"""Training/eval data: online tiles from data/vdz (images) + data/masks, split lists from data/splits.

Keys keep the source form "<batch>/<file>"; file names are unique, so images are found in data/vdz by name.
Mask values: 0 background, 1 road marking, 2 look-alike, 255 ignore (excluded from loss and metrics).

Training follows docs/research/reports/Augmentation combinations and split handling.md, "recommended pipeline":
centre sampling -> ~920 px window -> D4 -> one Affine (p .3) -> CenterCrop 512 -> photometric -> one degradation
-> noise -> mask threshold. Marking and valid (= not ignore) masks are warped linearly as 0/255, thresholded at 128.
Augmentation is online and train-only; val/test are read whole by evaluate.py.

Optional copy-paste (data.copy_paste = probability per tile, 0 = off, ablation arm S6): objects of train images
(connected components of road marking and of look-alikes) are pasted into the raw window *before* D4/Affine and
the photometric chain, so pasted and native pixels share every later transform. See TrainTiles._paste.
"""
import functools, os, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
VDZ, MASKS, SPLITS = ROOT / "data" / "vdz", ROOT / "data" / "masks", ROOT / "data" / "splits"
IGNORE = 255  # mask value excluded from loss and metrics (red surface in pictograms, see masks.py)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet stats; DINOv3 LVD weights use the same
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_split(split):
    return [l.strip() for l in (SPLITS / f"{split}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


@functools.lru_cache(maxsize=None)
def _vdz_images():
    return {p.name: p for p in VDZ.glob("*/*/images/*")}


def image_path(key):
    return _vdz_images()[key.split("/")[1]]


def mask_path(key):
    b, f = key.split("/")
    return MASKS / b / (Path(f).stem + ".png")


def load_image(key):
    img = cv2.imread(str(image_path(key)), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(image_path(key))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(key):
    m = cv2.imread(str(mask_path(key)), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(mask_path(key))
    return m


def _decoded_paths(key):
    mp = mask_path(key)
    d = ROOT / "data" / "cache" / "decoded" / mp.parent.name
    return (image_path(key), d / (mp.stem + "_img.npy"), load_image), (mp, d / (mp.stem + "_mask.npy"), load_mask)


def build_decoded(key):
    """Raw uint8 copies of image and mask (data/cache/decoded/), so training crops don't decode the whole JPEG/PNG.

    Pixel-identical to load_image/load_mask; rebuilt when the source file is newer (e.g. after a label change).
    """
    for src, f, loader in _decoded_paths(key):
        if f.is_file() and f.stat().st_mtime >= src.stat().st_mtime:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, loader(key))
        os.replace(tmp, f)  # atomic: concurrent runs may build the same file


def load_decoded(key):
    """(image, mask) as read-only memory maps of the decoded cache; call build_decoded first."""
    (_, fi, _), (_, fm, _) = _decoded_paths(key)
    return np.load(fi, mmap_mode="r"), np.load(fm, mmap_mode="r")


def worker_init(_):
    cv2.setNumThreads(1)  # many loader workers per run: keep OpenCV from oversubscribing the CPUs


def normalize(img_u8):
    return ((img_u8.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


# copy-paste object bank (data.copy_paste)
CP_MIN_AREA = 64      # source px; smaller components are mostly annotation crumbs
CP_MAX_FRAC = 0.05     # components over 5 % of the image are skipped (e.g. one look-alike polygon over a whole photo)
CP_MAX_SIDE = 320     # source px; longer thin objects (width <= 80 px: lines, curbs) are cut to a random window
CP_MARGIN = 4         # px of the source's own surroundings pasted with the object and feathered into the destination
CP_P_HN = 0.6         # share of pastes that are look-alikes: false positives on them are the main failure mode
CP_MAX_OBJECTS = 3    # 1..3 objects per pasted tile
CP_MIN_SHRINK = 0.8 * 0.6  # smallest Affine scale x smallest Downscale later in the chain (thin-line rule)


def _objects(key):
    """Bank rows (cls, x, y, w, h, area, width*10) of the class-1/2 components of one mask; call build_decoded first.

    width ~ 4 x mean distance-to-edge over the component (exact for a long straight stripe). Cached in
    data/cache/objects/ and rebuilt when the mask is newer, like the centres cache.
    """
    mp = mask_path(key)
    cache = ROOT / "data" / "cache" / "objects" / mp.parent.name / (mp.stem + ".npy")
    if cache.is_file() and cache.stat().st_mtime >= mp.stat().st_mtime:
        return np.load(cache)
    m = np.asarray(load_decoded(key)[1])
    rows = []
    for c in (1, 2):
        b = (m == c).astype(np.uint8)
        if not b.any():
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        dt = cv2.distanceTransform(b, cv2.DIST_L2, 3)
        dsum = np.bincount(lab.ravel(), weights=dt.ravel(), minlength=n)
        for j in range(1, n):
            x, y, w, h, area = (int(v) for v in st[j])
            if CP_MIN_AREA <= area <= CP_MAX_FRAC * m.size:
                rows.append((c, x, y, w, h, area, int(min(40 * dsum[j] / area, 9999))))
    arr = np.array(rows, np.int32).reshape(-1, 7)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, cache)
    return arr


def build_aug(tile, level="full"):
    """level: 'paper' (H/V flips only, the previous author's), 'd4', 'affine', 'photo', 'full' (A0..A4 ablation arms)."""
    t = []
    if level == "paper":
        t += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]
    else:
        t += [A.SquareSymmetry(p=1.0)]
    if level in ("affine", "photo", "full"):
        t += [A.Affine(rotate=(-45, 45), scale=(0.8, 1.25), interpolation=cv2.INTER_LINEAR,
                       mask_interpolation=cv2.INTER_LINEAR, p=0.3)]
    t += [A.CenterCrop(tile, tile)]
    if level in ("photo", "full"):
        t += [A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.2, p=0.4),
              A.RandomGamma(gamma_limit=(80, 125), p=0.3),
              # default blackbody range (3000-15000 K) gave strong orange/blue casts in the preview; keep it mild
              A.PlanckianJitter(temperature_limit=(4500, 8500), p=0.2)]
    if level == "full":
        t += [A.OneOf([A.Downscale(scale_range=(0.6, 0.9),
                                   interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}),
                       A.GaussianBlur(sigma_limit=(0.3, 1.0)),
                       A.ImageCompression(quality_range=(60, 95))], p=0.25),
              A.GaussNoise(std_range=(0.005, 0.02), p=0.1)]
    return A.Compose(t, mask_interpolation=cv2.INTER_LINEAR)


class TrainTiles(Dataset):
    """Each item: k random tiles from one training image (k>1 = repeated augmentation, ablation S5).

    Centre sampling per tile: p_fg on a road-marking pixel (+-18 % tile shift), p_hn on a hard-negative pixel,
    otherwise uniform. scale<1 trains at reduced resolution (window read at tile/scale, resized to tile).
    copy_paste: probability per tile of pasting 1-3 objects from the training images (see _paste).
    """

    def __init__(self, keys, tile=512, scale=1.0, k=1, aug="full", p_fg=0.5, p_hn=0.2,
                 tiles_per_epoch=4000, skeleton=False, seed=0, copy_paste=0.0):
        self.keys, self.tile, self.scale, self.k = keys, tile, scale, k
        self.p_fg, self.p_hn, self.n, self.skeleton = p_fg, p_hn, tiles_per_epoch // k, skeleton
        self.window = int(np.ceil(tile * np.sqrt(2) / 0.8)) + 8 if aug in ("affine", "photo", "full") else tile
        self.aug = build_aug(tile, aug)
        self.seed = seed
        self.centres = [self._centres(k_) for k_ in keys]  # subsampled pixel coords per class, for sampling
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(build_decoded, keys))
        self.copy_paste, self.bank = copy_paste, {}
        if copy_paste > 0:  # object bank: train keys only (the keys this dataset gets)
            with ThreadPoolExecutor(16) as ex:
                objs = list(ex.map(_objects, keys))
            allo = np.concatenate([np.c_[np.full(len(o), i, np.int32), o] for i, o in enumerate(objs)])
            # objects larger than CP_MAX_SIDE get cut to a window; that only works for thin ones (lines, curbs).
            # A cut of a wide filled region would paste a square of foreign texture, so those are left out.
            allo = allo[(allo[:, 4:6].max(1) <= CP_MAX_SIDE) | (allo[:, 7] <= CP_MAX_SIDE * 10 // 4)]
            self.bank = {c: allo[allo[:, 1] == c] for c in (1, 2) if (allo[:, 1] == c).any()}
            print("copy-paste bank: " + ", ".join(f"class {c}: {len(v)} objects" for c, v in self.bank.items()))

    @staticmethod
    def _centres(key, stride=8):
        # cached next to the mask; rebuilt automatically when the mask is newer (e.g. after re-annotation)
        mp = mask_path(key)
        cache = ROOT / "data" / "cache" / "centres" / mp.parent.name / (mp.stem + ".npz")
        if cache.is_file() and cache.stat().st_mtime >= mp.stat().st_mtime:
            z = np.load(cache)
            return z["fg"], z["hn"], int(z["h"]), int(z["w"])
        m = load_mask(key)
        h, w = m.shape
        m = m[::stride, ::stride]
        fg = (np.argwhere(m == 1) * stride).astype(np.int32)
        hn = (np.argwhere(m == 2) * stride).astype(np.int32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, fg=fg, hn=hn, h=h, w=w)
        return fg, hn, h, w

    def __len__(self):
        return self.n

    def _crop(self, img, m, cy, cx, win):
        h, w = m.shape
        y0 = int(np.clip(cy - win // 2, 0, max(0, h - win)))
        x0 = int(np.clip(cx - win // 2, 0, max(0, w - win)))
        ci, cm = np.array(img[y0:y0 + win, x0:x0 + win]), np.array(m[y0:y0 + win, x0:x0 + win])  # copy out of memmap
        if ci.shape[0] < win or ci.shape[1] < win:  # image smaller than window: reflect-pad image, mask stays 0
            ph, pw = win - ci.shape[0], win - ci.shape[1]
            ci = cv2.copyMakeBorder(ci, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            cm = cv2.copyMakeBorder(cm, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        return ci, cm

    def _paste_sites(self, ci, cm):
        """Candidate paste centres (window coords, stride-8 grid) inside the part of the window that survives the
        centre crop. Road-like = grey (HSV S < 60, 35 < V < 200) and not an object; preferred within 64 px of the
        tile's own marking/look-alike pixels. Fallbacks: any grey pixel, then anything not marking."""
        st, win = 8, ci.shape[0]
        half = int(win * self.tile / self.window / 2)  # half the final tile, in window px (before the affine zoom)
        lo, hi = max(0, win // 2 - half), min(win, win // 2 + half)
        hsv = cv2.cvtColor(np.ascontiguousarray(ci[lo:hi:st, lo:hi:st]), cv2.COLOR_RGB2HSV)
        lab = cm[lo:hi:st, lo:hi:st]
        obj = ((lab == 1) | (lab == 2)).astype(np.uint8)
        grey = (hsv[..., 1] < 60) & (hsv[..., 2] > 35) & (hsv[..., 2] < 200) & (obj == 0)
        near = cv2.dilate(obj, np.ones((17, 17), np.uint8)).astype(bool) & grey
        for cand in (near, grey, lab != 1):
            yx = np.argwhere(cand)
            if len(yx) >= 4:
                return yx * st + lo
        return np.argwhere(np.ones_like(lab, bool)) * st + lo

    def _paste(self, rng, ci, cm):
        """Paste 1..CP_MAX_OBJECTS bank objects into the raw window ci/cm (in place, at source resolution).

        Object = its bbox (or a random CP_MAX_SIDE window of a long one); footprint = the pixels of its class dilated
        by CP_MARGIN (so a rim of its own surroundings comes along), Gaussian-feathered into the alpha. Rotated by
        k*90 deg +-15 deg, scaled 0.8-1.25 but never below the thin-line rule (width x scale x 0.8 x 0.6 >= 2 px).
        Labels travel with the pixels: where alpha >= 0.5 the destination label, ignore included, is replaced by the
        source label (0, 1, 2 or the source's own 255); feathered pixels below 0.5 keep the destination label.
        A site whose footprint would cover > 1 % destination marking is re-drawn (4 tries, then the object is skipped).
        """
        sites, win = self._paste_sites(ci, cm), ci.shape[0]
        for _ in range(rng.randint(1, CP_MAX_OBJECTS)):
            c = 2 if 2 in self.bank and (1 not in self.bank or rng.random() < CP_P_HN) else 1
            ki, _, x, y, w, h, _, wid10 = (int(v) for v in self.bank[c][rng.randrange(len(self.bank[c]))])
            simg, slab = load_decoded(self.keys[ki])
            for _ in range(3):  # long objects: a random window of the bbox that still holds enough object pixels
                x0 = max(0, x + rng.randrange(max(1, w - CP_MAX_SIDE + 1)) - CP_MARGIN)
                y0 = max(0, y + rng.randrange(max(1, h - CP_MAX_SIDE + 1)) - CP_MARGIN)
                x1 = min(slab.shape[1], x0 + min(w, CP_MAX_SIDE) + 2 * CP_MARGIN)
                y1 = min(slab.shape[0], y0 + min(h, CP_MAX_SIDE) + 2 * CP_MARGIN)
                pl = np.array(slab[y0:y1, x0:x1])
                if (pl == c).sum() >= CP_MIN_AREA:
                    break
            pi = np.array(simg[y0:y1, x0:x1])
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CP_MARGIN + 1, 2 * CP_MARGIN + 1))
            alpha = cv2.GaussianBlur(cv2.dilate((pl == c).astype(np.uint8), ker).astype(np.float32), (5, 5), 1.0)
            smin = min(1.0, 2.0 / (max(wid10, 1) / 10 * CP_MIN_SHRINK * self.scale))
            s = rng.uniform(max(0.8, smin), 1.25)
            ph, pw = pl.shape
            d = int(np.ceil(np.hypot(ph, pw) * s)) + 2
            M = cv2.getRotationMatrix2D((pw / 2, ph / 2), 90 * rng.randrange(4) + rng.uniform(-15, 15), s)
            M[:, 2] += (d / 2 - pw / 2, d / 2 - ph / 2)
            wi = cv2.warpAffine(pi, M, (d, d), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            wa = cv2.warpAffine(alpha, M, (d, d), flags=cv2.INTER_LINEAR, borderValue=0)
            wl = np.zeros((d, d), np.uint8)
            for v in (IGNORE, 2, 1):  # each label warped linearly as 0/255 and thresholded at 128, as in the chain
                ind = cv2.warpAffine(np.where(pl == v, 255, 0).astype(np.uint8), M, (d, d), flags=cv2.INTER_LINEAR)
                wl[ind >= 128] = v
            for _ in range(4):
                cy, cx = (int(v) for v in sites[rng.randrange(len(sites))])
                ay, ax = max(0, d // 2 - cy), max(0, d // 2 - cx)  # top-left in the warped patch
                by, bx = max(0, cy - d // 2), max(0, cx - d // 2)  # top-left in the window
                hh, ww = min(d - ay, win - by), min(d - ax, win - bx)
                a = wa[ay:ay + hh, ax:ax + ww]
                on = a > 0.02  # the whole footprint, feather included
                if (cm[by:by + hh, bx:bx + ww][on] == 1).sum() <= 0.01 * on.sum():
                    break
            else:
                continue  # no site that leaves the destination's markings alone: skip this object
            on = a >= 0.5
            dst = ci[by:by + hh, bx:bx + ww]
            dst[:] = (dst * (1 - a[..., None]) + wi[ay:ay + hh, ax:ax + ww] * a[..., None] + 0.5).astype(np.uint8)
            cm[by:by + hh, bx:bx + ww][on] = wl[ay:ay + hh, ax:ax + ww][on]

    def __getitem__(self, idx):
        rng = random.Random((self.seed, idx, torch.initial_seed()).__hash__())
        i = rng.randrange(len(self.keys))
        key = self.keys[i]
        img, lab = load_decoded(key)
        fg, hn, _, _ = self.centres[i]
        win = int(round(self.window / self.scale))
        xs, ys, vs, ss = [], [], [], []
        for _ in range(self.k):
            r = rng.random()
            if r < self.p_fg and len(fg):
                cy, cx = fg[rng.randrange(len(fg))]
                cy += int(rng.uniform(-0.18, 0.18) * self.tile / self.scale)
                cx += int(rng.uniform(-0.18, 0.18) * self.tile / self.scale)
            elif r < self.p_fg + self.p_hn and len(hn):
                cy, cx = hn[rng.randrange(len(hn))]
            else:
                cy, cx = rng.randrange(lab.shape[0]), rng.randrange(lab.shape[1])
            ci, cm = self._crop(img, lab, cy, cx, win)
            cp = getattr(self, "copy_paste", 0.0)  # getattr: a dataset pickled by an older data.py still loads
            if cp and rng.random() < cp:  # off: no extra RNG draw, items unchanged
                self._paste(rng, ci, cm)
            ms = [np.where(cm == 1, 255, 0).astype(np.uint8), np.where(cm == IGNORE, 0, 255).astype(np.uint8)]
            if self.scale != 1.0:
                ci = cv2.resize(ci, (self.window, self.window), interpolation=cv2.INTER_AREA)
                ms = [cv2.resize(m_, (self.window, self.window), interpolation=cv2.INTER_LINEAR) for m_ in ms]
            out = self.aug(image=ci, masks=ms)
            y = (out["masks"][0] >= 128).astype(np.float32)
            xs.append(normalize(out["image"]))
            ys.append(y[None]); vs.append((out["masks"][1] >= 128).astype(np.float32)[None])
            if self.skeleton:
                ss.append(skeletonize(y > 0).astype(np.float32)[None])
        item = {"image": torch.from_numpy(np.stack(xs)), "mask": torch.from_numpy(np.stack(ys)),
                "valid": torch.from_numpy(np.stack(vs))}
        if self.skeleton:
            item["skel"] = torch.from_numpy(np.stack(ss))
        return item


def collate_k(batch):
    """Flatten the k tiles of each item into the batch dimension."""
    return {k: torch.cat([b[k] for b in batch]) for k in batch[0]}
