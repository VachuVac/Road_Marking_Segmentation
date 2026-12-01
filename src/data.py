"""Training/eval data: online tiles from data/vdz (images) + data/masks, split lists from data/splits.

Keys keep the source form "<batch>/<file>"; file names are unique, so images are found in data/vdz by name.
Mask values: 0 background, 1 road marking, 2 look-alike, 255 ignore (excluded from loss and metrics).

Training follows docs/research/reports/Augmentation combinations and split handling.md, "recommended pipeline":
centre sampling -> ~920 px window -> D4 -> one Affine (p .3) -> CenterCrop 512 -> photometric -> one degradation
-> noise -> mask threshold. Marking and valid (= not ignore) masks are warped linearly as 0/255, thresholded at 128.
Augmentation is online and train-only; val/test are read whole by evaluate.py.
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
    """

    def __init__(self, keys, tile=512, scale=1.0, k=1, aug="full", p_fg=0.5, p_hn=0.2,
                 tiles_per_epoch=4000, skeleton=False, seed=0):
        self.keys, self.tile, self.scale, self.k = keys, tile, scale, k
        self.p_fg, self.p_hn, self.n, self.skeleton = p_fg, p_hn, tiles_per_epoch // k, skeleton
        self.window = int(np.ceil(tile * np.sqrt(2) / 0.8)) + 8 if aug in ("affine", "photo", "full") else tile
        self.aug = build_aug(tile, aug)
        self.seed = seed
        self.centres = [self._centres(k_) for k_ in keys]  # subsampled pixel coords per class, for sampling
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(build_decoded, keys))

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
