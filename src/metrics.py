"""Losses, sliding-window inference and evaluation metrics."""
import numpy as np
import torch
import torch.nn.functional as F
from skimage.morphology import skeletonize

IGNORE = 255  # same value as data.IGNORE / masks.py


# ---------- losses ----------
def bce_dice(logits, y, pos_weight=None, valid=None):
    """valid: 1 where the pixel counts, 0 for ignore regions (default: all count)."""
    v = torch.ones_like(y) if valid is None else valid
    bce = (F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none") * v).sum() / v.sum().clamp(min=1)
    p = torch.sigmoid(logits) * v
    y = y * v
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def skeleton_recall_loss(logits, skel):
    """Skeleton Recall (Kirchhoff et al., ECCV 2024): 1 - soft recall of the GT skeleton. Tiles without skeleton count 0."""
    p = torch.sigmoid(logits)
    s = skel.sum((1, 2, 3))
    rec = (p * skel).sum((1, 2, 3)) / s.clamp(min=1)
    return ((1 - rec) * (s > 0)).sum() / (s > 0).sum().clamp(min=1)


# ---------- inference ----------
def _weights(tile, device):
    """Gaussian blending window (sigma = tile/8, as nnU-Net / MONAI 'gaussian' mode)."""
    g = torch.arange(tile, device=device, dtype=torch.float32) - (tile - 1) / 2
    g = torch.exp(-(g ** 2) / (2 * (tile / 8) ** 2))
    w = g[:, None] * g[None, :]
    return (w / w.max()).clamp(min=1e-3)


@torch.no_grad()
def predict_image(model, img_chw, tile=1024, overlap=0.25, batch=4, scale=1.0, amp_dtype=torch.bfloat16, tta=False):
    """Whole-image probability map (H, W) on CPU float32. img_chw: normalised float32 numpy (3, H, W)."""
    dev = next(model.parameters()).device
    x = torch.from_numpy(img_chw).to(dev)[None]
    H, W = x.shape[-2:]
    if scale != 1.0:
        x = F.interpolate(x, scale_factor=scale, mode="area")
    h, w = x.shape[-2:]
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if (ph < h and pw < w) else "replicate")
    hh, ww = x.shape[-2:]
    stride = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, hh - tile + 1, stride)); xs = list(range(0, ww - tile + 1, stride))
    if ys[-1] != hh - tile: ys.append(hh - tile)
    if xs[-1] != ww - tile: xs.append(ww - tile)
    coords = [(y, x_) for y in ys for x_ in xs]
    acc = torch.zeros((hh, ww), device=dev); norm = torch.zeros((hh, ww), device=dev)
    wt = _weights(tile, dev)
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        xb = torch.cat([x[..., y:y + tile, x_:x_ + tile] for y, x_ in cs])
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
            if tta:  # D4 test-time augmentation
                p = 0
                for k in range(4):
                    for flip in (False, True):
                        t = torch.rot90(xb, k, (2, 3)); t = t.flip(3) if flip else t
                        o = torch.sigmoid(model(t).float())
                        o = o.flip(3) if flip else o
                        p = p + torch.rot90(o, -k, (2, 3))
                p = p / 8
            else:
                p = torch.sigmoid(model(xb).float())
        for (y, x_), pi in zip(cs, p[:, 0]):
            acc[y:y + tile, x_:x_ + tile] += pi * wt
            norm[y:y + tile, x_:x_ + tile] += wt
    prob = (acc / norm)[:h, :w]
    if scale != 1.0:
        prob = F.interpolate(prob[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return prob.float().cpu().numpy()


# ---------- metrics ----------
def image_metrics(prob, label, thr=0.5, cldice=True, cl_downscale=2):
    """label: uint8 (0 bg, 1 marking, 2 hard negative, 255 ignore). Returns counts and scores for one image."""
    pred = (prob >= thr) & (label != IGNORE)  # ignore pixels are neither rewarded nor punished
    gt = label == 1
    tp = int(np.count_nonzero(pred & gt)); fp = int(np.count_nonzero(pred & ~gt)); fn = int(np.count_nonzero(~pred & gt))
    hn = label == 2
    r = dict(tp=tp, fp=fp, fn=fn, gt_px=int(gt.sum()), pred_px=int(pred.sum()),
             hn_px=int(hn.sum()), fp_in_hn=int(np.count_nonzero(pred & hn)))
    r["iou"] = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")  # nan: empty GT and empty prediction
    r["precision"] = tp / (tp + fp) if (tp + fp) else float("nan")
    r["recall"] = tp / (tp + fn) if (tp + fn) else float("nan")
    r["f1"] = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan")
    r["fp_rate_hn"] = r["fp_in_hn"] / r["hn_px"] if r["hn_px"] else float("nan")
    if cldice and gt.any():
        # clDice (Shit et al., CVPR 2021) on a downscaled grid to keep skeletonisation cheap on 20 MP images
        s = cl_downscale
        g, p_ = gt[::s, ::s], pred[::s, ::s]
        sg, sp = skeletonize(g), skeletonize(p_)
        tprec = (sp & g).sum() / max(1, sp.sum())   # topology precision
        tsens = (sg & p_).sum() / max(1, sg.sum())   # topology sensitivity = skeleton recall
        r["skel_recall"] = float(tsens)
        r["cldice"] = float(2 * tprec * tsens / (tprec + tsens)) if (tprec + tsens) else 0.0
    return r


def summarize(rows, group_key=None):
    """Mean and sd over images (and over groups, e.g. place) plus pooled pixel scores."""
    def ms(vals):
        v = np.array([x for x in vals if x == x], dtype=float)
        return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))
    out = {}
    for m in ("iou", "precision", "recall", "f1", "cldice", "skel_recall", "fp_rate_hn"):
        out[f"{m}_img_mean"], out[f"{m}_img_sd"] = ms(r.get(m, float("nan")) for r in rows)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    out.update(pooled_iou=tp / max(1, tp + fp + fn), pooled_precision=tp / max(1, tp + fp),
               pooled_recall=tp / max(1, tp + fn), pooled_f1=2 * tp / max(1, 2 * tp + fp + fn),
               pooled_fp_rate_hn=sum(r["fp_in_hn"] for r in rows) / max(1, sum(r["hn_px"] for r in rows)),
               fp_px_on_empty_images=sum(r["fp"] for r in rows if r["gt_px"] == 0),
               n_images=len(rows))
    if group_key:
        groups = {}
        for r in rows:
            groups.setdefault(r[group_key], []).append(r)
        per = []
        for g in groups.values():
            t, f_, n = (sum(r[k] for r in g) for k in ("tp", "fp", "fn"))
            per.append(t / (t + f_ + n) if (t + f_ + n) else float("nan"))
        out["iou_place_mean"], out["iou_place_sd"] = ms(per)
        out["n_places"] = len(groups)
    return out
