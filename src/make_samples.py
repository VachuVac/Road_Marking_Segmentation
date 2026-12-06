"""Visual examples of predictions, one file per view. Val by default; --split test --all draws every test
image for a model already scored with --final (drawing only: nothing here may be used for tuning).

  .venv/Scripts/python src/make_samples.py --models runs/A runs/B --thr 0.45 --out outputs/val_samples

The prediction is the mean of the models' probabilities (one model = that model alone). For each picked image:
  NN_<why>_<key>_1_photo.jpg       the photo
  NN_<why>_<key>_2_prediction.jpg  prediction: green = correct marking, red = false marking, blue = missed marking
Masks are drawn after downscaling, filled and outlined with thick lines, so thin markings stay visible.
Images are picked from the first model's eval_<split>[_tta]/per_image.csv (best, middle, worst, look-alike-heavy),
or all of them with --all (named place, then key).
JPEG via OpenCV (no EXIF, so no GPS). outputs/ is git-ignored: the photos show accident sites.
"""
import argparse, csv
from pathlib import Path

import cv2
import numpy as np
import torch

from data import ROOT, load_image, load_mask, normalize
from metrics import predict_image
from models import build_model


def pick(per_image_csv, n):
    rows = list(csv.DictReader(open(per_image_csv, encoding="utf-8")))
    fg = sorted([r for r in rows if float(r["gt_px"]) > 0], key=lambda r: float(r["iou"]))
    k = max(1, n // 4)
    mid = len(fg) // 2
    chosen = {r["image"]: "worst" for r in fg[:k]}
    chosen.update({r["image"]: "typical" for r in fg[mid - k // 2: mid - k // 2 + k]})
    chosen.update({r["image"]: "best" for r in fg[-k:]})
    for r in sorted(rows, key=lambda r: -float(r["hn_px"])):
        if len(chosen) >= n:
            break
        chosen.setdefault(r["image"], "lookalikes")
    return chosen


def small(mask, s, grow):
    """Downscale a binary mask keeping thin lines: dilate first, then nearest resize."""
    m = mask.astype(np.uint8)
    if grow > 1:
        m = cv2.dilate(m, np.ones((grow, grow), np.uint8))
    return cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0


def paint(img, mask, color, alpha=0.5, thick=3):
    m = mask.astype(np.uint8)
    img[mask] = ((1 - alpha) * img[mask] + alpha * np.array(color)).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, color, thick, cv2.LINE_AA)


def banner(img, text):
    h = max(36, img.shape[0] // 28)
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, int(h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, h / 48, (0, 0, 0), max(1, h // 22), cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5, help="threshold on the (mean) probability, chosen on val")
    ap.add_argument("--label", default="ensemble DPT-L + UperNet-B")
    ap.add_argument("--out", default="outputs/val_samples")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--width", type=int, default=2400)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--all", action="store_true", help="every image of the split")
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for r in a.models:
        ck = torch.load(Path(r) / "best.pt", map_location="cpu", weights_only=False)
        m = build_model(ck["cfg"]["model"]); m.load_state_dict(ck["model"]); m.to(dev).eval()
        models.append((m, ck["cfg"]))
        del ck

    csv_path = Path(a.models[0]) / f"eval_{a.split}{'_tta' if a.tta else ''}" / "per_image.csv"
    if a.split == "test" and not csv_path.exists():
        raise SystemExit("Draw test only for a model already scored once with --final.")
    if a.all:
        rows = sorted(csv.DictReader(open(csv_path, encoding="utf-8")), key=lambda r: (int(r["place"]), r["image"]))
        chosen = {r["image"]: f"place{r['place']}" for r in rows}
    else:
        chosen = pick(csv_path, a.n)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for i, (key, why) in enumerate(chosen.items(), 1):
        img, lab = load_image(key), load_mask(key)
        x = normalize(img)
        with torch.no_grad():
            prob = np.mean([np.asarray(predict_image(m, x, tile=c["eval"]["tile"], overlap=c["eval"]["overlap"],
                                                     batch=c["eval"]["batch"], scale=c["data"]["scale"], tta=a.tta))
                            for m, c in models], 0)
        valid = lab != 255
        pred, gt = (prob >= a.thr) & valid, (lab == 1) & valid
        iou = (pred & gt).sum() / max(1, (pred | gt).sum())

        s = min(1.0, a.width / img.shape[1])
        grow = max(1, int(round(1 / s)))
        base = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        thick = max(2, base.shape[1] // 600)
        stem = f"{i:03d}_{why}_{key.replace('/', '_').rsplit('.', 1)[0]}"
        save = lambda im, suffix: cv2.imwrite(str(out / f"{stem}_{suffix}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                                              [cv2.IMWRITE_JPEG_QUALITY, 90])

        save(banner(base.copy(), f"{key}  ({why})"), "1_photo")

        pb = base.copy()
        paint(pb, small(gt & ~pred, s, grow), (30, 90, 255), 0.6, thick)    # missed
        paint(pb, small(pred & ~gt, s, grow), (255, 30, 30), 0.6, thick)    # false
        paint(pb, small(pred & gt, s, grow), (0, 230, 0), 0.5, thick)       # correct
        txt = f"IoU {iou:.3f}" if gt.any() else f"no marking in label, {int(pred.sum())} px predicted"
        save(banner(pb, f"{a.label}: {txt}   green = correct, red = false, blue = missed"), "2_prediction")
        print(f"[{i}/{len(chosen)}] {stem}  {txt}", flush=True)


if __name__ == "__main__":
    main()
