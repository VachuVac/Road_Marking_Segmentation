"""Run a trained model on new images (no labels): a binary mask and an overlay per image.

  .venv/Scripts/python src/predict.py --model models/s3_dpt_dinov3_vit_l_t768_seed1 --thr 0.40 --tta \
      --input Inputs/OPJAK_aurel --out outputs/opjak_aurel_dpt_vit_l_seed1

Procedure (the same as in evaluation): the whole image at full resolution (model's data.scale, 1.0 for DPT-L),
ImageNet normalisation, sliding window with the model's eval tile (1024 px) and overlap (0.25, Hann-weighted
blending), optional D4 TTA (8 views averaged), threshold on the probability (chosen on val). No downscaling.
Outputs per image (under <out>/<parent folder name>/ when --list is used):
  <stem>_mask.png     original size, 255 = road marking, 0 = background
  <stem>_overlay.jpg  downscaled to --width, road marking filled green and outlined
  <stem>_prob.png     with --save-prob: probability x 255 (8-bit), original size, raw pixel orientation
--list FILE takes image paths (one per line) instead of --input; --shard i/n processes every n-th of them.
Pixels are read in raw sensor orientation (EXIF orientation ignored), so masks align with photogrammetry cameras.
timing.jsonl in <out> gets one line per image (seconds).
Images are read and written with OpenCV, so no EXIF (and no GPS) reaches the outputs.
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch

from data import normalize
from metrics import predict_image
from models import build_model

cv2.setNumThreads(8)
EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def overlay(img, mask, width):
    s = min(1.0, width / img.shape[1])
    base = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    grow = max(1, int(round(1 / s)))
    m = cv2.dilate(mask.astype(np.uint8), np.ones((grow, grow), np.uint8)) if grow > 1 else mask.astype(np.uint8)
    m = cv2.resize(m, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    base[m] = (0.5 * base[m] + 0.5 * np.array([0, 230, 0])).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(base, cnts, -1, (0, 230, 0), max(2, base.shape[1] // 800), cv2.LINE_AA)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="run or models/ folder with best.pt")
    ap.add_argument("--input", default=None)
    ap.add_argument("--list", default=None, help="text file with one image path per line")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th image starting at i")
    ap.add_argument("--save-prob", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, required=True, help="threshold chosen on val")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--scale", type=float, default=None, help="override the model's data.scale (default: as trained)")
    ap.add_argument("--width", type=int, default=3000, help="overlay width in px")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(a.model) / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"]); model.load_state_dict(ck["model"]); model.to(dev).eval()
    del ck
    ev, scale = cfg["eval"], a.scale or cfg["data"]["scale"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.list:
        files = [Path(l.strip()) for l in open(a.list, encoding="utf-8") if l.strip()]
    else:
        files = sorted(p for p in Path(a.input).iterdir() if p.suffix.lower() in EXT)
    si, sn = map(int, a.shard.split("/"))
    files = files[si::sn]
    print(f"{len(files)} images; tile {ev['tile']} overlap {ev['overlap']} scale {scale} tta {a.tta} thr {a.thr}", flush=True)
    for i, p in enumerate(files, 1):
        t0 = time.time()
        od = out / p.parent.name if a.list else out
        od.mkdir(parents=True, exist_ok=True)
        if (od / f"{p.stem}_mask.png").exists():
            continue  # resume
        bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); del bgr
        with torch.no_grad():
            prob = predict_image(model, normalize(img), tile=ev["tile"], overlap=ev["overlap"], batch=ev["batch"],
                                 scale=scale, tta=a.tta)
        t_inf = time.time() - t0
        mask = prob >= a.thr
        if a.save_prob:
            cv2.imwrite(str(od / f"{p.stem}_prob.png"), np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8))
        cv2.imwrite(str(od / f"{p.stem}_overlay.jpg"), cv2.cvtColor(overlay(img, mask, a.width), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(od / f"{p.stem}_mask.png"), mask.astype(np.uint8) * 255)  # last: marks the image done
        with open(out / "timing.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"image": p.name, "w": img.shape[1], "h": img.shape[0], "inference_s": round(t_inf, 2),
                                "total_s": round(time.time() - t0, 2)}) + "\n")
        print(f"[{i}/{len(files)}] {p.name} {img.shape[1]}x{img.shape[0]}  marking {mask.mean()*100:.2f}% of px  "
              f"{time.time()-t0:.0f}s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
