"""Run a trained model on one large orthophoto (GeoTIFF or any image Pillow reads), block by block.

  .venv/Scripts/python src/predict_ortho.py --model models/s3_dpt_dinov3_vit_l_t768_seed1 --thr 0.40 --tta \
      --input "Inputs/<site>/<ortho>.tif" --out runs/ortho_<site>/ortho_s1

The orthophoto is read into RAM (612 MP RGBA = 2.4 GB) and cut into blocks (--block, default 8192 px) with a margin
(--margin, 512 px) so that tile borders inside a block never meet a block edge. Each block goes through the same
sliding-window inference as predict.py (model's eval tile/overlap, optional D4 TTA, --scale). Blocks with no valid
pixels (alpha 0) are skipped. Outputs, pixel-aligned with the input but WITHOUT georeferencing (no location in files):
  prob.png      probability x 255 (8-bit), 0 outside the valid area
  mask.png      255 = road marking (prob >= thr)
  overview.jpg  downscaled overlay (--width)
  timing.json   read / inference / write seconds, megapixels processed
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from data import normalize
from metrics import predict_image
from models import build_model
from predict import overlay

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--block", type=int, default=8192)
    ap.add_argument("--margin", type=int, default=512)
    ap.add_argument("--width", type=int, default=6000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(a.model) / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"]); model.load_state_dict(ck["model"]); model.to(dev).eval()
    del ck
    ev, scale = cfg["eval"], a.scale or cfg["data"]["scale"]

    t0 = time.time()
    im = Image.open(a.input)
    arr = np.asarray(im.convert("RGBA") if im.mode not in ("RGB", "RGBA") else im)
    rgb = np.ascontiguousarray(arr[..., :3])
    valid = arr[..., 3] > 0 if arr.shape[-1] == 4 else np.ones(arr.shape[:2], bool)
    del arr, im
    H, W = valid.shape
    t_read = time.time() - t0
    print(f"{W}x{H}, valid {valid.mean()*100:.1f}%, read {t_read:.0f}s; tile {ev['tile']} overlap {ev['overlap']} "
          f"scale {scale} tta {a.tta} thr {a.thr}", flush=True)

    prob8 = np.zeros((H, W), np.uint8)
    B, M = a.block, a.margin
    blocks = [(y, x) for y in range(0, H, B) for x in range(0, W, B)]
    t1, mp = time.time(), 0.0
    for i, (y, x) in enumerate(blocks, 1):
        y1, x1 = min(H, y + B), min(W, x + B)
        if not valid[y:y1, x:x1].any():
            continue
        ya, xa, yb, xb = max(0, y - M), max(0, x - M), min(H, y1 + M), min(W, x1 + M)
        with torch.no_grad():
            p = predict_image(model, normalize(rgb[ya:yb, xa:xb]), tile=ev["tile"], overlap=ev["overlap"],
                              batch=ev["batch"], scale=scale, tta=a.tta)
        prob8[y:y1, x:x1] = np.clip(p[y - ya:y1 - ya, x - xa:x1 - xa] * 255 + 0.5, 0, 255).astype(np.uint8)
        mp += (yb - ya) * (xb - xa) / 1e6
        print(f"block {i}/{len(blocks)} done, {time.time()-t1:.0f}s", flush=True)
        torch.cuda.empty_cache()
    t_inf = time.time() - t1
    prob8[~valid] = 0

    t2 = time.time()
    mask = prob8 >= int(round(a.thr * 255))
    cv2.imwrite(str(out / "prob.png"), prob8)
    cv2.imwrite(str(out / "mask.png"), mask.astype(np.uint8) * 255)
    ov = overlay(rgb, mask, a.width)
    vs = cv2.resize(valid.astype(np.uint8), (ov.shape[1], ov.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
    ov[vs] = 255
    cv2.imwrite(str(out / "overview.jpg"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    t_write = time.time() - t2
    tm = {"width": W, "height": H, "valid_share": float(valid.mean()), "megapixels_inferred": round(mp, 1),
          "scale": scale, "tta": a.tta, "thr": a.thr, "read_s": round(t_read, 1), "inference_s": round(t_inf, 1),
          "write_s": round(t_write, 1), "marking_share_of_valid": float(mask[valid].mean())}
    json.dump(tm, open(out / "timing.json", "w"), indent=2)
    print(json.dumps(tm), flush=True)


if __name__ == "__main__":
    main()
