"""Outline the L2 `road_sign_pictogram` boxes with SAM 3 (box prompt) so pictograms can become road_marking.

  .venv/Scripts/python src/sam_pictograms.py [--limit N]

For each rotated box: crop the full-resolution image around it (SAM sees the symbol at high resolution), prompt
SAM 3 with the box, keep the mask inside the rotated box, and turn it into polygons (one instance per box).
Writes data/review/pictograms/sam_outlines.json (polygons in full-image pixels; empty list = SAM found nothing).
Read-only on data/raw. Needs the gated facebook/sam3 weights (HF login).
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "review" / "pictograms"
MIN_FRAC = 0.01  # drop mask pieces smaller than 1 % of the box area


def boxes():
    """Yield (batch, image dict, annotation) for every pictogram, grouped by image."""
    for f in sorted(RAW.glob("*/annotations/level2.json")):
        d = json.load(open(f, encoding="utf-8"))
        pic = {c["id"] for c in d["categories"] if c["name"] == "road_sign_pictogram"}
        ims = {i["id"]: i for i in d["images"]}
        anns = sorted((a for a in d["annotations"] if a["category_id"] in pic), key=lambda a: a["image_id"])
        for a in anns:
            yield f.parts[-3], ims[a["image_id"]], a


def to_polys(mask, min_area):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, 1.0, True)
        if len(c) >= 3:
            out.append(c.reshape(-1).astype(float).tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="facebook/sam3")
    a = ap.parse_args()
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3TrackerProcessor.from_pretrained(a.model)
    model = Sam3TrackerModel.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()

    OUT.mkdir(parents=True, exist_ok=True)
    res, cur, img = [], None, None
    items = list(boxes())[: a.limit or None]
    for i, (batch, im, ann) in enumerate(items):
        key = f"{batch}/{im['file_name']}"
        if key != cur:
            cur, img = key, cv2.cvtColor(cv2.imread(str(RAW / batch / "images" / im["file_name"])), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        quad = np.array(ann["segmentation"][0], np.float32).reshape(-1, 2)
        x0, y0 = quad.min(0); x1, y1 = quad.max(0)
        pad = max(64.0, 0.5 * max(x1 - x0, y1 - y0))
        cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        cx1, cy1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
        crop = img[cy0:cy1, cx0:cx1]
        box = [[[float(x0 - cx0), float(y0 - cy0), float(x1 - cx0), float(y1 - cy0)]]]
        inputs = proc(images=crop, input_boxes=box, return_tensors="pt").to(dev)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.no_grad():
            o = model(**inputs, multimask_output=False)
        m = proc.post_process_masks(o.pred_masks.float().cpu(), inputs["original_sizes"].cpu())[0][0, 0].numpy()
        score = float(o.iou_scores.float().flatten()[0])
        inside = np.zeros(m.shape, np.uint8)
        cv2.fillPoly(inside, [np.round(quad - [cx0, cy0]).astype(np.int32)], 1)
        mask = (m > 0).astype(np.uint8) & inside
        box_area = float(cv2.contourArea(quad))
        polys = [(np.array(p).reshape(-1, 2) + [cx0, cy0]).reshape(-1).tolist()
                 for p in to_polys(mask, MIN_FRAC * box_area)]
        res.append({"image": key, "image_id": im["id"], "src_ann_id": ann["id"], "box": ann["segmentation"][0],
                    "polygons": polys, "sam_score": round(score, 3),
                    "fill": round(float(mask.sum()) / max(1.0, box_area), 3)})
        print(f"[{i+1}/{len(items)}] {key} ann {ann['id']}: {len(polys)} parts, score {score:.2f}, "
              f"fill {res[-1]['fill']:.2f}", flush=True)
    json.dump(res, open(OUT / "sam_outlines.json", "w", encoding="utf-8"))
    print(f"done: {len(res)} boxes, {sum(not r['polygons'] for r in res)} empty -> {OUT / 'sam_outlines.json'}")


if __name__ == "__main__":
    main()
