"""Turn SAM's pictogram outlines into road_marking candidates (rules: docs/decisions.md, 2026-11-19).

  .venv/Scripts/python src/refine_pictograms.py

Per SAM outline (data/review/pictograms/sam_outlines.json):
  1. duplicate of hand-drawn road_marking (IoU >= 0.7 with one instance, or >= 70 % covered) -> dropped;
     hand-drawn counts as confidence 1.0, so it always wins. No score floor.
  2. paint only: keep pixels brighter than a per-box Otsu threshold on lightness (drops asphalt and coloured
     surface); if that leaves < 10 % (low contrast, e.g. faded), SAM's outline is kept as is.
     Red surface inside the outline becomes an ignore region (ignore_polygons): not rewarded, not punished.
  3. pixels already covered by road_marking are removed, so hand-drawn polygons are never changed.
Writes data/review/pictograms/sam_final.json. CPU only; reads data/raw, never writes it.
"""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW, REVIEW = ROOT / "data" / "raw", ROOT / "data" / "review" / "pictograms"
DUP = 0.7          # IoU or coverage for "same marking"
MIN_FRAC = 0.01    # drop pieces under 1 % of the box area
LOW_CONTRAST = 0.1  # paint step kept < 10 % of SAM's outline -> keep SAM's outline
RED_A = 10         # Lab a* above neutral (128) for red surface; orange street light is excluded by a* >= 1.5 b*


def rast(polys, o, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(p, float).reshape(-1, 2) - o).astype(np.int32) for p in polys], 1)
    return m


def to_polys(mask, min_area, o):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # shortcut: outer contours only, so rings (wheels, 'O') get filled; the owner fixes these in the tool
    return [(cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) + o).reshape(-1).astype(float).tolist()
            for c in cnts if cv2.contourArea(c) >= min_area and len(cv2.approxPolyDP(c, 1.0, True)) >= 3]


def clean(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, np.uint8); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def main():
    sam = json.load(open(REVIEW / "sam_outlines.json", encoding="utf-8"))
    hand, img_cache = {}, {}
    def hand_inst(batch, image_id):
        if batch not in hand:
            d = json.load(open(RAW / batch / "annotations" / "level3.json", encoding="utf-8"))
            rm = {c["id"] for c in d["categories"] if c["name"] == "road_marking"}
            hand[batch] = defaultdict(list)
            for a in d["annotations"]:
                if a["category_id"] in rm:
                    hand[batch][a["image_id"]].append(a["segmentation"])
        return hand[batch][image_id]

    out, stats = [], defaultdict(int)
    for s in sam:
        r = {k: s[k] for k in ("image", "image_id", "src_ann_id", "box", "sam_score")}
        if not s["polygons"]:
            out.append(dict(r, status="empty", polygons=[])); stats["empty"] += 1; continue
        batch, fn = s["image"].split("/")
        q = np.asarray(s["box"], float).reshape(-1, 2)
        o = np.floor(q.min(0) - 50).clip(0)
        shape = tuple((np.ceil(q.max(0) + 50) - o).astype(int))[::-1]
        m = rast(s["polygons"], o, shape)
        cover, best = np.zeros_like(m), 0.0
        for seg in hand_inst(batch, s["image_id"]):
            k = rast(seg, o, shape)
            if (m & k).any():
                best = max(best, (m & k).sum() / (m | k).sum()); cover |= k
        cov = float((m & cover).sum() / m.sum())
        r.update(dup_iou=round(best, 3), dup_cov=round(cov, 3))
        if best >= DUP or cov >= DUP:
            out.append(dict(r, status="duplicate", polygons=[])); stats["duplicate"] += 1; continue

        if s["image"] not in img_cache:
            img_cache.clear(); img_cache[s["image"]] = cv2.imread(str(RAW / batch / "images" / fn))
        img = img_cache[s["image"]]
        y0, x0 = int(o[1]), int(o[0])
        win = img[y0:y0 + shape[0], x0:x0 + shape[1]]
        m, cover = m[:win.shape[0], :win.shape[1]], cover[:win.shape[0], :win.shape[1]]
        box = rast([s["box"]], o, m.shape)
        L = cv2.cvtColor(win, cv2.COLOR_BGR2LAB)[:, :, 0]
        t, _ = cv2.threshold(L[box == 1].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        min_area = MIN_FRAC * float(box.sum())
        paint = cv2.morphologyEx(((L > t) & (m == 1)).astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) & box
        paint = clean(paint, min_area)
        # red surface (cycle square, red symbol border) -> ignore region: not rewarded, not punished.
        # Red is part of the marking in some symbols (e.g. a red-bordered triangle); the owner draws those as
        # road_marking in the tool, and road_marking overrides ignore when masks are built.
        lab = cv2.cvtColor(win, cv2.COLOR_BGR2LAB).astype(int)
        a_, b_ = lab[:, :, 1] - 128, lab[:, :, 2] - 128
        red = ((a_ >= RED_A) & (a_ >= 1.5 * b_) & (m == 1) & (box == 1) & (paint == 0)).astype(np.uint8)
        ignore = cv2.morphologyEx(clean(red, min_area), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        low = paint.sum() < LOW_CONTRAST * m.sum()
        final = m if low else paint
        trimmed = 1.0 - final.sum() / m.sum()
        final = clean(final & (1 - cover), min_area)  # never overlap hand-drawn road_marking
        polys = to_polys(final, min_area, o)
        ign = to_polys(clean(ignore & (1 - final) & (1 - cover), min_area), min_area, o) if not low else []
        status = "kept" if polys else "empty"
        out.append(dict(r, status=status, polygons=polys, ignore_polygons=ign, trimmed=round(float(trimmed), 3),
                        low_contrast=bool(low)))
        stats[status] += 1; stats["trimmed>30%"] += trimmed > 0.3; stats["low_contrast"] += low
        stats["with_red_ignore"] += bool(ign)
    json.dump(out, open(REVIEW / "sam_final.json", "w", encoding="utf-8"))
    print(dict(stats), "->", REVIEW / "sam_final.json")


if __name__ == "__main__":
    main()
