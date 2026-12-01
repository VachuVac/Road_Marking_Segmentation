"""Find `curb` polygons (L3) that contain yellow paint, so yellow curb paint can be labelled consistently.

  .venv/Scripts/python src/scan_yellow_curb.py [--min-frac 0.10]

Writes data/review/yellow_curb/: candidates.csv and one crop per candidate (raw | outlined), named
<batch>__<image stem>__ann<annotation id>.jpg (the curb outline in red, existing road_marking in green).
Read-only on data/raw. Works at 1/4 resolution.
"""
import argparse, csv, json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "review" / "yellow_curb"
S = 4  # IMREAD_REDUCED_COLOR_4


def polys(a):
    return [(np.array(s, np.float32).reshape(-1, 2) / S).round().astype(np.int32) for s in a["segmentation"]]


def yellow(bgr):  # OpenCV hue 0..179: yellow is ~18..35
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    return (h >= 18) & (h <= 35) & (s >= 90) & (v >= 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frac", type=float, default=0.10, help="yellow share of the curb polygon (unmarked part)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, n_curb, n_img = [], 0, 0
    for f in sorted(RAW.glob("*/annotations/level3.json")):
        batch = f.parts[-3]
        d = json.load(open(f, encoding="utf-8"))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        by_img = {}
        for an in d["annotations"]:
            by_img.setdefault(an["image_id"], []).append(an)
        for im in d["images"]:
            anns = by_img.get(im["id"], [])
            curbs = [x for x in anns if cat[x["category_id"]] == "curb"]
            if not curbs:
                continue
            img = cv2.imread(str(f.parents[1] / "images" / im["file_name"]), cv2.IMREAD_REDUCED_COLOR_4)
            if img is None:
                continue
            n_img += 1
            yel = yellow(img)
            mark = np.zeros(img.shape[:2], np.uint8)
            for x in anns:
                if cat[x["category_id"]] == "road_marking":
                    cv2.fillPoly(mark, polys(x), 1)
            for c in curbs:
                n_curb += 1
                m = np.zeros_like(mark); cv2.fillPoly(m, polys(c), 1)
                free = (m == 1) & (mark == 0)          # curb pixels not already labelled road_marking
                if free.sum() < 50:
                    continue
                frac = float(yel[free].mean())
                if frac < a.min_frac:
                    continue
                name = f"{batch}__{Path(im['file_name']).stem}__ann{c['id']}.jpg"
                x, y, w, h = cv2.boundingRect(np.concatenate(polys(c)))
                pad = max(w, h) // 3 + 20
                y0, x0 = max(0, y - pad), max(0, x - pad)
                raw = img[y0:y + h + pad, x0:x + w + pad]
                crop = raw.copy()
                cv2.polylines(crop, [p - [x0, y0] for p in polys(c)], True, (0, 0, 255), 2)
                cnts, _ = cv2.findContours(mark[y0:y + h + pad, x0:x + w + pad], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(crop, cnts, -1, (0, 255, 0), 2)
                cv2.imwrite(str(OUT / name), np.hstack([raw, np.full((raw.shape[0], 6, 3), 255, np.uint8), crop]), [cv2.IMWRITE_JPEG_QUALITY, 85])
                rows.append({"crop": name, "image": f"{batch}/{im['file_name']}", "curb_ann_id": c["id"],
                             "yellow_frac": round(frac, 3),
                             "marked_frac": round(float(((m == 1) & (mark == 1)).sum() / max(1, m.sum())), 3)})
    rows.sort(key=lambda r: -r["yellow_frac"])
    with open(OUT / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["crop", "image", "curb_ann_id", "yellow_frac", "marked_frac"])
        w.writeheader(); w.writerows(rows)
    print(f"images with curbs: {n_img}  curb polygons: {n_curb}  yellow candidates: {len(rows)} "
          f"in {len({r['image'] for r in rows})} images  -> {OUT}")


if __name__ == "__main__":
    main()
