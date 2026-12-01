"""Build the working-copy masks: one label PNG per image, at native resolution.

Values: 0 background, 1 road_marking, 2 look-alike (hard negative), 255 ignore.
Sources: road_marking and image sizes from the curated dataset data/vdz (owner-approved, pictograms included);
look-alikes from the source annotations data/raw/*/annotations (L2 spray_mark, L3 evidence_marker, L3 curb);
ignore = red surface from data/vdz/ignore_regions.json. Road marking wins over ignore, ignore over look-alike.
Output: data/masks/<batch>/<image stem>.png (keys keep the source batch).

Usage: .venv/Scripts/python src/masks.py [--workers 6] [--check 6]
"""
import argparse, json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from data import image_path

ROOT = Path(__file__).resolve().parent.parent
RAW, VDZ, OUT = ROOT / "data" / "raw", ROOT / "data" / "vdz", ROOT / "data" / "masks"
IGNORE = 255
HARD_NEG = {("level2", "spray_mark"), ("level3", "evidence_marker"), ("level3", "curb")}
SHIFT = 4  # sub-pixel polygon precision for fillPoly (coords * 16)


def polys(a):
    return [p for p in a.get("segmentation") or [] if isinstance(p, list) and len(p) >= 6]


def collect():
    """{(batch, file_name): {"size": (h, w), "mark": [polys], "neg": [polys], "ign": [polys]}}"""
    vdz = {}  # file name -> size + road_marking polygons, from the curated dataset
    for f in VDZ.glob("*/*/annotations/level3.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        rm = {c["id"] for c in d["categories"] if c["name"] == "road_marking"}
        imgs = {i["id"]: i for i in d["images"]}
        for i in imgs.values():
            vdz[i["file_name"]] = {"size": (i["height"], i["width"]), "mark": [], "neg": [], "ign": []}
        for a in d["annotations"]:
            if a["category_id"] in rm:
                vdz[imgs[a["image_id"]]["file_name"]]["mark"] += polys(a)
    for r in json.loads((VDZ / "ignore_regions.json").read_text(encoding="utf-8")):
        vdz[r["file_name"]]["ign"] += r["polygons"]
    items = {}
    for ann in sorted(RAW.glob("*/annotations/level*.json")):  # look-alikes; the batch gives the key
        lvl, batch = ann.stem, ann.parent.parent.name
        d = json.loads(ann.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        imgs = {i["id"]: i["file_name"] for i in d.get("images", []) if i["file_name"] in vdz}
        for fn in imgs.values():
            items[(batch, fn)] = vdz[fn]
        for a in d.get("annotations", []):
            if (lvl, cats.get(a["category_id"])) in HARD_NEG and a["image_id"] in imgs:
                vdz[imgs[a["image_id"]]]["neg"] += polys(a)
    assert len(items) == len(vdz), f"{len(vdz) - len(items)} curated images not found in data/raw annotations"
    return items


def fill(mask, polys, value):
    pts = [np.round(np.asarray(p, np.float64).reshape(-1, 2) * (1 << SHIFT)).astype(np.int32) for p in polys]
    if pts:
        cv2.fillPoly(mask, pts, value, lineType=cv2.LINE_8, shift=SHIFT)


def render(job):
    (batch, name), it = job
    h, w = it["size"]
    m = np.zeros((h, w), np.uint8)
    fill(m, it["neg"], 2)
    fill(m, it["ign"], IGNORE)
    fill(m, it["mark"], 1)
    out = OUT / batch / (Path(name).stem + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), m)
    return int((m == 1).sum()), int((m == 2).sum()), int((m == IGNORE).sum())


def check(items, n):
    """Overlay a few masks on their images for a visual check (written to data/masks/_check/)."""
    keys = ([k for k, v in items.items() if v["ign"]][: n // 2] + [k for k, v in items.items() if v["mark"] and v["neg"]])[:n]
    (OUT / "_check").mkdir(parents=True, exist_ok=True)
    for batch, name in keys:
        img = cv2.imread(str(image_path(f"{batch}/{name}")))
        m = cv2.imread(str(OUT / batch / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        assert img.shape[:2] == m.shape, (batch, name, img.shape, m.shape)
        ov = img.copy()
        ov[m == 1] = (0, 255, 0)
        ov[m == 2] = (255, 0, 255)
        ov[m == IGNORE] = (255, 255, 0)
        ov = cv2.addWeighted(img, 0.5, ov, 0.5, 0)
        s = 1600 / max(ov.shape[:2])
        cv2.imwrite(str(OUT / "_check" / f"{batch}_{Path(name).stem}.jpg"), cv2.resize(ov, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", type=int, default=6, help="write N overlay previews")
    a = ap.parse_args()
    items = collect()
    missing = [k for k, v in items.items() if v["size"] is None]
    assert not missing, f"images without size info: {missing[:5]}"
    with Pool(a.workers) as pool:
        res = pool.map(render, items.items(), chunksize=8)
    print(f"masks written: {len(res)}  marking px: {sum(r[0] for r in res):,}  look-alike px: {sum(r[1] for r in res):,}"
          f"  ignore px: {sum(r[2] for r in res):,}")
    print(f"images with marking px: {sum(r[0] > 0 for r in res)}")
    check(items, a.check)


if __name__ == "__main__":
    main()
