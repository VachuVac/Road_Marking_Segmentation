"""Build the curated dataset (copy 2): one class, road_marking + SAM pictogram outlines, one folder per visit.

  .venv/Scripts/python src/build_curated.py            # refuses if data/vdz exists (it holds the owner's edits)
  .venv/Scripts/python src/build_curated.py --crops-only   # only (re)write the review crops from an existing data/vdz

Layout: data/vdz/<split>/scene_<place>_<visit>/ (or train/no_gps/), each in the batch layout the annotation tool
opens: images/ (copies), annotations/level1.json + level2.json (categories, 0 annotations), level3.json
(road_marking only; SAM instances carry "source": "sam3"), _pending.json, _unmapped.json, project.json.
Annotation ids are renumbered per folder (batches reuse ids); data/vdz/provenance.csv maps them to the source.
Review crops: data/review/pictograms/<split>__<folder>__<image stem>__ann<id>__s<SAM score>[__trimmed][__red][__lowcontrast].jpg
(raw | outlined; EMPTY = box with no outline). Red surface goes to data/vdz/ignore_regions.json, outside the tool folders.
Reads data/raw (never writes it) and data/splits/scenes.csv. GPS is used only to tell GPS from no-GPS images.
"""
import argparse, csv, json, shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from make_splits import read_exif

ROOT = Path(__file__).resolve().parents[1]
RAW, VDZ = ROOT / "data" / "raw", ROOT / "data" / "vdz"
REVIEW = ROOT / "data" / "review" / "pictograms"


def load(p):
    return json.load(open(p, encoding="utf-8"))


def area(poly):
    p = np.asarray(poly, float).reshape(-1, 2)
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2)


def bbox(polys):
    p = np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in polys])
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def folders():
    """image key -> (split, folder name), from the split and visit table."""
    rows = list(csv.DictReader(open(ROOT / "data/splits/scenes.csv", encoding="utf-8")))
    visits = defaultdict(set)
    for r in rows:
        visits[r["place"]].add(int(r["scene"]))
    out = {}
    for r in rows:
        p = RAW / r["image"].split("/")[0] / "images" / r["image"].split("/")[1]
        if p.suffix.lower() not in (".jpg", ".jpeg") or read_exif(p)[0] is None:  # same rule as make_splits
            out[r["image"]] = (r["split"], "no_gps")
        else:
            v = sorted(visits[r["place"]]).index(int(r["scene"])) + 1
            out[r["image"]] = (r["split"], f"scene_{int(r['place']):03d}_{v}")
    return out


def build():
    if VDZ.exists():
        raise SystemExit(f"{VDZ} exists and may hold the owner's edits; not overwriting. Move it away to rebuild.")
    where = folders()
    sam = defaultdict(list)
    for s in load(REVIEW / "sam_final.json"):  # from refine_pictograms.py
        sam[s["image"]].append(s)
    names = [k.split("/")[1] for k in where]
    assert len(set(names)) == len(names), "file names must be unique across the dataset (ignore_regions.json uses them)"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    groups = defaultdict(list)  # (split, folder) -> [image key]
    for k, sf in where.items():
        groups[sf].append(k)

    cats, proj, src = {}, {}, {}  # per batch: level categories, project.json, (level3 json)
    def batch(b):
        if b not in src:
            a = RAW / b / "annotations"
            cats[b] = {l: load(a / f"level{l}.json")["categories"] for l in (1, 2)}
            src[b] = load(a / "level3.json")
            proj[b] = load(RAW / b / "project.json")
        return src[b]

    prov, ignore = [], []
    for (split, name), keys in sorted(groups.items()):
        d = VDZ / split / name
        (d / "images").mkdir(parents=True); (d / "annotations").mkdir()
        imgs, anns, pimgs, l12, l3cats, settings = [], [], [], None, None, None
        names = [k.split("/")[1] for k in keys]
        assert len(set(names)) == len(names), f"file name clash in {name}"
        for k in sorted(keys):
            b, fn = k.split("/")
            s3 = batch(b)
            rm = {c["id"] for c in s3["categories"] if c["name"] == "road_marking"}
            l12 = l12 or cats[b]; l3cats = l3cats or s3["categories"]; settings = settings or proj[b].get("settings", {})
            assert cats[b] == l12 and s3["categories"] == l3cats, f"category lists differ between batches ({b})"
            im = next(i for i in s3["images"] if i["file_name"] == fn)
            assert im["id"] not in {i["id"] for i in imgs}, f"image id clash in {name}"
            imgs.append(im)
            pimgs.append(next((i for i in proj[b]["images"] if i["file_name"] == fn), im))
            shutil.copy2(RAW / b / "images" / fn, d / "images" / fn)
            for a in s3["annotations"]:
                if a["image_id"] == im["id"] and a["category_id"] in rm:
                    anns.append(dict(a, id=len(anns) + 1))
                    prov.append([split, name, fn, anns[-1]["id"], "level3", a["id"], "annotation"])
            for s in sam.get(k, []):
                if s.get("ignore_polygons"):
                    ignore.append({"split": split, "folder": name, "file_name": fn, "src_ann_id": s["src_ann_id"],
                                   "polygons": s["ignore_polygons"]})
                if s["status"] != "kept":
                    prov.append([split, name, fn, "", "level2", s["src_ann_id"], f"sam3_{s['status']}"])
                    continue
                anns.append({"category_id": next(iter(rm)), "iscrowd": 0, "segmentation": s["polygons"],
                             "bbox": bbox(s["polygons"]), "area": sum(map(area, s["polygons"])), "rotation": 0,
                             "id": len(anns) + 1, "image_id": im["id"], "source": "sam3"})
                prov.append([split, name, fn, anns[-1]["id"], "level2", s["src_ann_id"], "sam3"])
        a_dir = d / "annotations"
        for l in (1, 2):
            json.dump({"images": imgs, "categories": l12[l], "annotations": [], "level": l},
                      open(a_dir / f"level{l}.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump({"images": imgs, "categories": l3cats, "annotations": anns, "level": 3},
                  open(a_dir / "level3.json", "w", encoding="utf-8"), ensure_ascii=False)
        for f in ("_pending.json", "_unmapped.json"):
            (a_dir / f).write_text("[]", encoding="utf-8")
        json.dump({"format_version": 1, "name": name, "created": now, "modified": now, "images": pimgs,
                   "settings": settings}, open(d / "project.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(VDZ / "provenance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "folder", "file_name", "ann_id", "src_level", "src_ann_id", "kind"])
        w.writerows(prov)
    json.dump(ignore, open(VDZ / "ignore_regions.json", "w", encoding="utf-8"))
    n = sum(1 for p in prov if p[-1] == "sam3")
    print(f"{len(groups)} folders, {len(where)} images, {n} SAM pictogram instances, "
          f"{sum(1 for p in prov if p[-1] == 'sam3_duplicate')} duplicates dropped, "
          f"{sum(1 for p in prov if p[-1] == 'sam3_empty')} empty, {len(ignore)} red ignore regions -> {VDZ}")


def crops():
    """Review crops for every SAM instance (and empty box), named so the owner can find them in the tool."""
    REVIEW.mkdir(parents=True, exist_ok=True)
    for f in REVIEW.glob("*.jpg"):
        f.unlink()
    boxes = {(s["image"].split("/")[1], s["src_ann_id"]): s for s in load(REVIEW / "sam_final.json")}
    prov = [r for r in csv.DictReader(open(VDZ / "provenance.csv", encoding="utf-8"))
            if r["kind"] in ("sam3", "sam3_empty")]
    rows = []
    for r in prov:
        d = VDZ / r["split"] / r["folder"]
        s = boxes[(r["file_name"], int(r["src_ann_id"]))]
        img = cv2.imread(str(d / "images" / r["file_name"]))
        l3 = load(d / "annotations" / "level3.json")
        im_id = next(i["id"] for i in l3["images"] if i["file_name"] == r["file_name"])
        q = np.asarray(s["box"], float).reshape(-1, 2)
        pad = max(40, int(0.3 * (q.max(0) - q.min(0)).max()))
        x0, y0 = np.maximum(0, q.min(0).astype(int) - pad); x1, y1 = q.max(0).astype(int) + pad
        raw = img[y0:y1, x0:x1]; out = raw.copy()
        sh = lambda p: np.round(np.asarray(p, float).reshape(-1, 2) - [x0, y0]).astype(np.int32)
        lw = max(2, int((x1 - x0) / 300))
        for a in l3["annotations"]:  # existing road_marking (green), SAM instance (yellow), box (blue), ignore (magenta)
            if a["image_id"] == im_id and a.get("source") != "sam3":
                cv2.polylines(out, [sh(p) for p in a["segmentation"]], True, (0, 200, 0), lw)
        cv2.polylines(out, [sh(q)], True, (255, 80, 0), lw)
        a = next((a for a in l3["annotations"] if str(a["id"]) == r["ann_id"]), None)
        if a:
            cv2.polylines(out, [sh(p) for p in a["segmentation"]], True, (0, 255, 255), lw)
        for p in s.get("ignore_polygons", []):  # red surface -> ignore region (magenta)
            cv2.polylines(out, [sh(p)], True, (255, 0, 255), lw)
        tile = np.hstack([raw, np.full((raw.shape[0], 8, 3), 255, np.uint8), out])
        f = min(1.0, 1600 / tile.shape[1])
        tag = f"ann{r['ann_id']}" if r["ann_id"] else f"box{r['src_ann_id']}__EMPTY"
        flags = [k for k, on in (("trimmed", s.get("trimmed", 0) > 0.3), ("red", bool(s.get("ignore_polygons"))),
                                 ("lowcontrast", s.get("low_contrast"))) if on]
        name = "__".join([r["split"], r["folder"], Path(r["file_name"]).stem, tag, f"s{s['sam_score']:.2f}", *flags]) + ".jpg"
        cv2.imwrite(str(REVIEW / name), cv2.resize(tile, None, fx=f, fy=f), [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append({"crop": name, "folder": f"{r['split']}/{r['folder']}", "file_name": r["file_name"],
                     "ann_id": r["ann_id"], "src_l2_box": r["src_ann_id"], "sam_score": s["sam_score"],
                     "flags": " ".join(flags)})
    rows.sort(key=lambda x: x["sam_score"])
    with open(REVIEW / "crops.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} crops -> {REVIEW} (crops.csv sorted by SAM score, lowest first)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops-only", action="store_true")
    a = ap.parse_args()
    if not a.crops_only:
        build()
    crops()
