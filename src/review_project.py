"""One review project for the owner's annotation tool, and merging it back into the curated dataset.

  .venv/Scripts/python src/review_project.py make     # -> data/vdz_review/ (refuses if it exists)
  .venv/Scripts/python src/review_project.py merge    # data/vdz_review/level3 -> data/vdz (replaces road_marking per image)

make: every image with an L2 road_sign_pictogram box, plus the extra images below, copied full size into one
folder in batch layout. level2.json = the original pictogram boxes (a guide; ignored by merge), level3.json =
all road_marking of those images from data/vdz (hand-drawn + SAM, "source": "sam3"), level1.json empty.
merge: for every image in the review project, its road_marking in data/vdz is replaced by the review version
(merged ones get new ids; others keep theirs). Does not delete anything; remove data/vdz_review yourself after checking.
"""
import argparse, csv, json, shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, VDZ, REV = ROOT / "data" / "raw", ROOT / "data" / "vdz", ROOT / "data" / "vdz_review"
EXTRA = ["batch_18/c0407750-B554-BRCP.jpg", "batch_05/c2b73c00-5PTC-E368.jpg"]  # possible yellow curb paint


def load(p):
    return json.load(open(p, encoding="utf-8"))


def dump(obj, p):
    json.dump(obj, open(p, "w", encoding="utf-8"), ensure_ascii=False)


def vdz_folders():
    """file name -> data/vdz/<split>/<folder> (file names are unique, asserted by build_curated)."""
    return {i["file_name"]: f.parent for f in VDZ.glob("*/*/project.json") for i in load(f)["images"]}


def make():
    if REV.exists():
        raise SystemExit(f"{REV} exists (it may hold your edits); not overwriting.")
    where = vdz_folders()
    pics = defaultdict(list)  # "batch/file" -> L2 pictogram annotations
    l2cats = None
    for f in sorted(RAW.glob("*/annotations/level2.json")):
        d = load(f); l2cats = l2cats or d["categories"]
        pic = {c["id"] for c in d["categories"] if c["name"] == "road_sign_pictogram"}
        ims = {i["id"]: i["file_name"] for i in d["images"]}
        for a in d["annotations"]:
            if a["category_id"] in pic:
                pics[f"{f.parts[-3]}/{ims[a['image_id']]}"].append(a)
    keys = sorted(set(pics) | set(EXTRA))
    (REV / "images").mkdir(parents=True); (REV / "annotations").mkdir()
    imgs, pimgs, l2, l3, l1cats, l3cats, settings = [], [], [], [], None, None, None
    for k in keys:
        fn = k.split("/")[1]
        d = where[fn]
        v3, proj = load(d / "annotations" / "level3.json"), load(d / "project.json")
        l1cats = l1cats or load(d / "annotations" / "level1.json")["categories"]
        l3cats = l3cats or v3["categories"]; settings = settings or proj.get("settings", {})
        im = next(i for i in v3["images"] if i["file_name"] == fn)
        assert im["id"] not in {i["id"] for i in imgs}, f"image id clash: {k}"
        imgs.append(im); pimgs.append(next(i for i in proj["images"] if i["file_name"] == fn))
        shutil.copy2(d / "images" / fn, REV / "images" / fn)
        for a in v3["annotations"]:
            if a["image_id"] == im["id"]:
                l3.append(dict(a, id=len(l3) + 1))
        for a in pics.get(k, []):
            l2.append(dict(a, id=len(l2) + 1, image_id=im["id"]))
    for lvl, cats, anns in ((1, l1cats, []), (2, l2cats, l2), (3, l3cats, l3)):
        dump({"images": imgs, "categories": cats, "annotations": anns, "level": lvl},
             REV / "annotations" / f"level{lvl}.json")
    for f in ("_pending.json", "_unmapped.json"):
        (REV / "annotations" / f).write_text("[]", encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dump({"format_version": 1, "name": "vdz_review", "created": now, "modified": now, "images": pimgs,
          "settings": settings}, REV / "project.json")
    print(f"{len(imgs)} images, {len(l2)} pictogram boxes (level2), {len(l3)} road_marking "
          f"({sum(a.get('source') == 'sam3' for a in l3)} from SAM) -> {REV}")


def merge():
    rev = load(REV / "annotations" / "level3.json")
    rm = {c["id"] for c in rev["categories"] if c["name"] == "road_marking"}
    fn_of = {i["id"]: i["file_name"] for i in rev["images"]}
    new = defaultdict(list)
    for a in rev["annotations"]:
        if a["category_id"] in rm:
            new[fn_of[a["image_id"]]].append(a)
    other = [a for a in rev["annotations"] if a["category_id"] not in rm]
    if other:
        print(f"note: {len(other)} non-road_marking annotations in the review are ignored")
    by_folder = defaultdict(list)
    for fn, d in vdz_folders().items():
        if fn in fn_of.values():
            by_folder[d].append(fn)
    log, before, after = [], 0, 0
    for d, fns in sorted(by_folder.items()):
        p = d / "annotations" / "level3.json"
        v3 = load(p)
        ids = {i["file_name"]: i["id"] for i in v3["images"]}
        targets = {ids[fn] for fn in fns}
        before += sum(a["image_id"] in targets for a in v3["annotations"])
        keep = [a for a in v3["annotations"] if a["image_id"] not in targets]
        nxt = max([a["id"] for a in keep], default=0) + 1  # untouched images keep their ids (provenance.csv)
        for fn in fns:
            for a in new.get(fn, []):
                keep.append(dict(a, image_id=ids[fn], id=nxt)); nxt += 1
            after += len(new.get(fn, []))
        v3["annotations"] = keep
        dump(v3, p)
        log.append([str(d.relative_to(VDZ)), len(fns)])
    with open(VDZ / "merge_log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f); stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        w.writerows([[stamp, *r] for r in log])
    print(f"merged {len(fn_of)} images in {len(log)} folders: road_marking {before} -> {after}")


if __name__ == "__main__":
    import os
    if os.environ.get("VDZ_ROOT"):  # self-test against a scratch copy
        VDZ = Path(os.environ["VDZ_ROOT"])
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "merge"])
    {"make": make, "merge": merge}[ap.parse_args().cmd]()
