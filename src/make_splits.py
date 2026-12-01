"""Group data/raw images into scenes by EXIF GPS + capture date, then split whole scenes
into train/val/test.

A scene = photos within --radius metres AND at most --max-gap-days apart. Visits to the same
place months apart become separate scenes (the road may have been remarked, and other tasks
than road markings care about the event, not the place).

Usage:
  python src/make_splits.py --inspect     # stats for several radii, writes nothing
  python src/make_splits.py               # defaults: 300 m, 3 days; writes data/splits/

GPS and dates are used in memory only and never written out (accident sites are sensitive).
"""
import argparse, datetime, json, math, random, struct, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def read_exif(path):
    """((lat, lon) or None, capture day as date ordinal or None) from JPEG EXIF.
    Stdlib only; reads just the header."""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            return None, None
        while True:
            hdr = f.read(4)
            if len(hdr) < 4 or hdr[0] != 0xFF:
                return None, None
            marker, size = hdr[1], struct.unpack(">H", hdr[2:])[0]
            if marker == 0xE1:
                seg = f.read(size - 2)
                if seg[:6] == b"Exif\x00\x00":
                    return _exif_from_tiff(seg[6:])
            elif marker in (0xDA, 0xD9):  # image data starts: no EXIF
                return None, None
            else:
                f.seek(size - 2, 1)


def _exif_from_tiff(t):
    e = "<" if t[:2] == b"II" else ">"

    def ifd(off):
        n = struct.unpack(e + "H", t[off:off + 2])[0]
        out = {}
        for i in range(n):
            tag, typ, cnt, val = struct.unpack(e + "HHI4s", t[off + 2 + 12 * i: off + 14 + 12 * i])
            out[tag] = (typ, cnt, val)
        return out

    def rationals(entry):
        _, cnt, val = entry
        off = struct.unpack(e + "I", val)[0]
        nums = struct.unpack(e + "I" * (2 * cnt), t[off: off + 8 * cnt])
        return [nums[i] / nums[i + 1] if nums[i + 1] else 0.0 for i in range(0, 2 * cnt, 2)]

    ifd0 = ifd(struct.unpack(e + "I", t[4:8])[0])

    day = None
    if 0x8769 in ifd0:  # Exif sub-IFD -> DateTimeOriginal "YYYY:MM:DD HH:MM:SS"
        ex = ifd(struct.unpack(e + "I", ifd0[0x8769][2])[0])
        if 0x9003 in ex:
            off = struct.unpack(e + "I", ex[0x9003][2])[0]
            try:
                day = datetime.date(*map(int, t[off:off + 10].decode().split(":"))).toordinal()
            except ValueError:
                pass

    gps = None
    if 0x8825 in ifd0:
        g = ifd(struct.unpack(e + "I", ifd0[0x8825][2])[0])
        if all(k in g for k in (1, 2, 3, 4)):
            dms = lambda x: x[0] + x[1] / 60 + x[2] / 3600
            lat, lon = dms(rationals(g[2])), dms(rationals(g[4]))
            if g[1][2][:1] == b"S":
                lat = -lat
            if g[3][2][:1] == b"W":
                lon = -lon
            gps = None if lat == 0 and lon == 0 else (lat, lon)
    return gps, day


def metres(a, b):
    dlat, dlon = math.radians(b[0] - a[0]), math.radians(b[1] - a[1])
    h = math.sin(dlat / 2) ** 2 + math.cos(math.radians(a[0])) * math.cos(math.radians(b[0])) * math.sin(dlon / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def load_images():
    """[{key, has_marking, gps, day}] for every file in <batch>/images/ (skips stray copies like Batch_52/batch052)."""
    marked = set()  # file names with road_marking in the curated dataset (pictograms included)
    for ann in (ROOT / "data" / "vdz").glob("*/*/annotations/level3.json"):
        d = json.loads(ann.read_text(encoding="utf-8"))
        rm = {c["id"] for c in d.get("categories", []) if c.get("name") == "road_marking"}
        names = {i["id"]: i["file_name"] for i in d.get("images", [])}
        for a in d.get("annotations", []):
            if a.get("category_id") in rm and a.get("image_id") in names:
                marked.add(names[a["image_id"]])
    imgs = []
    for p in sorted(RAW.glob("*/images/*")):
        key = f"{p.parent.parent.name}/{p.name}"
        gps, day = read_exif(p) if p.suffix.lower() in (".jpg", ".jpeg") else (None, None)
        imgs.append({"key": key, "has_marking": p.name in marked, "gps": gps, "day": day})
    return imgs


def same_visit(a, b, max_gap_days):
    # unknown date can't prove a different visit, so it links (errs toward merging = less leakage)
    return a["day"] is None or b["day"] is None or abs(a["day"] - b["day"]) <= max_gap_days


def scenes(imgs, radius, max_gap_days):
    """Single-linkage clustering: images within `radius` m AND `max_gap_days` share a scene.
    No GPS -> own scene."""
    parent = list(range(len(imgs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    geo = [i for i, im in enumerate(imgs) if im["gps"]]
    for x, i in enumerate(geo):
        for j in geo[x + 1:]:
            if same_visit(imgs[i], imgs[j], max_gap_days) and metres(imgs[i]["gps"], imgs[j]["gps"]) <= radius:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(imgs)):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=lambda g: imgs[g[0]]["key"])


def split(imgs, groups, seed, forced=()):
    """Greedy in random order: each scene to the split furthest below its targets for both
    image count and no-marking image count (so negatives spread evenly too).
    Images without GPS can't be placed in a scene, so they all go to train: val/test then hold
    only GPS-verified scenes, and an unknown twin is likelier to sit in train too (70% vs 30%)."""
    rng = random.Random(seed)
    neg = lambda g: sum(not imgs[i]["has_marking"] for i in g)
    out = {s: [] for s in RATIOS}
    forced = {tuple(g) for g in forced}  # e.g. places visited on several dates -> always train
    nogps = [g for g in groups if not imgs[g[0]]["gps"] or tuple(g) in forced]
    gs = [g for g in groups if imgs[g[0]]["gps"] and tuple(g) not in forced]
    out["train"] += nogps
    n_img, n_neg = len(imgs), max(1, sum(neg(g) for g in groups))
    got_img = Counter(train=sum(map(len, nogps)))
    got_neg = Counter(train=sum(neg(g) for g in nogps))
    rng.shuffle(gs)  # random order (no size sort), so each seed is a genuinely different candidate
    for g in gs:
        s = max(RATIOS, key=lambda s: (RATIOS[s] * n_img - got_img[s]) / n_img
                                      + (RATIOS[s] * n_neg - got_neg[s]) / n_neg)
        out[s].append(g)
        got_img[s] += len(g)
        got_neg[s] += neg(g)
    return out


def stats(imgs, groups):
    geo = sorted((len(g) for g in groups if imgs[g[0]]["gps"]), reverse=True)
    return f"gps_scenes={len(geo):4d} (singletons={geo.count(1)}) largest={geo[:5]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=300.0, help="metres; photos closer than this can share a scene")
    ap.add_argument("--max-gap-days", type=int, default=3, help="photos further apart in time are different scenes")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--inspect", action="store_true", help="print scene stats for several radii, write nothing")
    a = ap.parse_args()

    imgs = load_images()
    no_gps = sum(1 for im in imgs if not im["gps"])
    no_day = sum(1 for im in imgs if im["gps"] and im["day"] is None)
    print(f"images={len(imgs)} with_marking={sum(im['has_marking'] for im in imgs)} "
          f"no_gps={no_gps} gps_but_no_date={no_day}")
    if a.inspect:
        for r in (25, 50, 100, 150, 300, 500, 1000):
            print(f"radius {r:5d} m, gap {a.max_gap_days} d: {stats(imgs, scenes(imgs, r, a.max_gap_days))}")
        return

    # scene = one visit (place + time); place = GPS only. Split unit is the place, so all visits
    # to one place share a split; places visited on several dates are forced into train.
    visits = scenes(imgs, a.radius, a.max_gap_days)
    groups = scenes(imgs, a.radius, 10**9)
    visit_of = {i: n for n, g in enumerate(visits) for i in g}
    multi = [g for g in groups if imgs[g[0]]["gps"] and len({visit_of[i] for i in g}) > 1]
    print(f"places={sum(1 for g in groups if imgs[g[0]]['gps'])} visits(scenes)="
          f"{sum(1 for g in visits if imgs[g[0]]['gps'])} places_with_several_visits={len(multi)} -> train")

    def imbalance(parts):
        # distance from target image share + distance from the overall no-marking share, per split
        neg_all = sum(not im["has_marking"] for im in imgs) / len(imgs)
        cost = 0.0
        for s, gs in parts.items():
            n = sum(map(len, gs))
            neg = sum(not imgs[i]["has_marking"] for g in gs for i in g)
            cost += abs(n / len(imgs) - RATIOS[s]) + abs(neg / max(1, n) - neg_all)
        return cost

    # greedy is order-sensitive with few big places: try 2000 orders, keep the most balanced (deterministic)
    parts = min((split(imgs, groups, a.seed + k, forced=multi) for k in range(2000)), key=imbalance)
    assert all(g in parts["train"] for g in multi), "multi-visit place not in train"

    # self-check: every image exactly once, no scene shared between splits
    seen = [i for s in parts for g in parts[s] for i in g]
    assert sorted(seen) == list(range(len(imgs))), "image lost or duplicated"
    scene_of = {i: n for n, g in enumerate(groups) for i in g}
    for s in parts:
        for t in parts:
            if s < t:
                a_sc = {scene_of[i] for g in parts[s] for i in g}
                b_sc = {scene_of[i] for g in parts[t] for i in g}
                assert not a_sc & b_sc, f"scene leak {s}/{t}"

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scenes.csv", "w", encoding="utf-8") as f:
        f.write("image,place,scene,split,has_marking\n")
        for s in parts:
            for g in parts[s]:
                for i in sorted(g, key=lambda i: imgs[i]["key"]):
                    f.write(f"{imgs[i]['key']},{scene_of[i]},{visit_of[i]},{s},{int(imgs[i]['has_marking'])}\n")
    lines = [f"radius_m={a.radius} max_gap_days={a.max_gap_days} seed={a.seed} places: {stats(imgs, groups)} "
             f"| scenes (visits): {stats(imgs, visits)} | multi-visit places={len(multi)} (train) "
             f"| no_gps={no_gps} (train)"]
    for s in parts:
        keys = sorted(imgs[i]["key"] for g in parts[s] for i in g)
        (OUT / f"{s}.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
        pos = sum(imgs[i]["has_marking"] for g in parts[s] for i in g)
        n_geo = sum(1 for g in parts[s] if imgs[g[0]]["gps"])
        lines.append(f"{s:5s}: gps_scenes={n_geo:3d} images={len(keys):4d} ({len(keys)/len(imgs):.1%}) "
                     f"with_marking={pos} without={len(keys)-pos} ({1-pos/max(1,len(keys)):.1%} negative)")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
