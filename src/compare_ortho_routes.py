"""Compare road-marking results on one orthophoto: inferred on the ortho itself vs. fused from per-photo results.

  .venv/Scripts/python src/compare_ortho_routes.py --ortho "Inputs/<site>/<ortho>.tif" --thr 0.40 \
      --direct runs/ortho_<site>/ortho_s1 --fused <FUSE_OUT>/fused_mosaic.tif <FUSE_OUT>/fused_average.tif \
      --runs runs/ortho_<site> --out outputs/<site>_ortho_vs_photos

1. Each fused GeoTIFF (exported by src/metashape_fuse_masks.py, probability x 255 in band 1) is converted to
   runs/ortho_<site>/fused_<name>/{prob.png, mask.png, overview.jpg}: pixel-aligned with the ortho, NO georeferencing.
   The GeoTIFFs hold the location; delete them after this step.
2. Visuals in --out (git-ignored images): overview per route, agreement map (green both, red ortho only, blue photos
   only), and full-resolution crops (ortho | direct | fused routes) of the areas with the most marking (crop_NN) and
   with the most disagreement between routes (crop_disagree_NN).
Re-running with the converted fused_<name>/prob.png files as --fused works too (single band, already aligned).
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from predict import overlay

Image.MAX_IMAGE_PIXELS = None


def read_ortho(path):
    arr = np.asarray(Image.open(path).convert("RGBA"))
    return np.ascontiguousarray(arr[..., :3]), arr[..., 3] > 0


def read_fused(path, shape):
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.ndim == 2:
        prob, alpha = arr, np.full(arr.shape, 255, np.uint8)
    else:
        prob = arr[..., 0]
        alpha = arr[..., -1] if arr.shape[-1] in (2, 4) else np.full(prob.shape, 255, np.uint8)
    info = {"mode": im.mode, "size": list(im.size), "dtype": str(arr.dtype)}
    if prob.dtype != np.uint8:  # float export: probability 0..255 or 0..1
        prob = prob.astype(np.float32)
        prob = np.clip(prob * (255 if prob.max() <= 1.0 else 1) + 0.5, 0, 255).astype(np.uint8)
    if prob.shape != shape:
        info["resized_from"] = list(prob.shape)
        prob = cv2.resize(prob, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.array(prob, copy=True), alpha > 0, info


def save_overview(rgb, valid, mask, path, width):
    ov = overlay(rgb, mask, width)
    vs = cv2.resize(valid.astype(np.uint8), (ov.shape[1], ov.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
    ov[vs] = 255
    cv2.imwrite(str(path), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def agreement(rgb, valid, a, b, width):
    s = width / rgb.shape[1]
    base = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    base = (0.6 * base + 0.4 * 255).astype(np.uint8)  # faded photo
    g = max(1, int(round(1 / s)))
    k = np.ones((g, g), np.uint8)
    sz = (base.shape[1], base.shape[0])
    da = cv2.resize(cv2.dilate(a.astype(np.uint8), k), sz, interpolation=cv2.INTER_NEAREST) > 0
    db = cv2.resize(cv2.dilate(b.astype(np.uint8), k), sz, interpolation=cv2.INTER_NEAREST) > 0
    base[da & db] = (0, 170, 0); base[da & ~db] = (230, 0, 0); base[~da & db] = (0, 60, 255)
    base[cv2.resize(valid.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) == 0] = 255
    return base


def crop_panel(rgb, masks, names, y, x, c):
    tiles = []
    for name, m in [("orthophoto", None)] + list(zip(names, masks)):
        t = rgb[y:y + c, x:x + c].copy()
        if m is not None:
            mm = m[y:y + c, x:x + c]
            t[mm] = (0.45 * t[mm] + 0.55 * np.array([0, 230, 0])).astype(np.uint8)
            cnts, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, cnts, -1, (0, 200, 0), 1)
        cv2.rectangle(t, (0, 0), (c, 44), (255, 255, 255), -1)
        cv2.putText(t, name, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        tiles.append(t)
        tiles.append(np.full((c, 8, 3), 255, np.uint8))
    return np.concatenate(tiles[:-1], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--direct", required=True, help="folder with prob.png from predict_ortho.py")
    ap.add_argument("--fused", nargs="+", default=[], help="fused_<name>.tif from metashape_fuse_masks.py")
    ap.add_argument("--runs", required=True, help="where fused_<name>/ folders go")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--crop", type=int, default=1500)
    ap.add_argument("--ncrops", type=int, default=8)
    ap.add_argument("--width", type=int, default=6000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t8 = int(round(a.thr * 255))

    rgb, valid = read_ortho(a.ortho)
    H, W = valid.shape
    routes = {"direct (ortho)": cv2.imread(str(Path(a.direct) / "prob.png"), cv2.IMREAD_GRAYSCALE) >= t8}
    stats = {"direct (ortho)": {"marking_share_of_valid": float(routes["direct (ortho)"][valid].mean())}}
    for f in a.fused:
        name = (Path(f).parent.name if Path(f).stem == "prob" else Path(f).stem).replace("fused_", "")
        prob, fvalid, info = read_fused(f, (H, W))
        prob[~valid] = 0
        d = Path(a.runs) / f"fused_{name}"; d.mkdir(parents=True, exist_ok=True)
        mask = prob >= t8
        cv2.imwrite(str(d / "prob.png"), prob)
        cv2.imwrite(str(d / "mask.png"), mask.astype(np.uint8) * 255)
        save_overview(rgb, valid, mask, d / "overview.jpg", a.width)
        key = f"photos fused ({name})"
        routes[key] = mask
        stats[key] = {"source": info, "fused_coverage_of_valid": float(fvalid[valid].mean()),
                      "marking_share_of_valid": float(mask[valid].mean())}
        print(key, stats[key], flush=True)
    names = list(routes)
    d0 = routes[names[0]]
    for k in names[1:]:
        m = routes[k]
        inter, union = np.count_nonzero(d0 & m), np.count_nonzero(d0 | m)
        stats[k]["agreement_iou_with_direct"] = inter / max(1, union)
        stats[k]["share_of_direct_also_found"] = inter / max(1, np.count_nonzero(d0))
        stats[k]["share_found_also_in_direct"] = inter / max(1, np.count_nonzero(m))
    json.dump(stats, open(Path(a.runs) / "compare_routes.json", "w"), indent=2)
    print(json.dumps(stats, indent=1))

    # overviews and agreement maps
    for i, k in enumerate(names):
        save_overview(rgb, valid, routes[k], out / f"overview_{i}_{k.split()[0]}{'_' + k.split('(')[1][:-1] if i else ''}.jpg", a.width)
    for k in names[1:]:
        tag = k.split("(")[1][:-1]
        img = agreement(rgb, valid, d0, routes[k], a.width)
        cv2.imwrite(str(out / f"agreement_direct_vs_{tag}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # crops: grid cells with the most marking in any route, and with the most disagreement between routes
    c = a.crop
    anym, dis = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for m in routes.values():
        anym |= m
    for k in names[1:]:
        dis |= d0 ^ routes[k]
    s = 1200 / W
    for tag, score, n_pick in [("", anym, a.ncrops), ("disagree_", dis, a.ncrops // 2)]:
        cells = []
        for y in range(0, H - c + 1, c // 2):
            for x in range(0, W - c + 1, c // 2):
                if valid[y:y + c, x:x + c].mean() > 0.6:
                    cells.append((int(np.count_nonzero(score[y:y + c, x:x + c])), y, x))
        cells.sort(reverse=True)
        picked = []
        for n, y, x in cells:
            if all(abs(y - py) >= 2 * c or abs(x - px) >= 2 * c for _, py, px in picked):
                picked.append((n, y, x))
            if len(picked) == n_pick:
                break
        loc = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for i, (n, y, x) in enumerate(picked, 1):
            panel = crop_panel(rgb, [routes[k] for k in names], names, y, x, c)
            cv2.imwrite(str(out / f"crop_{tag}{i:02d}.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.rectangle(loc, (int(x * s), int(y * s)), (int((x + c) * s), int((y + c) * s)), (255, 0, 0), 2)
            cv2.putText(loc, str(i), (int(x * s), max(14, int(y * s) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.imwrite(str(out / f"crop_{tag}locations.jpg"), cv2.cvtColor(loc, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("crops written (no coordinates)")


if __name__ == "__main__":
    main()
