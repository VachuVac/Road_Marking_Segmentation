"""Evaluate an ensemble: the mean of the members' probability maps (each member uses its own eval settings and scale).

  .venv/Scripts/python src/ensemble.py --name ens_dptl_upb runs/s3_dpt_dinov3_vit_l_t768 runs/s3_upernet_... --split val --sweep --tta
  .venv/Scripts/python src/ensemble.py --name ens_dptl_upb <same runs> --split test --thr 0.45 --tta --final   # test: once

Writes runs/<name>/eval_<split>[_tta]/: per_image.csv, summary.json (same layout as evaluate.py), plus members.json.
All members stay on the GPU at once (check VRAM: DPT-L + UperNet-B fit easily in 24 GB).
"""
import argparse, csv, json
from pathlib import Path

import numpy as np
import torch

from data import ROOT, load_image, load_mask, normalize, read_split
from evaluate import label_issue_keys
from metrics import image_metrics, predict_image, summarize
from models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", type=float, nargs="*", default=None, help="per-member weights (default equal)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Test is scored once per final model. Re-run with --final if this is that run.")
    if a.split == "test" and a.sweep:
        raise SystemExit("Never tune the threshold on test.")
    wts = np.array(a.weights or [1.0] * len(a.runs), dtype=float)
    assert len(wts) == len(a.runs), "one weight per member"
    wts = wts / wts.sum()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = []
    for r in a.runs:
        ck = torch.load(Path(r) / a.ckpt, map_location="cpu", weights_only=False)
        m = build_model(ck["cfg"]["model"]); m.load_state_dict(ck["model"]); m.to(dev).eval()
        members.append((m, ck["cfg"], ck.get("epoch")))
        del ck

    place = {r["image"]: r["place"] for r in csv.DictReader(open(ROOT / "data/splits/scenes.csv", encoding="utf-8"))}
    keys = read_split(a.split)[: a.limit or None]
    sweep_thr = np.round(np.arange(0.2, 0.81, 0.05), 2)
    rows, sweep = [], {t: [0, 0, 0] for t in sweep_thr}
    for i, key in enumerate(keys):
        img = normalize(load_image(key))
        prob = 0
        with torch.no_grad():
            for (m, cfg, _), wgt in zip(members, wts):
                ev = cfg["eval"]
                prob = prob + wgt * predict_image(m, img, tile=ev["tile"], overlap=ev["overlap"], batch=ev["batch"],
                                                  scale=cfg["data"]["scale"], tta=a.tta)
        lab = load_mask(key)
        r = image_metrics(prob, lab, a.thr)
        r.update(image=key, place=place.get(key, "?"))
        rows.append(r)
        if a.sweep:
            gt = lab == 1
            for t in sweep_thr:
                p = (prob >= t) & (lab != 255)
                sweep[t][0] += int(np.count_nonzero(p & gt)); sweep[t][1] += int(np.count_nonzero(p & ~gt)); sweep[t][2] += int(np.count_nonzero(~p & gt))
        print(f"[{i+1}/{len(keys)}] {key} iou {r['iou']:.3f}", flush=True)

    out = ROOT / "runs" / a.name / f"eval_{a.split}{'_tta' if a.tta else ''}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"members": [str(Path(r).name) for r in a.runs], "weights": wts.tolist(), "ckpt": a.ckpt,
               "epochs": [e for _, _, e in members]}, open(out.parent / "members.json", "w"), indent=2)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, restval=""); wr.writeheader(); wr.writerows(rows)
    issues = label_issue_keys()
    summary = {"split": a.split, "thr": a.thr, "tta": a.tta, "members": [str(Path(r).name) for r in a.runs],
               "weights": wts.tolist(), "all": summarize(rows, "place"),
               "without_label_issues": summarize([r for r in rows if r["image"] not in issues], "place"),
               "excluded": sorted(issues & {r["image"] for r in rows})}
    if a.sweep:
        summary["threshold_sweep_pooled_iou"] = {float(t): v[0] / max(1, sum(v)) for t, v in sweep.items()}
        summary["best_thr"] = max(summary["threshold_sweep_pooled_iou"], key=summary["threshold_sweep_pooled_iou"].get)
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    s = summary["all"]
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}, indent=1))
    if a.sweep:
        print("best threshold on", a.split, summary["best_thr"])


if __name__ == "__main__":
    main()
