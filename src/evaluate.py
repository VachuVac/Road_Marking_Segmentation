"""Evaluate a trained run on whole images (sliding window).

  .venv/Scripts/python src/evaluate.py runs/unet_r34 --split val --sweep          # pick threshold on val
  .venv/Scripts/python src/evaluate.py runs/unet_r34 --split val --thr 0.45 --tta
  .venv/Scripts/python src/evaluate.py runs/unet_r34 --split test --thr 0.45 --final   # test: once, at the end

Writes runs/<name>/eval_<split>[_tta]/: per_image.csv, summary.json. Reports per image, per place and pooled,
plus a second summary without the images listed in docs/label_issues.md (suspected missing labels).
"""
import argparse, csv, json, re
from pathlib import Path

import cv2
import numpy as np
import torch

from data import ROOT, load_image, load_mask, normalize, read_split
from metrics import image_metrics, predict_image, summarize
from models import build_model


def label_issue_keys():
    # only images on still-unticked checklist lines ("- [ ] ...") are excluded; ticked = re-checked
    lines = (ROOT / "docs" / "label_issues.md").read_text(encoding="utf-8").splitlines()
    return {k for ln in lines if ln.lstrip().startswith("- [ ]")
            for k in re.findall(r"`((?:batch|Batch)_\d+/[^`]+\.(?:jpg|png))`", ln)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--sweep", action="store_true", help="also report IoU for thresholds 0.2..0.8 (val only)")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--final", action="store_true", help="required for --split test (test is scored once)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pred-dir", default=None, help="score binary PNG predictions (e.g. nnU-Net) instead of a checkpoint")
    a = ap.parse_args()
    if a.pred_dir and (a.sweep or a.tta):
        raise SystemExit("--sweep/--tta need probabilities; not available with --pred-dir")
    if a.split == "test" and not a.final:
        raise SystemExit("Test is scored once per final model. Re-run with --final if this is that run.")
    if a.split == "test" and a.sweep:
        raise SystemExit("Never tune the threshold on test.")

    run = Path(a.run)
    if a.pred_dir:  # external binary predictions (e.g. nnU-Net), named like to_nnunet.case_id; results go to <run>
        from to_nnunet import case_id
        ck, cfg, thr, model = {"epoch": None}, None, 0.5, None
    else:
        ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]; ev = cfg["eval"]
        thr = a.thr if a.thr is not None else ev["thr"]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(cfg["model"]); model.load_state_dict(ck["model"]); model.to(dev).eval()

    place = {r["image"]: r["place"] for r in csv.DictReader(open(ROOT / "data/splits/scenes.csv", encoding="utf-8"))}
    keys = read_split(a.split)[: a.limit or None]
    sweep_thr = np.round(np.arange(0.2, 0.81, 0.05), 2)
    rows, sweep = [], {t: [0, 0, 0] for t in sweep_thr}
    for i, key in enumerate(keys):
        if a.pred_dir:
            pred = cv2.imread(str(Path(a.pred_dir) / f"{case_id(key)}.png"), cv2.IMREAD_GRAYSCALE)
            if pred is None:
                raise FileNotFoundError(f"missing prediction for {key}")
            prob = (pred > 0).astype(np.float32)
        else:
            prob = predict_image(model, normalize(load_image(key)), tile=ev["tile"], overlap=ev["overlap"],
                                 batch=ev["batch"], scale=cfg["data"]["scale"], tta=a.tta)
        lab = load_mask(key)
        r = image_metrics(prob, lab, thr)
        r.update(image=key, place=place.get(key, "?"))
        rows.append(r)
        if a.sweep:
            gt = lab == 1
            for t in sweep_thr:
                p = (prob >= t) & (lab != 255)  # ignore regions
                sweep[t][0] += int(np.count_nonzero(p & gt)); sweep[t][1] += int(np.count_nonzero(p & ~gt)); sweep[t][2] += int(np.count_nonzero(~p & gt))
        print(f"[{i+1}/{len(keys)}] {key} iou {r['iou']:.3f}", flush=True)

    out = run / f"eval_{a.split}{'_tta' if a.tta else ''}"
    out.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))  # images without GT have no clDice fields
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, restval=""); wr.writeheader(); wr.writerows(rows)
    issues = label_issue_keys()
    summary = {"split": a.split, "thr": thr, "tta": a.tta, "ckpt": a.ckpt, "epoch": ck.get("epoch"),
               "all": summarize(rows, "place"),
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
