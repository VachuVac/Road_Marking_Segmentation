"""Score the previous author's ORIGINAL checkpoint (unet.pt, 4-class SmallUNet base 16) on our split, as he trained it.

  .venv/Scripts/python src/eval_prev_unet.py --ckpt runs/prev_author_unet_orig/unet.pt --norm imagenet --split val --sweep
  .venv/Scripts/python src/eval_prev_unet.py --ckpt ... --norm <val choice> --split test --thr <val choice> --final

Caveat: it was trained on a random by-photo split of the same VDZ photos (docs/02_data.md), so our val/test images
were probably in its training data. Its scores are a reference only, never a fair comparison (decisions.md 2026-12-07).
Road-marking probability = 1 - p(background) of its softmax. Inference mimics his app: 256 px tiles, 32 px overlap.
His preprocessing code (unet_worker.py) is not on the server, so the input normalisation is chosen on val (--norm).
Writes runs/<name>/eval_<split>/ with the same layout as evaluate.py.
"""
import argparse, csv, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import MEAN, ROOT, STD, load_image, load_mask, normalize, read_split
from evaluate import label_issue_keys
from metrics import image_metrics, predict_image, summarize
from models import SmallUNet


class PrevUNet(nn.Module):
    """Takes our ImageNet-normalised input, returns one logit whose sigmoid is 1 - p(background)."""

    def __init__(self, ck, norm):
        super().__init__()
        self.net = SmallUNet(num_classes=len(ck["classes"]), base=ck["base"])
        self.net.load_state_dict(ck["model"])
        self.bg, self.norm = ck["background_class"], norm
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        if self.norm == "unit":  # plain /255
            x = x * self.std + self.mean
        logp = torch.log_softmax(self.net(x).float(), 1)
        lbg = logp[:, self.bg:self.bg + 1]
        return torch.log(-torch.expm1(lbg).clamp_max(-1e-7)) - lbg  # logit of 1 - p_bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--norm", choices=["imagenet", "unit"], default="imagenet")
    ap.add_argument("--name", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--thr", type=float, default=0.45)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Test is scored once. Re-run with --final if this is that run.")
    if a.split == "test" and a.sweep:
        raise SystemExit("Never tune the threshold on test.")
    name = a.name or f"prev_author_unet_orig_{a.norm}"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = PrevUNet(ck, a.norm).to(dev).eval()

    place = {r["image"]: r["place"] for r in csv.DictReader(open(ROOT / "data/splits/scenes.csv", encoding="utf-8"))}
    keys = read_split(a.split)[: a.limit or None]
    sweep_thr = np.round(np.arange(0.2, 0.81, 0.05), 2)
    rows, sweep = [], {t: [0, 0, 0] for t in sweep_thr}
    for i, key in enumerate(keys):
        with torch.no_grad():
            prob = predict_image(model, normalize(load_image(key)), tile=256, overlap=0.125, batch=64,
                                 amp_dtype=torch.float32)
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

    out = ROOT / "runs" / name / f"eval_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, restval=""); wr.writeheader(); wr.writerows(rows)
    issues = label_issue_keys()
    summary = {"split": a.split, "thr": a.thr, "norm": a.norm, "tile": 256, "overlap": 0.125,
               "checkpoint_epoch": ck.get("epoch"), "caveat": "trained on a by-photo split of the same photos: reference only",
               "all": summarize(rows, "place"),
               "without_label_issues": summarize([r for r in rows if r["image"] not in issues], "place"),
               "excluded": sorted(issues & {r["image"] for r in rows})}
    if a.sweep:
        summary["threshold_sweep_pooled_iou"] = {float(t): v[0] / max(1, sum(v)) for t, v in sweep.items()}
        summary["best_thr"] = max(summary["threshold_sweep_pooled_iou"], key=summary["threshold_sweep_pooled_iou"].get)
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary["all"].items()}, indent=1))
    if a.sweep:
        print("best threshold on", a.split, summary["best_thr"], round(summary["threshold_sweep_pooled_iou"][summary["best_thr"]], 4))


if __name__ == "__main__":
    main()
