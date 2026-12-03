"""Train one configuration.

  .venv/Scripts/python src/train.py --config configs/unet_r34.yaml
  .venv/Scripts/python src/train.py --config configs/unet_r34.yaml --smoke     # a few steps + 2 val images

Writes runs/<name>/: config.yaml, history.csv, best.pt (by val pooled IoU), last.pt, val_best.json.
Validation = whole val images, sliding window, threshold 0.5 (threshold tuning happens in evaluate.py on val).
"""
import argparse, copy, csv, json, math, os, random, time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data import TrainTiles, collate_k, load_image, load_mask, normalize, read_split, worker_init, ROOT
from metrics import bce_dice, image_metrics, predict_image, skeleton_recall_loss, summarize
from models import build_model, param_count


def deep_update(d, u):
    for k, v in u.items():
        d[k] = deep_update(d.get(k, {}), v) if isinstance(v, dict) else v
    return d


DEFAULTS = {
    "data": {"tile": 512, "scale": 1.0, "k": 1, "aug": "full", "p_fg": 0.5, "p_hn": 0.2, "tiles_per_epoch": 4000,
             "copy_paste": 0.0},
    "train": {"epochs": 100, "batch": 16, "lr": 3e-4, "encoder_lr_mult": 0.1, "wd": 1e-4, "warmup_epochs": 2,
              "skel_weight": 0.0, "workers": 8, "amp": "bf16", "val_every": 5, "val_limit": 0, "seed": 0,
              "plain_aug_last_frac": 0.0, "accum": 1, "ema": 0.0},
    "eval": {"tile": 1024, "overlap": 0.25, "batch": 4, "thr": 0.5},
}


NO_DECAY_NAMES = ("pos_embed", "cls_token", "reg_token", "register_tokens", "mask_token", "dist_token",
                  "relative_position_bias_table")


def no_decay(name, p):
    """Norm weights, biases (1-D), layer-scale gammas and ViT position / class / register tokens."""
    last = name.rsplit(".", 1)[-1]
    return p.ndim <= 1 or last.startswith("gamma") or any(t in name for t in NO_DECAY_NAMES)


def param_groups(model, mcfg, tr):
    """AdamW groups: decoder at train.lr, pretrained encoder (smp models expose .net.encoder) at lr * encoder_lr_mult.
    train.wd_exclude_norm_bias (default off) splits each into a decay group and a weight_decay=0 group."""
    enc = getattr(getattr(model, "net", model), "encoder", None)
    enc_ids = {id(p) for p in enc.parameters()} if enc is not None and mcfg.get("weights", "imagenet") else set()
    parts = [(False, tr["lr"])] + ([(True, tr["lr"] * tr["encoder_lr_mult"])] if enc_ids else [])
    groups = []
    for is_enc, lr in parts:
        named = [(n, p) for n, p in model.named_parameters() if (id(p) in enc_ids) == is_enc]
        if not tr.get("wd_exclude_norm_bias", False):
            groups.append({"params": [p for _, p in named], "lr": lr})
            continue
        decay = [p for n, p in named if not no_decay(n, p)]
        keep = [p for n, p in named if no_decay(n, p)]
        groups.append({"params": decay, "lr": lr})  # uses the optimizer's weight_decay = train.wd
        if keep:
            groups.append({"params": keep, "lr": lr, "weight_decay": 0.0})
    return groups


def validate(model, keys, ev, scale, limit=0):
    model.eval()
    rows = []
    for key in (keys[:limit] if limit else keys):
        prob = predict_image(model, normalize(load_image(key)), tile=ev["tile"], overlap=ev["overlap"],
                             batch=ev["batch"], scale=scale)
        r = image_metrics(prob, load_mask(key), ev["thr"], cldice=False)
        r["image"] = key
        rows.append(r)
    model.train()
    return summarize(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = deep_update(json.loads(json.dumps(DEFAULTS)), yaml.safe_load(open(a.config, encoding="utf-8")))
    if a.smoke:
        deep_update(cfg, {"data": {"tiles_per_epoch": 16 * cfg["data"]["k"]},
                          "train": {"epochs": 2, "batch": 2, "workers": 0, "val_every": 1, "val_limit": 2, "warmup_epochs": 0}})
    tr, ev, dc = cfg["train"], cfg["eval"], cfg["data"]
    out = Path(a.out or ROOT / "runs" / (cfg["name"] + ("_smoke" if a.smoke else "")))
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config.yaml", "w", encoding="utf-8"), sort_keys=False)

    random.seed(tr["seed"]); np.random.seed(tr["seed"]); torch.manual_seed(tr["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(dev)
    if cfg["model"].get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    print(f"model {cfg['model']}  params {param_count(model):.1f} M  device {dev}")

    train_keys, val_keys = read_split("train"), read_split("val")
    t0 = time.time()
    ds = TrainTiles(train_keys, tile=dc["tile"], scale=dc["scale"], k=dc["k"], aug=dc["aug"], p_fg=dc["p_fg"],
                    p_hn=dc["p_hn"], tiles_per_epoch=dc["tiles_per_epoch"], skeleton=tr["skel_weight"] > 0, seed=tr["seed"],
                    copy_paste=dc["copy_paste"])
    print(f"dataset: {len(train_keys)} train images, {len(ds)} items/epoch x k={dc['k']}  (index {time.time()-t0:.0f}s)")
    accum = tr["accum"]  # gradient accumulation: train.batch stays the *effective* batch
    assert tr["batch"] % accum == 0, "train.batch must be divisible by train.accum"
    per_item = max(1, tr["batch"] // accum // dc["k"])
    dl = DataLoader(ds, batch_size=per_item, shuffle=True, num_workers=tr["workers"], collate_fn=collate_k, worker_init_fn=worker_init,
                    pin_memory=True, drop_last=True, persistent_workers=tr["workers"] > 0)

    groups = param_groups(model, cfg["model"], tr)
    opt = torch.optim.AdamW(groups, weight_decay=tr["wd"])
    base_lrs = [g["lr"] for g in groups]
    steps_per_epoch = len(dl) // accum  # optimizer steps; leftover micro-batches at epoch end are dropped
    total = steps_per_epoch * tr["epochs"]
    warm = steps_per_epoch * tr["warmup_epochs"]
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(tr["amp"])
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    # EMA of the weights (train.ema = decay, 0 = off). When on, validation and the saved checkpoints use the EMA
    # weights, so evaluate.py needs no change. Warm-up: decay ramps as (1+n)/(10+n) so early EMA isn't stuck at init.
    ema = None
    if tr["ema"] > 0:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)

    def ema_update():
        d = min(tr["ema"], (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
            for eb, mb in zip(ema.buffers(), model.buffers()):
                eb.copy_(mb)

    hist = open(out / "history.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(hist); w.writerow(["epoch", "step", "loss", "lr", "sec", "val_pooled_iou", "val_iou_img", "val_f1_img", "peak_gb"])
    best, step = -1.0, 0
    for epoch in range(1, tr["epochs"] + 1):
        if tr["plain_aug_last_frac"] and epoch > tr["epochs"] * (1 - tr["plain_aug_last_frac"]):
            ds.aug = __import__("data").build_aug(dc["tile"], "d4")  # late switch-off (ablation S4); affects new workers only
        t0, losses = time.time(), []
        torch.cuda.reset_peak_memory_stats() if dev.type == "cuda" else None
        for i, b in enumerate(dl):
            if i >= steps_per_epoch * accum:
                break
            lr_f = (step + 1) / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, bl in zip(opt.param_groups, base_lrs):
                g["lr"] = bl * lr_f
            x, y = b["image"].to(dev, non_blocking=True), b["mask"].to(dev, non_blocking=True)
            if cfg["model"].get("channels_last"):
                x = x.to(memory_format=torch.channels_last)
            with torch.autocast(dev.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None and dev.type == "cuda"):
                logits = model(x)
            logits = logits.float()
            loss = bce_dice(logits, y, valid=b["valid"].to(dev, non_blocking=True))
            if tr["skel_weight"] > 0:
                loss = loss + tr["skel_weight"] * skeleton_recall_loss(logits, b["skel"].to(dev))
            scaler.scale(loss / accum).backward()
            losses.append(loss.item())
            if (i + 1) % accum == 0:
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema_update()
                step += 1
        peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0
        row = [epoch, step, float(np.mean(losses)), opt.param_groups[0]["lr"], round(time.time() - t0, 1), "", "", "", round(peak, 2)]
        net = ema if ema is not None else model  # the weights that get validated and saved
        if epoch % tr["val_every"] == 0 or epoch == tr["epochs"]:
            s = validate(net, val_keys, ev, dc["scale"], tr["val_limit"])
            if ema is not None:
                ema.eval()  # validate() puts the model back into train mode
            row[5:8] = [round(s["pooled_iou"], 4), round(s["iou_img_mean"], 4), round(s["f1_img_mean"], 4)]
            if s["pooled_iou"] > best:
                best = s["pooled_iou"]
                if not a.smoke:  # smoke runs only prove the pipeline; checkpoints would just eat disk
                    torch.save({"model": net.state_dict(), "cfg": cfg, "epoch": epoch}, out / "best.pt")
                json.dump({"epoch": epoch, **s}, open(out / "val_best.json", "w"), indent=2)
        w.writerow(row); hist.flush()
        print(f"epoch {epoch}/{tr['epochs']} loss {row[2]:.4f} {row[4]}s val_pooled_iou {row[5]} peak {row[8]} GB", flush=True)
        if not a.smoke:
            torch.save({"model": net.state_dict(), "cfg": cfg, "epoch": epoch}, out / "last.pt")
    print(f"done. best val pooled IoU {best:.4f} -> {out}")


if __name__ == "__main__":
    os.environ.setdefault("TORCH_CUDNN_V8_API_ENABLED", "1")
    main()
