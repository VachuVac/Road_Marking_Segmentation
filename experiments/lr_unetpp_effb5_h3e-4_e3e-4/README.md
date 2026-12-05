# lr_unetpp_effb5_h3e-4_e3e-4

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): unetpp_effb5, head 0.0003, encoder 0.0003; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_unetpp_effb5_h3e-4_e3e-5`. Encoder LR 3e-4 (same as head).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UnetPlusPlus, encoder `efficientnet-b5` (pretrained).
- Key hyperparameters (`runs/lr_unetpp_effb5_h3e-4_e3e-4/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 0.0003 (×1.0), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unetpp_effb5_h3e-4_e3e-4.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7526** at epoch 27 of 30 (`best.pt`). Last epoch: 0.7468.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.723, 6: 0.740, 9: 0.441, 12: 0.708, 15: 0.669, 18: 0.706, 21: 0.739, 24: 0.751, 27: 0.753, 30: 0.747. Collapse to 0.44 at epoch 9; slow recovery to 0.753.
- Train loss at the end 0.197; peak VRAM 17.79 GB; about 1.2 h on one A5000.

## Conclusion / next step
Worse (0.753). Not picked.
