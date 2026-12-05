# s2_unetpp_effb5_t512_s05

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for unetpp_effb5: tuned LR (head 0.0003, encoder 3e-05), 30 epochs, EMA. Anchor at 512/1.0 = lr_unetpp_effb5_h3e-4_e3e-5
- **Change vs baseline:** anchor: `lr_unetpp_effb5_h3e-4_e3e-5` (512/1.0). Scale 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UnetPlusPlus, encoder `efficientnet-b5` (pretrained).
- Key hyperparameters (`runs/s2_unetpp_effb5_t512_s05/config.yaml`):
  - data: tile 512, scale 0.5, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_unetpp_effb5_t512_s05.yaml`.
- Code version / commit: 11d6561

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7470** at epoch 24 of 30 (`best.pt`). Last epoch: 0.7422.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.686, 6: 0.735, 9: 0.600, 12: 0.725, 15: 0.730, 18: 0.746, 21: 0.744, 24: 0.747, 27: 0.735, 30: 0.742. Collapse at epoch 9 (0.600), then 0.73–0.75.
- Train loss at the end 0.141; peak VRAM 17.79 GB; about 1.2 h on one A5000.

## Conclusion / next step
Scale 0.5 hurts (0.747 vs 0.772). Not picked.
