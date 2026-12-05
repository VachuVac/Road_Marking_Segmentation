# s2_upernet_dinov3_convnext_b_t512_s05

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for upernet_dinov3_convnext_b: tuned LR (head 1e-4, encoder 1e-5, from the DINOv3 ConvNeXt-T sweep), 30 epochs, EMA
- **Change vs baseline:** anchor: `s2_upernet_dinov3_convnext_b_t512`. Scale 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s2_upernet_dinov3_convnext_b_t512_s05/config.yaml`):
  - data: tile 512, scale 0.5, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_upernet_dinov3_convnext_b_t512_s05.yaml`.
- Code version / commit: e21ae5e

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8005** at epoch 6 of 30 (`best.pt`). Last epoch: 0.7743.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.768, 6: 0.800, 9: 0.796, 12: 0.750, 15: 0.797, 18: 0.787, 21: 0.782, 24: 0.777, 27: 0.775, 30: 0.774. Peak 0.801 at epoch 6, falls to 0.774.
- Train loss at the end 0.111; peak VRAM 15.94 GB; about 1.3 h on one A5000.

## Conclusion / next step
Scale 0.5 hurts (0.801 vs 0.811). Not picked.
