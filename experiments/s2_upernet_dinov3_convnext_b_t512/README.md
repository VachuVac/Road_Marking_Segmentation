# s2_upernet_dinov3_convnext_b_t512

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for upernet_dinov3_convnext_b: tuned LR (head 1e-4, encoder 1e-5, from the DINOv3 ConvNeXt-T sweep), 30 epochs, EMA
- **Change vs baseline:** anchor: phase-1 `upernet_dinov3_convnext_b`. Tuned LR from the DINOv3 ConvNeXt-T sweep (head 1e-4, encoder 1e-5), 30 ep, EMA, 512 px.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s2_upernet_dinov3_convnext_b_t512/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_upernet_dinov3_convnext_b_t512.yaml`.
- Code version / commit: e21ae5e

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8106** at epoch 6 of 30 (`best.pt`). Last epoch: 0.7970.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.795, 6: 0.811, 9: 0.780, 12: 0.768, 15: 0.786, 18: 0.785, 21: 0.782, 24: 0.790, 27: 0.792, 30: 0.797. Peak 0.811 at epoch 6, then falls to 0.77–0.80.
- Train loss at the end 0.113; peak VRAM 15.94 GB; about 1.0 h on one A5000.

## Conclusion / next step
The tuned LR lifts UperNet-B from 0.752 to 0.811. The early peak, then a drop, is overfitting on 861 images.
