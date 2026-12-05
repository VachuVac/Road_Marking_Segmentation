# s3_upernet_dinov3_convnext_b_t1024_reg_cp_e12

- **Date:** 2026-12-04
- **Hypothesis:** UperNet-B e12 (0.830) with 1024 px crops (768 beat 512 for this model): more context per crop; accum 8 = micro-batch 2.
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12`. Tile 1024 (accum 8).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t1024_reg_cp_e12/config.yaml`):
  - data: tile 1024, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 8), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 2, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t1024_reg_cp_e12.yaml`.
- Code version / commit: 49f01d3

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8228** at epoch 12 of 12 (`best.pt`). Last epoch: 0.8228.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.788, 4: 0.806, 6: 0.810, 8: 0.808, 10: 0.816, 12: 0.823. Rises to 0.823 at the last epoch.
- Train loss at the end 0.331; peak VRAM 9.16 GB; about 1.6 h on one A5000.

## Conclusion / next step
No gain (0.823 vs 0.830). 768 stays.
