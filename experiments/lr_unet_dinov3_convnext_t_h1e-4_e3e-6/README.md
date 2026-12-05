# lr_unet_dinov3_convnext_t_h1e-4_e3e-6

- **Date:** 2026-12-02
- **Hypothesis:** LR sweep (best-model phase, 12-02): unet_dinov3_convnext_t, head 0.0001, encoder 3e-06; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_unet_dinov3_convnext_t_h1e-4_e1e-5`. Encoder LR 3e-6 instead of 1e-5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/lr_unet_dinov3_convnext_t_h1e-4_e3e-6/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unet_dinov3_convnext_t_h1e-4_e3e-6.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7865** at epoch 15 of 30 (`best.pt`). Last epoch: 0.7810.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.728, 6: 0.754, 9: 0.775, 12: 0.764, 15: 0.786, 18: 0.780, 21: 0.775, 24: 0.774, 27: 0.778, 30: 0.781. Flat 0.774–0.787 from epoch 9; no clear peak.
- Train loss at the end 0.142; peak VRAM 7.42 GB; about 0.6 h on one A5000.

## Conclusion / next step
Second (0.787 vs 0.808). Not picked.
