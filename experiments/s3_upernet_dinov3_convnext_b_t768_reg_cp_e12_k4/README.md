# s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_k4

- **Date:** 2026-12-04
- **Hypothesis:** UperNet-B e12 (0.830) + repeated augmentation (data.k, ablation S5): k tiles per decoded image. k=4 instead of the planned 3 so the effective batch stays 16 with accum 4 (16/4/4 = 1 image x 4 tiles per micro-batch).
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12`. Repeated augmentation k=4 (k tiles per decoded image).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_k4/config.yaml`):
  - data: tile 768, scale 1.0, k 4, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 2, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_k4.yaml`.
- Code version / commit: 61cbbf2

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8290** at epoch 10 of 12 (`best.pt`). Last epoch: 0.8269.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.781, 4: 0.793, 6: 0.821, 8: 0.829, 10: 0.829, 12: 0.827. Best 0.829 at epoch 10, last 0.827.
- Train loss at the end 0.360; peak VRAM 10.08 GB; about 0.9 h on one A5000.

## Conclusion / next step
No gain (0.829 vs 0.830 / 0.831). k stays 1.
