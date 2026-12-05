# s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_skel

- **Date:** 2026-12-04
- **Hypothesis:** UperNet-B e12 (0.830) + Skeleton Recall loss (train.skel_weight 1.0): does it help thin and faded markings?
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12`. + Skeleton Recall loss (skel_weight 1.0).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_skel/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.2, wd without norm/bias, skel_weight 1.0, EMA 0.999, bf16, val every 2, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_skel.yaml`.
- Code version / commit: 5117ef4

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8221** at epoch 12 of 12 (`best.pt`). Last epoch: 0.8221.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.753, 4: 0.773, 6: 0.811, 8: 0.813, 10: 0.818, 12: 0.822. Lower than the anchor at every check; 0.822 at the last epoch.
- Train loss at the end 0.416; peak VRAM 10.08 GB; about 0.9 h on one A5000.

## Conclusion / next step
No gain (0.822 vs 0.830). Skeleton Recall dropped.
