# s3_upernet_dinov3_convnext_b_t768_reg_cp

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 3 (regularisation against the early-peak overfitting): s2_upernet_dinov3_convnext_b_t768 + drop path 0.2, wd 0.05 without norm/bias + copy-paste 0.5
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg`. + copy-paste 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg_cp/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 30 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg_cp.yaml`.
- Code version / commit: 109297c

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8226** at epoch 9 of 30 (`best.pt`). Last epoch: 0.8099.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.789, 6: 0.812, 9: 0.823, 12: 0.815, 15: 0.801, 18: 0.803, 21: 0.818, 24: 0.821, 27: 0.812, 30: 0.810. Peak 0.823 at epoch 9, holds 0.80–0.82 to the end (unregularised: falls to ~0.79).
- Train loss at the end 0.163; peak VRAM 10.08 GB; about 2.2 h on one A5000.

## Conclusion / next step
Copy-paste is the regulariser that works. It goes into the later UperNet and ConvNeXt-T runs.
