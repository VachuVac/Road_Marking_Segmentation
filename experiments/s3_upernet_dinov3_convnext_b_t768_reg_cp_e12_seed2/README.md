# s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed2

- **Date:** 2026-12-05
- **Hypothesis:** UperNet-B e12 with seed 2: third seed (seed noise, ensemble member).
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12`. Seed 2.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed2/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 2, seed 2
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed2.yaml`.
- Code version / commit: ce6ab79

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8215** at epoch 12 of 12 (`best.pt`). Last epoch: 0.8215.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.776, 4: 0.804, 6: 0.814, 8: 0.816, 10: 0.816, 12: 0.822. Rises to 0.8215 at the last epoch; 0.008–0.01 below seeds 0/1 throughout.
- Train loss at the end 0.364; peak VRAM 10.08 GB; about 0.9 h on one A5000.

## Conclusion / next step
Seed noise for UperNet-B is up to ~0.01 (0.8300 / 0.8313 / 0.8215; mean 0.8276). Gaps under ~0.01 between single runs are ties. No val eval run.
