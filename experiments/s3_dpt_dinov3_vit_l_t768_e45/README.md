# s3_dpt_dinov3_vit_l_t768_e45

- **Date:** 2026-12-05
- **Hypothesis:** DPT-L 768 (0.838) trained longer: DPT-B gained +0.008 from 30 -> 60 epochs (0.815 -> 0.823). 45 epochs with EMA 0.9995 (longer run, research report). Copy-paste + drop path hurt DPT-L (0.813), so the plain recipe.
- **Change vs baseline:** anchor: `s3_dpt_dinov3_vit_l_t768`. 45 epochs, EMA 0.9995.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_large_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_dpt_dinov3_vit_l_t768_e45/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 45 epochs, batch 16 (accum 8), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.9995, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_dpt_dinov3_vit_l_t768_e45.yaml`.
- Code version / commit: 9ccf5c3

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8361** at epoch 45 of 45 (`best.pt`). Last epoch: 0.8361.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.687, 6: 0.800, 9: 0.816, 12: 0.790, 15: 0.825, 18: 0.795, 21: 0.829, 24: 0.785, 27: 0.833, 30: 0.834, 33: 0.830, 36: 0.833, 39: 0.836, 42: 0.836, 45: 0.836. Zig-zags until epoch 27, then 0.830–0.836; best 0.8361 at the last epoch.
- Train loss at the end 0.089; peak VRAM 13.35 GB; about 11.6 h on one A5000.

## Conclusion / next step
No gain (0.8361 vs seeds 0.8376 / 0.8431). DPT-L stays at 30 ep.
