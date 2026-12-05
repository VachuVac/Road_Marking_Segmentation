# s2_unet_convnext_t_in22k_t512_s05

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for unet_convnext_t_in22k: tuned LR (head 0.0001, encoder 5e-05), 30 epochs, EMA. Anchor at 512/1.0 = lr_unet_convnext_t_in22k_h1e-4_e5e-5
- **Change vs baseline:** anchor: `lr_unet_convnext_t_in22k_h1e-4_e5e-5` (512/1.0). Scale 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (pretrained).
- Key hyperparameters (`runs/s2_unet_convnext_t_in22k_t512_s05/config.yaml`):
  - data: tile 512, scale 0.5, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 5e-05 (×0.5), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_unet_convnext_t_in22k_t512_s05.yaml`.
- Code version / commit: 11d6561

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7873** at epoch 12 of 30 (`best.pt`). Last epoch: 0.7833.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.722, 6: 0.760, 9: 0.783, 12: 0.787, 15: 0.765, 18: 0.749, 21: 0.772, 24: 0.780, 27: 0.783, 30: 0.783. Peak 0.787 at epoch 12; dips to 0.749, ends 0.783.
- Train loss at the end 0.112; peak VRAM 7.42 GB; about 1.0 h on one A5000.

## Conclusion / next step
Tie with 512/1.0 (0.787 vs 0.794), below 768. Not picked.
