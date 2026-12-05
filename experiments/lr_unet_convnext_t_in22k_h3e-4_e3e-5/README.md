# lr_unet_convnext_t_in22k_h3e-4_e3e-5

- **Date:** 2026-12-02
- **Hypothesis:** LR sweep (best-model phase, 12-02): unet_convnext_t_in22k, head 0.0003, encoder 3e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_unet_convnext_t_in22k_h1e-4_e5e-5`. Head 3e-4, encoder 3e-5 (the phase-1 LR).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (pretrained).
- Key hyperparameters (`runs/lr_unet_convnext_t_in22k_h3e-4_e3e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unet_convnext_t_in22k_h3e-4_e3e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7688** at epoch 30 of 30 (`best.pt`). Last epoch: 0.7688.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.741, 6: 0.755, 9: 0.372, 12: 0.740, 15: 0.751, 18: 0.742, 21: 0.755, 24: 0.768, 27: 0.767, 30: 0.769. One collapse at epoch 9 (0.372), then a slow climb to 0.769 at the last epoch.
- Train loss at the end 0.134; peak VRAM 7.42 GB; about 0.7 h on one A5000.

## Conclusion / next step
The phase-1 LR on the short schedule: 0.769. Not picked.
