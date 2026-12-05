# s2_unet_convnext_t_in22k_t768

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for unet_convnext_t_in22k: tuned LR (head 0.0001, encoder 5e-05), 30 epochs, EMA. Anchor at 512/1.0 = lr_unet_convnext_t_in22k_h1e-4_e5e-5
- **Change vs baseline:** anchor: `lr_unet_convnext_t_in22k_h1e-4_e5e-5` (512/1.0). Tile 768 (accum 2).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (pretrained).
- Key hyperparameters (`runs/s2_unet_convnext_t_in22k_t768/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 2), head lr 0.0001, encoder lr 5e-05 (×0.5), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_unet_convnext_t_in22k_t768.yaml`.
- Code version / commit: 11d6561

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7996** at epoch 21 of 30 (`best.pt`). Last epoch: 0.7957.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.756, 6: 0.765, 9: 0.763, 12: 0.776, 15: 0.785, 18: 0.793, 21: 0.800, 24: 0.792, 27: 0.793, 30: 0.796. Steady rise to 0.800 at epoch 21, then flat 0.79–0.80.
- Train loss at the end 0.133; peak VRAM 8.42 GB; about 1.3 h on one A5000.

## Conclusion / next step
Picked: 768 px (0.800 vs 0.794; within noise, but steadier).
