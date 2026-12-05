# lr_unet_dinov3_convnext_t_h1e-4_efrozen

- **Date:** 2026-12-02
- **Hypothesis:** LR sweep (best-model phase, 12-02): unet_dinov3_convnext_t, head 0.0001, encoder frozen; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_unet_dinov3_convnext_t_h1e-4_e1e-5`. Encoder frozen (LR 0).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/lr_unet_dinov3_convnext_t_h1e-4_efrozen/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 0 (×0.0), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unet_dinov3_convnext_t_h1e-4_efrozen.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7617** at epoch 21 of 30 (`best.pt`). Last epoch: 0.7494.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.612, 6: 0.722, 9: 0.708, 12: 0.707, 15: 0.737, 18: 0.758, 21: 0.762, 24: 0.754, 27: 0.738, 30: 0.749. Slow rise to 0.762 at epoch 21; train loss stays high (0.36 at the end).
- Train loss at the end 0.361; peak VRAM 7.42 GB; about 0.6 h on one A5000.

## Conclusion / next step
Third (0.762). A frozen ConvNeXt-T encoder underfits. Not picked.
