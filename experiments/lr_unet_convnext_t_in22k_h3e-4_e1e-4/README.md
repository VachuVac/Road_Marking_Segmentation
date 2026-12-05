# lr_unet_convnext_t_in22k_h3e-4_e1e-4

- **Date:** 2026-12-02
- **Hypothesis:** LR sweep (best-model phase, 12-02): unet_convnext_t_in22k, head 0.0003, encoder 0.0001; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_unet_convnext_t_in22k_h1e-4_e5e-5`. Head 3e-4, encoder 1e-4.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (pretrained).
- Key hyperparameters (`runs/lr_unet_convnext_t_in22k_h3e-4_e1e-4/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 0.0001 (×0.3333), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unet_convnext_t_in22k_h3e-4_e1e-4.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7692** at epoch 27 of 30 (`best.pt`). Last epoch: 0.7654.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.733, 6: 0.759, 9: 0.725, 12: 0.693, 15: 0.716, 18: 0.749, 21: 0.750, 24: 0.760, 27: 0.769, 30: 0.765. Dips to 0.69 at epoch 12, recovers to 0.769 at epoch 27.
- Train loss at the end 0.149; peak VRAM 7.42 GB; about 0.6 h on one A5000.

## Conclusion / next step
Too high for the encoder (0.769). Not picked.
