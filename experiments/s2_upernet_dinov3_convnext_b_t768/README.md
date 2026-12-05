# s2_upernet_dinov3_convnext_b_t768

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for upernet_dinov3_convnext_b: tuned LR (head 1e-4, encoder 1e-5, from the DINOv3 ConvNeXt-T sweep), 30 epochs, EMA
- **Change vs baseline:** anchor: `s2_upernet_dinov3_convnext_b_t512`. Tile 768 (accum 4).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s2_upernet_dinov3_convnext_b_t768/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_upernet_dinov3_convnext_b_t768.yaml`.
- Code version / commit: e21ae5e

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8223** at epoch 6 of 30 (`best.pt`). Last epoch: 0.7961.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.813, 6: 0.822, 9: 0.817, 12: 0.808, 15: 0.792, 18: 0.797, 21: 0.798, 24: 0.789, 27: 0.794, 30: 0.796. Peak 0.822 at epoch 6, then down to 0.79 by epoch 15 and flat.
- Train loss at the end 0.117; peak VRAM 10.09 GB; about 2.2 h on one A5000.

## Conclusion / next step
Picked: 768 px (+0.011). The overfitting pattern stays, so regularisation comes next, not a longer run.
