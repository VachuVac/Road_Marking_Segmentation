# s3_upernet_dinov3_convnext_b_t768_reg

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 3 (regularisation against the early-peak overfitting): s2_upernet_dinov3_convnext_b_t768 + drop path 0.2, wd 0.05 without norm/bias
- **Change vs baseline:** anchor: `s2_upernet_dinov3_convnext_b_t768`. + drop path 0.2, wd 0.05 without norm/bias.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg.yaml`.
- Code version / commit: 109297c

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8162** at epoch 9 of 30 (`best.pt`). Last epoch: 0.7964.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.782, 6: 0.799, 9: 0.816, 12: 0.816, 15: 0.779, 18: 0.807, 21: 0.803, 24: 0.807, 27: 0.803, 30: 0.796. Peak 0.816 at epoch 9, then 0.78–0.81, ends 0.796.
- Train loss at the end 0.133; peak VRAM 10.08 GB; about 2.2 h on one A5000.

## Conclusion / next step
Drop path + wd delay the train-loss drop but do not stop the val drop (peak 0.816 vs 0.822). Not enough alone.
