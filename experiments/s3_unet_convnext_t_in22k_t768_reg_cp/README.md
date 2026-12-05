# s3_unet_convnext_t_in22k_t768_reg_cp

- **Date:** 2026-12-04
- **Hypothesis:** Best-model phase step 3 for unet_convnext_t_in22k: step 2 pick (768) + the UperNet-B regularisation: drop path 0.1, wd 0.05 without norm/bias, copy-paste 0.5.
- **Change vs baseline:** anchor: `s2_unet_convnext_t_in22k_t768`. + drop path 0.1, wd 0.05 without norm/bias, copy-paste 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (pretrained).
- Key hyperparameters (`runs/s3_unet_convnext_t_in22k_t768_reg_cp/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 30 epochs, batch 16 (accum 2), head lr 0.0001, encoder lr 5e-05 (×0.5), warmup 2, wd 0.05, drop path 0.1, wd without norm/bias, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_unet_convnext_t_in22k_t768_reg_cp.yaml`, then `python src/evaluate.py runs/s3_unet_convnext_t_in22k_t768_reg_cp --split val --sweep` (and `--tta`).
- Code version / commit: 53cad6a

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8057** at epoch 21 of 30 (`best.pt`). Last epoch: 0.8027.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8057 | 0.30 | 0.8067 | 0.6117 | 0.7136 | 24673 | 0.9341 | 0.8543 | 0.0022 |
| TTA | 0.8083 | 0.25 | 0.8123 | 0.6159 | 0.7185 | 21960 | 0.9390 | 0.8531 | 0.0016 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.669, 6: 0.771, 9: 0.777, 12: 0.774, 15: 0.798, 18: 0.802, 21: 0.806, 24: 0.805, 27: 0.805, 30: 0.803. Rises to 0.806 at epoch 21, flat to the end.
- Train loss at the end 0.196; peak VRAM 8.43 GB; about 1.2 h on one A5000.

## Conclusion / next step
Small gain from copy-paste (0.806 vs 0.800; TTA 0.8123). Best non-DINOv3 model, 0.03 behind the leaders.
