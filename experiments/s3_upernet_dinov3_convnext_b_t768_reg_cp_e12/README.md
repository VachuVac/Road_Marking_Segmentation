# s3_upernet_dinov3_convnext_b_t768_reg_cp_e12

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 3: reg_cp peaked at epoch 9 of 30 (0.823) while the LR was still high. Shorter schedule so the cosine reaches zero near the peak: 12 epochs, warmup 2, val every 2.
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp`. 12 epochs (warmup 2, val every 2), so the cosine ends near the peak.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 2, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12.yaml`, then `python src/evaluate.py runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12 --split val --sweep` (and `--tta`).
- Code version / commit: 53cad6a

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8300** at epoch 12 of 12 (`best.pt`). Last epoch: 0.8300.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8300 | 0.45 | 0.8302 | 0.6282 | 0.7329 | 25728 | 0.9324 | 0.8831 | 0.0020 |
| TTA | 0.8326 | 0.45 | 0.8331 | 0.6369 | 0.7430 | 15512 | 0.9372 | 0.8818 | 0.0016 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.788, 4: 0.810, 6: 0.824, 8: 0.821, 10: 0.829, 12: 0.830. Rises every check to 0.830 at the last epoch.
- Train loss at the end 0.360; peak VRAM 10.08 GB; about 0.9 h on one A5000.

## Conclusion / next step
Best UperNet-B recipe (0.830 vs 0.823 peak at 30 ep). A short cosine that ends near the peak beats stopping early. Ensemble member.
