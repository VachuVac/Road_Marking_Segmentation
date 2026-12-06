# s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1

- **Date:** 2026-12-04
- **Hypothesis:** UperNet-B e12 (0.830) with seed 1: measures seed-to-seed noise, which sets how big a val gap counts as real.
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12`. Seed 1.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_base.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 2, seed 1
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1.yaml`, then `python src/evaluate.py runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1 --split val --sweep` (and `--tta`).
- Code version / commit: 5117ef4

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8313** at epoch 10 of 12 (`best.pt`). Last epoch: 0.8305.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8313 | 0.55 | 0.8313 | 0.6316 | 0.7368 | 33697 | 0.9295 | 0.8872 | 0.0018 |
| TTA | 0.8341 | 0.45 | 0.8344 | 0.6355 | 0.7414 | 29322 | 0.9335 | 0.8868 | 0.0015 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.789, 4: 0.814, 6: 0.822, 8: 0.827, 10: 0.831, 12: 0.831. Same shape as seed 0; best 0.831 at epoch 10, last 0.831.
- Train loss at the end 0.371; peak VRAM 10.08 GB; about 0.9 h on one A5000.

## Results (test, scored once 2026-12-06)
`--final`, thr 0.45 (from val), D4 TTA, 184 images, 15 places. Log: `runs/_logs/test_s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1.log`.

| Split | thr | IoU (pooled) | P | R | F1 | clDice | FP on hard neg | IoU (place, excl. empty place 51) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 0.45 | 0.8446 | 0.8966 | 0.9358 | 0.9158 | 0.9000 | 0.0203 | 0.8175 |

Third of three on test; lowest precision and the most false positives on look-alikes. Comparison of the three: "Test" in `docs/04_evaluation.md`.

## Conclusion / next step
Seed 0 and 1 agree within 0.0013. Seed 2 later showed the noise is larger (up to ~0.01). Ensemble member.
