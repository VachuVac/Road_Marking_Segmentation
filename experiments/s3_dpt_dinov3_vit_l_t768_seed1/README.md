# s3_dpt_dinov3_vit_l_t768_seed1

- **Date:** 2026-12-04
- **Hypothesis:** DPT-L 768 (0.838, leader) with seed 1: the finalist's second seed (and a member for the ensemble).
- **Change vs baseline:** anchor: `s3_dpt_dinov3_vit_l_t768`. Seed 1.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_large_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_dpt_dinov3_vit_l_t768_seed1/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 8), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 1
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_dpt_dinov3_vit_l_t768_seed1.yaml`, then `python src/evaluate.py runs/s3_dpt_dinov3_vit_l_t768_seed1 --split val --sweep` (and `--tta`).
- Code version / commit: cf3f763

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8431** at epoch 30 of 30 (`best.pt`). Last epoch: 0.8431.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8431 | 0.40 | 0.8439 | 0.6503 | 0.7587 | 6009 | 0.9403 | 0.8908 | 0.0015 |
| TTA | 0.8447 | 0.40 | 0.8458 | 0.6526 | 0.7614 | 5287 | 0.9410 | 0.8919 | 0.0014 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.739, 6: 0.812, 9: 0.800, 12: 0.829, 15: 0.816, 18: 0.811, 21: 0.836, 24: 0.841, 27: 0.842, 30: 0.843. Rises to 0.836 by epoch 21 and keeps rising to 0.8431 at the last epoch.
- Train loss at the end 0.094; peak VRAM 13.35 GB; about 7.9 h on one A5000.

## Results (test, scored once 2026-12-06)
`--final`, thr 0.40 (from val), D4 TTA, 184 images, 15 places. Log: `runs/_logs/test_s3_dpt_dinov3_vit_l_t768_seed1.log`.

| Split | thr | IoU (pooled) | P | R | F1 | clDice | FP on hard neg | IoU (place, excl. empty place 51) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 0.40 | 0.8841 | 0.9435 | 0.9336 | 0.9385 | 0.9517 | 0.0037 | 0.8614 |

Best finalist on test and the recommended model. Comparison of the three: "Test" in `docs/04_evaluation.md`.

## Conclusion / next step
Best single model (seed mean 0.8404). Ensemble member.
