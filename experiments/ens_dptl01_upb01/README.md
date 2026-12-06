# ens_dptl01_upb01

- **Date:** 2026-12-05
- **Hypothesis:** Averaging both seeds of both models, with DPT-L and UperNet-B weighted equally, keeps the ensemble gain without relying on one seed.
- **Change vs baseline:** an ensemble, no training. Mean of the members' probability maps.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Members (`members.json`, checkpoint `best.pt`):
  - `s3_dpt_dinov3_vit_l_t768` (epoch 27), weight 0.250
  - `s3_dpt_dinov3_vit_l_t768_seed1` (epoch 30), weight 0.250
  - `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12` (epoch 12), weight 0.250
  - `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1` (epoch 10), weight 0.250
- Command: `python src/ensemble.py --name ens_dptl01_upb01 runs/s3_dpt_dinov3_vit_l_t768 runs/s3_dpt_dinov3_vit_l_t768_seed1 runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12 runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1 --split val --sweep --tta` (without `--tta` for the plain eval).
- Code version / commit: 7e16986 (`src/ensemble.py`)

## Results (val)

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TTA | 0.8453 | 0.40 | 0.8493 | 0.6501 | 0.7584 | 1401 | 0.9440 | 0.8900 | 0.0012 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Results (test, scored once 2026-12-06)
`--final`, thr 0.40 (from val), D4 TTA, 184 images, 15 places. Log: `runs/_logs/test_ens_dptl01_upb01.log`.

| Split | thr | IoU (pooled) | P | R | F1 | clDice | FP on hard neg | IoU (place, excl. empty place 51) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 0.40 | 0.8703 | 0.9189 | 0.9428 | 0.9307 | 0.9235 | 0.0133 | 0.8531 |

Below DPT-L seed 1 alone on test (0.8841): the UperNet-B members add false positives (place 11, marking-free place 51). Comparison of the three: "Test" in `docs/04_evaluation.md`.

## Conclusion / next step
TTA 0.8493 (thr 0.40), level with the best pair (0.8495) and above the pair seed mean (0.8481). The most robust candidate; costs 4 forward passes x 8 TTA views.
