# ens_dptl1_upb1

- **Date:** 2026-12-05
- **Hypothesis:** The seed-1 pair repeats the ensemble gain of the seed-0 pair.
- **Change vs baseline:** an ensemble, no training. Mean of the members' probability maps.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Members (`members.json`, checkpoint `best.pt`):
  - `s3_dpt_dinov3_vit_l_t768_seed1` (epoch 30), weight 0.500
  - `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1` (epoch 10), weight 0.500
- Command: `python src/ensemble.py --name ens_dptl1_upb1 runs/s3_dpt_dinov3_vit_l_t768_seed1 runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1 --split val --sweep --tta` (without `--tta` for the plain eval).
- Code version / commit: 7e16986 (`src/ensemble.py`)

## Results (val)

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TTA | 0.8452 | 0.40 | 0.8495 | 0.6497 | 0.7580 | 1596 | 0.9429 | 0.8908 | 0.0012 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Conclusion / next step
Best val number: TTA 0.8495 vs DPT-L s1 alone 0.8458 (+0.004). Seed mean of the pair (TTA): 0.8481. Test not scored.
