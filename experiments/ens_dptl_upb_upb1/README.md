# ens_dptl_upb_upb1

- **Date:** 2026-12-04
- **Hypothesis:** A second UperNet-B seed adds diversity to the DPT-L + UperNet-B pair.
- **Change vs baseline:** an ensemble, no training. Mean of the members' probability maps.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Members (`members.json`, checkpoint `best.pt`):
  - `s3_dpt_dinov3_vit_l_t768` (epoch 27), weight 0.333
  - `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12` (epoch 12), weight 0.333
  - `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1` (epoch 10), weight 0.333
- Command: `python src/ensemble.py --name ens_dptl_upb_upb1 runs/s3_dpt_dinov3_vit_l_t768 runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12 runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1 --split val --sweep --tta` (without `--tta` for the plain eval).
- Code version / commit: 7e16986 (`src/ensemble.py`)

## Results (val)

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TTA | 0.8418 | 0.40 | 0.8433 | 0.6453 | 0.7528 | 5357 | 0.9414 | 0.8883 | 0.0012 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Conclusion / next step
Lower than the 2-member pair (0.8433 vs 0.8466). It gives UperNet two thirds of the weight. Dropped. Test not scored.
