# ens_dptl_upb

- **Date:** 2026-12-04
- **Hypothesis:** Averaging DPT-L (ViT) and UperNet-B (ConvNeXt) beats either alone, because the two make different errors.
- **Change vs baseline:** an ensemble, no training. Mean of the members' probability maps.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Members (`members.json`, checkpoint `best.pt`):
  - `s3_dpt_dinov3_vit_l_t768` (epoch 27), weight 0.500
  - `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12` (epoch 12), weight 0.500
- Command: `python src/ensemble.py --name ens_dptl_upb runs/s3_dpt_dinov3_vit_l_t768 runs/s3_upernet_dinov3_convnext_b_t768_reg_cp_e12 --split val --sweep --tta` (without `--tta` for the plain eval).
- Code version / commit: 7e16986 (`src/ensemble.py`)

## Results (val)

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8411 | 0.45 | 0.8429 | 0.6464 | 0.7542 | 312 | 0.9441 | 0.8852 | 0.0013 |
| TTA | 0.8438 | 0.40 | 0.8466 | 0.7574 | 0.7574 | 0 | 0.9447 | 0.8877 | 0.0012 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Conclusion / next step
Seed-0 pair. TTA 0.8466 vs DPT-L alone 0.8396 (+0.007). Test not scored.
