# s3_dpt_dinov3_vit_b_t768_e60

- **Date:** 2026-12-04
- **Hypothesis:** Best-model phase step 3 for dpt_dinov3_vit_b: the 768 run was still rising at epoch 30 (0.815), so train 60 epochs. EMA 0.9995 for the longer run (research report).
- **Change vs baseline:** anchor: `s2_dpt_dinov3_vit_b_t768`. 60 epochs, EMA 0.9995.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_dpt_dinov3_vit_b_t768_e60/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 60 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.9995, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_dpt_dinov3_vit_b_t768_e60.yaml`, then `python src/evaluate.py runs/s3_dpt_dinov3_vit_b_t768_e60 --split val --sweep` (and `--tta`).
- Code version / commit: cac4241

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8228** at epoch 42 of 60 (`best.pt`). Last epoch: 0.8219.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8228 | 0.50 | 0.8228 | 0.7414 | 0.7414 | 0 | 0.9338 | 0.8738 | 0.0030 |
| TTA | 0.8189 | 0.55 | 0.8190 | 0.7377 | 0.7377 | 0 | 0.9368 | 0.8668 | 0.0027 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.715, 6: 0.776, 9: 0.774, 12: 0.723, 15: 0.780, 18: 0.800, 21: 0.793, 24: 0.801, 27: 0.789, 30: 0.805, 33: 0.818, 36: 0.821, 39: 0.822, 42: 0.823, 45: 0.822, 48: 0.821, 51: 0.822, 54: 0.822, 57: 0.822, 60: 0.822. Plateau at 0.82 from epoch 36; best 0.8228 at epoch 42.
- Train loss at the end 0.090; peak VRAM 9.19 GB; about 7.1 h on one A5000.

## Conclusion / next step
+0.008 over 30 ep (0.815). TTA hurts here (0.8190). Used in a 3-member ensemble, which did not beat the 2-member one.
