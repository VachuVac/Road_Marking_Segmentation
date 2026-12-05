# s3_dpt_dinov3_vit_l_t768

- **Date:** 2026-12-04
- **Hypothesis:** Best-model phase: DINOv3 ViT-L + DPT with the tuned DPT-B recipe (head 1e-4, encoder 3e-6, 768 px, EMA). L comes back because the tuned B models clearly gained (DPT-B 0.815, UperNet-B 0.822). accum 8 = micro-batch 2 for VRAM.
- **Change vs baseline:** anchor: `s2_dpt_dinov3_vit_b_t768` recipe with the ViT-L encoder (accum 8).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_large_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_dpt_dinov3_vit_l_t768/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 8), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_dpt_dinov3_vit_l_t768.yaml`, then `python src/evaluate.py runs/s3_dpt_dinov3_vit_l_t768 --split val --sweep` (and `--tta`).
- Code version / commit: 008a966

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8376** at epoch 27 of 30 (`best.pt`). Last epoch: 0.8354.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8376 | 0.35 | 0.8389 | 0.7527 | 0.7527 | 0 | 0.9383 | 0.8865 | 0.0018 |
| TTA | 0.8392 | 0.45 | 0.8396 | 0.7510 | 0.7510 | 0 | 0.9380 | 0.8885 | 0.0018 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.727, 6: 0.811, 9: 0.822, 12: 0.827, 15: 0.797, 18: 0.834, 21: 0.827, 24: 0.830, 27: 0.838, 30: 0.835. Climbs to 0.83 by epoch 18 with one dip at 15; best 0.8376 at epoch 27, last 0.835.
- Train loss at the end 0.098; peak VRAM 13.35 GB; about 7.8 h on one A5000.

## Conclusion / next step
Best single model of seed 0. Larger encoder +0.015 over DPT-B 768. Ensemble member.
