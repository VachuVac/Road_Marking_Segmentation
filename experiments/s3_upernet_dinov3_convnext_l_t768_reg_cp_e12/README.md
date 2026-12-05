# s3_upernet_dinov3_convnext_l_t768_reg_cp_e12

- **Date:** 2026-12-04
- **Hypothesis:** Best-model phase: UperNet + DINOv3 ConvNeXt-L with the winning UperNet-B recipe (768, copy-paste 0.5, wd 0.05 without norm/bias, 12 epochs, EMA). L comes back because the tuned B models gained (UperNet-B e12 0.830; DPT-L 0.838 vs DPT-B 0.823). Drop path 0.3 for the larger model; accum 8 = micro-batch 2 for VRAM.
- **Change vs baseline:** anchor: `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12`. ConvNeXt-L encoder, drop path 0.3, accum 8.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UPerNet, encoder `tu-convnext_large.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_upernet_dinov3_convnext_l_t768_reg_cp_e12/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 12 epochs, batch 16 (accum 8), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 2, wd 0.05, drop path 0.3, wd without norm/bias, EMA 0.999, bf16, val every 2, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_upernet_dinov3_convnext_l_t768_reg_cp_e12.yaml`, then `python src/evaluate.py runs/s3_upernet_dinov3_convnext_l_t768_reg_cp_e12 --split val --sweep` (and `--tta`).
- Code version / commit: 70e7f34

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8288** at epoch 10 of 12 (`best.pt`). Last epoch: 0.8285.

| Eval | IoU (pooled) @0.5 | best thr | IoU @best thr | IoU (place) | IoU (place, w/o 49) | FP px place 49 | P | R | FP on hard neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.8288 | 0.40 | 0.8297 | 0.6271 | 0.7316 | 27396 | 0.9352 | 0.8793 | 0.0019 |
| TTA | 0.8332 | 0.40 | 0.8338 | 0.6312 | 0.7364 | 12994 | 0.9395 | 0.8804 | 0.0015 |

- P, R, the place means and FP on hard negatives are at thr 0.5. "IoU (place)" is the evaluator's mean; it counts place 49 (no markings) as 0 when any pixel is predicted there and skips it otherwise. "w/o 49" is the mean over the other 6 places, computed from `per_image.csv`, and is comparable across runs.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 2: 0.771, 4: 0.803, 6: 0.818, 8: 0.823, 10: 0.829, 12: 0.829. Rises to 0.829 at epoch 10, flat at 12.
- Train loss at the end 0.382; peak VRAM 9.86 GB; about 1.4 h on one A5000.

## Conclusion / next step
No gain over B (0.829 vs 0.830; TTA 0.8338 vs 0.8331). UperNet stays at B, the cheaper model.
