# s3_dpt_dinov3_vit_l_t768_reg_cp

- **Date:** 2026-12-04
- **Hypothesis:** Best-model phase: DPT-L 768 (0.838, the leader) + the regularisation that worked for UperNet-B: copy-paste 0.5, drop path 0.2, wd 0.05 without norm/bias/tokens. 30 epochs as before.
- **Change vs baseline:** anchor: `s3_dpt_dinov3_vit_l_t768`. + copy-paste 0.5, drop path 0.2, wd 0.05 without norm/bias/tokens.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_large_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s3_dpt_dinov3_vit_l_t768_reg_cp/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 30 epochs, batch 16 (accum 8), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.05, drop path 0.2, wd without norm/bias, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_dpt_dinov3_vit_l_t768_reg_cp.yaml`.
- Code version / commit: d9d74f1

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8140** at epoch 21 of 30 (`best.pt`). Last epoch: 0.7994.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.581, 6: 0.641, 9: 0.739, 12: 0.775, 15: 0.795, 18: 0.797, 21: 0.814, 24: 0.805, 27: 0.813, 30: 0.799. Slow start (0.58 at epoch 3); peak 0.814 at epoch 21, ends 0.799.
- Train loss at the end 0.225; peak VRAM 13.35 GB; about 7.9 h on one A5000.

## Conclusion / next step
Hurts DPT-L (0.814 vs 0.838). DPT-L keeps its plain recipe.
