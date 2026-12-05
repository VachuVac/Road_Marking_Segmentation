# s2_dpt_dinov3_vit_b_t512_s05

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for dpt_dinov3_vit_b: tuned LR (head 1e-4, encoder 3e-6), 30 epochs, EMA. Anchor at 512/1.0 = lr_dpt_dinov3_vit_b_h1e-4_e3e-6
- **Change vs baseline:** anchor: `lr_dpt_dinov3_vit_b_h1e-4_e3e-6` (512/1.0). Scale 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s2_dpt_dinov3_vit_b_t512_s05/config.yaml`):
  - data: tile 512, scale 0.5, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_dpt_dinov3_vit_b_t512_s05.yaml`.
- Code version / commit: 4587261

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8002** at epoch 27 of 30 (`best.pt`). Last epoch: 0.7998.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.653, 6: 0.739, 9: 0.726, 12: 0.784, 15: 0.797, 18: 0.795, 21: 0.797, 24: 0.795, 27: 0.800, 30: 0.800. Rises to 0.800 at epoch 27 and holds.
- Train loss at the end 0.110; peak VRAM 13.8 GB; about 1.7 h on one A5000.

## Conclusion / next step
Tie with 512/1.0 (0.800 vs 0.803). Not picked.
