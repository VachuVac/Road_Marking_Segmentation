# lr_dpt_dinov3_vit_b_h1e-4_efrozen

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): dpt_dinov3_vit_b, head 0.0001, encoder frozen; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_dpt_dinov3_vit_b_h1e-4_e1e-5`. Encoder frozen.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/lr_dpt_dinov3_vit_b_h1e-4_efrozen/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 0 (×0.0), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_dpt_dinov3_vit_b_h1e-4_efrozen.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7871** at epoch 30 of 30 (`best.pt`). Last epoch: 0.7871.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.375, 6: 0.749, 9: 0.764, 12: 0.751, 15: 0.776, 18: 0.774, 21: 0.782, 24: 0.785, 27: 0.784, 30: 0.787. Rises slowly and steadily to 0.787 at the last epoch.
- Train loss at the end 0.130; peak VRAM 13.8 GB; about 1.4 h on one A5000.

## Conclusion / next step
Frozen DINOv3 ViT-B already gives 0.787: the features are strong as they come. Not picked.
