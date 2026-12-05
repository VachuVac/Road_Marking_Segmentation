# lr_dpt_dinov3_vit_b_h1e-4_e1e-5

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): dpt_dinov3_vit_b, head 0.0001, encoder 1e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: phase-1 `dpt_dinov3_vit_b` (head 3e-4, encoder 3e-5, 100 ep). Here head 1e-4, encoder 1e-5, 30 ep, EMA.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/lr_dpt_dinov3_vit_b_h1e-4_e1e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_dpt_dinov3_vit_b_h1e-4_e1e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8069** at epoch 15 of 30 (`best.pt`). Last epoch: 0.7897.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.669, 6: 0.772, 9: 0.781, 12: 0.774, 15: 0.807, 18: 0.774, 21: 0.785, 24: 0.786, 27: 0.791, 30: 0.790. Single peak 0.807 at epoch 15, then 0.774–0.791; last-4 mean about 0.788.
- Train loss at the end 0.128; peak VRAM 13.8 GB; about 1.5 h on one A5000.

## Conclusion / next step
Highest peak, but less steady than encoder 3e-6. Not picked.
