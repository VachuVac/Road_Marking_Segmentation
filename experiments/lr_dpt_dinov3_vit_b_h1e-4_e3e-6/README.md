# lr_dpt_dinov3_vit_b_h1e-4_e3e-6

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): dpt_dinov3_vit_b, head 0.0001, encoder 3e-06; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_dpt_dinov3_vit_b_h1e-4_e1e-5`. Encoder LR 3e-6.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/lr_dpt_dinov3_vit_b_h1e-4_e3e-6/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_dpt_dinov3_vit_b_h1e-4_e3e-6.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8030** at epoch 21 of 30 (`best.pt`). Last epoch: 0.8004.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.652, 6: 0.758, 9: 0.781, 12: 0.571, 15: 0.788, 18: 0.790, 21: 0.803, 24: 0.801, 27: 0.796, 30: 0.800. One dip at epoch 12 (0.571); from epoch 18 steady at 0.79–0.80 (last-4 mean about 0.800).
- Train loss at the end 0.128; peak VRAM 13.8 GB; about 1.4 h on one A5000.

## Conclusion / next step
Picked for DPT (steadier end than 1e-5; peaks 0.803 vs 0.807 are a tie). It is the 512/1.0 anchor of the DPT-B step 2.
