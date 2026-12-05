# s2_dpt_dinov3_vit_b_t768

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for dpt_dinov3_vit_b: tuned LR (head 1e-4, encoder 3e-6), 30 epochs, EMA. Anchor at 512/1.0 = lr_dpt_dinov3_vit_b_h1e-4_e3e-6
- **Change vs baseline:** anchor: `lr_dpt_dinov3_vit_b_h1e-4_e3e-6` (512/1.0). Tile 768 (accum 4).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: DPT, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (pretrained).
- Key hyperparameters (`runs/s2_dpt_dinov3_vit_b_t768/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 4), head lr 0.0001, encoder lr 3e-06 (×0.03), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_dpt_dinov3_vit_b_t768.yaml`.
- Code version / commit: 4587261

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8150** at epoch 30 of 30 (`best.pt`). Last epoch: 0.8150.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.696, 6: 0.767, 9: 0.786, 12: 0.786, 15: 0.791, 18: 0.800, 21: 0.814, 24: 0.814, 27: 0.813, 30: 0.815. Still rising at the last check (best at epoch 30). No overfitting in 30 ep.
- Train loss at the end 0.107; peak VRAM 9.19 GB; about 3.6 h on one A5000.

## Conclusion / next step
Picked: 768 px (0.815 vs 0.803). Next step is a longer run, not regularisation.
