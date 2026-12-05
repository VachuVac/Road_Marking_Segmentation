# s2_segformer_b2_t512_s05

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for segformer_b2: tuned LR (head 0.0003, encoder 3e-05), 30 epochs, EMA. Anchor at 512/1.0 = lr_segformer_b2_h3e-4_e3e-5
- **Change vs baseline:** anchor: `lr_segformer_b2_h3e-4_e3e-5` (512/1.0). Scale 0.5.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Segformer, encoder `mit_b2` (pretrained).
- Key hyperparameters (`runs/s2_segformer_b2_t512_s05/config.yaml`):
  - data: tile 512, scale 0.5, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_segformer_b2_t512_s05.yaml`.
- Code version / commit: 11d6561

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7534** at epoch 12 of 30 (`best.pt`). Last epoch: 0.6822.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.671, 6: 0.688, 9: 0.730, 12: 0.753, 15: 0.687, 18: 0.718, 21: 0.720, 24: 0.685, 27: 0.681, 30: 0.682. Peak 0.753 at epoch 12, then 0.68–0.72.
- Train loss at the end 0.143; peak VRAM 11.53 GB; about 0.7 h on one A5000.

## Conclusion / next step
Scale 0.5 hurts (0.753 vs 0.778). Not picked.
