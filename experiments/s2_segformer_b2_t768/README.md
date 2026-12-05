# s2_segformer_b2_t768

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for segformer_b2: tuned LR (head 0.0003, encoder 3e-05), 30 epochs, EMA. Anchor at 512/1.0 = lr_segformer_b2_h3e-4_e3e-5
- **Change vs baseline:** anchor: `lr_segformer_b2_h3e-4_e3e-5` (512/1.0). Tile 768 (accum 4).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Segformer, encoder `mit_b2` (pretrained).
- Key hyperparameters (`runs/s2_segformer_b2_t768/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 4), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_segformer_b2_t768.yaml`.
- Code version / commit: 11d6561

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7638** at epoch 6 of 30 (`best.pt`). Last epoch: 0.7527.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.756, 6: 0.764, 9: 0.747, 12: 0.757, 15: 0.740, 18: 0.747, 21: 0.745, 24: 0.752, 27: 0.753, 30: 0.753. Early peak 0.764 at epoch 6, then 0.74–0.75.
- Train loss at the end 0.119; peak VRAM 8.7 GB; about 1.8 h on one A5000.

## Conclusion / next step
768 hurts (0.764 vs 0.778). SegFormer stays at 512/1.0.
