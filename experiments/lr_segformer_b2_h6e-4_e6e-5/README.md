# lr_segformer_b2_h6e-4_e6e-5

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): segformer_b2, head 0.0006, encoder 6e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_segformer_b2_h3e-4_e3e-5`. LR ×2 (head 6e-4, encoder 6e-5).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Segformer, encoder `mit_b2` (pretrained).
- Key hyperparameters (`runs/lr_segformer_b2_h6e-4_e6e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0006, encoder lr 6e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_segformer_b2_h6e-4_e6e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7678** at epoch 9 of 30 (`best.pt`). Last epoch: 0.7169.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.758, 6: 0.758, 9: 0.768, 12: 0.712, 15: 0.714, 18: 0.680, 21: 0.673, 24: 0.693, 27: 0.717, 30: 0.717. Early peak 0.768 at epoch 9, then falls to 0.67–0.72.
- Train loss at the end 0.151; peak VRAM 11.53 GB; about 0.7 h on one A5000.

## Conclusion / next step
Too high. Not picked.
