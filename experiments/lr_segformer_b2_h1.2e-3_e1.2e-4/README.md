# lr_segformer_b2_h1.2e-3_e1.2e-4

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): segformer_b2, head 0.0012, encoder 0.00012; 30-epoch compressed schedule
- **Change vs baseline:** anchor: `lr_segformer_b2_h3e-4_e3e-5`. LR ×4 (head 1.2e-3, encoder 1.2e-4).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Segformer, encoder `mit_b2` (pretrained).
- Key hyperparameters (`runs/lr_segformer_b2_h1.2e-3_e1.2e-4/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0012, encoder lr 0.00012 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_segformer_b2_h1.2e-3_e1.2e-4.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7050** at epoch 15 of 30 (`best.pt`). Last epoch: 0.6717.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.663, 6: 0.633, 9: 0.648, 12: 0.699, 15: 0.705, 18: 0.694, 21: 0.687, 24: 0.665, 27: 0.677, 30: 0.672. Unstable: 0.63–0.71 throughout.
- Train loss at the end 0.184; peak VRAM 11.53 GB; about 0.7 h on one A5000.

## Conclusion / next step
Far too high (0.705). Not picked.
