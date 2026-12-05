# s2_unetpp_effb5_t768

- **Date:** 2026-12-03
- **Hypothesis:** Best-model phase step 2 (crop/scale) for unetpp_effb5: tuned LR (head 0.0003, encoder 3e-05), 30 epochs, EMA. Anchor at 512/1.0 = lr_unetpp_effb5_h3e-4_e3e-5
- **Change vs baseline:** anchor: `lr_unetpp_effb5_h3e-4_e3e-5` (512/1.0). Tile 768 (accum 4).

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UnetPlusPlus, encoder `efficientnet-b5` (pretrained).
- Key hyperparameters (`runs/s2_unetpp_effb5_t768/config.yaml`):
  - data: tile 768, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 4), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s2_unetpp_effb5_t768.yaml`.
- Code version / commit: 11d6561

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7652** at epoch 24 of 30 (`best.pt`). Last epoch: 0.7623.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.681, 6: 0.746, 9: 0.757, 12: 0.496, 15: 0.733, 18: 0.745, 21: 0.761, 24: 0.765, 27: 0.749, 30: 0.762. Collapse at epoch 12 (0.496), recovers to 0.765.
- Train loss at the end 0.163; peak VRAM 10.38 GB; about 2.7 h on one A5000.

## Conclusion / next step
768 does not help (0.765 vs 0.772). EffB5 stays at 512/1.0; it got no step-3 run.
