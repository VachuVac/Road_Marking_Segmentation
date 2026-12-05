# s3_segformer_b5_reg_cp

- **Date:** 2026-12-04
- **Hypothesis:** Best-model phase step 3 for SegFormer: B5 replaces B2 (phase 1: 0.795 vs 0.788). B2's picks carry over: LR 3e-4 / x0.1, 512 px at scale 1.0. Regularisation that worked for UperNet-B: copy-paste 0.5, wd 0.05 without norm/bias (MiT already has drop path 0.1).
- **Change vs baseline:** anchor: phase-1 `segformer_b5` with the B2 picks (LR 3e-4 / ×0.1, 512/1.0), 30 ep. + copy-paste 0.5, wd 0.05 without norm/bias.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Segformer, encoder `mit_b5` (pretrained).
- Key hyperparameters (`runs/s3_segformer_b5_reg_cp/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch, copy-paste 0.5
  - train: 30 epochs, batch 16 (accum 2), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.05, wd without norm/bias, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/best/s3_segformer_b5_reg_cp.yaml`.
- Code version / commit: 53cad6a

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7889** at epoch 15 of 30 (`best.pt`). Last epoch: 0.7778.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.690, 6: 0.763, 9: 0.766, 12: 0.768, 15: 0.789, 18: 0.785, 21: 0.782, 24: 0.778, 27: 0.776, 30: 0.778. Peak 0.789 at epoch 15, then 0.776–0.785.
- Train loss at the end 0.171; peak VRAM 13.54 GB; about 2.0 h on one A5000.

## Conclusion / next step
Below phase 1 (0.795 at 100 ep). SegFormer falls behind the DINOv3 models and is dropped.
