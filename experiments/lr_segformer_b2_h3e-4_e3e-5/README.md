# lr_segformer_b2_h3e-4_e3e-5

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): segformer_b2, head 0.0003, encoder 3e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: phase-1 `segformer_b2` LR (head 3e-4, encoder 3e-5), on the 30-epoch EMA schedule.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Segformer, encoder `mit_b2` (pretrained).
- Key hyperparameters (`runs/lr_segformer_b2_h3e-4_e3e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_segformer_b2_h3e-4_e3e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7782** at epoch 21 of 30 (`best.pt`). Last epoch: 0.7726.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.732, 6: 0.741, 9: 0.744, 12: 0.756, 15: 0.769, 18: 0.775, 21: 0.778, 24: 0.771, 27: 0.772, 30: 0.773. Steady rise to 0.778 at epoch 21, then flat at 0.771–0.773.
- Train loss at the end 0.133; peak VRAM 11.53 GB; about 0.7 h on one A5000.

## Conclusion / next step
Best of the SegFormer sweep: the phase-1 LR stays. It carries over to B5. 512/1.0 anchor of the SegFormer step 2.
