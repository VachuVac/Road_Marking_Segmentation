# lr_unetpp_effb5_h3e-4_e3e-5

- **Date:** 2026-12-03
- **Hypothesis:** LR sweep (best-model phase, 12-02): unetpp_effb5, head 0.0003, encoder 3e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: phase-1 `unetpp_effb5` LR (head 3e-4, encoder 3e-5), on the 30-epoch EMA schedule.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: UnetPlusPlus, encoder `efficientnet-b5` (pretrained).
- Key hyperparameters (`runs/lr_unetpp_effb5_h3e-4_e3e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0003, encoder lr 3e-05 (×0.1), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unetpp_effb5_h3e-4_e3e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7722** at epoch 24 of 30 (`best.pt`). Last epoch: 0.7686.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.691, 6: 0.740, 9: 0.767, 12: 0.705, 15: 0.760, 18: 0.756, 21: 0.771, 24: 0.772, 27: 0.770, 30: 0.769. Dip at epoch 12 (0.705), then 0.756–0.772 to the end.
- Train loss at the end 0.158; peak VRAM 17.79 GB; about 1.2 h on one A5000.

## Conclusion / next step
Best of the EffB5 sweep: the phase-1 LR stays. 512/1.0 anchor of the EffB5 step 2.
