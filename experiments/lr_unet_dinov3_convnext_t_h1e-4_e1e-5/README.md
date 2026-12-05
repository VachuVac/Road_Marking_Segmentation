# lr_unet_dinov3_convnext_t_h1e-4_e1e-5

- **Date:** 2026-12-02
- **Hypothesis:** LR sweep (best-model phase, 12-02): unet_dinov3_convnext_t, head 0.0001, encoder 1e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: phase-1 `unet_dinov3_convnext_t` (head 3e-4, encoder 3e-5, 100 ep). Here head 1e-4, encoder 1e-5, 30 ep, EMA.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.dinov3_lvd1689m` (pretrained).
- Key hyperparameters (`runs/lr_unet_dinov3_convnext_t_h1e-4_e1e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 1e-05 (×0.1), warmup 5, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unet_dinov3_convnext_t_h1e-4_e1e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.8082** at epoch 18 of 30 (`best.pt`). Last epoch: 0.7872.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.718, 6: 0.740, 9: 0.762, 12: 0.777, 15: 0.805, 18: 0.808, 21: 0.799, 24: 0.776, 27: 0.783, 30: 0.787. Rises to a peak at epoch 18, then drops about 0.02 and ends at 0.787.
- Train loss at the end 0.142; peak VRAM 7.42 GB; about 0.6 h on one A5000.

## Conclusion / next step
Winner of the DINOv3 ConvNeXt-T sweep: +0.078 over phase 1 (0.7299). The phase-1 encoder LR was the DINOv3 problem. Head 1e-4 / encoder 1e-5 is carried to UperNet-B.
