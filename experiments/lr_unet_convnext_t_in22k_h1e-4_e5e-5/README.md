# lr_unet_convnext_t_in22k_h1e-4_e5e-5

- **Date:** 2026-12-02
- **Hypothesis:** LR sweep (best-model phase, 12-02): unet_convnext_t_in22k, head 0.0001, encoder 5e-05; 30-epoch compressed schedule
- **Change vs baseline:** anchor: phase-1 `unet_convnext_t_in22k` (head 3e-4, encoder 3e-5). Here head 1e-4, encoder 5e-5, 30 ep, EMA.

## Setup
- Data / split: curated dataset `data/vdz/`, frozen split; val, 182 images, 7 places.
- Model / init: Unet, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (pretrained).
- Key hyperparameters (`runs/lr_unet_convnext_t_in22k_h1e-4_e5e-5/config.yaml`):
  - data: tile 512, scale 1.0, k 1, aug `full`, 4000 tiles/epoch
  - train: 30 epochs, batch 16 (accum 1), head lr 0.0001, encoder lr 5e-05 (×0.5), warmup 2, wd 0.0001, EMA 0.999, bf16, val every 3, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/lr_sweep/lr_unet_convnext_t_in22k_h1e-4_e5e-5.yaml`.
- Code version / commit: 5a17806

## Results (val)
Best in-train val pooled IoU (thr 0.5, EMA weights): **0.7938** at epoch 21 of 30 (`best.pt`). Last epoch: 0.7594.

## Observations
- **Val curve (pooled IoU, thr 0.5):** 3: 0.748, 6: 0.771, 9: 0.768, 12: 0.790, 15: 0.786, 18: 0.789, 21: 0.794, 24: 0.789, 27: 0.767, 30: 0.759. At 0.79 from epoch 12 to 24, then dips to 0.759 at the end.
- Train loss at the end 0.126; peak VRAM 7.42 GB; about 0.6 h on one A5000.

## Conclusion / next step
Picked (0.794 vs 0.769 for the others). The late dip looks like val noise. 512/1.0 anchor of the ConvNeXt-T step 2.
