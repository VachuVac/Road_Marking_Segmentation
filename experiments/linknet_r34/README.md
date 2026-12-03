# linknet_r34

- **Date:** 2026-12-01
- **Hypothesis:** LinkNet with an ImageNet-pretrained ResNet34 encoder (a lighter decoder that
  adds encoder features instead of concatenating them) does as well as U-Net ResNet34 on thin
  road markings, and beats the bar by a wide margin.
- **Change vs baseline:** architecture `Linknet` + `resnet34` (ImageNet) instead of `SmallUNet`
  from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4 with encoder lr
  x0.1 instead of 1e-3. Same config as `unet_r34` except the architecture.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Linknet`, encoder `resnet34` with ImageNet weights, 21.8 M parameters.
- Key hyperparameters (`runs/linknet_r34/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/linknet_r34.yaml` with `CUDA_VISIBLE_DEVICES=3`
  (PCI bus order). Eval: `python src/evaluate.py runs/linknet_r34 --split val --sweep`, then
  `--thr 0.45`.
- Code version / commit: f99c395

## Results
The threshold comes from the val sweep: 0.45 gives a pooled IoU of 0.7491, against 0.7490 at
0.5. The sweep is very flat: between 0.3 and 0.6 pooled IoU stays between 0.7482 and 0.7491.
Checkpoint `best.pt` is from epoch 50.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1732** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.45 | 0.7491 | 0.7491 | 0.6557 | 0.5485 | 0.8822 | 0.8323 | 0.8565 | 0.7980 | 0.0084 | 1:28 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.7901 | 0.0040 |
  | 28 | 26 | 0.4392 | 0.0136 |
  | 40 | 52 | 0.8190 | 0.0035 |
  | 49 | 22 | 0.0000 | 0.0010 |
  | 53 | 9 | 0.7294 | 0.0083 |
  | 63 | 7 | 0.3875 | 0.0046 |
  | 74 | 10 | 0.6743 | 0.0016 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.5485. Here
  81k px are predicted there (the bar: 758k). False positives on all empty images total 532k px
  (the bar: 1.57 M; unet_r34: 228k).
- Every place except 63 improves on the bar (63: 0.39 -> 0.39). Place 28 (0.44) is clearly
  weaker than with U-Net (0.54); places 13 and 53 are marginally better than U-Net.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** it is noisy throughout. It rises from
  0.643 at epoch 5 to 0.73 by epoch 15-30, then oscillates between 0.66 and 0.75. The best
  epoch (50, 0.7490) is a spike: the neighbouring evaluations are 0.70 (epoch 45) and 0.68
  (epoch 55), and from epoch 70 on val sits at 0.72-0.74. Last epoch (100): 0.7292, 0.020 below
  best. As with the bar, the best-checkpoint number is somewhat optimistic.
- **End of training:** val is flat at 0.72-0.74 over the last 30 epochs and is not rising.
  More epochs at the same lr are unlikely to help.
- **Loss:** training loss falls from 1.32 at epoch 1 to 0.18 at epoch 50 and about 0.145 at
  epochs 80-100, slightly below U-Net's, so the gap on val is not underfitting.
- **Threshold:** tuning it gains nothing (+0.0001 over 0.5).
- **Runtime:** 1 h 28 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with two other training runs; 3.7 GB peak VRAM. Epoch 1 took 293 s (start-up and
  the sampling cache), later epochs about 37-66 s.
- **vs unet_r34:** LinkNet is behind by 0.0075 pooled IoU (0.7491 vs 0.7566), with a spikier
  val curve and more false positives on empty images; it has slightly higher recall but lower
  precision.

## Conclusion / next step
LinkNet ResNet34 reaches pooled IoU **0.7491** on val at thr 0.45, +0.17 over the bar, but
trails U-Net ResNet34 and its best epoch is a spike. Weak spots are places 63 (0.39) and 28
(0.44).
