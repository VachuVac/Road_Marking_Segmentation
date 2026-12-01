# unet_r34

- **Date:** 2026-12-01
- **Hypothesis:** A standard U-Net with an ImageNet-pretrained ResNet34 encoder, 512 px tiles and
  full augmentation beats the bar (a small U-Net from scratch) by a wide margin on the same split.
  This is the phase-1 reference CNN.
- **Change vs baseline:** architecture `Unet` + `resnet34` (ImageNet) instead of `SmallUNet`
  from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4 with encoder lr
  x0.1 instead of 1e-3.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Unet`, encoder `resnet34` with ImageNet weights, 24.4 M parameters.
- Key hyperparameters (`runs/unet_r34/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/unet_r34.yaml` with `CUDA_VISIBLE_DEVICES=2`
  (PCI bus order). Eval: `python src/evaluate.py runs/unet_r34 --split val --sweep`, then
  `--thr 0.65`.
- Code version / commit: 74317f3

## Results
The threshold comes from the val sweep: 0.65 gives a pooled IoU of 0.7566, against 0.7555 at
0.5. The sweep is flat between 0.5 and 0.8, where pooled IoU stays between 0.7549 and 0.7566.
Checkpoint `best.pt` is from epoch 95.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1807** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.65 | 0.7566 | 0.7566 | 0.6559 | 0.5635 | 0.9051 | 0.8218 | 0.8614 | 0.8077 | 0.0070 | 1:35 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.7830 | 0.0057 |
  | 28 | 26 | 0.5361 | 0.0085 |
  | 40 | 52 | 0.8223 | 0.0043 |
  | 49 | 22 | 0.0000 | 0.0051 |
  | 53 | 9 | 0.7207 | 0.0090 |
  | 63 | 7 | 0.4022 | 0.0041 |
  | 74 | 10 | 0.6803 | 0.0014 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.5635. Here
  only 59k px are predicted there (the bar: 758k). False positives on all empty images total
  228k px (the bar: 1.57 M).
- Every place improves on the bar. The largest gains are place 28 (0.30 -> 0.54) and place 13
  (0.59 -> 0.78); place 63 barely moves (0.39 -> 0.40).

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** it is noisy in the first half. It starts
  high (0.687 at epoch 5, thanks to the pretrained encoder), wanders between 0.58 and 0.71 up to
  epoch 50 (a dip to 0.58 at epoch 45), then climbs steadily to 0.72-0.76 from epoch 55. From
  epoch 60 on it stays at 0.733-0.756, so the best epoch (95, 0.7555) sits on a plateau, not a
  spike. Last epoch (100): 0.7502, 0.005 below best.
- **End of training:** val has plateaued over the last 40 epochs of the cosine schedule and is
  not clearly still rising. More epochs at the same lr would likely give little.
- **Loss:** training loss falls from 1.57 at epoch 1 to 0.19 at epoch 50 and 0.15 at epoch 100.
- **Threshold:** the gain from tuning it is small (+0.0011 over 0.5); the model is well
  calibrated around 0.5-0.8.
- **Runtime:** 1 h 35 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with two other training runs; 3.6 GB peak VRAM. Epoch 1 took 290 s (start-up and
  the sampling cache), later epochs about 40-65 s.
- **vs linknet_r34:** U-Net is ahead by +0.0075 pooled IoU (0.7566 vs 0.7491) with a steadier
  val curve; LinkNet has slightly higher recall but lower precision.

## Conclusion / next step
U-Net ResNet34 reaches pooled IoU **0.7566** on val at thr 0.65, +0.18 over the bar. Weak spots
are places 63 (0.40) and 28 (0.54).
