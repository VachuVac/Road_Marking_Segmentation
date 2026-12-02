# deeplabv3plus_r50

- **Date:** 2026-12-02
- **Hypothesis:** DeepLabV3+ with an ImageNet-pretrained ResNet50 encoder (atrous spatial pyramid
  pooling, a light decoder at 1/4 resolution) is a strong, widely used control. On the same
  recipe it should land close to U-Net ResNet34; the question is whether its larger receptive
  field and bigger encoder help or whether its coarse decoder hurts thin lines.
- **Change vs baseline:** architecture `DeepLabV3Plus` + `resnet50` (ImageNet) instead of
  `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4 with
  encoder lr x0.1 instead of 1e-3. The recipe is the same as unet_r34 and linknet_r34; only the
  architecture and encoder differ.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `DeepLabV3Plus`, encoder `resnet50` with ImageNet weights, 26.7 M parameters.
- Key hyperparameters (`runs/deeplabv3plus_r50/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/deeplabv3plus_r50.yaml` with
  `CUDA_VISIBLE_DEVICES=3` (PCI bus order). Eval: `python src/evaluate.py runs/deeplabv3plus_r50
  --split val --sweep`, then `--thr 0.3`.
- Code version / commit: 74317f3

## Results
The threshold comes from the val sweep: 0.3 gives a pooled IoU of 0.7675, against 0.7635 at
0.5. The sweep is flat between 0.2 and 0.45 (0.7655-0.7675) and falls off above 0.5 (0.7569 at
0.65, 0.7436 at 0.8). Checkpoint `best.pt` is from epoch 95. The thr-0.5 outputs are kept in
`runs/deeplabv3plus_r50/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1916** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.30 | 0.7675 | 0.7675 | 0.7084 | 0.5914 | 0.9117 | 0.8291 | 0.8685 | 0.8478 | 0.0082 | 1:47 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.7739 | 0.0127 |
  | 28 | 26 | 0.6957 | 0.0051 |
  | 40 | 52 | 0.8347 | 0.0032 |
  | 49 | 22 | 0.0000 | 0.0058 |
  | 53 | 9 | 0.7201 | 0.0062 |
  | 63 | 7 | 0.4046 | 0.0073 |
  | 74 | 10 | 0.7106 | 0.0023 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.5914. Here
  only 13k px are predicted there (the bar: 758k; unet_r34: 59k; linknet_r34: 81k).
- **Images without markings:** false positives on all 29 empty val images total 35k px (the
  bar: 1.57 M; unet_r34: 228k; linknet_r34: 532k). Only 5 of the 29 have any predicted pixel
  (unet_r34: 10, linknet_r34: 9). Because an empty image with no prediction counts as NaN and is
  left out of the per-image mean, while one with any prediction counts as IoU 0, this alone lifts
  IoU (img) to 0.7084 against about 0.656 for the two ResNet34 models.
- Every place improves on the bar. The largest gain is place 28 (bar 0.30 -> 0.70; unet_r34
  0.54, linknet_r34 0.44). Place 63 still barely moves (0.39 -> 0.40). Place 13 is slightly
  below unet_r34 (0.774 vs 0.783) and has the highest hard-negative FP rate of any place (0.0127).

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** noisy for the first 70 epochs. It starts
  at 0.687 (epoch 5), wanders between 0.61 and 0.71 up to epoch 70, with a lone spike to 0.758 at
  epoch 40 (neighbours 0.68 and 0.69) and a dip to 0.61 at epoch 30. From epoch 75 on it settles
  at 0.743-0.764: 0.749, 0.748, 0.743, 0.750, then the best at epoch 95 (0.7635) and 0.7553 at
  the last epoch (100), 0.008 below best. The best epoch is at the top of a plateau, a little
  above its neighbours but not an isolated spike.
- **End of training:** val rises late as the cosine lr goes to zero and is flat-to-slightly-up
  over the last 25 epochs. More epochs at the same schedule might add a little, but not much.
- **Loss:** training loss falls from 1.27 at epoch 1 to 0.149 at epoch 50 and about 0.12 at epoch
  100, lower than U-Net ResNet34 (0.15) and LinkNet (0.145).
- **Threshold:** the best threshold (0.3) is lower than for the ResNet34 models (0.65, 0.45);
  tuning gains +0.0040 over 0.5, more than for the others. The model is precise (P 0.928 at 0.5)
  and lowering the threshold trades a little precision for recall (0.812 -> 0.829).
- **Runtime:** 1 h 47 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with other runs; 5.9 GB peak VRAM. Epoch 1 took 276 s (start-up and the
  sampling cache), later epochs about 56-76 s.
- **vs unet_r34 and linknet_r34:** DeepLabV3+ is ahead by +0.0109 pooled IoU over U-Net
  (0.7675 vs 0.7566) and +0.0184 over LinkNet (0.7491). It has the highest precision of the three (0.912)
  with recall (0.829) between U-Net (0.822) and LinkNet (0.832), the best clDice (0.848 vs 0.808 / 0.798) despite its coarse
  decoder, and by far the fewest false positives on empty images. Most of the pooled gain comes
  from place 28. Its hard-negative FP rate (0.0082) is between U-Net (0.0070) and LinkNet
  (0.0084). Note the encoder is larger (ResNet50 vs ResNet34), so architecture and encoder are
  confounded.

## Conclusion / next step
DeepLabV3+ ResNet50 reaches pooled IoU **0.7675** on val at thr 0.3, +0.19 over the bar and the
best of phase 1 so far (+0.011 over unet_r34). It is cleanest on images without markings. Weak
spots are place 63 (0.40) and look-alikes at place 13.
