# unetpp_effb5

- **Date:** 2026-12-02
- **Hypothesis:** U-Net++ (nested, densely connected skip paths) with an EfficientNet-B5 encoder
  is the classic strong CNN choice for thin structures. Its denser decoder should keep thin
  lines and line ends better than a plain U-Net, and the larger encoder should help separate
  road markings from look-alikes.
- **Change vs baseline:** architecture `UnetPlusPlus` + `efficientnet-b5` (ImageNet) instead of
  `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4 with
  encoder lr x0.1 instead of 1e-3. The recipe is the same as the other phase-1 smp runs
  (unet_r34, linknet_r34, deeplabv3plus_r50, segformer_b2, unet_hrnet_w18,
  unet_convnext_t_in22k); only the architecture and encoder differ.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `UnetPlusPlus`, encoder `efficientnet-b5` with ImageNet weights
  (`smp-hub/efficientnet-b5.imagenet`), 31.9 M parameters.
- Key hyperparameters (`runs/unetpp_effb5/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16 (accum 1), lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4,
    bf16 AMP, no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/unetpp_effb5.yaml` with
  `CUDA_VISIBLE_DEVICES=3` (PCI bus order). Eval (on GPU 1): `python src/evaluate.py
  runs/unetpp_effb5 --split val --sweep`, then `--thr 0.2`.
- Code version / commit: `src/train.py` as of f99c395 (config from 55f05d3).

## Results
The threshold comes from the val sweep: 0.2 gives a pooled IoU of 0.7811, against 0.7780 at
0.5. 0.2 is the lower edge of the sweep range (0.2-0.8), but 0.25 gives the same value
(0.78115 vs 0.78115) and the curve is flat from 0.2 to 0.4 (0.7798-0.7811), so a lower
threshold would not gain anything that matters. It falls off slowly above 0.5 (0.7739 at 0.65,
0.7662 at 0.8). Checkpoint `best.pt` is from epoch 100 (the last epoch). The thr-0.5 outputs
are kept in `runs/unetpp_effb5/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.2052** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.20 | 0.7811 | 0.7811 | 0.6824 | 0.5931 | 0.9252 | 0.8338 | 0.8771 | 0.8312 | 0.0036 | 3:43 |
| val | 0.50 | 0.7780 | 0.7780 | 0.6894 | 0.5950 | 0.9429 | 0.8164 | 0.8751 | 0.8349 | 0.0026 | |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives), at thr 0.2:

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.7938 | 0.0043 |
  | 28 | 26 | 0.6609 | 0.0023 |
  | 40 | 52 | 0.8352 | 0.0039 |
  | 49 | 22 | 0.0000 | 0.0020 |
  | 53 | 9 | 0.7520 | 0.0068 |
  | 63 | 7 | 0.4184 | 0.0046 |
  | 74 | 10 | 0.6913 | 0.0022 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model.
  Here 26k px are predicted there (unet_convnext_t_in22k: 6k; segformer_b2: 40k).
- **Images without markings:** false positives on all 29 empty val images total 99k px at thr
  0.2 (82k at 0.5), on 9 of the 29 images (8 at 0.5). unet_convnext_t_in22k: 111k px on 7;
  segformer_b2: 63k px on 8.
- Best place so far at 53 (0.752; unet_convnext_t_in22k 0.747) and second at 74 (0.691;
  deeplabv3plus_r50 0.711). Below the two leaders at 13 (0.794 vs 0.805/0.806) and 40 (0.835 vs
  0.850 for ConvNeXt), and the weakest of the top three at 63 (0.418 vs 0.449/0.456). Place 28
  (0.661) is like ConvNeXt (0.648), well below segformer_b2 (0.777); at thr 0.5 it is 0.686.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):**

  | Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | val | 0.756 | 0.717 | 0.746 | 0.755 | 0.742 | 0.725 | 0.744 | 0.765 | 0.762 | 0.769 | 0.761 | 0.774 | 0.765 | 0.774 | 0.772 | 0.775 | 0.776 | 0.775 | 0.776 | **0.778** |
  | loss | 0.544 | 0.323 | 0.199 | 0.182 | 0.161 | 0.164 | 0.157 | 0.136 | 0.139 | 0.138 | 0.142 | 0.135 | 0.124 | 0.136 | 0.128 | 0.124 | 0.129 | 0.126 | 0.129 | 0.130 |

  Strong start (0.756 at epoch 5), dips at 10 and 30, then a slow, steady climb. From epoch 60
  the curve sits at 0.765-0.778 and the last five checks are all within 0.003 (0.772-0.778).
  The best is the last epoch, so the number is not inflated by picking a spike; it is still
  creeping up by about 0.001 per check as the cosine lr goes to zero.
- **Loss:** training loss ends at about 0.12-0.13, higher than unet_convnext_t_in22k (0.112) and
  segformer_b2 (0.116); the model fits the training tiles a little less tightly.
- **Threshold:** tuning gains +0.0031 over 0.5. Lowering the threshold trades precision (0.943
  -> 0.925) for recall (0.816 -> 0.834). At 0.5 it has the highest precision and the lowest
  hard-negative FP rate (0.0026) of all phase-1 runs so far, but recall is the weak point.
- **Runtime:** 3 h 43 min of epoch time (sum of history.csv, same measure as the other runs) on
  one A5000, shared with other runs. About 130 s per epoch (127.6-143.1 s; epoch 1 408 s with
  start-up and the sampling cache), about 1.9x ConvNeXt-T (70 s). Peak VRAM 17.67 GB (torch
  peak; about 19.4 GB in nvidia-smi), the largest of phase 1 so far: post-run evals must not
  share its GPU (WDDM spill, see the 12-02 progress log).
- **vs the val leaderboard (pooled IoU, each at its own val threshold):**

  | Rank | Run | IoU (pooled) | Δ vs unetpp_effb5 |
  |---:|---|---:|---:|
  | 1 | unet_convnext_t_in22k | 0.7883 | +0.0072 |
  | 2 | segformer_b2 | 0.7876 | +0.0065 |
  | 3 | **unetpp_effb5** | **0.7811** | — |
  | 4 | unet_hrnet_w18 | 0.7740 | −0.0071 |
  | 5 | deeplabv3plus_r50 | 0.7675 | −0.0136 |
  | 6 | unet_r34 | 0.7566 | −0.0245 |
  | 7 | linknet_r34 | 0.7491 | −0.0320 |
  | 8 | unet_dinov3_convnext_t | 0.7299 | −0.0512 |
  | 9 | nnunet_2d_f0_250ep | 0.5822 | −0.1989 |
  | 10 | a0_prev_smallunet_scratch (bar) | 0.5759 | −0.2052 |

  Val curves are noisy (0.02-0.05 between checks for several runs), so gaps under about 0.01
  are ties until seed 1. By that rule unetpp_effb5 is level with both leaders and with
  unet_hrnet_w18; it is clearly ahead of deeplabv3plus_r50 and the ResNet34 models. Its clDice
  (0.831) is below SegFormer (0.879), ConvNeXt (0.850) and DeepLab (0.848), so the nested decoder
  did not give better line continuity here.

## Conclusion / next step
U-Net++ EfficientNet-B5 reaches pooled IoU **0.7811** on val at thr 0.2, +0.205 over the bar and
third in phase 1, 0.007 behind unet_convnext_t_in22k and segformer_b2 (a tie within the noise).
It has the steadiest end of training (best = last epoch) and the highest precision, but lower
recall and clDice than the leaders, and it costs about twice the time and VRAM of ConvNeXt-T.
Not a priority for phase 2 unless seed 1 moves the leaders down; since it is still rising at
epoch 100, it may profit from the longer schedule in phase 3 more than the plateaued runs.
