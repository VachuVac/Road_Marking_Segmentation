# upernet_dinov3_convnext_b

- **Date:** 2026-12-02
- **Hypothesis:** DINOv3 under a U-Net decoder fell well short of supervised encoders
  (`unet_dinov3_convnext_t` 0.7299, `unet_dinov3_convnext_b` 0.7239 vs 0.7883 for
  `unet_convnext_t_in22k`). UPerNet (PPM + FPN) is the decoder ConvNeXt was
  benchmarked with for segmentation. With the same ConvNeXt-B encoder, a decoder that fuses all
  four stages through a pyramid might use the DINOv3 features better than the U-Net skips.
- **Change vs baseline:** architecture `UPerNet` + `tu-convnext_base.dinov3_lvd1689m` (timm)
  instead of `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`;
  lr 3e-4 with encoder lr x0.1 instead of 1e-3. The recipe is the same as the other phase-1
  runs; vs `unet_dinov3_convnext_b` only the decoder differs (U-Net -> UPerNet).

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `UPerNet`, encoder `tu-convnext_base.dinov3_lvd1689m` (timm, DINOv3
  ConvNeXt-B distilled on LVD-1689M, Meta DINOv3 licence), 97.7 M parameters.
- Key hyperparameters (`runs/upernet_dinov3_convnext_b/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16 (accum 1), lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4,
    bf16 AMP, no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/upernet_dinov3_convnext_b.yaml` with
  `CUDA_VISIBLE_DEVICES=3` (PCI bus order). Eval (on GPU 3): `python src/evaluate.py
  runs/upernet_dinov3_convnext_b --split val --sweep`. The sweep picked 0.5, so no second
  `--thr` run was needed.
- Code version / commit: `src/train.py` as of 74317f3 (config from 1079043).

## Results
The threshold comes from the val sweep: 0.5 is the best, with pooled IoU 0.7521. The sweep is
flat from 0.4 to 0.6 (0.7510-0.7521) and falls off slowly at the ends (0.7474 at 0.2, 0.7440 at
0.8). Checkpoint `best.pt` is from **epoch 45**. Since the best threshold is 0.5, the sweep
outputs are also the final ones: `runs/upernet_dinov3_convnext_b/eval_val/summary.json` and
`per_image.csv` are copied to `summary_sweep.json` and `per_image_thr0.5.csv` to keep the file
layout of the other runs.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1762** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.50 | 0.7521 | 0.7521 | 0.6548 | 0.5369 | 0.9041 | 0.8172 | 0.8585 | 0.8069 | 0.0058 | 3:07 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives), at thr 0.5, next to the U-Net with the same
  encoder and the supervised ConvNeXt-T (each at its own threshold):

  | Place | Images | IoU (this run) | FP on hard neg | U-Net DINOv3-B IoU | IN-22k T IoU |
  |---|---:|---:|---:|---:|---:|
  | 13 | 56 | 0.7765 | 0.0065 | 0.7546 | 0.8052 |
  | 28 | 26 | 0.5768 | 0.0053 | 0.4037 | 0.6483 |
  | 40 | 52 | 0.8064 | 0.0032 | 0.8495 | 0.8499 |
  | 49 | 22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.7090 | 0.0073 | 0.7143 | 0.7471 |
  | 63 | 7 | 0.2286 | 0.0008 | 0.4331 | 0.4494 |
  | 74 | 10 | 0.6607 | 0.0017 | 0.6732 | 0.6742 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model.
  Here 68k px are predicted there (U-Net DINOv3-B: 19k; unet_convnext_t_in22k: 6k).
- **Place 28** recovers from the U-Net's 0.404 to 0.577 (false positives 1.76 M px vs 4.75 M),
  but stays below supervised ConvNeXt-T (0.648) and far below segformer_b2 (0.777).
- **Place 63** drops to 0.229 (U-Net DINOv3-B 0.433, all others 0.43-0.46 except DINOv3-T's
  0.19). Only 7 images, mostly a recall loss (17k FP px there, the fewest of these runs).
- **Place 40** is 0.043 below both U-Nets (1.47 M FP px vs 0.67 M), the only large place where
  this run is clearly worse than the U-Net with the same encoder.
- **Images without markings:** 184k FP px on 8 of the 29 empty val images (U-Net DINOv3-B 705k
  on 10; unet_convnext_t_in22k 111k on 7; segformer_b2 63k on 8).
- **Hard negatives:** pooled FP rate on look-alikes 0.0058, less than half the U-Net's 0.0137
  and within the range of the supervised runs (0.0036-0.0084).

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):**

  | Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | val | 0.651 | 0.629 | 0.695 | 0.715 | 0.667 | 0.653 | 0.687 | 0.648 | **0.752** | 0.715 | 0.607 | 0.717 | 0.637 | 0.612 | 0.654 | 0.681 | 0.738 | 0.729 | 0.727 | 0.725 |
  | loss | 0.403 | 0.329 | 0.242 | 0.268 | 0.242 | 0.264 | 0.266 | 0.254 | 0.194 | 0.183 | 0.155 | 0.166 | 0.169 | 0.151 | 0.151 | 0.137 | 0.137 | 0.130 | 0.127 | 0.133 |

- **Is the best checkpoint val noise?** Very likely, in large part. The epoch-45 value (0.752)
  is a single spike: its neighbours are 0.648 (40) and 0.715 (50), and no other check reaches
  0.74. In epochs 50-100 the checks swing between 0.607 and 0.738 (mean 0.686), the widest
  wobble of any phase-1 run, and only settle in the last four checks (85-100: 0.738, 0.729,
  0.727, 0.725; mean 0.730). The checkpoint is chosen as the max of 20 checks on the same 182
  val images (7 places) that we then report on, so a run with a noisy curve gets a larger
  selection bonus than a run with a smooth curve. The swings are driven by a few places (place
  28 alone moves 0.40-0.78 between models, and 63 has only 7 images), so one check can jump by
  0.03-0.05 without the model being better on new places. A fairer level for this run is the
  settled end, **about 0.73** (last.pt at epoch 100: 0.7246 at thr 0.5, from the in-train
  check, which uses the same whole-image protocol and matched `evaluate.py` exactly at epoch
  45). The epoch-45 model is also a mid-training model (train loss 0.194 vs 0.133 at the end),
  which makes it less likely to be systematically better. Seed 1 (or EMA / checkpoint
  averaging, the phase-3 idea from 12-02) would tell. The same caveat applied to a0 (spike at
  65), linknet_r34 (50) and unet_dinov3_convnext_t (45), and partly to segformer_b2.
- **Training loss vs the U-Net with the same encoder** (mean over 10-epoch blocks):

  | Epochs | 1-10 | 11-20 | 21-30 | 31-40 | 41-50 | 51-60 | 61-70 | 71-80 | 81-90 | 91-100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | IN-22k ConvNeXt-T (U-Net) | 0.565 | 0.180 | 0.168 | 0.141 | 0.144 | 0.126 | 0.122 | 0.115 | 0.113 | 0.111 |
  | DINOv3 ConvNeXt-B, U-Net | 0.628 | 0.376 | 0.337 | 0.298 | 0.253 | 0.227 | 0.210 | 0.180 | 0.173 | 0.162 |
  | DINOv3 ConvNeXt-B, UPerNet (this run) | 0.445 | 0.285 | 0.255 | 0.242 | 0.204 | 0.191 | 0.170 | 0.152 | 0.138 | 0.132 |

  UPerNet fits the training tiles better than the U-Net in every block, by 0.03-0.18, and ends
  at **0.133 vs 0.168** at epoch 100. It also trains more smoothly: after epoch 10 the loss
  never exceeds 0.35 (the U-Net had spikes of 0.67, 0.51, 0.44, 0.42 and 0.37 up to epoch 42).
  It still ends above the supervised ConvNeXt-T U-Net (0.111), and that run got there by epoch
  40. So the decoder accounts for part of the DINOv3 fitting gap, not all of it: the
  encoder-LR question (`unet_dinov3_convnext_t_enclr1`, running) remains open. Better training
  fit did not translate into a steadier val curve; the val swings here are larger than the
  U-Net's.
- **Threshold:** best at 0.5, flat 0.4-0.6. Unlike the U-Net DINOv3-B (0.55), there is no sign
  of over-prediction; precision (0.904) is in the range of the supervised runs.
- **Runtime:** 3 h 07 min of epoch time (sum of history.csv, same measure as the other runs) on
  one A5000 (GPU 3), shared with other runs. About 110 s per epoch (107.9-112.7 s; epoch 1 341
  s with start-up and the sampling cache), about 1.07x the U-Net with the same encoder (103 s).
  Peak VRAM 15.58 GB (torch peak), as in the 12-02 VRAM probe (15.6 GB).
- **vs the val leaderboard (pooled IoU, each at its own val threshold):**

  | Rank | Run | IoU (pooled) | Δ vs upernet_dinov3_convnext_b |
  |---:|---|---:|---:|
  | 1 | unet_convnext_t_in22k | 0.7883 | +0.0362 |
  | 2 | segformer_b2 | 0.7876 | +0.0355 |
  | 3 | unetpp_effb5 | 0.7811 | +0.0290 |
  | 4 | unet_hrnet_w18 | 0.7740 | +0.0219 |
  | 5 | deeplabv3plus_r50 | 0.7675 | +0.0154 |
  | 6 | unet_r34 | 0.7566 | +0.0045 |
  | 7 | **upernet_dinov3_convnext_b** | **0.7521** | — |
  | 8 | linknet_r34 | 0.7491 | −0.0030 |
  | 9 | unet_dinov3_convnext_t | 0.7299 | −0.0222 |
  | 10 | unet_dinov3_convnext_b | 0.7239 | −0.0282 |
  | 11 | nnunet_2d_f0_250ep | 0.5822 | −0.1699 |
  | 12 | a0_prev_smallunet_scratch (bar) | 0.5759 | −0.1762 |

  Val curves are noisy (0.02-0.05 between checks), so gaps under about 0.01 are ties until seed
  1. By that rule this run ties with unet_r34 and linknet_r34, is the best DINOv3 run so far,
  and is 0.015-0.036 behind the top five. Judged by its settled end level (~0.73) instead of
  the spike, it would sit level with the two DINOv3 U-Nets.

## Did UPerNet help over the U-Net with the same DINOv3 ConvNeXt-B encoder?
**Somewhat, but less than the headline suggests.** At the selected checkpoints: 0.7521 vs
0.7239 (+0.028), with clearly better precision (0.904 vs 0.874), less than half the
look-alike FP (0.0058 vs 0.0137), a quarter of the empty-image FP (184k vs 705k px) and place
28 up by 0.17. It also fits the training tiles better (0.133 vs 0.168 at epoch 100) and more
smoothly. But the U-Net's number comes from a stable end (best at 95, last five checks
0.716-0.724), while this one is a spike; at the settled end the two are about 0.73 vs 0.72, a
tie by the 0.01 rule. Places 40 and 63 are worse with UPerNet. The cost is small (+5 M
parameters, +7 % epoch time, +2.2 GB VRAM).

## Conclusion / next step
UPerNet with DINOv3 ConvNeXt-B reaches pooled IoU **0.7521** on val at thr 0.5, +0.176 over the
bar, the best DINOv3 run so far, tied with unet_r34 / linknet_r34 and 0.036 behind the leaders.
The best checkpoint (epoch 45) is a single spike on a very noisy val curve, so the number is
optimistic; the settled level is about 0.73. The UPerNet decoder fits better and confuses
look-alikes less than the U-Net on the same encoder, which makes it the preferred decoder if
DINOv3 ConvNeXt is pursued further (e.g. after the encoder-LR check). Not a candidate for
phases 2-3 on its own. Checkpoint selection on a single noisy val curve is a general issue:
EMA or averaging the last checkpoints (phase-3 idea) would make runs like this one comparable.
