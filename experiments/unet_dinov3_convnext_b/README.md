# unet_dinov3_convnext_b

- **Date:** 2026-12-02
- **Hypothesis:** DINOv3 is the chosen foundation backbone (`docs/03_models.md`). DINOv3
  ConvNeXt-T fell well short of supervised ConvNeXt-T under the phase-1 recipe
  (`unet_dinov3_convnext_t`, 0.7299 vs 0.7883). A larger distilled student (ConvNeXt-B, 3x the
  parameters) has stronger features and might close that gap with the same recipe.
- **Change vs baseline:** architecture `Unet` + `tu-convnext_base.dinov3_lvd1689m` (timm)
  instead of `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`;
  lr 3e-4 with encoder lr x0.1 instead of 1e-3. The recipe is the same as the other phase-1
  runs; vs `unet_dinov3_convnext_t` only the encoder size differs (T -> B).

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Unet`, encoder `tu-convnext_base.dinov3_lvd1689m` (timm, DINOv3 ConvNeXt-B
  distilled on LVD-1689M, Meta DINOv3 licence), 92.7 M parameters.
- Key hyperparameters (`runs/unet_dinov3_convnext_b/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16 (accum 1), lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4,
    bf16 AMP, no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/unet_dinov3_convnext_b.yaml` with
  `CUDA_VISIBLE_DEVICES=1` (PCI bus order). Eval (on GPU 2): `python src/evaluate.py
  runs/unet_dinov3_convnext_b --split val --sweep`, then `--thr 0.55`.
- Code version / commit: `src/train.py` as of 74317f3 (config from 1079043).

## Results
The threshold comes from the val sweep: 0.55 gives a pooled IoU of 0.7239, against 0.7238 at
0.5. The sweep is flat from 0.45 to 0.70 (0.7230-0.7239; 0.55 and 0.60 are equal to four
places), so the choice over 0.5 is nominal; it falls off at the ends (0.7146 at 0.2, 0.7196 at
0.8). Checkpoint `best.pt` is from epoch 95. The thr-0.5 outputs are kept in
`runs/unet_dinov3_convnext_b/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1480** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.55 | 0.7239 | 0.7239 | 0.6468 | 0.5469 | 0.8738 | 0.8084 | 0.8398 | 0.8029 | 0.0137 | 3:00 |
| val | 0.50 | 0.7238 | 0.7238 | 0.6467 | 0.5462 | 0.8697 | 0.8118 | 0.8397 | 0.8022 | 0.0142 | |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives), at thr 0.55, next to DINOv3 ConvNeXt-T and
  supervised ConvNeXt-T (each at its own threshold):

  | Place | Images | IoU (this run) | FP on hard neg | DINOv3-T IoU | IN-22k T IoU |
  |---|---:|---:|---:|---:|---:|
  | 13 | 56 | 0.7546 | 0.0103 | 0.7544 | 0.8052 |
  | 28 | 26 | 0.4037 | 0.0174 | 0.5198 | 0.6483 |
  | 40 | 52 | 0.8495 | 0.0019 | 0.8138 | 0.8499 |
  | 49 | 22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.7143 | 0.0208 | 0.6822 | 0.7471 |
  | 63 | 7 | 0.4331 | 0.0038 | 0.1916 | 0.4494 |
  | 74 | 10 | 0.6732 | 0.0012 | 0.6644 | 0.6742 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model.
  Here 19k px are predicted there (DINOv3-T: 85k; unet_convnext_t_in22k: 6k).
- **Place 28 is the weak spot:** 0.404, the lowest of any pretrained phase-1 model (DINOv3-T
  0.520, unet_r34 0.54, segformer_b2 0.777). It is a precision failure: 4.75 M false-positive
  px there (DINOv3-T 2.55 M, IN-22k 1.42 M), spread over many images, and a hard-negative FP
  rate of 0.0174. Seven of the eight val images with the most false positives (at thr 0.5) are at place 28.
- **Images without markings:** false positives on all 29 empty val images total 705k px at thr
  0.55 (737k at 0.5), on 10 of the 29 images, the most of any pretrained phase-1 model (DINOv3-T
  446k on 8; unet_convnext_t_in22k 111k on 7; segformer_b2 63k on 8).
- **Hard negatives:** the pooled FP rate on look-alikes (0.0137) is the highest of phase 1,
  above even the bar (0.0117) and 1.7x DINOv3-T (0.0081); the pretrained runs otherwise span
  0.0036-0.0084. Places 53 (0.0208) and 28 (0.0174) drive it.
- vs DINOv3-T, ConvNeXt-B gains at 63 (+0.24, from the outlier 0.19 back to the normal range),
  40 (+0.036) and 53 (+0.032), is level at 13 and 74, and loses 0.116 at 28. At 40 and 74 it
  matches the supervised ConvNeXt-T; at 13, 28 and 53 it stays below it.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):**

  | Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | val | 0.363 | 0.494 | 0.597 | 0.193 | 0.653 | 0.577 | 0.660 | 0.647 | 0.676 | 0.704 | 0.682 | 0.697 | 0.693 | 0.679 | 0.714 | 0.723 | 0.716 | 0.717 | **0.724** | 0.723 |
  | loss | 0.538 | 0.667 | 0.510 | 0.306 | 0.283 | 0.420 | 0.281 | 0.247 | 0.306 | 0.234 | 0.221 | 0.224 | 0.199 | 0.201 | 0.168 | 0.174 | 0.182 | 0.159 | 0.159 | 0.168 |

  The weakest start of any pretrained run (0.363 at epoch 5; DINOv3-T 0.648, IN-22k 0.735) and
  a collapse to **0.193 at epoch 20**, the lowest val check of any pretrained phase-1 run, while
  the training loss at that epoch (0.306) was normal for this run. It then climbs slowly and
  settles from epoch 75: the last five checks are 0.716-0.724, best at 95, last 0.723. Unlike
  DINOv3-T (an isolated peak at 45, 0.013 above its last epoch), the best here is not a spike;
  the end level of both DINOv3 runs is about the same (B 0.72, T 0.717).
- **Training loss vs the supervised ConvNeXt-T** (mean over 10-epoch blocks):

  | Epochs | 1-10 | 11-20 | 21-30 | 31-40 | 41-50 | 51-60 | 61-70 | 71-80 | 81-90 | 91-100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | IN-22k ConvNeXt-T | 0.565 | 0.180 | 0.168 | 0.141 | 0.144 | 0.126 | 0.122 | 0.115 | 0.113 | 0.111 |
  | DINOv3 ConvNeXt-T | 0.605 | 0.476 | 0.378 | 0.304 | 0.297 | 0.239 | 0.209 | 0.200 | 0.178 | 0.174 |
  | DINOv3 ConvNeXt-B (this run) | 0.628 | 0.376 | 0.337 | 0.298 | 0.253 | 0.227 | 0.210 | 0.180 | 0.173 | 0.162 |

  All three start at the same place (epochs 1-5 within 0.03 of each other). The supervised
  encoder then drops to 0.18 within epochs 11-20 and flattens. Both DINOv3 encoders instead
  descend slowly through the whole schedule, with loss spikes up to epoch 42 (0.667 at 10,
  0.510 at 15, 0.439 at 27, 0.420 at 30, 0.371 at 42), and still end at 0.16-0.17, the level
  the supervised run reached by epoch 20. ConvNeXt-B fits a little better than T (0.162 vs
  0.174 in the last block) but stays far above supervised T (0.111). So the larger DINOv3
  encoder fits the training tiles **worse** than a supervised encoder of a third its size. This
  is the same pattern as for DINOv3-T and points at optimisation under this recipe rather than
  at model capacity: the DINOv3 features do not adapt quickly with the encoder at lr 3e-5 (lr
  3e-4 x0.1), and the decoder alone sits on top of features that do not separate thin markings
  from look-alikes well (the high hard-negative FP rate fits that). This is an observation only;
  nothing here tests it, and the phase-1 recipe stays fixed (owner, 12-01).
- **Threshold:** the sweep is flat; 0.55 gains +0.0001 over 0.5. Like unet_r34 (0.65) and a0
  (0.60), its best threshold is above 0.5: it over-predicts a little,
  in line with the low precision.
- **Runtime:** 3 h 00 min of epoch time (sum of history.csv, same measure as the other runs) on
  one A5000 (GPU 1), shared with other runs. About 103 s per epoch (101.9-106.7 s; epoch 1 342
  s with start-up and the sampling cache; epochs 60-65 124-148 s while another job shared the
  machine), about 1.5x ConvNeXt-T (70 s). Peak VRAM 13.34 GB (torch peak), as in the 12-02 VRAM
  probe (13.3 GB).
- **vs the val leaderboard (pooled IoU, each at its own val threshold):**

  | Rank | Run | IoU (pooled) | Δ vs unet_dinov3_convnext_b |
  |---:|---|---:|---:|
  | 1 | unet_convnext_t_in22k | 0.7883 | +0.0644 |
  | 2 | segformer_b2 | 0.7876 | +0.0637 |
  | 3 | unetpp_effb5 | 0.7811 | +0.0572 |
  | 4 | unet_hrnet_w18 | 0.7740 | +0.0501 |
  | 5 | deeplabv3plus_r50 | 0.7675 | +0.0436 |
  | 6 | unet_r34 | 0.7566 | +0.0327 |
  | 7 | linknet_r34 | 0.7491 | +0.0252 |
  | 8 | unet_dinov3_convnext_t | 0.7299 | +0.0060 |
  | 9 | **unet_dinov3_convnext_b** | **0.7239** | — |
  | 10 | nnunet_2d_f0_250ep | 0.5822 | −0.1417 |
  | 11 | a0_prev_smallunet_scratch (bar) | 0.5759 | −0.1480 |

  Val curves are noisy (0.02-0.05 between checks), so gaps under about 0.01 are ties until seed
  1. By that rule ConvNeXt-B ties with DINOv3 ConvNeXt-T and is clearly behind every
  supervised-encoder model, including the ResNet34 ones.

## Did going from DINOv3 ConvNeXt-T to -B help?
**No.** Pooled IoU 0.7239 vs 0.7299 (−0.006, a tie), with 2.9x the parameters (92.7 M vs
31.9 M), 1.5x the epoch time and 1.8x the VRAM. B is better on clDice (0.803 vs 0.776), at place
63 and in the stability of its last 25 epochs, but it is worse on precision (0.874 vs 0.885),
hard-negative FP (0.0137 vs 0.0081), empty-image FP (705k vs 446k px) and place 28. The gap to
the supervised ConvNeXt-T (−0.064) is as large as T's (−0.058). Encoder size is not what holds
DINOv3 back under this recipe.

## Conclusion / next step
U-Net with DINOv3 ConvNeXt-B reaches pooled IoU **0.7239** on val at thr 0.55, +0.148 over the
bar, level with DINOv3 ConvNeXt-T and 0.064 behind the leaders. Scaling the DINOv3 encoder from
T to B did not help; both DINOv3 runs fit the training tiles worse than supervised ConvNeXt-T
and confuse look-alikes more. Not a candidate for phases 2-3. For the queued DINOv3 runs
(`upernet_dinov3_convnext_b`, `dpt_dinov3_vit_b`, `unet_dinov3_convnext_l`, `dpt_dinov3_vit_l`)
the same recipe is likely to give the same picture; the LR / encoder-LR check raised in
`unet_dinov3_convnext_t` remains the open question for the owner's leaderboard review.
