# unet_dinov3_convnext_t

- **Date:** 2026-12-02
- **Hypothesis:** DINOv3 is the chosen foundation backbone (`docs/03_models.md`). Its ConvNeXt
  variants, distilled from the ViT-7B on LVD-1689M, should give stronger features than
  supervised ImageNet weights. This run tests that in the clean comparison: the same U-Net
  ConvNeXt-T and recipe as `unet_convnext_t_in22k`, only the encoder weights differ.
- **Change vs baseline:** architecture `Unet` + `tu-convnext_tiny.dinov3_lvd1689m` (timm) instead
  of `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4
  with encoder lr x0.1 instead of 1e-3. The recipe is the same as the other phase-1 runs; vs
  `unet_convnext_t_in22k` only the encoder weights differ.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Unet`, encoder `tu-convnext_tiny.dinov3_lvd1689m` (timm, DINOv3 ConvNeXt-T
  distilled on LVD-1689M, Meta DINOv3 licence), 31.9 M parameters.
- Key hyperparameters (`runs/unet_dinov3_convnext_t/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/unet_dinov3_convnext_t.yaml` with
  `CUDA_VISIBLE_DEVICES=2` (PCI bus order). Eval: `python src/evaluate.py
  runs/unet_dinov3_convnext_t --split val --sweep`, then `--thr 0.45`.
- Code version / commit: f99c395
- **Weights check (orchestrator, before this write-up):** all 178 encoder tensors in the smp
  encoder equal timm's pretrained DINOv3 weights, and timm's `pretrained_cfg` for both ConvNeXt-T
  variants uses the ImageNet mean/std that `data.normalize` applies. The result below is not a
  loading or normalisation bug.

## Results
The threshold comes from the val sweep: 0.45 gives a pooled IoU of 0.7299, against 0.7296 at
0.5. The sweep is flat between 0.4 and 0.65 (0.7291-0.7299), so the choice of 0.45 over 0.5 is
nominal; it falls off at the ends (0.7219 at 0.2, 0.7247 at 0.8). Checkpoint `best.pt` is from
epoch 45. The thr-0.5 outputs are kept in
`runs/unet_dinov3_convnext_t/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1540** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.45 | 0.7299 | 0.7299 | 0.6396 | 0.5180 | 0.8853 | 0.8061 | 0.8438 | 0.7759 | 0.0081 | 2:04 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.7544 | 0.0072 |
  | 28 | 26 | 0.5198 | 0.0090 |
  | 40 | 52 | 0.8138 | 0.0037 |
  | 49 | 22 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.6822 | 0.0120 |
  | 63 | 7 | 0.1916 | 0.0056 |
  | 74 | 10 | 0.6644 | 0.0022 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.5180. Here
  85k px are predicted there (the bar: 758k; linknet_r34: 81k; unet_r34: 59k; segformer_b2: 40k;
  unet_hrnet_w18: 22k; deeplabv3plus_r50: 13k; unet_convnext_t_in22k: 6k).
- **Images without markings:** false positives on all 29 empty val images total 446k px (the
  bar: 1.57 M; linknet_r34: 532k; unet_r34: 228k; unet_hrnet_w18: 141k; unet_convnext_t_in22k:
  111k; segformer_b2: 63k; deeplabv3plus_r50: 35k). 8 of the 29 have any predicted pixel
  (unet_convnext_t_in22k: 7, deeplabv3plus_r50: 5). At thr 0.5 it is 410k px on the same 8
  images.
- Place 63 is the outlier: 0.192, half of every pretrained phase-1 model (0.39-0.46). Places 13
  (0.754) and 28 (0.520) are the lowest of the pretrained models; 53 (0.682) and 74 (0.664) are
  close to the CNN range. Place 53 has the highest hard-negative FP rate (0.0120), as for
  segformer_b2 (0.0279).

## Finding: DINOv3 vs supervised weights (same architecture and recipe)
**Under the fixed phase-1 recipe (AdamW, lr 3e-4, encoder lr x0.1, warmup 2 epochs, cosine,
100 epochs x 4000 tiles of 512 px), DINOv3 ConvNeXt-T weights are clearly worse than supervised
ImageNet-22k ConvNeXt-T weights in the same U-Net: 0.7299 vs 0.7883 pooled IoU (−0.058).** It is
behind at the first val check (0.648 vs 0.735 at epoch 5), unstable early (0.441 at epoch 15),
and never catches up (a plateau of about 0.70-0.72 against 0.77-0.785).

| Encoder weights | thr | IoU (pooled) | IoU (img) | IoU (place) | P | R | clDice | FP on hard neg | FP px on empty images (n with any) | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IN-22k → 1k (`unet_convnext_t_in22k`) | 0.30 | **0.7883** | **0.7042** | **0.5963** | **0.9242** | **0.8427** | **0.8498** | **0.0048** | **111k (7)** | 65 |
| DINOv3 LVD-1689M (this run) | 0.45 | 0.7299 | 0.6396 | 0.5180 | 0.8853 | 0.8061 | 0.7759 | 0.0081 | 446k (8) | 45 |

Per place (pooled IoU):

| Place | Images | IN-22k | DINOv3 | Δ (DINOv3 − IN-22k) |
|---|---:|---:|---:|---:|
| 13 | 56 | 0.8052 | 0.7544 | −0.051 |
| 28 | 26 | 0.6483 | 0.5198 | −0.129 |
| 40 | 52 | 0.8499 | 0.8138 | −0.036 |
| 49 | 22 | 0 (6k px predicted) | 0 (85k px predicted) | — |
| 53 | 9 | 0.7471 | 0.6822 | −0.065 |
| 63 | 7 | 0.4494 | 0.1916 | −0.258 |
| 74 | 10 | 0.6742 | 0.6644 | −0.010 |

Val curve (pooled IoU at thr 0.5) and training loss, every 5 epochs:

| Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IN-22k val | 0.735 | 0.755 | 0.710 | 0.743 | 0.749 | 0.741 | 0.764 | 0.764 | 0.745 | 0.785 | 0.782 | 0.771 | **0.786** | 0.773 | 0.766 | 0.779 | 0.775 | 0.784 | 0.785 | 0.785 |
| DINOv3 val | 0.648 | 0.580 | 0.441 | 0.601 | 0.582 | 0.545 | 0.643 | 0.661 | **0.730** | 0.660 | 0.714 | 0.725 | 0.669 | 0.708 | 0.680 | 0.677 | 0.703 | 0.718 | 0.717 | 0.717 |
| IN-22k loss | 0.512 | 0.228 | 0.178 | 0.174 | 0.161 | 0.183 | 0.132 | 0.137 | 0.146 | 0.125 | 0.127 | 0.133 | 0.115 | 0.119 | 0.114 | 0.107 | 0.115 | 0.106 | 0.118 | 0.112 |
| DINOv3 loss | 0.532 | 0.484 | 0.551 | 0.393 | 0.519 | 0.385 | 0.258 | 0.255 | 0.273 | 0.297 | 0.240 | 0.221 | 0.227 | 0.191 | 0.203 | 0.180 | 0.183 | 0.167 | 0.176 | 0.190 |

- DINOv3 is worse on every metric and at every place with markings. The gap is largest at
  place 63 (−0.26) and 28 (−0.13), smallest at 74 (−0.01).
- **It is not only a val gap.** The training loss is also higher throughout. Epoch 1 starts
  lower (1.14 vs 1.29), but the supervised run falls to 0.23 by epoch 10, while the DINOv3 run
  stays at 0.37-0.62 up to epoch 30 with spikes (0.62 at epoch 13, 0.55 at 15, 0.54 at 18). It
  only reaches about 0.19 at epoch 100, which is still above every other pretrained phase-1
  model (0.11-0.15). Under this recipe the DINOv3 weights fit the training tiles worse too.
- **Possible reasons (hypotheses, not tested):**
  - The LR and recipe may not suit DINOv3 features. All phase-1 runs share one recipe tuned for
    supervised encoders; the early loss spikes and the unstable val curve fit an optimisation
    problem, but nothing here isolates it (no LR sweep, no frozen-encoder or layer-wise-decay
    run).
  - The DINOv3 ConvNeXt is distilled from a ViT-7B, at a different input resolution from our
    512 px tiles of drone photos; its features may transfer differently to thin lines at this
    scale.
  - Neither is shown to be the cause. A small LR / encoder-LR-mult check on val would be the
    cheapest way to tell whether the gap is about the recipe.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** weaker from the start (0.648 at epoch 5)
  and then falling to 0.580 at epoch 10 and 0.441 at epoch 15, the lowest point of any
  pretrained phase-1 run. It recovers to 0.55-0.66 up to epoch 40, peaks at epoch 45 (0.7296,
  the best checkpoint; neighbours 0.661 and 0.660), and then oscillates between 0.669 and 0.725
  before settling at 0.703-0.718 over the last four checks; 0.7167 at the last epoch (100),
  0.013 below best. The best epoch is an isolated peak, so the best-checkpoint number is
  somewhat optimistic; the end-of-training level is about 0.72.
- **End of training:** val rises a little in the last 20 epochs (0.677 -> 0.718) as the cosine lr
  goes to zero, then flattens. More epochs at this schedule are unlikely to close a gap of 0.06.
- **Loss:** 1.14 at epoch 1, 0.297 at epoch 50 and about 0.19 at epoch 100, the highest of the
  pretrained phase-1 models (unet_hrnet_w18 0.141, U-Net ResNet34 0.15, segformer_b2 0.116,
  unet_convnext_t_in22k 0.112).
- **Threshold:** the sweep is flat; 0.45 gains only +0.0003 over 0.5. Lowering the threshold
  trades precision (0.890 -> 0.885) for recall (0.802 -> 0.806).
- **Runtime:** 2 h 04 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with other runs; 7.3 GB peak VRAM, the same as the supervised ConvNeXt-T. Epoch
  1 took 307 s (start-up and the sampling cache), later epochs 65-91 s (median 70 s); epochs
  10-20 ran slower (81-91 s) while the GPU was shared.
- **vs the other phase-1 runs:** at 0.7299 it is the lowest of the pretrained phase-1 models:
  −0.019 behind linknet_r34 (0.7491), −0.027 behind unet_r34 (0.7566) and −0.058 behind the
  same architecture with supervised weights. It still beats the bar by +0.15. Its clDice
  (0.776) is the lowest of the pretrained models (0.798-0.879), and its hard-negative FP rate
  (0.0081) is in the CNN range (0.0065-0.0084).

## Conclusion / next step
Under the fixed phase-1 recipe, U-Net with DINOv3 ConvNeXt-T weights reaches pooled IoU
**0.7299** on val at thr 0.45, +0.15 over the bar but −0.058 behind the identical model with
supervised ImageNet-22k weights, and the weakest pretrained model of phase 1. The gap is there
from the first val check, in both the training loss and val, and at every place. The cause is
open: the recipe (LR, encoder LR multiplier) may not suit DINOv3 features, or the features may
transfer less well at this resolution. Before spending GPU time on the larger DINOv3 ConvNeXt
runs (B, L) with the same recipe, a short LR / encoder-LR check on val with ConvNeXt-T could tell
the two apart.
