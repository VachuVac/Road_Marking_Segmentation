# unet_convnext_t_in22k

- **Date:** 2026-12-02
- **Hypothesis:** a modern CNN encoder (ConvNeXt-T, supervised ImageNet-22k pretraining,
  fine-tuned on ImageNet-1k) in a U-Net decoder should beat the ResNet34 U-Net on the same
  recipe. It is also the clean comparison point for DINOv3: `unet_dinov3_convnext_t` uses the
  same architecture and recipe, and only the encoder weights differ (`docs/03_models.md`).
- **Change vs baseline:** architecture `Unet` + `tu-convnext_tiny.fb_in22k_ft_in1k` (timm) instead
  of `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4
  with encoder lr x0.1 instead of 1e-3. The recipe is the same as unet_r34, linknet_r34,
  deeplabv3plus_r50, segformer_b2 and unet_hrnet_w18; only the architecture and encoder differ.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Unet`, encoder `tu-convnext_tiny.fb_in22k_ft_in1k` (timm, ImageNet-22k
  pretraining with ImageNet-1k fine-tuning, Apache-2.0), 31.9 M parameters.
- Key hyperparameters (`runs/unet_convnext_t_in22k/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/unet_convnext_t_in22k.yaml` with
  `CUDA_VISIBLE_DEVICES=3` (PCI bus order). Eval: `python src/evaluate.py
  runs/unet_convnext_t_in22k --split val --sweep`, then `--thr 0.3`.
- Code version / commit: 74317f3

## Results
The threshold comes from the val sweep: 0.3 gives a pooled IoU of 0.7883, against 0.7857 at
0.5. The sweep is flat between 0.2 and 0.45 (0.7872-0.7883) and falls off slowly above 0.5
(0.7823 at 0.65, 0.7751 at 0.8). Checkpoint `best.pt` is from epoch 65. The thr-0.5 outputs are
kept in `runs/unet_convnext_t_in22k/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.2124** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.30 | 0.7883 | 0.7883 | 0.7042 | 0.5963 | 0.9242 | 0.8427 | 0.8816 | 0.8498 | 0.0048 | 1:59 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.8052 | 0.0039 |
  | 28 | 26 | 0.6483 | 0.0060 |
  | 40 | 52 | 0.8499 | 0.0024 |
  | 49 | 22 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.7471 | 0.0061 |
  | 63 | 7 | 0.4494 | 0.0053 |
  | 74 | 10 | 0.6742 | 0.0024 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.5963. Here
  only 6k px are predicted there, the fewest so far (the bar: 758k; unet_r34: 59k; linknet_r34:
  81k; deeplabv3plus_r50: 13k; segformer_b2: 40k; unet_hrnet_w18: 22k).
- **Images without markings:** false positives on all 29 empty val images total 111k px (the
  bar: 1.57 M; unet_r34: 228k; linknet_r34: 532k; deeplabv3plus_r50: 35k; segformer_b2: 63k;
  unet_hrnet_w18: 141k). 7 of the 29 have any predicted pixel (deeplabv3plus_r50: 5,
  unet_hrnet_w18: 6, segformer_b2: 8). At thr 0.5 it is 100k px on the same 7 images.
- Best place so far at 40 (0.850; deeplabv3plus_r50 0.835, segformer_b2 0.831) and 53 (0.747;
  unet_hrnet_w18 0.728, linknet_r34 0.729), level with segformer_b2 at 13 (0.805 vs 0.806) and
  63 (0.449 vs 0.456). The weak spot is place 28 (0.648): above unet_r34 (0.536) and
  unet_hrnet_w18 (0.560) but below deeplabv3plus_r50 (0.696) and well below segformer_b2
  (0.777). Place 74 (0.674) is a little below DeepLab (0.711).

## Supervised vs DINOv3 (same architecture and recipe)
`unet_dinov3_convnext_t` differs only in the encoder weights (`convnext_tiny.dinov3_lvd1689m`).
Both start from commit 74317f3 and the same config apart from the encoder name; each at its own
val-chosen threshold.

| Encoder weights | thr | IoU (pooled) | IoU (img) | IoU (place) | P | R | clDice | FP on hard neg | FP px on empty images (n with any) | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IN-22k → 1k (this run) | 0.30 | **0.7883** | **0.7042** | **0.5963** | **0.9242** | **0.8427** | **0.8498** | **0.0048** | **111k (7)** | 65 |
| DINOv3 LVD-1689M | 0.45 | 0.7299 | 0.6396 | 0.5180 | 0.8853 | 0.8061 | 0.7759 | 0.0081 | 446k (8) | 45 |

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

- Supervised weights win by **+0.058 pooled IoU** and on every metric and every place with
  markings. The gap is largest at place 63 (−0.26) and 28 (−0.13) and smallest at 74 (−0.01).
- The supervised encoder leads at every val check, from the first (0.735 vs 0.648 at epoch 5).
- Under this recipe the DINOv3 run also fits the training tiles worse: its training loss stays
  at 0.37-0.62 up to epoch 30 while this run is already at 0.16-0.18, and it ends at about 0.19
  vs 0.11. See `experiments/unet_dinov3_convnext_t/README.md` for the finding and the open
  hypotheses.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** a good start (0.735 at epoch 5, 0.755 at
  epoch 10), one dip to 0.710 at epoch 15, then 0.74-0.76 up to epoch 45. It steps up to 0.785
  at epoch 50 and stays on a plateau at 0.766-0.786 from there: the best at epoch 65 (0.7857),
  and 0.784, 0.785, 0.785 over the last three checks, 0.0007 below best at the last epoch (100).
  The best epoch sits on a stable plateau, so the best-checkpoint number is not inflated by
  selection, unlike segformer_b2's peak.
- **End of training:** val is flat at about 0.785 over the last 15 epochs as the cosine lr goes
  to zero. More epochs at this schedule are unlikely to help much.
- **Loss:** training loss falls from 1.29 at epoch 1 to 0.125 at epoch 50 and about 0.112 at
  epoch 100, level with segformer_b2 (0.116) and below deeplabv3plus_r50 (0.12) and U-Net
  ResNet34 (0.15).
- **Threshold:** the best threshold is 0.3; tuning gains +0.0026 over 0.5. Lowering the
  threshold trades precision (0.935 -> 0.924) for recall (0.831 -> 0.843).
- **Runtime:** 1 h 59 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with other runs; 7.3 GB peak VRAM. Epoch 1 took 314 s (start-up and the
  sampling cache), later epochs 64-77 s (median 70 s).
- **vs the other phase-1 runs:** ConvNeXt-T is level with segformer_b2 on pooled IoU (0.7883 vs
  0.7876, +0.0007, well within the epoch-to-epoch noise of either curve) and ahead of
  unet_hrnet_w18 by +0.0143, deeplabv3plus_r50 by +0.0208 and unet_r34 by +0.0317 (same decoder,
  so this is the encoder effect). It has the highest precision so far (0.924 vs 0.909 for
  SegFormer, 0.912 for DeepLab) at lower recall than SegFormer (0.843 vs 0.855); its clDice
  (0.850) is second to SegFormer (0.879) and level with DeepLab (0.848). Its hard-negative FP
  rate (0.0048) is second to SegFormer (0.0040). It is faster than SegFormer (about 70 s vs 75 s
  per epoch) with less VRAM (7.3 vs 11.4 GB). Where SegFormer gains at place 28, ConvNeXt gains
  at 40 and 53; the two are equal elsewhere.

## Conclusion / next step
U-Net ConvNeXt-T (ImageNet-22k) reaches pooled IoU **0.7883** on val at thr 0.3, +0.21 over the
bar and level with segformer_b2 (0.7876) for the top of phase 1, with a stable plateau rather
than a peak, the highest precision, the fewest false positives at place 49 and a permissive
licence. Weak spot: place 28 (0.648 vs 0.777 for SegFormer). On the same recipe it beats the
DINOv3 ConvNeXt-T by +0.058, so a ConvNeXt with supervised weights is the reference to beat for
the larger DINOv3 ConvNeXt runs (B, L).
