# segformer_b2

- **Date:** 2026-12-02
- **Hypothesis:** SegFormer with a MiT-B2 encoder (a hierarchical transformer, global attention
  from the first stage, an all-MLP decoder at 1/4 resolution) is the rank-3 family in
  `docs/03_models.md`. On the same recipe its global context should help separate road markings
  from look-alikes and keep long lines continuous; the question is whether the 1/4-resolution
  MLP decoder loses thin lines.
- **Change vs baseline:** architecture `Segformer` + `mit_b2` (ImageNet-1k, NVIDIA weights via
  smp-hub, research-only licence) instead of `SmallUNet` from scratch; tile 512 instead of 256;
  aug `full` instead of `paper`; lr 3e-4 with encoder lr x0.1 instead of 1e-3. The recipe is the
  same as unet_r34, linknet_r34 and deeplabv3plus_r50; only the architecture and encoder differ.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Segformer`, encoder `mit_b2` with ImageNet weights
  (`smp-hub/mit_b2.imagenet`), 24.7 M parameters.
- Key hyperparameters (`runs/segformer_b2/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/segformer_b2.yaml` with
  `CUDA_VISIBLE_DEVICES=2` (PCI bus order). Eval: `python src/evaluate.py runs/segformer_b2
  --split val --sweep`, then `--thr 0.25`.
- Code version / commit: 74317f3

## Results
The threshold comes from the val sweep: 0.25 gives a pooled IoU of 0.7876, against 0.7828 at
0.5. The sweep is flat between 0.2 and 0.35 (0.7867-0.7876) and falls off slowly above 0.4
(0.7749 at 0.65, 0.7606 at 0.8). Checkpoint `best.pt` is from epoch 80. The thr-0.5 outputs are
kept in `runs/segformer_b2/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.2117** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.25 | 0.7876 | 0.7876 | 0.7215 | 0.6064 | 0.9085 | 0.8554 | 0.8812 | 0.8786 | 0.0040 | 2:11 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.8059 | 0.0018 |
  | 28 | 26 | 0.7773 | 0.0004 |
  | 40 | 52 | 0.8305 | 0.0033 |
  | 49 | 22 | 0.0000 | 0.0057 |
  | 53 | 9 | 0.6961 | 0.0279 |
  | 63 | 7 | 0.4564 | 0.0063 |
  | 74 | 10 | 0.6782 | 0.0037 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.6064. Here
  40k px are predicted there (the bar: 758k; unet_r34: 59k; linknet_r34: 81k; deeplabv3plus_r50:
  13k).
- **Images without markings:** false positives on all 29 empty val images total 63k px (the
  bar: 1.57 M; unet_r34: 228k; linknet_r34: 532k; deeplabv3plus_r50: 35k). 8 of the 29 have any
  predicted pixel (deeplabv3plus_r50: 5, unet_r34: 10, linknet_r34: 9). At thr 0.5 it is 39k px
  on the same 8 images. Unlike deeplabv3plus_r50, its IoU (img) of 0.7215 (the highest so far)
  is not mainly an empty-image effect: it has more empty images with a prediction than DeepLab.
- Best place so far at 13 (0.806; deeplabv3plus_r50 0.774, linknet_r34 0.790), 28 (0.777;
  deeplabv3plus_r50 0.696, unet_r34 0.536) and 63 (0.456; all others 0.39-0.40). Slightly below
  the CNNs at 40 (0.831 vs 0.835 for DeepLab), 53 (0.696 vs 0.72-0.73) and 74 (0.678 vs 0.711
  for DeepLab). Place 53 is its weak spot for look-alikes: an FP rate of 0.0279 on hard
  negatives, 3-4x that of the CNNs there (0.006-0.009), while every other place is at or below
  0.006.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** strong from the start (0.739 at epoch 5,
  above every CNN's first value), then noisy: 0.665-0.769 up to epoch 45. It jumps to 0.781 at
  epoch 50 and then oscillates between 0.730 and 0.783: 0.774, 0.760, 0.746, 0.739, 0.730, the
  best at epoch 80 (0.7828), then 0.765, 0.756, 0.762 and 0.7608 at the last epoch (100), 0.022
  below best. The best epoch is a peak (neighbours 0.730 and 0.765), not the top of a plateau,
  and epoch 50 was almost as good (0.781). Picking the best of 20 noisy val points makes the
  best-checkpoint number somewhat optimistic; the last 25 epochs sit around 0.76, which is still
  roughly level with deeplabv3plus_r50's best.
- **End of training:** no late rise as the cosine lr goes to zero; val is flat at about 0.76
  over the last 20 epochs. More epochs at this schedule are unlikely to help. Checkpoint
  averaging or EMA might recover the gap between the peaks and the plateau.
- **Loss:** training loss falls from 1.05 at epoch 1 to 0.137 at epoch 50 and about 0.116 at
  epoch 100, the lowest of phase 1 so far (deeplabv3plus_r50 0.12, U-Net ResNet34 0.15).
- **Threshold:** the best threshold (0.25) is the lowest so far (deeplabv3plus_r50 0.3); tuning
  gains +0.0048 over 0.5. Lowering the threshold trades precision (0.931 -> 0.909) for recall
  (0.831 -> 0.855).
- **Runtime:** 2 h 11 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with other runs; 11.4 GB peak VRAM, about twice deeplabv3plus_r50 (5.9 GB).
  Epoch 1 took 301 s (start-up and the sampling cache), later epochs 71-91 s (median 75 s).
- **vs the other phase-1 runs:** SegFormer is ahead by +0.0201 pooled IoU over
  deeplabv3plus_r50 (0.7876 vs 0.7675), +0.0136 over unet_hrnet_w18 (0.7740), +0.0310 over
  unet_r34 (0.7566) and +0.0385 over linknet_r34 (0.7491). It has the highest recall (0.855 vs
  0.829 for DeepLab) at similar precision (0.909 vs 0.912), the best clDice (0.879 vs 0.848), and
  the lowest pooled hard-negative FP rate (0.0040 vs 0.0070-0.0084 for the CNNs), despite the
  outlier at place 53. Most of the pooled gain comes from places 13 and 28. The 1/4-resolution
  decoder does not seem to hurt thin lines here.

## Conclusion / next step
SegFormer MiT-B2 reaches pooled IoU **0.7876** on val at thr 0.25, +0.21 over the bar and the
best of phase 1 so far (+0.020 over deeplabv3plus_r50). It leads on recall, line continuity and
look-alikes. Weak spots are place 63 (0.46, though best of all models), look-alikes at place 53,
and a noisy val curve whose best checkpoint is a peak. The weights carry a research-only licence
(NVIDIA), which matters if it becomes a final model.
