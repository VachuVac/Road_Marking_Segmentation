# a0_prev_smallunet_scratch

- **Date:** 2026-12-01
- **Hypothesis:** This run is the bar. It retrains the previous author's method (a small U-Net
  from scratch, 256 px tiles, the paper's augmentation) on our clean, place-based split, so that
  every other model is compared with it on the same data. It is not a finalist.
- **Change vs baseline:** none. This run is the baseline.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: `SmallUNet`, random init.
- Key hyperparameters (`runs/a0_prev_smallunet_scratch/config.yaml`):
  - data: tile 256, scale 1.0, aug `paper`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 1e-3 (warmup 2 epochs), wd 1e-4, bf16 AMP, no skeleton
    loss, val every 5 epochs, seed 0
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/a0_prev_smallunet_scratch.yaml` with
  `CUDA_VISIBLE_DEVICES=1`. Eval:
  `python src/evaluate.py runs/a0_prev_smallunet_scratch --split val --sweep`, then `--thr 0.6`.
- Code version / commit: f99c395

## Results
The threshold comes from the val sweep: 0.60 gives a pooled IoU of 0.5759, against 0.5749 at
0.5. The sweep is flat between 0.45 and 0.65, where pooled IoU stays between 0.5735 and 0.5759.
Checkpoint `best.pt` is from epoch 65.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.60 | 0.5759 | 0.5759 | 0.5317 | 0.4654 | 0.7653 | 0.6994 | 0.7308 | 0.7040 | 0.0117 | 0:32 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.5882 | 0.0064 |
  | 28 | 26 | 0.3020 | 0.0170 |
  | 40 | 52 | 0.7175 | 0.0355 |
  | 49 | 22 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.6368 | 0.0083 |
  | 63 | 7 | 0.3862 | 0.0143 |
  | 74 | 10 | 0.6270 | 0.0012 |

- Place 49 has no road marking in any of its 22 val images. Every predicted pixel there is a
  false positive (758k px), so its IoU is 0 by definition. This pulls the per-place mean down to
  0.4654. False positives on all empty images total 1.57 M px.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** it is noisy. It rises from 0.34 at epoch
  5 to about 0.50 at epochs 45–55, then jumps to its peak of 0.5749 at epoch 65. After that it
  falls back to 0.50–0.55 (0.5518 at epoch 100). The peak looks like a favourable spike more
  than a plateau, so the bar's best-checkpoint number is slightly optimistic.
- **End of training:** at the end of the cosine schedule val sits around 0.54–0.55 and is not
  clearly rising. More epochs at the same lr are unlikely to help much.
- **Loss:** training loss falls steadily, from 1.31 at epoch 1 to about 0.30–0.34 at epochs
  90–100. It flattens after about epoch 80.
- **Runtime:** 32 min on one A5000, with 1.6 GB peak VRAM. Epoch 1 took 242 s, most of it
  start-up and building the sampling cache. Later epochs took 14–33 s.

## Conclusion / next step
The bar on val is pooled IoU **0.5759** at thr 0.60. The weak spots are place 28 (0.30), place
63 (0.39), and false positives on the marking-free place 49.
