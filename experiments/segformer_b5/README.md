# segformer_b5

- **Date:** 2026-12-02
- **Hypothesis:** SegFormer MiT-B2 is joint best of phase 1 (0.7876). The larger MiT-B5 encoder
  (82 M vs 24.7 M parameters, same all-MLP decoder) has more capacity and deeper stage 3, which
  might separate road markings from look-alikes better and steady the noisy B2 val curve. The
  question is whether it is worth about 3x the training time.
- **Change vs baseline:** architecture `Segformer` + `mit_b5` (ImageNet-1k, NVIDIA weights via
  smp-hub) instead of `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of
  `paper`; lr 3e-4 with encoder lr x0.1 instead of 1e-3. Same recipe as the other phase-1 runs.
  vs `segformer_b2` only the encoder size differs, plus gradient accumulation (`train.accum: 2`,
  2 x 8 tiles per optimizer step; effective batch still 16), because batch 16 in one pass spilled
  out of VRAM on Windows.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Segformer`, encoder `mit_b5` with ImageNet weights
  (`smp-hub/mit_b5.imagenet`), 82.0 M parameters. The MiT weights carry NVIDIA's SegFormer
  licence (research / non-commercial use): fine for this academic work, but it matters if the
  model is ever used commercially.
- Key hyperparameters (`runs/segformer_b5/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16 (accum 2), lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4,
    bf16 AMP, no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/segformer_b5.yaml` with
  `CUDA_VISIBLE_DEVICES=2` (PCI bus order). Eval (on GPU 2): `python src/evaluate.py
  runs/segformer_b5 --split val --sweep`, then `--thr 0.35`.
- Code version / commit: `src/train.py` as of 74317f3 (config from 56aa560, accum 2).

## Results
The threshold comes from the val sweep: 0.35 gives pooled IoU 0.7950, against 0.7942 at 0.5. The
sweep is very flat: 0.7928-0.7950 from 0.2 to 0.55, 0.7904 at 0.65, 0.7813 at 0.8. Checkpoint
`best.pt` is from **epoch 85**. The thr-0.5 outputs are kept in
`runs/segformer_b5/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.2191** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.35 | 0.7950 | 0.7950 | 0.7260 | 0.6101 | 0.9259 | 0.8490 | 0.8858 | 0.8647 | 0.0035 | 6:07 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives) at thr 0.35, next to segformer_b2 (thr 0.25)
  and unet_convnext_t_in22k (thr 0.3):

  | Place | Images | IoU (this run) | FP on hard neg | B2 IoU | B2 FP on hard neg | IN-22k T IoU |
  |---|---:|---:|---:|---:|---:|---:|
  | 13 | 56 | 0.8144 | 0.0017 | 0.8059 | 0.0018 | 0.8052 |
  | 28 | 26 | 0.7692 | 0.0002 | 0.7773 | 0.0004 | 0.6483 |
  | 40 | 52 | 0.8304 | 0.0042 | 0.8305 | 0.0033 | 0.8499 |
  | 49 | 22 | 0.0000 | 0.0000 | 0.0000 | 0.0057 | 0.0000 |
  | 53 | 9 | 0.7082 | 0.0255 | 0.6961 | 0.0279 | 0.7471 |
  | 63 | 7 | 0.4625 | 0.0039 | 0.4564 | 0.0063 | 0.4494 |
  | 74 | 10 | 0.6859 | 0.0021 | 0.6782 | 0.0037 | 0.6742 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model.
  Here 19k px are predicted there (B2: 40k; unet_convnext_t_in22k: 6k).
- **Images without markings:** 42k FP px on 6 of the 29 empty val images (B2: 63k on 8;
  unet_convnext_t_in22k: 111k on 7). At thr 0.5: 32k px on the same 6.
- Per place, B5 is within ±0.013 of B2 everywhere: better at 13 (+0.009), 53 (+0.012), 63 and
  74 (+0.006/+0.008), slightly worse at 28 (−0.008), level at 40. The pooled gain comes mostly
  from place 13 (the largest), where B5 has 0.58 M fewer FP px than B2 at the same FN.
- **Look-alikes:** pooled FP rate on hard negatives 0.0035 (B2 0.0040; the lowest so far is
  unetpp_effb5 with 0.0036 at its own thr, so B5 is now the lowest). Place 53 is still the weak
  spot of both SegFormers (0.0255 vs 0.0279 for B2, 0.0061 for ConvNeXt-T); B5 barely fixes it.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):**

  | Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | val | 0.744 | 0.743 | 0.752 | 0.769 | 0.773 | 0.763 | 0.761 | 0.782 | 0.748 | 0.781 | 0.785 | 0.774 | 0.779 | 0.778 | 0.787 | 0.791 | **0.794** | 0.793 | 0.794 | 0.794 |
  | loss | 0.517 | 0.202 | 0.178 | 0.165 | 0.149 | 0.168 | 0.159 | 0.143 | 0.148 | 0.153 | 0.142 | 0.136 | 0.141 | 0.122 | 0.123 | 0.121 | 0.112 | 0.108 | 0.114 | 0.123 |

- **Stability: the steadiest curve of phase 1.** After epoch 45 the checks only move between
  0.774 and 0.794, and the curve climbs slowly as the cosine lr goes to zero. The last four
  checks (85-100) are 0.7942, 0.7926, 0.7935, 0.7935: a spread of 0.0016, and `last.pt` (epoch
  100) is 0.0007 below best. So the best checkpoint is not a spike, and the selection bonus from
  picking the max of 20 checks is small here. This is the main difference to B2, whose best
  (0.7828 at thr 0.5, epoch 80) was a peak and whose last 25 epochs sat around 0.76 (last.pt
  0.7608, 0.022 below best).
- **Slow start:** the loss stays at 0.47-0.54 for epochs 3-7 and only drops at epoch 8 (0.25);
  epoch-5 val is 0.744 anyway. B2 had no such plateau. Probably the larger encoder at lr x0.1
  with warmup; not a problem, but worth knowing for a short LR-sweep schedule.
- **Threshold:** best at 0.35, but the sweep is flat (0.5 is only 0.0008 lower). Lowering the
  threshold trades precision (0.9375 → 0.9259) for recall (0.8386 → 0.8490).
- **Loss:** ends at 0.11-0.12, about the same as B2 (0.116). The extra capacity does not fit the
  training tiles much better; it mainly generalises more steadily.
- **Runtime:** 6 h 07 min of epoch time (sum of history.csv, same measure as the other runs) on
  one A5000 (GPU 2), shared with other runs. About 215 s per epoch (median; epoch 1 468 s with
  start-up and the sampling cache, epochs 61-64 at 260-290 s while another run started), 2.8x B2
  (2:11, ~75 s per epoch). Part of the gap is the accum-2 split into two smaller forward passes.
  Peak VRAM 13.24 GB (torch peak) with accum 2.
- **vs the val leaderboard (pooled IoU, each at its own val threshold):**

  | Rank | Run | IoU (pooled) | Δ vs segformer_b5 |
  |---:|---|---:|---:|
  | 1 | **segformer_b5** | **0.7950** | — |
  | 2 | unet_convnext_t_in22k | 0.7883 | −0.0067 |
  | 3 | segformer_b2 | 0.7876 | −0.0074 |
  | 4 | unetpp_effb5 | 0.7811 | −0.0139 |
  | 5 | unet_hrnet_w18 | 0.7740 | −0.0210 |
  | 6 | deeplabv3plus_r50 | 0.7675 | −0.0275 |
  | 7 | unet_r34 | 0.7566 | −0.0384 |
  | 8 | upernet_dinov3_convnext_b | 0.7521 (spike; settled ~0.73) | −0.0429 |
  | 9 | linknet_r34 | 0.7491 | −0.0459 |
  | 10 | unet_dinov3_convnext_t | 0.7299 | −0.0651 |
  | 11 | unet_dinov3_convnext_b | 0.7239 | −0.0711 |
  | 12 | nnunet_2d_f0_250ep | 0.5822 | −0.2128 |
  | 13 | a0_prev_smallunet_scratch (bar) | 0.5759 | −0.2191 |

  Gaps under about 0.01 are ties until seed 1, so by that rule B5 ties with
  unet_convnext_t_in22k and segformer_b2 at the top, and is 0.014 ahead of unetpp_effb5. It is the
  highest pooled IoU, precision and F1 so far, and the lowest look-alike FP rate.

## Is B5 worth about 3x the time of B2?
**On the headline number, no: +0.0074 is a tie.** But B5 wins on most other points:
- **Stability:** settled level about 0.793 (last four checks) vs about 0.76 for B2. If runs are
  judged by their settled end instead of their best check, B5 is ahead by about 0.03. This is
  the strongest argument for B5, and it makes its number the most trustworthy one in phase 1.
- **Per place:** better or level at 6 of 7 places, worse only at 28 (−0.008).
- **Look-alikes:** pooled FP on hard negatives 0.0035 vs 0.0040, fewer FP px on empty images
  (42k on 6 vs 63k on 8), place 49 FP halved. Place 53 stays bad for both.
- **clDice is lower:** 0.8647 vs 0.8786 (−0.014). B5 is more precise (0.926 vs 0.909) and
  slightly less complete (recall 0.849 vs 0.855), so thin or faint line parts are dropped a bit
  more often. Its clDice is still above every CNN (≤ 0.850).
- **Cost:** 6:07 vs 2:11 per 100 epochs, 82 M vs 25 M parameters, 13.2 vs 11.4 GB.

With EMA or checkpoint averaging (now in `train.py`), B2's peak-vs-plateau gap might close, so the
stability argument is partly a recipe question. Still, B5 is the better SegFormer candidate for
the best-model phase, if the budget allows a ~6 h run per step; B2 stays useful for quick LR /
crop sweeps whose winner can then be moved to B5.

## Conclusion / next step
SegFormer MiT-B5 reaches pooled IoU **0.7950** on val at thr 0.35, +0.219 over the bar and the
highest of phase 1, but tied (gap < 0.01) with unet_convnext_t_in22k and segformer_b2. Its val
curve is the steadiest of phase 1 (last four checks within 0.002), so unlike B2's peak its number
is close to its settled level. It has the best precision and the lowest look-alike FP rate, but
lower clDice than B2. Per the short list ("segformer_b5 if it beats b2"), B5 should replace B2 in
the best-model phase, taking into account ~3x the training time per step. Weights under NVIDIA's
SegFormer licence (fine for academic use).
