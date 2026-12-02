# dpt_dinov3_vit_b

- **Date:** 2026-12-02
- **Hypothesis:** The DINOv3 ConvNeXt encoders underperformed under the shared phase-1 recipe
  (`unet_dinov3_convnext_t` 0.7299, `unet_dinov3_convnext_b` 0.7239,
  `upernet_dinov3_convnext_b` 0.7521 as a spike). The DINOv3 ViT is the model family the DINOv3
  paper actually evaluates for dense tasks, and DPT is the head it uses for depth. A ViT-B/16 with
  a DPT head might use the self-supervised features better than the distilled ConvNeXts.
- **Change vs baseline:** architecture `DPT` + `tu-vit_base_patch16_dinov3.lvd1689m` (timm)
  instead of `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`;
  lr 3e-4 with encoder lr x0.1 instead of 1e-3. Same recipe as the other phase-1 runs (not the
  low encoder LR that DINOv3 fine-tunes usually use; see Observations).

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `DPT`, encoder `tu-vit_base_patch16_dinov3.lvd1689m` (timm, DINOv3 ViT-B/16
  pre-trained on LVD-1689M, Meta DINOv3 licence), 120.9 M parameters.
- Key hyperparameters (`runs/dpt_dinov3_vit_b/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16 (accum 1), lr 3e-4 (encoder x0.1 = 3e-5, warmup 2 epochs),
    wd 1e-4, bf16 AMP, no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/dpt_dinov3_vit_b.yaml` (PCI bus order, one
  GPU). Eval (on GPU 1): `python src/evaluate.py runs/dpt_dinov3_vit_b --split val --sweep`,
  then `--thr 0.55`.
- Code version / commit: `src/train.py` as of 74317f3 (config from 1079043).

## Results
The threshold comes from the val sweep: 0.55 gives pooled IoU 0.81004, against 0.81000 at 0.5,
a difference of 0.00004, so 0.5 and 0.55 are the same. The sweep is the flattest of phase 1:
0.8068-0.8100 from 0.35 to 0.7, 0.7963 at 0.2, 0.8009 at 0.8. Checkpoint `best.pt` is from
**epoch 100** (the last epoch). The thr-0.5 outputs are kept in
`runs/dpt_dinov3_vit_b/eval_val/summary_sweep.json` and `per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.2341** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.55 | 0.8100 | 0.8100 | 0.7670 | 0.6147 (0.7172 w/o 49) | 0.9313 | 0.8615 | 0.8950 | 0.8877 | 0.0022 | 4:33 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- **IoU (place) needs care.** `evaluate.py` reports 0.7172, but that is a mean over 6 places:
  this model predicts **no pixel at all** on place 49 (no markings in its 22 val images), so
  that place's IoU is 0/0 = NaN and is skipped. Every other run predicted something there, got
  IoU 0, and had place 49 in its mean. With place 49 counted as 0, as for the other rows, the
  place mean is **0.6147** (vs 0.6101 for segformer_b5). The same NaN effect lifts IoU (img), as
  noted for deeplab: empty images without predictions are skipped. Rank by pooled IoU.
- Per place (pooled IoU, FP rate on hard negatives) at thr 0.55, next to segformer_b5 (thr 0.35),
  unet_convnext_t_in22k (thr 0.3) and unet_dinov3_convnext_t (thr 0.45):

  | Place | Images | IoU (this run) | FP on hard neg | B5 IoU | B5 FP on hard neg | IN-22k T IoU | DINOv3 T IoU |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 13 | 56 | 0.8303 | 0.0018 | 0.8144 | 0.0017 | 0.8052 | 0.7544 |
  | 28 | 26 | 0.7675 | 0.0009 | 0.7692 | 0.0002 | 0.6483 | 0.5198 |
  | 40 | 52 | 0.8493 | 0.0026 | 0.8304 | 0.0042 | 0.8499 | 0.8138 |
  | 49 | 22 | NaN (0 px predicted) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.7320 | 0.0097 | 0.7082 | 0.0255 | 0.7471 | 0.6822 |
  | 63 | 7 | 0.4514 | 0.0061 | 0.4625 | 0.0039 | 0.4494 | 0.1916 |
  | 74 | 10 | 0.6728 | 0.0020 | 0.6859 | 0.0021 | 0.6742 | 0.6644 |

- vs segformer_b5: better at 13 (+0.016, the largest place), 40 (+0.019) and 53 (+0.024),
  level at 28, slightly worse at 63 (−0.011) and 74 (−0.013). It is the first model that is
  at or near the top at every place: it matches unet_convnext_t_in22k at 40 and segformer_b5 at
  28, the two places where those models differ most.
- **Images without markings:** 10.8k FP px on 1 of the 29 empty val images (one place-28
  image). segformer_b5: 42k on 6; unet_convnext_t_in22k: 111k on 7. The cleanest by far.
- **Look-alikes:** pooled FP rate on hard negatives 0.0022, the lowest of phase 1 (segformer_b5
  0.0035, unetpp_effb5 0.0036). Place 53, the weak spot of both SegFormers (0.0255 for B5), is
  at 0.0097.

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):**

  | Epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | val | 0.776 | **0.576** | 0.706 | 0.751 | 0.750 | 0.735 | 0.739 | 0.742 | 0.759 | 0.761 | 0.766 | 0.756 | 0.788 | 0.798 | 0.809 | 0.807 | 0.802 | 0.806 | 0.809 | **0.810** |
  | loss | 0.521 | 0.236 | 0.225 | 0.188 | 0.159 | 0.186 | 0.144 | 0.143 | 0.133 | 0.151 | 0.130 | 0.117 | 0.117 | 0.109 | 0.111 | 0.104 | 0.106 | 0.100 | 0.105 | 0.099 |

- **Early collapse, then a steady climb.** Epoch 5 (0.776, still on a high train loss of 0.52)
  is already at the level of deeplab. At epoch 10, right after the LR reached its peak (3e-4
  head / 3e-5 encoder from epoch 2), val falls to 0.576, the level of the bar. The train loss
  does not spike there (it drops from 0.52 to 0.23 between epochs 5 and 9), so this looks like
  the encoder's pre-trained features being overwritten at too high an encoder LR, not a
  divergence. The model then recovers slowly while the cosine LR decays: 0.75 at epoch 20, a
  plateau at 0.73-0.77 until epoch 60, and 0.79-0.81 from epoch 65 on.
- **Still rising at the end.** The best check is the last one (epoch 100, 0.8100), and the last
  seven checks (70-100) are 0.798-0.810. So the number is not a spike (last.pt = best.pt), and a longer
  schedule, or the same length with a lower encoder LR that avoids the epoch-10 collapse, may
  give more. The epoch-5 score suggests that much of the recovery time is spent relearning
  what the encoder knew before.
- **Contrast with the DINOv3 ConvNeXts.** Under the same recipe the three DINOv3 ConvNeXt runs
  stayed at 0.72-0.75 and never caught up with the supervised ConvNeXt-T (0.7883). The ViT-B
  with DPT took the same early hit but recovered past every supervised model. The LR research
  (`docs/research/reports/Fine-tuning learning rates per encoder.md`) concludes that DINOv3
  backbones want a much lower encoder LR (3e-6 to 1e-5, or frozen) than our 3e-5, and cites this
  run's epoch-10 drop as evidence. The LR sweep now running (`configs/lr_sweep/`, including
  `lr_dpt_dinov3_vit_b_h1e-4_e1e-5`, `_e3e-6` and `_efrozen`) tests exactly this; if it removes
  the collapse, this model should gain the most from tuning.
- **Threshold:** best at 0.55 but irrelevant (+0.00004 over 0.5). Precision 0.931 and recall
  0.862 are both the highest of phase 1 at the same time.
- **clDice 0.8877**, the highest of phase 1 (segformer_b2 0.8786, segformer_b5 0.8647): lines
  stay connected, despite DPT working from 1/16-resolution tokens.
- **Runtime:** 4 h 33 min of epoch time (sum of history.csv, same measure as the other runs) on
  one A5000, shared with other runs. About 160 s per epoch (epoch 1 383 s with start-up and the
  sampling cache), 0.75x segformer_b5 (6:07). Peak VRAM 13.35 GB (torch peak) at batch 16 with
  no accum. Eval at ~5 s per val image.
- **vs the val leaderboard (pooled IoU, each at its own val threshold):**

  | Rank | Run | IoU (pooled) | Δ vs dpt_dinov3_vit_b |
  |---:|---|---:|---:|
  | 1 | **dpt_dinov3_vit_b** | **0.8100** | — |
  | 2 | segformer_b5 | 0.7950 | −0.0150 |
  | 3 | unet_convnext_t_in22k | 0.7883 | −0.0217 |
  | 4 | segformer_b2 | 0.7876 | −0.0224 |
  | 5 | unetpp_effb5 | 0.7811 | −0.0289 |
  | 6 | unet_hrnet_w18 | 0.7740 | −0.0360 |
  | 7 | deeplabv3plus_r50 | 0.7675 | −0.0425 |
  | 8 | unet_r34 | 0.7566 | −0.0534 |
  | 9 | upernet_dinov3_convnext_b | 0.7521 (spike; settled ~0.73) | −0.0579 |
  | 10 | linknet_r34 | 0.7491 | −0.0609 |
  | 11 | unet_dinov3_convnext_t | 0.7299 | −0.0801 |
  | 12 | unet_dinov3_convnext_b | 0.7239 | −0.0861 |
  | 13 | nnunet_2d_f0_250ep | 0.5822 | −0.2278 |
  | 14 | a0_prev_smallunet_scratch (bar) | 0.5759 | −0.2341 |

  Gaps under about 0.01 are ties until seed 1. The lead over segformer_b5 (+0.015) is above that,
  and the last six checks (75-100, 0.802-0.810) are all above B5's best (0.7950), so it is not
  a lucky check. It also leads on precision, recall, F1, clDice, look-alike FP and FP on
  empty images.

## Conclusion / next step
DPT with the DINOv3 ViT-B/16 encoder reaches pooled IoU **0.8100** on val at thr 0.55, +0.234
over the bar and +0.015 over segformer_b5: the best of phase 1, outside the tie band, and best on
every other metric too (P, R, F1, clDice, look-alike FP, FP on empty images; it predicts nothing
at all on place 49). This happened despite a collapse to 0.576 at epoch 10 under an encoder LR
that the research says is too high for DINOv3, and the curve was still rising at epoch 100. It
belongs on the best-model short list as the lead candidate. Next: the running LR sweep (encoder
1e-5 / 3e-6 / frozen, head 1e-4); then a longer schedule with EMA. If the tuned ViT-B gains
clearly, the on-hold `dpt_dinov3_vit_l` comes back per the 12-02 owner rule. Weights under the
Meta DINOv3 licence.
