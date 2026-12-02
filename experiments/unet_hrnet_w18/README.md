# unet_hrnet_w18

- **Date:** 2026-12-02
- **Hypothesis:** HRNet keeps a full-resolution branch (1/4 of the input) through the whole
  encoder and fuses it with lower-resolution branches at every stage. Under a U-Net decoder this
  should preserve thin, long road-marking lines better than encoders that downsample early; the
  question is whether that beats the plain ResNet encoders on the same recipe.
- **Change vs baseline:** architecture `Unet` + `tu-hrnet_w18` (timm, ImageNet-1k) instead of
  `SmallUNet` from scratch; tile 512 instead of 256; aug `full` instead of `paper`; lr 3e-4 with
  encoder lr x0.1 instead of 1e-3. The recipe is the same as unet_r34, linknet_r34,
  deeplabv3plus_r50 and segformer_b2; only the encoder differs from unet_r34.

## Setup
- Data / split: the curated dataset `data/vdz/` and the frozen place-based split (2026-11-30).
  Val has 182 images from 7 places.
- Model / init: smp `Unet`, encoder `tu-hrnet_w18` with timm weights `hrnet_w18.ms_aug_in1k`
  (ImageNet-1k), 16.1 M parameters. The "unexpected keys" warning at load time is the unused
  classification head.
- Key hyperparameters (`runs/unet_hrnet_w18/config.yaml`):
  - data: tile 512, scale 1.0, aug `full`, p_fg 0.5, p_hn 0.2, 4000 tiles/epoch
  - train: 100 epochs, batch 16, lr 3e-4 (encoder x0.1, warmup 2 epochs), wd 1e-4, bf16 AMP,
    no skeleton loss, val every 5 epochs, seed 0, 20 loader workers
  - eval: whole image, sliding window (tile 1024, overlap 0.25)
- Command: `python src/train.py --config configs/unet_hrnet_w18.yaml` with
  `CUDA_VISIBLE_DEVICES=1` (PCI bus order). Eval (on GPU 2): `python src/evaluate.py
  runs/unet_hrnet_w18 --split val --sweep`, then `--thr 0.35`.
- Code version / commit: 74317f3

## Results
The threshold comes from the val sweep: 0.35 gives a pooled IoU of 0.7740, against 0.7722 at
0.5. The sweep is flat between 0.3 and 0.45 (0.7734-0.7740) and falls off at both ends (0.7697
at 0.2, 0.7672 at 0.65, 0.7548 at 0.8). Checkpoint `best.pt` is from epoch 90. The thr-0.5
outputs are kept in `runs/unet_hrnet_w18/eval_val/summary_sweep.json` and
`per_image_thr0.5.csv`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.1981** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.35 | 0.7740 | 0.7740 | 0.6907 | 0.5735 | 0.9067 | 0.8409 | 0.8726 | 0.8294 | 0.0065 | 3:28 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- Per place (pooled IoU, FP rate on hard negatives):

  | Place | Images | IoU | FP on hard neg |
  |---|---:|---:|---:|
  | 13 | 56 | 0.8015 | 0.0058 |
  | 28 | 26 | 0.5600 | 0.0070 |
  | 40 | 52 | 0.8263 | 0.0055 |
  | 49 | 22 | 0.0000 | 0.0000 |
  | 53 | 9 | 0.7281 | 0.0094 |
  | 63 | 7 | 0.4158 | 0.0058 |
  | 74 | 10 | 0.6828 | 0.0021 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). This pulls the per-place mean down to 0.5735. Here
  22k px are predicted there (the bar: 758k; unet_r34: 59k; linknet_r34: 81k; deeplabv3plus_r50:
  13k; segformer_b2: 40k).
- **Images without markings:** false positives on all 29 empty val images total 141k px (the
  bar: 1.57 M; unet_r34: 228k; linknet_r34: 532k; deeplabv3plus_r50: 35k; segformer_b2: 63k).
  Only 6 of the 29 have any predicted pixel (deeplabv3plus_r50: 5, segformer_b2: 8, unet_r34:
  10). At thr 0.5 it is 113k px on the same 6 images. Its IoU (img) of 0.6907 is below
  deeplabv3plus_r50 (0.7084) even though its pooled IoU is higher; the empty-image effect only
  explains part of that (6 vs 5 empty images scored 0), so compare on pooled IoU.
- Second-best place so far at 13 (0.802; segformer_b2 0.806, unet_r34 0.783) and best at 53
  (0.728, level with linknet_r34 0.729; segformer_b2 0.696). The weak spot is place 28 (0.560):
  above unet_r34 (0.536) but far below deeplabv3plus_r50 (0.696) and segformer_b2 (0.777). This
  one place accounts for most of the gap to SegFormer. Place 63 barely moves (0.416; others
  0.39-0.46).

## Observations
- **Val curve (pooled IoU, thr 0.5, every 5 epochs):** slow start (0.661 at epoch 5; training
  loss stays near 0.5-0.55 until epoch 10, then drops), then noisy up to epoch 65: 0.70-0.75
  with dips to 0.635 at epoch 40 and 0.624 at epoch 60. From epoch 70 on it settles on a
  plateau at 0.757-0.772: 0.764, 0.764, 0.757, 0.770, the best at epoch 90 (0.7722), then 0.771
  and 0.7692 at the last epoch (100), 0.003 below best. The best epoch is at the top of a stable
  plateau, not a spike, so the best-checkpoint number is not inflated by selection.
- **End of training:** val rises late as the cosine lr goes to zero and is flat over the last
  15 epochs. More epochs at the same schedule might add a little, but not much.
- **Loss:** training loss falls from 1.38 at epoch 1 to 0.192 at epoch 50 and about 0.141 at
  epoch 100, the highest of the pretrained phase-1 models (U-Net ResNet34 0.15, deeplabv3plus_r50
  0.12, segformer_b2 0.116).
- **Threshold:** the best threshold is 0.35; tuning gains only +0.0018 over 0.5. Lowering the
  threshold trades precision (0.918 -> 0.907) for recall (0.829 -> 0.841).
- **Runtime:** 3 h 28 min of epoch time (sum of history.csv, same measure as the bar) on one
  A5000, shared with other runs; 7.3 GB peak VRAM. Epoch 1 took 353 s (start-up and the
  sampling cache), later epochs 115-194 s (median 121 s): the slowest per epoch of phase 1 so
  far (deeplabv3plus_r50 ~60 s, segformer_b2 ~75 s) despite the fewest parameters, because the
  high-resolution branches are expensive in compute and memory traffic.
- **vs the other phase-1 runs:** HRNet-W18 is +0.0174 pooled IoU over unet_r34 (0.7740 vs
  0.7566; same decoder, so this is the encoder effect), +0.0249 over linknet_r34 and +0.0065 over
  deeplabv3plus_r50 (0.7675), but -0.0136 behind segformer_b2 (0.7876). Recall (0.841) is second
  only to SegFormer (0.855); precision (0.907) is a little below DeepLab and SegFormer. Despite
  the high-resolution branch, clDice (0.829) is below deeplabv3plus_r50 (0.848) and
  segformer_b2 (0.879), so the hypothesis that it keeps thin lines more continuous is not
  supported. Its hard-negative FP rate (0.0065) is between SegFormer (0.0040) and U-Net ResNet34
  (0.0070).

## Conclusion / next step
U-Net HRNet-W18 reaches pooled IoU **0.7740** on val at thr 0.35, +0.20 over the bar, second in
phase 1 behind segformer_b2 (0.7876) and just ahead of deeplabv3plus_r50 (0.7675). Its val curve
is the most stable at the end of training. It is held back by place 28 and by its cost: it is
the slowest model per epoch. It does not deliver better line continuity than the coarser
decoders.
