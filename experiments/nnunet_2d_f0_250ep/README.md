# nnunet_2d_f0_250ep

- **Date:** 2026-12-02
- **Hypothesis:** nnU-Net v2 with its self-configured recipe is a strong out-of-the-box reference
  for segmentation. Trained from scratch on our split, it should be competitive with the smp
  models from phase 1, which use our own recipe and ImageNet-pretrained encoders.
- **Change vs baseline:** a different framework altogether. nnU-Net's own plan, preprocessing,
  augmentation, loss, schedule and inference replace `src/train.py`. Only the data and the split
  are shared. The schedule is 250 epochs instead of nnU-Net's default 1000 (`docs/decisions.md`,
  2026-12-02).

## Setup
- Data / split: the curated dataset `data/vdz/`, exported to `F:\nnunet\nnUNet_raw\Dataset501_VDZ`
  by `src/to_nnunet.py`. Fold 0 in `splits_final.json` is our frozen place-based split
  (2026-11-30): 861 train, 182 val from 7 places. The test images sit in `imagesTs`/`labelsTs` and
  were not touched. Labels: 0 background, 1 road marking, 2 ignore (our 255). Look-alikes are
  background, so nnU-Net never sees them as a separate class.
- Model / init: nnU-Net `PlainConvUNet`, 9 stages (32, 64, 128, 256, 512, 512, 512, 512, 512
  features), InstanceNorm, LeakyReLU, deep supervision, **random init (no pretraining)**.
- Plans (2d, `runs/nnunet_2d_f0_250ep/nnUNetPlans.json`): patch 1024 x 1536, batch 2, spacing 1 x 1
  (no resampling), z-score per RGB channel; median image 3648 x 5280.
- Training: trainer `nnUNetTrainer_250epochs` = 250 epochs x 250 iterations (+50 val iterations
  each epoch), SGD (lr 1e-2, Nesterov) with poly decay, Dice + CE loss, nnU-Net's default
  augmentation (rotation, scaling, noise, blur, brightness/contrast, gamma, mirroring), 33 %
  foreground oversampling. torch.compile off (Windows, no triton).
- Prediction: whole image with a sliding window and mirroring TTA (nnU-Net defaults), from
  `checkpoint_final.pth` (epoch 250). The output is the argmax, the same as thr 0.5 on the
  softmax. `--npz` also saved the softmax.
- Environment: separate venv `F:\nnunet\venv` (CPython 3.12, torch 2.11.0+cu128, nnunetv2 2.8.1).
  Setup and commands: `F:\nnunet\RUN.md` (outside the repo).
- Command: `nnUNetv2_train.exe 501 2d 0 -tr nnUNetTrainer_250epochs --npz` with
  `CUDA_VISIBLE_DEVICES=1` (PCI bus order). Eval: `python src/evaluate.py runs/nnunet_2d_f0_250ep
  --split val --pred-dir F:/nnunet/nnUNet_results/Dataset501_VDZ/nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0/validation`
  (CPU only).
- Code version / commit: 9448c32 (for `evaluate.py` and `to_nnunet.py`). nnU-Net's own training
  log is kept as `runs/nnunet_2d_f0_250ep/training_log_2026_12_2_02_44_54.txt`.

## Results
No threshold sweep: `--pred-dir` takes binary masks only, so the predictions are scored at argmax.
The `.npz` softmax in nnU-Net's `validation\` folder would allow a sweep later (a small script
that thresholds class 1 into PNGs). `summary.json` records `thr 0.5` and `ckpt best.pt`; those
are defaults in `evaluate.py` and mean nothing for `--pred-dir`. The predictions come from
`checkpoint_final`.

**Margin over the bar** (a0_prev_smallunet_scratch, 0.5759): **+0.0063** pooled IoU.

| Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | argmax | 0.5822 | 0.5822 | 0.5388 | 0.4997 | 0.8659 | 0.6399 | 0.7359 | 0.7524 | 0.0075 | 5:21 |

- P, R and F1 are pooled. clDice is the mean over images with ground truth. "FP on hard neg" is
  the pooled share of look-alike pixels predicted as road marking.
- **w/o LI** is the same as the full set because no val image is on the open label-issue list.
- **Cross-check:** nnU-Net's own validation summary gives a per-case mean Dice of 0.6401 and a
  mean IoU of 0.5388. Our `f1_img_mean` (0.6401) and `iou_img_mean` (0.5388) match exactly, so the
  export, the case names and the GT agree. A spot check of the worst images also showed
  predictions aligned with the GT: flipped or rotated, the IoU drops to about 0.
- Per place (pooled IoU, FP rate on hard negatives), with unet_convnext_t_in22k for comparison:

  | Place | Images | IoU | FP on hard neg | IoU unet_convnext_t_in22k |
  |---|---:|---:|---:|---:|
  | 13 | 56 | 0.5318 | 0.0012 | 0.8052 |
  | 28 | 26 | 0.4354 | 0.0095 | 0.6483 |
  | 40 | 52 | 0.7971 | 0.0091 | 0.8499 |
  | 49 | 22 | 0.0000 | 0.0005 | 0.0000 |
  | 53 | 9 | 0.6763 | 0.0269 | 0.7471 |
  | 63 | 7 | 0.3887 | 0.0084 | 0.4494 |
  | 74 | 10 | 0.6685 | 0.0015 | 0.6742 |

- Place 49 has no road marking in any of its 22 val images, so its IoU is 0 for every model
  (any predicted pixel is a false positive). nnU-Net predicts 11k px there (unet_convnext_t_in22k:
  6k; deeplabv3plus_r50: 13k; the bar: 758k).
- **Images without markings:** false positives on all 29 empty val images total 544k px, and 19 of
  the 29 have any predicted pixel. That is the most after the bar (1.57 M) and level with
  linknet_r34 (532k); unet_convnext_t_in22k has 111k on 7 images, deeplabv3plus_r50 35k on 5.

## Comparison with phase 1 so far
Val pooled IoU, each at its val-chosen threshold (nnU-Net at argmax):

| Run | IoU (pooled) |
|---|---:|
| a0_prev_smallunet_scratch (the bar) | 0.5759 |
| **nnunet_2d_f0_250ep** | **0.5822** |
| unet_dinov3_convnext_t | 0.7299 |
| linknet_r34 | 0.7491 |
| unet_r34 | 0.7566 |
| deeplabv3plus_r50 | 0.7675 |
| unet_hrnet_w18 | 0.7740 |
| segformer_b2 | 0.7876 |
| unet_convnext_t_in22k | 0.7883 |

- nnU-Net only just clears the bar (+0.006) and is 0.15-0.21 below every smp model.
- The deficit is **recall**: 0.640, below even the bar (0.699) and far below the smp models
  (0.81-0.86). Precision (0.866) is reasonable, though below the smp models (0.88-0.92).
- The loss comes mainly from place 13 (0.53 vs 0.81 for ConvNeXt-T) and place 28 (0.44 vs 0.65).
  At place 13 nnU-Net misses about half of large, dense marking areas: on many images it predicts
  about half the GT pixels at good precision (for example 0.93 M predicted vs 1.85 M GT, IoU 0.47,
  where ConvNeXt-T reaches 0.94). At place 28 it errs the other way: on images with little marking
  it predicts 3-6x the GT area, but not on look-alikes (place-28 FP rate on hard negatives 0.0095),
  so the false positives fall on unlabelled background. Places 40, 53 and 74 are close to the smp
  models.

## Training curve (nnU-Net log)
Means over 10 epochs. nnU-Net's losses are negative (Dice + CE, with Dice entering as −Dice).
Pseudo-Dice is nnU-Net's per-epoch foreground Dice on 50 val patches (33 % foreground-oversampled),
so it is higher than our whole-image numbers and not comparable with them.

| Epochs | 0-9 | 40-49 | 90-99 | 140-149 | 160-169 | 190-199 | 210-219 | 220-229 | 230-239 | 240-249 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train loss | −0.358 | −0.591 | −0.653 | −0.681 | −0.709 | −0.726 | −0.747 | −0.754 | −0.754 | −0.760 |
| val loss | −0.299 | −0.399 | −0.462 | −0.476 | −0.488 | −0.547 | −0.529 | −0.578 | −0.564 | −0.564 |
| pseudo-Dice | 0.514 | 0.603 | 0.664 | 0.652 | 0.674 | 0.715 | 0.719 | 0.748 | 0.767 | 0.750 |
| lr (start) | 0.0100 | 0.0086 | 0.0067 | 0.0048 | 0.0040 | 0.0028 | 0.0019 | 0.0015 | 0.0010 | 0.0006 |

- **Still improving at the end.** The EMA pseudo-Dice set new bests up to epoch 243 of 250 (0.7579
  at 239, 0.7620 at 241, 0.7647 at 243). The 10-epoch means rise from about 0.67 (epochs 160-189)
  through 0.72 (190-219) to 0.75-0.77 (220-249), and the training loss is still falling
  (−0.709 → −0.760 over the last 90 epochs). Val loss levels off from epoch 220 at about −0.56.
- Part of the late gain coincides with the poly lr going to 0 (annealing), so the curve alone does
  not show how much more 1000 epochs would give. It never plateaued, though, so this run is
  under-trained relative to nnU-Net's default schedule, as the 2026-12-02 decision expected.
  Per-epoch pseudo-Dice stays noisy (0.68-0.83 over the last 20 epochs).
- `checkpoint_best` (by EMA pseudo-Dice) is from epoch 243, 7 epochs before the final checkpoint,
  so `--val_best` would probably change little.
- **Runtime:** 5 h 21 min from the start of training (02:45) to "Training done" (08:06),
  excluding nnU-Net's final validation of 20 min. The sum of epoch times is 5 h 13 min; epoch 0
  took 229 s, later epochs about 73 s (median), on one A5000 shared with another run. This is
  wall-clock time, while the smp rows count summed epoch time (about the same thing here).

## Conclusion / next step
nnU-Net v2 2d with its own recipe, 250 epochs from scratch, reaches pooled IoU **0.5822** on val
at argmax: barely above the bar (0.5759) and 0.21 below the best phase-1 models
(unet_convnext_t_in22k 0.7883, segformer_b2 0.7876). Its weakness is recall, mainly on the large
marking areas of place 13, and it has more false positives on empty images than any smp model
except linknet_r34. Training was still improving at epoch 250, but closing a 0.2 gap would take
far more than a longer schedule seems likely to give. The 2026-12-02 decision says a longer run is
the follow-up only if nnU-Net ends near the top, and it does not. Cheap, val-only checks if
wanted: a threshold sweep on the saved `.npz` softmax (recall is the weak side, so a lower
threshold may help) and `--val_best`.
