# Overnight work plan (2026-11-18 → 19)

The project owner is away until tomorrow. Claude works through this list on
its own. **When resuming after a reset, read this file first and continue
from the first unchecked item.** Append to the log at the bottom after every
step.

## Ground rules
- **Never modify `before_our_work/` or `data/raw/`.** Both are read-only.
- **Disk:** 51 GB free at start. Keep total new data under about 35 GB and
  log what is created.
- **GPS and dates stay in memory only.** Never write them to files.
- **Laptop GPU:** RTX 3060, 6 GB. Use it only for smoke tests. Real training
  happens on the server (about 60 GB VRAM) later.
- **No pushing or publishing anything externally.** Downloading packages and
  pretrained weights is fine.
- If something is ambiguous, write the question under "Questions for the
  owner" below instead of guessing.

## Tasks
- [x] 1. **Document today's decisions:** write `docs/STATUS.md` and fill in
      the goals and evaluation templates.
- [x] 2. **Python environment:** `.venv` (Python 3.12 via uv) with torch
      (CUDA), smp, timm, transformers, albumentations 2.0.8, opencv,
      torchmetrics. Record exact versions in `requirements.lock.txt`.
- [x] 3. **Step-0 measurements (data audit):**
  - [x] 3a. Marking width in px per annotation (from polygons), overall and
        per split. Feeds the augmentation scale limits and the
        DINOv3-ViT viability question.
  - [x] 3b. Dataset stats: image sizes, annotation counts, hard-negative
        classes per split.
  - [x] 3c. Spot-check images without markings: contact sheet of thumbnails,
        visual check of a sample.
- [x] 4. **Rasterise masks:** `data/masks/` (binary road_marking, plus a
      hard-negative mask for `spray_mark` / `evidence_marker`). Verify by
      overlay.
- [x] 5. **Training code** (`src/`): dataset and online tiling, the
      augmentation pipeline from the report, the model factory (smp U-Net
      R34, ConvNeXt, U-Net++, HRNet, DeepLabV3+, SegFormer, DINOv3 + U-Net
      decoder), losses (BCE+Dice, Skeleton Recall), a training loop with
      AMP, sliding-window evaluation (IoU, P/R/F1, clDice, FP on hard
      negatives, per image and per place), and configs.
- [x] 6. **(Done 11-19: all 15 pass.)** Smoke test on the laptop: a few iterations per model at small
      batch, and a VRAM profile, to prove the pipeline runs end to end.
- [ ] 7. **(ON HOLD: needs the owner's OK, because of the RAM limit.)**
      Baseline A0 run on the laptop if time allows: smp U-Net with an
      ImageNet ResNet34 encoder, short schedule. Not a final result, just a
      sanity check of the learning curve.
- [x] 8. **Server handover:** `docs/SERVER_SETUP.md` with environment
      instructions, run commands and the experiment matrix.

## Questions for the owner
1. ~~Missing labels~~: the owner will re-check and re-annotate on 11-19.
   The checklist is at the top of `docs/label_issues.md`.
2. ~~Yellow curb paint~~: the owner will look and decide, same checklist.
3. ~~Target metric~~: no numeric target. The goal is to improve on the
   previous work.
4. Is the clustering comparison (OPJAK_VZ3_APP) needed? Still open.

## Log
- 2026-11-18 evening: plan created. A resume job runs every 2 h at :17
  (session-only, expires after 7 days).
- Task 1 done: `docs/STATUS.md` written. `01_goals.md` and
  `04_evaluation.md` filled in. STATUS linked from the README.
- Task 2 done: `.venv` has Python 3.12, smp 0.6.0, timm 1.0.31,
  transformers 5.23.0, albumentations 2.0.8 and opencv 5.1.0. Versions are
  pinned in `requirements.lock.txt`. (The torch/CUDA line wasn't captured in
  the log tail; re-check with `.venv/Scripts/python -c "import torch;
  print(torch.cuda.is_available())"`.)
- **Usage limit reached here.** Next up is task 4 (`src/masks.py`). The
  pipeline spec for task 5 is in the augmentation report, "The recommended
  pipeline, in order" (steps 0–9). Resume from task 4.
- 11-19, after the reset:
  - **Owner's answers:** they will re-check the 6 images and the yellow
    curb paint (checklist at the top of `docs/label_issues.md`). No numeric
    target; the goal is to improve on the previous work.
  - **Environment:** torch 2.11+cu128 sees the GPU. timm has the DINOv3
    ConvNeXt T/S/B/L and ViT S/B/L/H+/7B weights, plus SAT ViT-L/7B.
- Task 4 done: `src/masks.py` → `data/masks/<batch>/<stem>.png`
  (0 bg / 1 marking / 2 hard negative).
  - 1227 masks, 75 MB, 26 s. Overlays in `data/masks/_check/` look correct.
  - All four classes are polygons. `spray_mark` is coarse (rotated) boxes,
    so hard-negative regions include plain asphalt around the spray.
- Task 5, training code written:
  - `src/data.py`: online tiles and the augmentation report's pipeline,
    with ablation levels paper / d4 / affine / photo / full, k crops per
    image, and a centre-index cache in `data/cache/centres`.
  - `src/models.py`: smp + timm models, plus the previous author's
    SmallUNet.
  - `src/metrics.py`: BCE+Dice, Skeleton Recall loss, Gaussian
    sliding-window inference with D4 test-time augmentation, and IoU / P /
    R / F1 / clDice / hard-negative FP, summarised per image, per place and
    pooled.
  - `src/train.py`: bf16 AMP, AdamW, lower LR for the encoder, cosine with
    warmup, validation on whole val images, best.pt by pooled IoU.
  - `src/evaluate.py`: threshold sweep on val only; test needs `--final`;
    reports results with and without the label-issue images.
  - `src/preview_aug.py`, and 15 configs in `configs/`.
- Smoke tests: `a0_prev_smallunet_scratch` (0.3 GB) and `unet_r34`
  (0.8 GB) run end to end.
- **Augmentation preview** (`runs/_preview/`): masks follow the markings
  through the warp and crop. **PlanckianJitter's default range (3000–15000
  K) caused strong orange/blue casts, so it's narrowed to 4500–8500 K.**
  Also noticed: cycle-lane symbols (bicycle, chevrons) seem unannotated
  while the dashes are annotated. Added to the owner's check.
- Smoke-testing the other 13 configs in the background. Logs go to
  `runs/_smoke_logs/`.
- Self-checks: `src/test_metrics.py` passes (metrics, sliding-window
  reassembly, summaries).
- **Bug fixed** in `evaluate.py`: per-image CSV fields when the first image
  has no GT. Added a `--pred-dir` mode for nnU-Net predictions.
- Wrote `src/to_nnunet.py` (server only, ~40 GB), `src/README.md` and
  `docs/SERVER_SETUP.md` (task 8).
- **The background smoke job was stopped by Claude Code because the system
  was critically low on RAM.**
  - Passed: `unet_convnext_t_in22k`, `unet_dinov3_convnext_t` (1.45 GB),
    `unet_dinov3_convnext_b` (3.09 GB). The DINOv3 weights downloaded with
    no licence gate.
  - `upernet_dinov3_convnext_b` was stopped mid-run, and 9 configs are
    untested.
  - Per the stop notice, nothing heavy is restarted automatically. **The
    resume job was deleted**, so the owner decides tasks 6 and 7.
- Disk used so far: venv ≈ 6 GB, masks 75 MB, cache 160 MB, timm/HF weights
  ≈ 1 GB.
- Task 3 done (`src/audit_data.py` → `docs/data_audit.md`):
  - **Width:** median 28 px, p5 8.8 px, only 1 % under 4 px. Markings are
    wide, so the thin-line risk is small and patch-16 ViTs are viable.
  - **New hard negative:** `curb` (L3).
  - **Test** has only 6 `evidence_marker`.
  - **Spot check:** 6 images have clearly missing labels (2 val, 1 test),
    written up in `docs/label_issues.md`.
