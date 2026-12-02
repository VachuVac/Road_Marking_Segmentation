# Project status

**Now (2026-12-02):**
- The work runs on the Windows server (`F:\AI_FINAL`, 4× A5000 24 GB). See
  [SERVER_SETUP.md](SERVER_SETUP.md) §1–2.
- The data is final: the curated dataset `data/vdz/` holds 13 066
  `road_marking`, and the split is frozen.
- **Phase 1 is nearly done.** Every run clears the bar: a0 0.576 val pooled
  IoU, the top three (`unet_convnext_t_in22k`, `segformer_b2`,
  `unetpp_effb5`) are at 0.78–0.79. `segformer_b5` and `dpt_dinov3_vit_b`
  are still training; the DINOv3 L runs are on hold. Results:
  [04_evaluation.md](04_evaluation.md); live queue: the progress log in
  [ORCHESTRATION.md](ORCHESTRATION.md).
- **Next: the best-model phase (owner, 12-02).** It replaces phases 2–3.
  Short list of ~5 models, each with its own tuned LR, crop/scale and
  length, EMA weights, then copy-paste / Skeleton Recall / k=3 / TTA on the
  best, seeds and an ensemble for the finals. Plan:
  [ORCHESTRATION.md](ORCHESTRATION.md); reasons: [decisions.md](decisions.md)
  12-02. Done for it: `train.ema` in `train.py`; a DINOv3 encoder-LR check
  is running; copy-paste is being implemented.
- Test is still untouched; the owner picks the finals from the val
  leaderboard.

This is a one-page summary of what was established from 2026-11-18 on.
Details are in the linked docs, and the reasons for each decision are in
[decisions.md](decisions.md).

## 1. Starting point
- **Previous work is frozen** in `before_our_work/`. Never edit it. Review:
  [00_previous_work_review.md](00_previous_work_review.md).
- **The previous author's published paper** is `8_FINAL.docx`, written up
  in [previous_author/article_final.md](previous_author/article_final.md).
  It reports these IoU scores on one orthophoto: clustering 0.661, SAM 3
  0.465, U-Net 0.292.
- **Why their U-Net's 0.80 is unreliable:**
  - It was trained from scratch, a 4-class model used as binary.
  - The data was split randomly per photo, so photos of one scene sat on
    both sides of the split.
  - There was no test set.
  - The test image was an orthophoto, which differs from the training data.

## 2. Scope
- **Task:** binary segmentation of road markings (VDZ; class `road_marking`
  in `level3.json`) in the **individual drone photos**.
- **Orthophotos are out of scope**, so our numbers aren't directly
  comparable with the paper's.
- **Academic, non-commercial.** Licences are not a selection criterion, but
  citation and attribution obligations still apply (see decisions).

## 3. Data: [02_data.md](02_data.md)
- **Dataset:** `data/raw/`, read-only. 48 batches, **1227 images**, of which
  1016 contain `road_marking` (12 745 instances).
  - It's a superset of the previous author's 1067 images.
  - `Batch_52/batch052/` is a duplicate folder; ignore it.
- **Hard negatives:** `spray_mark` (L2, 3 132 instances) and
  `evidence_marker` (L3, 777).
- **Split:** `data/splits/`, made by `src/make_splits.py`.
  - **By place:** photos within 300 m of each other (EXIF GPS) belong to one
    place, and **all visits to a place stay in one split**.
  - A scene is one visit (within 3 days). Scenes are recorded in
    `scenes.csv` for future tasks.
  - The **5 places visited on several dates go to train.**
  - The **66 images without GPS go to train.**
  - Result: **train 861 / val 182 / test 184** images. The share without
    markings is about 17 % in each split.
  - Batches are randomly mixed, so they are useless as a grouping.
  - GPS is never written to disk.
- **Test is used once, at the end.** Everything is tuned on val.

## 4. Augmentation: [report](research/reports/Augmentation%20combinations%20and%20split%20handling.md)
- **Online** (on the fly in the data loader), **train only**. Never write
  augmented copies to disk.
- **Variants stay with their source:** every variant, tile and visit stays
  in its place's split.
- **Pipeline:**
  - all 8 rotation/flip variants (D4) on every tile
  - **one** Affine warp (p 0.3, scale 0.8–1.25, ±45°); the mask is warped
    linearly and thresholded at 0.5
  - mild brightness, contrast and gamma
  - colour-temperature jitter
  - **one** of downscale, blur or JPEG
  - light noise
- **Not used:** elastic, grayscale, strong hue shifts, Mixup/CutMix,
  RandAugment. Copy-paste comes later, as a separate ablation.
- **Thin-line rule:** narrowest marking width × smallest scale × smallest
  downscale ≥ 2 px. That's why marking width has to be **measured before
  training**.

## 5. Models: [03_models.md](03_models.md), [report](research/reports/Road%20marking%20segmentation%20model%20candidates.md)
Ranking (written for "~60 GB VRAM"; the server turned out to have 4× 24 GB.
Every config fits on one card):
1. DINOv3 encoder + U-Net-style decoder
2. nnU-Net v2 (2D)
3. SegFormer-B5
4. U-Net/U-Net++ with a pretrained ConvNeXt or EfficientNet encoder
5. DINOv3 ViT as-is
6. HRNet-W48
7. UPerNet with Swin-L or ConvNeXt-L
8. EoMT
9. DeepLabV3+
10. SAM (pseudo-labels only)
11. YOLO

Baselines: the previous author's scratch U-Net retrained on our split, and a
U-Net with a pretrained ResNet34. **Main stack:** smp + timm + transformers,
on Python 3.12 + PyTorch.

## 6. Evaluation: [04_evaluation.md](04_evaluation.md)
- **Inference:** whole images, overlapping sliding window.
- **Metrics:** IoU, precision, recall, F1, line continuity (clDice / skeleton
  recall), and false positives on hard negatives, reported **per image and
  per place**.
- Seeds: at least 2–3 for the top candidates.

## 7. Research library: `docs/research/`
- `dataset_splits.md`: three splits, grouped. Its batch premise was later
  corrected.
- `data_augmentation.md`, `image_augmentation_general.md`, and
  `reports/Augmentation combinations and split handling.md`.
- `models/01–03`, `research_notes/`, and
  `reports/Road marking segmentation model candidates.md`.

## 8. Open items
- [x] **Measure marking width in px.** Median 28 px, p5 8.8 px, 1 % under
      4 px. The thin-line risk is small, and DINOv3 ViTs and SegFormer are
      viable at native resolution. See [02_data.md](02_data.md) and
      [data_audit.md](data_audit.md).
- [x] **Spot-check images without markings.** All 211 were checked. **6
      images have clearly unannotated markings (2 val, 1 test)** and 10 are
      unsure. See [label_issues.md](label_issues.md). These need fixing
      before final evaluation. Owner to decide: does yellow curb paint count
      as VDZ?
- [x] **Training environment and code.** `.venv`, `src/`, 15 configs in
      `configs/`, masks in `data/masks/`. 5 configs passed a laptop smoke
      test. See [SERVER_SETUP.md](SERVER_SETUP.md) for the server and the
      experiment plan.
- [x] **Smoke tests: all 15 configs pass** (11-19, see SERVER_SETUP §5).
      DPT + ViT-L needs the server (8.5 GB). The baselines wait for the
      working copy.
- [x] **Owner's re-check of labels**, done 11-19. Yellow curb paint is
      now `road_marking`.
- [x] **Pictograms (11-19):** SAM 3 outlines → `data/vdz/`, the **curated
      dataset**: one class, one folder per visit, batch layout. 203 new
      instances; 233 duplicates of hand-drawn markings dropped; 27 red
      ignore regions. Rules in [decisions.md](decisions.md), terms in
      [../CONTEXT.md](../CONTEXT.md).

- [x] **Working-copy code (11-26):**
  - `masks.py` builds from `data/vdz` plus the raw look-alikes, with 255 =
    ignore.
  - The loss and metrics skip 255, and nnU-Net gets an ignore label.
  - Images are read from `data/vdz`.
  - `make_splits.py` counts "has marking" from `data/vdz`.
  - Self-checks pass, and a smoke run trains with ignore regions.
- [x] **Owner gates (11-30):** pictogram review merged (13 066
      `road_marking`), `data/vdz_review/` deleted, split kept as of 11-18
      and frozen. Masks rebuilt.
- [x] **Move to the server (12-01):**
  - Two zips, verified and unpacked.
  - `setup_server.bat` passes all 7 steps.
  - The code is synced through the private GitHub repo.
  - Agent instructions are in [../CLAUDE.md](../CLAUDE.md).
- [x] **Server readiness check (12-01, end of day).** The laptop is retired,
      and all work continues on the server. Verified:
  - **Gates closed:** `merge_log.csv` exists, `data/vdz_review/` is gone,
    and the split is frozen.
  - **Data:** 1227 images in `data/vdz` and 1227 mask PNGs.
  - **Environment:** `.venv` has torch 2.11.0+cu128 with CUDA and sees 4
    GPUs; `test_metrics.py` prints 4× ok. The server has 64 CPUs.
  - **Git:** `F:\AI_FINAL` tracks `origin/main`, and pushing works.
  - **Hugging Face:** the expired token was replaced with a new **Read**
    token named `AI_FINAL`. `hf auth whoami` works, and the `config.json`
    files of all 5 DINOv3 encoders (gated) and ConvNeXt-T in22k download.
  - **Next:** start phase 1 with `a0_prev_smallunet_scratch` on GPU 1.
- [ ] **For later: the clustering code** (OPJAK_VZ3_APP). The owner will
      ask Pavel Vrtal in person. The message and what to do with the code
      are in [clustering_code_request.md](clustering_code_request.md).
