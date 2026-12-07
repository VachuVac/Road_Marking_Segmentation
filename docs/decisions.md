# Decisions log

Newest first. One entry per decision.

## YYYY-MM-DD: <decision>
- **Context:**
- **Options considered:**
- **Decision:**
- **Consequences:**

## 2026-12-07: Score the previous author's original U-Net on test (reference only)
- **Context:** The owner asked to run the previous author's own checkpoint
  (`unet.pt`, 4-class SmallUNet base 16, epoch 117) on our test set. It
  was trained on a random by-photo split of the same VDZ photos, so our
  val and test images were probably in its training data. The copy on the
  server was found in a deleted app folder in the recycle bin; it is
  copied to `runs/prev_author_unet_orig/unet.pt` (not committed).
- **Options considered:** skip it (a0 is the fair version of his method);
  run it on test once as a marked reference.
- **Decision:** run it once on test, owner's request. This is an
  exception to "test only for the final 2–3 models". Settings are fixed
  on val: input `/255` (ImageNet normalisation gives near-zero output),
  256 px tiles with 32 px overlap as in his app, marking probability =
  1 − p(background), threshold from the val sweep. Script
  `src/eval_prev_unet.py`.
- **Consequences:** its score is a reference marked "probably trained on
  test images", never a fair comparison. The bar stays a0. Nothing of
  ours is tuned on it.

## 2026-12-06: Finalists for the single test scoring
- **Context:** The best-model phase is done on val (leaderboard in
  `docs/04_evaluation.md`, "Best-model phase (val)"). The owner left the
  finalist choice to the agent ("you decide what is best").
- **Options considered:** the seed-1 pair ensemble (val 0.8495), the
  balanced 4-member ensemble (0.8493), DPT-L seed 1 (0.8458), UperNet-B
  seed 1 (0.8344), all with TTA. Seed noise is up to ~0.01.
- **Decision:** three finalists, each scored once on test with TTA at its
  val-chosen threshold:
  1. `ens_dptl01_upb01` (DPT-L s0+s1 + UperNet-B s0+s1, equal weights),
     thr 0.40: the most accurate option that does not rest on one seed.
     Chosen over the seed-1 pair, which ties it on val and would be picked
     only for being the luckier seed.
  2. `s3_dpt_dinov3_vit_l_t768_seed1`, thr 0.40: the best single model,
     about 4x cheaper than the ensemble.
  3. `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1`, thr 0.45: the
     cheapest strong model, and a second architecture family.
- **Consequences:** no more tuning after the test scores; the test numbers
  are reported as they come, whatever the order. Checkpoints, configs and
  val summaries go to `models/<name>/`.

## 2026-12-02: Copy-paste augmentation (`data.copy_paste`, arm S6): how objects are pasted
- **Context:** The main failure is false positives on look-alikes (spray
  marks, evidence markers, curbs). The augmentation report proposes
  copy-paste of markings and hard negatives (arm S6), with the photometric
  steps after the paste, and warns that pasting at random locations helps
  little.
- **Options considered:** paste anywhere vs on road-like pixels; paste
  after the geometric steps (one more resampling of the paste) vs before;
  cut big objects to fit vs skip them.
- **Decision:** It's opt-in, with a probability per tile (default 0 = off,
  bit-identical to before). 1–3 objects per tile come from the train images
  only, and 60 % of them are look-alikes. The paste goes into the raw window
  **before** D4/Affine and the photometric chain, so the paste and the
  destination share every later transform. Sites are grey (asphalt-like)
  pixels near the tile's own objects. A site whose paste would cover more
  than 1 % destination marking is skipped. Rotation is k·90° ± 15° and
  scale 0.8–1.25, kept within the thin-line rule. Labels travel with the
  pixels: under the paste (alpha ≥ 0.5), the destination label, ignore
  included, is replaced by the source's own 0/1/2/255. Objects too long to
  paste whole are cut to a 320 px window, but only if they are thin
  (≤ 80 px wide). Wide filled regions are left out, and so are components
  over 5 % of the image. One train mask (`batch_07/7FS4-5ZJ2`) is entirely
  look-alike.
- **Consequences:** Many look-alikes are labelled as boxes around the spray
  mark, so they get pasted as rectangles of foreign asphalt with a visible
  seam. Their label is background, and so is the surrounding destination
  pixels' label, so the seam carries no label cue. It's still a domain cue,
  and it is the main reason this has to be judged on val as an ablation.
  Data loading is 10–25 % slower per tile at p 0.5 (single process,
  measured on a busy server).

## 2026-12-02: After phase 1, aim for the best model, not the fairest comparison
- **Context:** Every phase-1 run clears the bar (a0 0.576; the top three
  are at 0.78–0.79 val pooled IoU). The fixed recipe (100 epochs × 4000
  tiles, one LR for all) was there to compare architectures fairly. It
  looks unfair to DINOv3: both DINOv3 encoders fit the training tiles worse
  than a supervised ConvNeXt-T a third their size, which points at the
  shared encoder LR (3e-5). The owner said the fixed recipe was never meant
  as a limit (Q&A 12-02).
- **Options considered:** keep the fixed recipe and report DINOv3 "under
  this recipe"; retune every architecture; tune a short list only.
- **Decision (owner, 12-02):**
  - Selection stays the same: val pooled IoU at the threshold chosen on
    val; test only for the 2–3 finals, once each.
  - Tune a **short list** only. DINOv3 gets a fair chance with its own LR.
  - **Per model:** training length (up to ~3× phase 1), LR (picked by a
    short sweep per model, following the families' published fine-tuning
    practice), crop size (512 vs 768–1024) and scale (1.0 vs 0.5).
  - **Against val overfitting:** gaps < 0.01 are ties; the finals get a
    second seed; EMA weights or checkpoint averaging.
  - An **ensemble** of 2–3 models (plus TTA) is allowed as one finalist,
    next to the best single model.
  - The phase-1 table stays as the same-recipe comparison. Tuned runs go in
    a separate "best model" section of `docs/04_evaluation.md`.
  - No hard date.
- **Consequences:** the two DINOv3 L runs are on hold until the LR check
  is in. The plan's details (short list, sweep grid, order) are still being
  settled with the owner.

## 2026-12-02: nnU-Net v2 runs 250 epochs, not its default 1000
- **Context:** nnU-Net's 2d plan for our photos uses 1024×1536 patches at
  batch 2. Its default schedule (1000 epochs × 250 iterations) would hold
  one of our three GPUs for days, while 8 phase 1 configs are still queued.
- **Options considered:** the default 1000 epochs; `nnUNetTrainer_250epochs`;
  dropping nnU-Net.
- **Decision:** `nnUNetTrainer_250epochs`, 2d, fold 0 (= our train/val), on
  GPU 1. Everything else is nnU-Net's own recipe (augmentation, SGD, poly
  LR, mirroring at prediction). Val is scored with `evaluate.py --pred-dir`
  at argmax, with no threshold sweep.
- **Consequences:** nnU-Net may be under-trained compared with its usual
  results. If it ends near the top on val, a longer schedule (500 or 1000
  epochs) is the obvious phase 3 follow-up. Setup and commands are in
  `F:\nnunet\RUN.md`, outside the repo.

## 2026-12-01: Decoded-image cache for training tiles (55 GB on disk)
- **Context:** the first phase 1 runs were CPU-bound: about 180 s/epoch with
  the GPUs near 0 %, so about 5 h even for `unet_r34`. Each training tile
  decoded the whole 5280×3956 JPEG (~300 ms) and mask PNG (~100 ms) just to
  crop a ~920 px window. OpenCV also used 64 threads in each of the 60
  loader workers.
- **Options considered:** more workers (no spare CPUs); fewer tiles per
  epoch (changes the fixed recipe); a raw decoded cache read with memory
  maps.
- **Decision:** `TrainTiles` keeps raw uint8 copies of train images and
  masks in `data/cache/decoded/` (built at startup, rebuilt when the source
  is newer, as the centres cache is) and crops from memory maps. Loader
  workers run OpenCV with 1 thread. The crops are pixel-identical to the old
  loader (checked with augmentation off, including scale 0.5, k 3 and the
  skeleton). An item takes 42 ms instead of 391 ms. The first three runs
  were restarted on the new loader about 40 min in.
- **Consequences:** about 55 G of disk for the 861 train images (F: had
  409 GB free). Val and test reading in `evaluate.py` is unchanged.
  `data/cache/` can be deleted at any time; it rebuilds itself.

## 2026-12-01: How the experiment plan is run (owner Q&A before phase 1)
- **Context:** Gates are closed and the server is verified. Before any real
  training, the owner answered six questions about running SERVER_SETUP §4.
- **Decision:**
  - **Autonomy:** the agent runs phases 1→2→3 on val end to end, with no
    check-ins. After each run it writes the docs, commits and pushes. It
    **stops before any test scoring**, shows the val leaderboard, and the
    owner approves the 2–3 final models.
  - **GPUs:** use GPUs 1–3, one run each. **GPU 0 stays free at all times.**
    Don't ask about long runtimes. The owner watches the server and stops
    the agent if something is wrong.
  - **One fixed recipe for phase 1:** 100 epochs × 4000 tiles, `aug: full`,
    best checkpoint by val pooled IoU, for every architecture.
    `a0_prev_smallunet_scratch` keeps its own paper recipe (256 px, `paper`
    aug, lr 1e-3), because it stands for the previous author's method.
  - **Batch:** the effective batch is 16 everywhere. Models that don't fit
    16 in 24 GB (at least `dpt_dinov3_vit_l`, possibly
    `unet_dinov3_convnext_l`) use **gradient accumulation**, a new
    `train.accum` (default 1), with `train.batch` staying the *effective*
    batch. The owner left the choice to the agent; accumulation was
    preferred over batch+LR scaling (keeps the comparison fair) and over
    dropping ViT-L.
  - **Roster:** all 15 configs at seed 0, ordered cheap → expensive. Then
    seed 1 for the top 3 and for `a0`. nnU-Net v2 runs as a separate track
    (export ~40 GB; F: had 409 GB free) once a GPU is free.
  - **Bar is a soft goal:** the aim is the best model we can get, not a
    formal "beats a0" test. Report how far above (or how close to) `a0` we
    get.
  - **Orchestration:** one orchestrator session owns the GPU queue
    (launches, watches, chooses what's next). Subagents do bounded side
    work: a post-run agent per finished run (val threshold sweep, results
    table row, experiment README, copy to `models/` if a finalist), and an
    nnU-Net setup agent. **Subagents never touch test, labels or the
    split.**
- **Consequences:** the plan is in [ORCHESTRATION.md](ORCHESTRATION.md).
  `train.py` needs `train.accum` before the large models run.

## 2026-11-18: Academic, non-commercial use only
- **Context:** The research flagged weights and datasets limited to
  non-commercial use (NVIDIA SegFormer, Mask2Former, SkyScapes, UAVid,
  LoveDA) and AGPL code (Ultralytics), because of a possible commercial
  partner.
- **Decision:** This work is academic research with no commercial use.
  Licence is therefore not a model-selection criterion.
- **Remaining obligations:**
  - Cite every model and dataset used.
  - Acknowledge DINOv3 in publications.
  - Accept the gated terms to download DINOv3 and SAM 3.
  - Published fine-tuned weights inherit their base licence (DINOv3 licence;
    NVIDIA non-commercial for SegFormer).
  - Don't publish modified SkyScapes annotations (ND). Share anything
    derived from UAVid or LoveDA under the same licence (SA).
- **Consequences:** SegFormer moves to #3 in the ranking. **Revisit this if
  anyone (e.g. Aurel CZ) wants to use a trained model commercially.**

## 2026-11-30: Pictogram review merged; split kept as of 11-18
- **Context:** The owner finished correcting the pictograms in
  `data/vdz_review/`.
  - `review_project.py merge` took `road_marking` from 13 016 to 13 066.
    68 of the 182 images changed; no other image changed. 129 SAM outlines
    were kept as they were.
  - `data/vdz_review/` was deleted after the check.
  - Regenerating the split with the pictograms counted would have moved 626
    images to other splits.
- **Decision:** keep the 11-18 split, as the owner agreed for the case where
  a new split only reshuffles places. With the new labels it's still
  balanced: 16.5 / 15.9 / 16.3 % of train / val / test images have no
  marking. **The split is frozen.**
- **Consequences:**
  - The `data/vdz/` split folders still match the split.
  - The rejected candidate is kept in `data/splits_candidate_2026-11-30/`;
    `data/splits_2026-11-18/` is an identical backup.
  - The `has_marking` column in `data/splits/scenes.csv` is the 11-18
    version, with 10 images out of date. Nothing reads it for training or
    evaluation. The current value is in the candidate's `scenes.csv`.

## 2026-11-19: Deliverable and what counts as a road marking
- **Context:** The label re-check is done. Painted pictograms are labelled in
  level 2 (`road_sign_pictogram`) as 458 rotated boxes in 180 images, not as
  outlines. About 24 % of their area was already labelled `road_marking`.
- **Decision:**
  - **Objective:** train, and test once, the best model we can. The output is
    **scripts and trained models, not a tool or a paper**, so model size and
    speed are not criteria.
  - **Pictograms count as road marking.** Their outlines come from SAM 3,
    prompted with each box. A box can't be used as a positive label, because
    it contains asphalt. The **owner is responsible for checking them**: they
    get named crops and fix anything wrong in their annotation tool.
  - Build a **separate one-class dataset** (road marking plus pictograms) laid
    out like the batches but grouped by split and scene, so the owner can
    import it into their tool. The split is reviewed and finalised at the end.
  - **How SAM's pictogram outlines are merged** (adapted from the owner's
    thesis rule: when two overlap, keep the one with the higher confidence,
    with no fixed floor):
    - A hand-drawn annotation counts as confidence 1.0.
    - A SAM outline is **dropped** when its IoU with any single hand-drawn
      `road_marking` is ≥ 0.7, **or** when ≥ 70 % of it is already
      `road_marking`. That drops 233 of 456.
    - **No score floor:** every other outline is kept, and the score only
      orders the review.
    - Kept outlines are cut to **paint only** with a per-box Otsu threshold
      on lightness. This removes bare asphalt and coloured surface; BUS
      lines and text stay.
    - Pixels already covered by `road_marking` are removed, so hand-drawn
      polygons are never changed.
    - If the paint step leaves almost nothing (low contrast, e.g. a faded
      symbol), SAM's own outline is kept. **Faded markings are annotated**,
      and existing faded annotations stay.
    - **Red paint:**
      - Red that's part of a symbol (e.g. the red border of a triangle,
        `Batch_38/HKY2-M6D9.jpg`) **is road marking**. The owner draws it by
        hand, because it can't be told apart from a red surface
        automatically.
      - The red surface of a cycle square should preferably not be marking,
        but the model shouldn't be punished for it. It becomes an **ignore
        region** (`data/vdz/ignore_regions.json`, Lab a* ≥ 138 and redder
        than yellow, inside the pictogram outline).
      - Mask value 255 is excluded from the loss and the metrics, and
        `road_marking` overrides it. That code goes in with the working copy.
      - Crops with red are tagged `__red`.
    - Calibration on the 233 duplicates: SAM score ≥ 0.9 matches the
      hand-drawn outline (IoU ≥ 0.75) 96 % of the time, 0.8–0.9 only 54 %.
  - **Three copies** (glossary terms in `CONTEXT.md`):
    1. the **source dataset**, `data/raw`, never edited;
    2. the **curated dataset**: per visit, in the tool's layout, with
       `level1.json` and `level2.json` present but empty and `level3.json`
       holding only `road_marking`. It holds SAM's output, which the owner
       corrects and approves;
    3. the **working copy**, used for training/val/test. It's created only
       after that approval.
  - **Yellow curb paint counts as road marking.** The owner re-annotated
    batches 04 and 23 accordingly.
  - The split is **reviewed again once the pictogram outlines are in the
    masks**, before any real training.
  - **Clustering comparison:** the owner is asking for the OPJAK_VZ3_APP code.
- **Consequences:** Masks change twice: now for the re-annotation, and again
  after the pictogram outlines. Baselines must be trained on the final masks.

## 2026-11-18: Scope and split
- **Context:** The previous paper tested on an orthophoto. Our data is the
  individual drone images, with images mixed randomly across batches.
- **Decision:**
  - Train, validation and test all come from the drone images in `data/raw/`.
    Orthophotos are out of scope.
  - Use three splits.
  - Group the split by scene, rebuilt from EXIF GPS and time, not by batch.
    A scene is photos within 300 m and no more than 3 days apart: one visit,
    recorded for future tasks. The split itself is by **place** (GPS only),
    so all visits to one place stay together. The 5 places visited on
    several dates are forced into train.
- **Consequences:**
  - Our scores can't be compared directly with the paper's.
  - Building scenes from EXIF is a prerequisite for the split.
  - EXIF GPS marks accident locations, which is sensitive data. Keep it local
    and out of anything published.

## 2026-11-18: Freeze previous work
- **Context:** Earlier attempt mixed code, data, outputs and archives in one folder.
- **Decision:** Moved everything as-is to `before_our_work/`. It stays frozen; our work goes in the new structure.
- **Consequences:** `before_our_work/AI_FINAL.exe` still treats its own folder as `AI_ROOT`, so it should still run from there (not tested).
