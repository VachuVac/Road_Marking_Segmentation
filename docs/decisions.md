# Decisions log

Newest first. One entry per decision.

## YYYY-MM-DD: <decision>
- **Context:**
- **Options considered:**
- **Decision:**
- **Consequences:**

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
