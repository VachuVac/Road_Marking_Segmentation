# Data

> **TODO: split the new set into train, validation and test. Not done yet.**
> The rules are under "Splits" below. The test set must be fixed before any
> training run that we report.

## Sources
| Name | Location | Images | Annotation format | Use |
|---|---|---:|---|---|
| **Our set (2026-11-18)** | `data/raw/` | **1227** in 48 batches | COCO-like, see below | train / val / test, **split not decided yet** |
| Previous author's snapshot | `before_our_work/old/AI_V2/training_data/data/` | 1067 in 33 batches | same | not used. All 1067 images are also in `data/raw/`, so ours = theirs + 160 new |
| test2 roundabout + `OK1.dxf` reference | `before_our_work/photo_outputs/test2/manual_reference/` | 1 | binary mask from DXF hatches | baseline from the paper only |
| External sets (WhiteRoadLines, RoadMark-binary, SkyScapes) | `before_our_work/old/AI_V2/training_data/` | ~120 k files | various | undecided |

### Layout of `data/raw/`
`data/raw/` is our copy of the source data. Never edit it.
```
data/raw/<batch>/
  project.json                  images list (id, file_name, width, height, source zip)
  images/*.jpg|png              originals, 1920–8000 px wide
  annotations/level{1,2,3}.json COCO-like, one file per level
  annotations/_pending.json, _unmapped.json   always empty, can be ignored
```
- **Batch names:** `batch_01..35` are lower-case and `Batch_37..57` are
  capitalised. Numbers 14, 22, 27, 36, 42–44, 49 and 50 are missing. Batch 14's
  images are in another batch now: every old image is in the new set.
- **Batch sizes:** up to 50 images for `batch_01..24`, 8–19 for 25–28, and
  exactly 10 for 29 onward.
- **Duplicate folder:** `Batch_52/batch052/` holds the same 10 images as
  `Batch_52/images/` (checked by MD5). Ignore it when loading.

### Class definition
- **Road markings (VDZ) = class `road_marking` in `level3.json`.** It has
  12 745 instances across **1016 of the 1227 images**. Both previous
  pipelines use this definition.
- These are **not** VDZ, but they look similar and make good hard negatives:
  - L2 `spray_mark` (3 132): spray paint left by police at the scene
  - L3 `evidence_marker` (777)
- L1 contains no marking classes.
- **To decide:** edge cases such as worn paint, curbs, white objects off the
  road, and measurement marks.

## Splits

### How the previous work split the data
Both of their splits were **random by photo**. Neither split by batch or by
location.

| Cache | Used by | Method | Train / val / test |
|---|---|---|---|
| `road_marking_tiles_20260825` (256 px) | **the paper's U-Net (`unet.pt`)** | `CocoRoadMarkingDataset` in `before_our_work/tools/unet_worker.py:212`. Key `batch/image_id`, shuffled with seed 13, `val_ratio 0.18` | 82 % / 18 % / **no test split**. Gives 6000 / 1200 tiles, the numbers in the paper |
| `unet_vdz_binary_tiles_512_shifted` (512 px) | the binary U-Net (rejected) | `split_records` in `old/AI_V2/tools/prepare_unet_vdz_binary_tiles.py:95`. Grouped by image path, seed 41 | 638 / 124 / 124 photos. Manifests list each tile's source image |

Notes on what they did:
- **The paper's validation set is our only score for it, and it isn't a test
  set.** No images were held out for testing. The checkpoint was chosen on
  the same 18 % it was scored on.
- **Their split was made on 1067 images.** Rebuilding it with the same seed
  on our 1227 images would give a different split.
- **Photos of one scene can land on both sides of their split.** Images are
  mixed randomly across batches, so photos of the same accident scene are
  spread over several batches. A random per-photo split puts neighbouring
  shots of one scene into both train and validation, which inflates the
  validation score.
- **Their training data and their test image are different kinds of
  picture.** The training data is drone photos. The paper's test image is an
  **orthophoto**. That mismatch likely explains much of the drop from 0.80 to
  0.29. It doesn't affect us: we stay with drone images.

### Our split (to decide)
- [x] **Three splits:** train, validation and test. Research:
      [dataset_splits.md](research/dataset_splits.md).
- [x] **All three splits come from `data/raw/` drone images. No orthophotos.**
- [x] **Split by scene, not batch** (batches are mixed). Script:
      `src/make_splits.py`.
  - **How scenes are found:** a scene is photos within **300 m** of each other
    (EXIF GPS) **and** taken no more than **3 days** apart (EXIF
    `DateTimeOriginal`). Every GPS-tagged image has a date. This gives **62
    scenes**. The count is stable from 50 m to 1 km, so the radius choice
    barely matters.
  - **Scene vs place.** A **scene** is one visit (an event); `scenes.csv`
    column `scene` records it for future tasks. A **place** is GPS only,
    with all visits together, and **the split is done by place**. So every
    visit to a place lands in the same split, and there's no leakage through
    unchanged markings. There are 57 places and 62 scenes.
  - **Places with several visits go to train.** 5 places were photographed
    on different dates, months to years apart (230 images including the
    no-GPS ones, 18.7 %).
  - **GPS and dates stay in memory.** They are never written to disk.
  - **Images without GPS:** 66 images (39 PNG, 27 JPG with stripped EXIF, all
    with markings) can't be assigned to a scene. **They all go to train.**
    If one shows the same place as a test scene, that's leakage; train is
    simply the least risky place to put them.
- [x] **Keep images without markings** in every split. They are the
      false-positive test. The split balances them across train, val and test.
- [x] **Ratios and seed:** target 70/15/15 by image count, seed 2026. The
      script assigns whole places greedily in random order, tries 2000
      orderings, and keeps the best balance of image share and no-marking
      share.

  | Split | Places | Images | % | Without marking |
  |---|---:|---:|---:|---:|
  | train | 35 (incl. the 5 multi-visit places) + 66 images without GPS | 861 | 70.2 | 148 (17.2 %) |
  | val | 7 (sizes 56, 52, 26, 22, 10, 9, 7) | 182 | 14.8 | 32 (17.6 %) |
  | test | 15 | 184 | 15.0 | 31 (16.8 %) |

  Val has only 7 places, so its score will be noisier than test's. That's
  acceptable for choosing checkpoints and thresholds.

  Output in `data/splits/`: `train.txt`, `val.txt` and `test.txt` (one
  `batch/file` per line), `scenes.csv` (image → scene, split, has_marking)
  and `summary.txt`. The script asserts that no image is lost or duplicated
  and that no scene crosses splits.
- [ ] **Test is used once only**, never for picking a checkpoint or a
      threshold.
- [ ] **Spot-check images without markings.** Confirm a few of the 211 truly
      have no markings and weren't just missed by annotators.
- [ ] **Balance:** check how many images have `road_marking` on each side,
      and how many have `spray_mark` or `evidence_marker` as hard negatives.
- [ ] **Store the split** as plain lists under `data/splits/`, e.g.
      `{train,val,test}.txt` with one `batch/file_name` per line, and commit
      them.

## Step-0 audit (2026-11-18), see [data_audit.md](data_audit.md)
- **Marking width** (2·area/perimeter per polygon, a lower bound):
  - median **28 px**
  - p5 **8.8 px**
  - p1 4.0 px
  - only **1 %** below 4 px, and 0.1 % below 2 px

  Val and test are wider still (p5 ≈ 12–13 px).
- **What this changes:**
  - **The thin-line risk is much smaller than assumed.** The ≥ 2 px rule
    holds for p5 markings even at scale 0.8 × downscale 0.5 (8.8 → 3.5 px).
    Only the thinnest 1 % are at risk.
  - **DINOv3 ViT (patch 16) and SegFormer (1/4 output) are viable at native
    resolution.** A 16 px patch spans about 0.6 of a median marking.
  - **Training at reduced resolution is an option.** For example, 0.5×
    gives 512 px tiles covering 1024 px of context, and keeps the median
    marking at about 14 px. **Worth an ablation.**
- **Hard negatives per split** (train / val / test):
  - `curb` (L3): 2398 / 222 / 267. Newly found, and added as a hard
    negative.
  - `spray_mark` (L2): 2317 / 316 / 499
  - `evidence_marker` (L3): 682 / 89 / **6**. Test has too few to report
    this one alone, so report FP over all hard negatives combined.
- **Image sizes:** 1920–8192 px wide. Most common: 5280×3956 (521 images)
  and 4000×3000 (333). Val and test contain no images smaller than 4000 px
  wide; the small ones are in train.

## Ground-truth test set
<!-- How it was made, who checked it, how many images, which hard cases it covers. -->

## Preprocessing / tiling
<!-- Tile size, overlap, resolution (GSD). -->

### Augmentation (planned, to decide)
We will enlarge the training set artificially, using contrast changes,
rotations and similar transforms. Research:
- `docs/research/data_augmentation.md`: for this project. A recommended
  starting set and a 7-arm ablation plan.
- `docs/research/image_augmentation_general.md`: general background.
- **`docs/research/reports/Augmentation combinations and split handling.md`:
  the current recommendation.** It has an ordered 10-step pipeline, the
  combinations to avoid, and an ablation plan. It supersedes the earlier
  note's Affine strength.

Settled rules:
- **Augment online**, on the fly in the data loader. Never write augmented
  copies to disk.
- **Every augmented variant, tile and repeat visit stays in its source
  place's split.** Only train is augmented.
- **Report "dataset size" as images and places**, not "N× augmented".
- **Before training, measure the narrowest marking width in pixels.** The
  minimum scale factors depend on it: width × smallest scale × smallest
  downscale must be ≥ 2 px.

What the previous work used:
- **Paper's U-Net (`unet.pt`):** online random flips, horizontal and
  vertical, p 0.5 each. The crop was shifted by up to ±18 % of a tile around
  each marking. Nothing else. Code: `before_our_work/tools/unet_worker.py:149`
  and `:294`.
- **Rejected binary U-Net:** offline, saved to disk once as part of the tile
  cache:
  - horizontal flip p 0.5, vertical flip p 0.15
  - rotation ±10° with scale 0.96–1.04, p 0.85 (image bilinear, mask nearest)
  - contrast 0.80–1.22 and brightness ±0.08, p 0.8
  - Gaussian blur, kernel 3 or 5, p 0.18
  - Gaussian noise, sigma 0.006–0.018, p 0.18

  Code: `before_our_work/old/AI_V2/tools/prepare_unet_vdz_binary_tiles.py:160`.

**Rule:** augment the training split only, never validation or test.
