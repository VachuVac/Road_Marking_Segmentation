# Review of previous work (`before_our_work/`)

Snapshot moved on 2026-11-18. Nothing inside `before_our_work/` was changed.
Sources: `KDE_JSOU_SOUBORY.txt`, `konferencni_popis_modelu_vdz_aktualni.txt`,
`souhrn_testu_vdz_test1_test2_test3.txt`, `old/AI_V2/*.md`, the model metadata
and training logs, and `photo_outputs/test2/FINALNI_VYHODNOCENI_VDZ_1TO1/`.

## 1. What the task was

Segment **VDZ** (*vodorovné dopravní značení*, horizontal road markings) in
large orthophoto and drone images (4k–8k px wide). The output is a binary mask:
VDZ vs background. It is meant for later geometry work (skeletonisation and
vector export).

## 2. What is in the folder

| Path | What it is | Size |
|---|---|---|
| `AI_FINAL.exe` | GUI app that runs the workers. Uses its own folder as `AI_ROOT` | 13 MB |
| `models/unet.pt` (+ `.training.json/.csv`) | The U-Net checkpoint the app uses | 8 MB |
| `tools/unet_worker.py` | U-Net inference **and** training (`train` subcommand) | |
| `tools/sam3_photo_worker.py`, `segearth_photo_worker.py` | SAM 3 / SegEarth-OV3 workers | |
| `tools/sam3_annotator_gui.py` | Annotation tool built on SAM 3 | |
| `scripts/dataset_io.py` | Shared loader for datasets and prompts | |
| `scripts/model_testing/{sam3,segearth_ov3}/` | Prompt sweeps, eval pipelines, vendored SegEarth code and weights | 3.3 GB |
| `photo_outputs/test1..3/` | The three comparison tests (see §5) | 3.8 GB |
| `old/AI_V2/` | Older working folder: training data, caches, all checkpoints, training `.bat/.ps1`, logs | **39 GB** |

Training data (all of it is in `old/AI_V2/training_data/`):

| Dataset | Files | Role |
|---|---:|---|
| `data/batch_01..33` | 1 233 | **Our own annotations.** COCO-like, `annotations/level{1,2,3}.json` plus `project.json`. The `road_marking` class is used as VDZ. Images are 1920–8000 px wide |
| `cache/road_marking_tiles_20260825` | ~14 k | VDZ tiles cut from `data/`. Main training source |
| `cache/vdz_hard_negatives` | ~3.5 k | Background-only tiles: curbs, bright edges, shadows |
| `cache/unet_vdz_binary_tiles_512_shifted` | | 512 px tiles. Train/val/test are **split by source photo** (overlap checked as 0) |
| `whiteroadlines` | 62 k | External set: continuous, dashed and lane-separation lines |
| `roadmark_binary` | 59 k | External set: binary ortho/mask pairs |
| `skyscapes_dense`, `skyscapes_multi_lane` | 38 + 38 | External sets, small |

## 3. Approaches that were tried

1. **U-Net (the main one).** `SmallUNet` is a 4-level encoder/decoder with
   `base=32` and no pretrained encoder. It runs over tiles at threshold 0.45 and
   takes about 4–9 s per image.
2. **SAM 3.** Prompted segmentation at three levels: L1 for surfaces, L2/L3 for
   detail, tiled. Confidence is 0.30. It needs the `hf_sam3` conda env, a
   Hugging Face token and a GPU, and takes about 150–480 s per image.
3. **Mathematical clustering.** Colour and brightness rules, then morphology,
   then DBSCAN. The current article says it lives in `OP_JAK_MATLAB`. The
   earlier draft says `OPJAK_VZ3_APP`, with Python files `ColorCategoryStore.py`,
   `RoadDetector.py`, `vdz_skeleton.py` and `rm_shape_fitting.py`. **That code
   is not in this folder**; only its exports are here.
4. **SegEarth-OV3.** Semantic segmentation of the scene at L1 (road, vegetation,
   etc.). It was judged a poor fit for thin markings and left out of the VDZ
   evaluation.

## 4. U-Net training history

| Checkpoint | Setup | Best validation score | Status |
|---|---|---|---|
| `whiteroadlines_unet.pt` → copied as `models/unet.pt` | 4-class head (continuous/dashed/lane-sep/bg), source `mixed-vdz` (own tiles + RoadMark + WhiteRoadLines), 256 px tiles, AdamW lr 2e-4, epoch 117, resumed several times | mIoU without background **0.801**. Only the `continuous_line` class is ever non-NaN, so this is effectively VDZ IoU on a *mixed* validation set | **In use** |
| `unet_vdz_binary.pt` | Binary head, BCE+Dice, pos_weight 4, 512 px tiles split by photo, 180 min, 33 epochs | VDZ IoU **0.740** | Rejected: looked worse in practice |
| "focused" runs (own tiles + hard negatives, lr 8e-5, 90/180 min) | Resumed from the best checkpoint | None of them beat 0.801. The checkpoint is dated 25.08 15:31, before every focused run | No gain |

The two validation scores **cannot be compared**. They come from different
validation sets and different tile sizes, and only the binary set is known to
be split by photo.

## 5. Evaluation done so far

- **test1–3.** Three images (Rozběřice 8437×1653, MB 8brána 5000×3500,
  Jaroměř 4104×2137). Each method was compared with the **clustering output,
  not with ground truth**. IoU against the clustering output:
  U-Net 0.683 / 0.296 / 0.418, SAM 3 0.648 / 0.429 / 0.471.
- **test2 against a manual reference.** The only real ground truth: hatches
  from `OK1.dxf`, 335 531 px. IoU / F1 per method:
  - clustering **0.661 / 0.796**
  - SAM 3 (road_marking, cleaned) 0.465 / 0.635
  - U-Net **0.292 / 0.452** (the weakest)

The two documents reach different conclusions:
- The test1–3 summary recommends **U-Net + clustering**.
- The test2 ground-truth evaluation says U-Net "is not yet fit to be the
  deciding model" and recommends **clustering + SAM 3**.

Neither conclusion rests on more than one ground-truth image.

The **final submitted paper** (`docs/previous_author/8_FINAL.docx`, written up
in [article_final.md](previous_author/article_final.md)) reports only the
test2 ground-truth numbers. It proposes clustering as the first mask and U-Net
or SAM 3 as a semantic check. Section 8 of that write-up lists where the paper
and the code disagree.

## 6. Problems and risks we inherit

- **Ground truth is a single image.** There is no held-out, hand-annotated
  test set. The previous authors list this as their main gap too.
- **Possible leakage.** `112321_VDBDig_MB_8brana.jpg` (test2) also sits in
  `old/AI_V2/test_data/`. Nobody has checked whether the same scene is in
  `data/`.
- **The active model's validation was split by photo, not by scene, and it
  was never tested on held-out data.** `road_marking_tiles_20260825` was a
  random 82/18 split by photo (seed 13), with no test set. Photos of one
  scene may sit on both sides, so the 0.80 score may be optimistic. Details
  in [02_data.md](02_data.md#splits).
- **Classes don't match.** The model in use was trained with a 4-class head
  for a binary task, and the binary rework never beat it.
- **The model is small and trained from scratch.** No pretrained encoder was
  tried.
- **Clustering code is missing.** It lives in `OP_JAK_MATLAB` /
  `OPJAK_VZ3_APP`, outside this folder, so the strongest method on the ground
  truth cannot be reproduced from here.
- **Paths point to another machine.** Docs, JSON and `.ps1` files hardcode
  `C:\Users\Pavel Vrtal\...`. Workers fall back to `AI_ROOT` or their own
  folder.
- **Code is duplicated.** Versions of the same scripts sit in both
  `scripts/`+`tools/` and `old/AI_V2/scripts|tools/`. The training worker was
  renamed (`whiteroadlines_worker.py` → `unet_worker.py`).

## 7. What is worth reusing

- The own annotations in `data/` (33 batches, three levels) and the
  split-by-photo 512 tile cache with its verifier.
- The hard-negative tiles.
- The DXF-hatch → mask reference pipeline from test2. This is how we can make
  more ground truth.
- The comparison and rendering outputs, and the timing reports.
