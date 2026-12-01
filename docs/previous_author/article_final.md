# Final article: Comparison of Procedural and AI-Based Methods for Road Marking Detection in Orthophoto Images

- **File:** [`8_FINAL.docx`](8_FINAL.docx) (final submitted version, English)
- **Authors:** Tomáš Blodek\* (corresponding author), Pavel Vrtal, Pavel Hájek,
  Zdeněk Svatý. Affiliations: ČVUT FD (Department of Forensic Experts in
  Transportation) and Aurel CZ s.r.o.
- **Funding:** OP JAK, CZ.02.01.01/00/23_021/0009003. The paper must be
  published open access under CC BY.
- **Figures:** [`figures/figure_1..7.png`](figures/). Colours: green = TP,
  magenta = FP, blue = FN.

This file documents the paper and adds notes where it disagrees with the code
in `before_our_work/` (§8). The earlier Czech drafts are
[article_current.md](article_current.md) and [article_v1_AI_V2.md](article_v1_AI_V2.md).

---

## 1. Claim in one paragraph
The paper runs three methods on one hand-annotated orthophoto of a
roundabout: procedural clustering (the authors' earlier method), SAM 3 with a
text prompt, and a locally trained U-Net. Each method's road-marking mask is
compared with the reference pixel by pixel. Clustering scores best
(IoU 0.661), then SAM 3 (0.465), then U-Net (0.292). The U-Net reached
0.801 IoU on its validation set, so the paper reads the drop to 0.292 as
**failure to generalise to a new location**. The paper itself says the result
can't be generalised statistically from one image. Its conclusion is that no
single method wins, and it proposes a combined workflow.

## 2. Context from the authors' earlier work (refs [1]–[3])
- The procedural pipeline goes: region of interest → pick relevant colours →
  binary mask → denoise → morphology → cluster pixels → vector curves.
- It was about **2.15× faster** than manual vectorisation on average, and
  **3.1×** on large intersection scenes.
- Earlier data: drone images at **2 cm/px**, roughly 4.5–18k × 3–10k px,
  covering up to about 350 × 210 m.
- **Vectorisation is out of scope** for this paper. The paper only measures
  how well each method finds the road-marking areas.

## 3. Test data and reference
- **One image:** a roundabout, 5000 × 3500 px, with **82 road-marking
  objects**. This is `112321_VDBDig_MB_8brana.jpg`, "test2" in the old outputs.
- **How the reference was made:** trained annotators drew polygons by hand,
  with no automated help. The old code turned them into a mask from the
  `OK1.dxf` hatches. The mask has **335 531 px**.
- **Annotation rules:**
  - Every visible marking is included, whatever its condition.
  - For worn markings, only the visible paint is annotated.
  - A small occlusion is annotated through as one continuous marking. A gap
    about as wide as the marking itself splits it into separate objects.
  - Unclear cases were settled by the annotation team as a group.
- The paper says a larger dataset will be released in a later publication.

## 4. Methods

### 4.1 Procedural clustering (the baseline)
- **How it works:** colour segmentation against a **predefined library of
  white shades**, then morphology, then clustering by spatial proximity and
  geometric coherence. It is deterministic and uses no training data.
- **Parameters:** the general setup from earlier experiments, **not tuned
  for this image**.
- **Strengths:** reproducible and transparent, and its output feeds directly
  into vectorisation.
- **Weaknesses:** sensitive to parameter choices. It is fooled by bright
  surfaces such as curbs, sidewalks and overexposed areas, and it misses
  shadowed, dirty or worn paint. It needs colour samples and tolerances set
  by hand, and its results may need manual checking.

### 4.2 SAM 3
- **What it is:** a general model that segments whatever a text prompt
  names, with no training on our data.
- **Annotation levels:** L1, L2 and L3 are **object-category levels, not
  resolutions**:
  - L1: large surfaces
  - L2: groups of objects and surface traces
  - L3: individual objects, including road markings
- Road markings were evaluated at **L3** with the prompt
  **"road marking painted line or arrow"**.
- **Resolution:** the app kept the original resolution, but SAM 3 resizes
  images internally. The paper says it used **full-frame processing, with no
  extra resizing or tiling at app level**. §8 shows the run log disagrees.
- **Known failures:** it misses thin or broken markings, merges markings
  with their surroundings, and returns several overlapping masks for one
  object.

### 4.3 U-Net
- **What it is:** a locally trained model that separates road markings from
  background (binary).
- **Training data:** public annotated datasets plus the authors' own
  annotated aerial images.
- **Training setup:** 6 000 training tiles and 1 200 validation tiles, all
  256 × 256 px. Training ran for about **117 epochs**, with best
  **validation IoU 0.801**.
- **Split:** the paper says overlapping crops of the same source image were
  kept out of validation.
- **Inference:** tile by tile at native resolution, producing a probability
  map. A threshold then gives a binary mask. The paper doesn't give the
  threshold value; the code uses 0.45.
- **The paper's own warnings:** the model depends heavily on its training
  data, and augmentation can't replace more real annotations. Train, val and
  test should be split **by source image or location**.

## 5. Evaluation protocol
Every pixel of the 5000 × 3500 image is labelled TP, FP, FN or TN against
the reference. The formulas are images in the docx; written out:

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- IoU = TP / (TP + FP + FN)
- F1 = 2·TP / (2·TP + FP + FN)

The table also gives reference px (TP + FN), predicted px (TP + FP) and
TP px.

## 6. Results (Table 1)

| Method | Precision % | Recall % | IoU | F1 | Ref px | Pred px | TP px | FP px | FN px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clustering | 72.3 | **88.5** | **0.661** | **0.796** | 335 531 | 410 327 | 296 786 | 113 541 | 38 745 |
| SAM 3 | 63.4 | 63.5 | 0.465 | 0.635 | 335 531 | 335 796 | 213 036 | 122 760 | 122 495 |
| U-Net | 45.8 | 44.5 | 0.292 | 0.452 | 335 531 | 326 219 | 149 407 | 176 812 | 186 124 |

I worked out the FP and FN columns from the paper's table.

**Errors seen in the figures:**
- **Clustering (Fig 3):** high recall. Its false positives are on bright
  surfaces, mainly the sidewalk; the paper expects the same on light asphalt.
- **SAM 3 (Fig 5):** errors are balanced between misses and false positives.
  It struggles with narrow and broken markings.
- **U-Net (Fig 7):** misses large parts of the outer ring line and the
  hatched areas. Its false positives sit along road edges and nearby paved
  areas. In the figure, much of that magenta is on the **edge of the
  orthophoto mosaic, next to the white no-data area**. The paper does not
  mention this. My reading is that masking the no-data area would cut a
  noticeable share of the U-Net false positives.

**No runtimes are in the paper.** The old logs give about 9 s per image for
U-Net, about 480 s for SAM 3, and none for clustering.

## 7. Conclusions and future work, as the paper states them
- No method is best overall:
  - clustering: transparent and close to vectorisation
  - SAM 3: general, needs no training
  - U-Net: fast, can be specialised
- **Proposed combined workflow:** clustering produces a fast first mask.
  U-Net or SAM 3 then acts as a semantic check. Pixels where the methods
  agree count as reliable; pixels only clustering found are candidates (thin
  real markings, or bright false positives). This hasn't been tested yet.
- **Planned next steps:**
  - train the U-Net further on a bigger annotated dataset
  - test every method on more, and more varied, locations
  - report how stable results are per location, compute cost, how much
    post-processing each needs, and the quality of the resulting geometry for
    vectorisation
  - build a hand-annotated orthophoto dataset to use as a shared benchmark

## 8. Where the paper and the code disagree
These matter if we reproduce the paper or build on it.

1. **U-Net "binary".** The checkpoint used (`models/unet.pt`) has a
   **4-class head**: continuous line, dashed line, lane separation and
   background. In the `mixed-vdz` training source, every marking was mapped
   to one class, so the task worked as binary. The truly binary model
   (BCE+Dice, 512 px tiles, split by photo, val IoU 0.740) was **rejected**
   and is not the one in the paper.
2. **Which validation set the 0.801 comes from.** The training logs show a
   mixed validation set: up to 1 000 own tiles, 1 000 RoadMark and 700
   WhiteRoadLines. The own-tile cache itself does match the paper:
   `road_marking_tiles_20260825` has 6000 / 1200 tiles, split **by photo**
   (82/18, seed 13). But it was split by photo, not by scene or batch, and
   **there was no test split**: the checkpoint was chosen on the set it was
   scored on. So the 0.801 → 0.292 drop may be partly **optimistic
   validation**, not only poor generalisation (see `docs/02_data.md`).
3. **SAM 3 tiling.** The paper says full-frame with no tiled inference. The
   test2 run log
   (`before_our_work/photo_outputs/test2/sam3/analysis_summary.txt`) says
   `tile_small: enabled`, with **L2 and L3 run tiled** (tile 1024, halo 256).
   Only L1 ran full-frame.
4. **SAM 3 prompt.** The paper's prompt matches the mapping in
   `scripts/model_testing/sam3/run_sam3_eval.py:171`. The prompt file
   `prompts/lvl3/road_marking.txt` holds 7 synonyms. Which of the two the
   photo worker used for test2 hasn't been checked.
5. **SAM 3 output post-processed.** The scored mask is "road_marking
   **clean**", meaning it went through the app's duplicate-removal step
   (~157 s). This isn't the raw SAM 3 output.
6. **Clustering code isn't in the repo.** It lives in
   `OP_JAK_MATLAB` / `OPJAK_VZ3_APP`, so the baseline can't be rerun from
   here.
7. **Was the test image in training?** The test image is in
   `old/AI_V2/test_data/`. Nobody has checked whether the scene is also in
   the training batches.

## 9. Key references (full list in the docx)
- [1] Vrtal et al. 2025, *Transportation Research Procedia* 91. The
  procedural method and the time savings. doi:10.1016/j.trpro.2025.10.039
- [2] Svatý et al. 2025, *ISPRS Annals* X-5/W3. doi:10.5194/isprs-annals-x-5-w3-2025-41-2025
- [3] Svatý et al. 2023, *ISPRS Archives* XLVIII-5/W2. doi:10.5194/isprs-archives-xlviii-5-w2-2023-111-2023
- [8] Carion et al. 2026, *SAM 3: Segment Anything with Concepts*, ICLR 2026
- [10] [11] SegEarth-OV (CVPR 2025) and SegEarth-OV3 (arXiv 2512.08730)
- [13] Liu et al. 2024, fine-tuning comparison of 12 segmentation models for
  aerial lane mapping. Shows pretraining plus domain adaptation matters.
  arXiv 2410.05717
- [14] Jose et al. 2025, segmentation and vectorisation of curbstones (WACVW)
- [15] ACPV-Net 2026, polygonal vectorisation of aerial imagery (CVPR)
- [16]–[20] Datasets: UAVid, iSAID, DOTA, LoveDA, **SkyScapes** (has
  road-marking classes)
- [21] Ronneberger et al. 2015, U-Net
