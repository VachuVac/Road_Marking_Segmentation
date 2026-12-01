# Augmentation pipelines for thin-structure and aerial segmentation, and limits for thin, colour-defined targets

Scope: full augmentation pipelines from winning or published thin-structure and aerial segmentation work, checked against the starting set in `docs/research/data_augmentation.md` (D4; Affine scale 0.75–1.33, ±45°; mild brightness/contrast/gamma; slight hue; one of Downscale/Blur/JPEG; light noise). Researched 2026-11-18.

Source quality: **[code]** means I read the winner's or library's own source. **[paper]** means primary paper text. **[2nd-hand]** means an aggregator, a search snippet or a non-winner write-up. Treat 2nd-hand items as leads, not facts.

## 1. Full pipelines used in practice, and their strengths

### Takeaway
Real winning or reference pipelines for thin and aerial structures are **simpler and milder in geometry than our starting set, but often stronger in colour**. The road winners (SpaceNet 3, DeepGlobe) used D4-style flips, small scale changes (±10 %), rotation of 0–30°, and quite strong HSV jitter. nnU-Net uses rare (p 0.2) but large rotation and scaling (0.7–1.4), plus a low-resolution simulation and gamma, and no hue or colour transform at all. The aerial lane-marking papers used only flips and crops.

### Cited Findings

**DeepGlobe 2018 road extraction, 1st place (D-LinkNet), [code]** — [data.py](https://raw.githubusercontent.com/zlckanata/DeepGlobe-Road-Extraction-Challenge/master/data.py)
- `randomHueSaturationValue(hue_shift_limit=(-30, 30), sat_shift_limit=(-5, 5), val_shift_limit=(-15, 15))`, applied with probability u = 0.5.
- `randomShiftScaleRotate(shift_limit=(-0.1, 0.1), scale_limit=(-0.1, 0.1), aspect_limit=(-0.1, 0.1), rotate_limit=(-0, 0))`: **no free rotation**, scale 0.9–1.1, aspect 0.9–1.1, border filled with zeros.
- Horizontal flip p 0.5, vertical flip p 0.5, `np.rot90` p 0.5: together these give D4.
- The mask is divided by 255 and thresholded: `mask[mask>=0.5] = 1`, `mask[mask<=0.5] = 0`. The ≥0.5 line runs first and the ≤0.5 line second, so pixels at exactly 0.5 end up 0.
- Order: HSV → shift/scale → hflip → vflip → rot90 → normalise (`img*3.2/255 - 1.6`).

**SpaceNet 3 roads, 1st place ("albu", A. Buslaev), [code]** — [transforms.py](https://github.com/SpaceNetChallenge/RoadDetector/blob/master/albu-solution/src/augmentations/transforms.py), [functional.py](https://github.com/SpaceNetChallenge/RoadDetector/blob/master/albu-solution/src/augmentations/functional.py), [train_eval.py](https://github.com/SpaceNetChallenge/RoadDetector/blob/master/albu-solution/src/train_eval.py), [README](https://github.com/SpaceNetChallenge/RoadDetector/tree/master/albu-solution)
- The pipeline actually used is `get_flips_colors_augmentation()`:
  ```python
  Compose([
      RandomFlip(0.5),          # flipCode = random.randint(-1, 1): h, v or both
      Transpose(0.5),
      RandomShiftScaleRotate(shift_limit=0.0625, scale_limit=0.10, rotate_limit=30, prob=.75),
      Jitter_HSV()              # defaults: hue (-20, 20), sat (-35, 35), val (-35, 35), prob=0.5
  ])
  ```
- `shift_scale_rotate` warps with `cv2.warpPerspective(..., flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)`. There is no nearest-neighbour flag in that function.
- The shift is drawn as `round(random.uniform(-self.shift_limit, self.shift_limit))` with shift_limit = 0.0625. Rounding a value in ±0.0625 always gives 0, so **the shift is effectively disabled**.
- The README reports training on 512 × 512 crops, batch size 11, 30 epochs, and RGB normalised per city with the mean min/max over training tiles. Test-time evaluation used `flips=3` (TTA) and a 22 px border.

**nnU-Net v2 default 2D training augmentation, [code]** — [nnUNetTrainer.py](https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py), [batchgeneratorsv2 spatial.py](https://raw.githubusercontent.com/MIC-DKFZ/batchgeneratorsv2/master/batchgeneratorsv2/transforms/spatial/spatial.py)

| Transform | p | Range |
|---|---|---|
| Rotation (in `SpatialTransform`) | 0.2 | ±180° (±15° only if the patch aspect ratio is > 1.5) |
| Scaling | 0.2 | (0.7, 1.4), synchronised across axes |
| Elastic deformation | 0 | off |
| GaussianNoise | 0.1 | variance (0, 0.1) |
| GaussianBlur | 0.2 | σ (0.5, 1.0), p_per_channel 0.5 |
| MultiplicativeBrightness | 0.15 | (0.75, 1.25) |
| Contrast | 0.15 | (0.75, 1.25), preserve_range |
| SimulateLowResolution | 0.25 | scale (0.5, 1.0), p_per_channel 0.5 |
| Gamma, inverted image | 0.1 | (0.7, 1.5), retain stats |
| Gamma | 0.3 | (0.7, 1.5), retain stats |
| Mirror | always | axes (0, 1) |

- There are no hue, saturation or colour transforms. nnU-Net treats channels as intensity channels.
- In batchgeneratorsv2 `SpatialTransform` the segmentation default is `mode_seg='bilinear'`. Each label's indicator is scaled ×1000 and resampled with `grid_sample`. In the two-label (binary) case the label is set where the interpolated value is ≥ or > half, which is **a soft warp followed by a 0.5 threshold**. With `mode_seg='nearest'` it uses `_grid_sample_nearest_label` instead.
- The 2D initial patch is enlarged with `get_patch_size` for rotation and scale (0.85, 1.25) before the spatial transform is applied, so rotations do not create empty corners.

**Severstal steel defects (thin, elongated defects), not the winner, [code/README, 2nd-hand for "winner" status]** — [khornlund README](https://github.com/khornlund/severstal-steel-defect-detection)
- The author's best private LB was 0.91023, against 0.90883 for the winning submission. His chosen submission ranked lower, so he did not win. The pipeline:
  ```python
  Compose([
      OneOf([CropNonEmptyMaskIfExists(h, w), RandomCrop(h, w)], p=1),
      OneOf([CLAHE(p=0.5), GaussianBlur(3, p=0.3), IAASharpen(alpha=(0.2, 0.3), p=0.3)], p=1),
      Flip(p=0.5),
      Normalize(mean=[0.3439], std=[0.0383]), ToTensor()])
  ```
- He wrote: "I found these augs worked better than simple crops/flips and stuck with them." There was no rotation or scaling.

**SenNet + HOA (vessels), 1st place, [2nd-hand]** — [zenn.dev roundup](https://zenn.dev/yume_neko/articles/5bc998cfd8cd05)
- The roundup reports a 3D rotation augmentation: the volume is rotated about a random axis and 2D slices are cut along it. In the team's ablation this alone raised the private score from 0.682 to 0.835. A Surface-Dice-based loss gave about +0.148. It cites Kaggle discussion 475260, which I could not read directly.

**Aerial lane markings, [paper]**
- Liu et al. 2024 (SkyScapes → Waterloo), Sec. IV-A: "Original images were flipped and cropped for data augmentation." No crop size, rotation, scale or colour transform is given. The GSD is 13 cm/px (SkyScapes) and 12 cm/px (Waterloo). There is no resampling and no statement on thin markings — [arXiv 2410.05717](https://arxiv.org/html/2410.05717)
- SkyScapes (Azimi 2019) uses horizontal and vertical flips on 512 × 512 crops, per the earlier note's reading — [ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Azimi_SkyScapes__Fine-Grained_Semantic_Understanding_of_Aerial_Scenes_ICCV_2019_paper.html) (not re-read here).

**Crack segmentation (OmniCrack30k), [paper abstract, details 2nd-hand]**
- nnU-Net "achieves a mean clIoU4px of 64%", outperforming all other approaches "by at least 10% points". The benchmark has 30k samples from over 20 datasets — [CVPRW 2024 abstract](https://openaccess.thecvf.com/content/CVPR2024W/VAND/html/Benz_OmniCrack30k_A_Benchmark_for_Crack_Segmentation_and_the_Reasonable_Effectiveness_CVPRW_2024_paper.html). The best crack model on this benchmark is therefore trained with nnU-Net's default augmentation (table above). The PDF returned 403, so I could not verify any augmentation ablation in it. A summary says TTA and ensembling were effective and that removing the TopoDS subset gave about +3 points — [emergentmind, 2nd-hand](https://www.emergentmind.com/topics/omnicrack30k-dataset).

**Retinal vessels, [paper]**
- Uysal et al. (DRIVE, "20 train and 20 test images") built their pipeline step by step: (1) rotation + flip; (2) shift, zoom and crop, added because of "the lack of performance in thin vessels"; (3) white noise + elastic; (4) gamma; (5) blur, dropout, histogram equalisation and distortion. The final result was AUC 0.9855, accuracy 0.9712, Dice 0.8255. **No per-step numbers are reported**, and no parameter ranges beyond noise ε ≥ 1 — [arXiv 2105.09365](https://ar5iv.labs.arxiv.org/html/2105.09365)
- BTS-DSN used rotation, flipping and scaling, expanding DRIVE, CHASE_DB1 and STARE ×13, ×16 and ×40. It notes "a fine retinal vessel is merely one pixel wide and too thin to respond in high layers" — [arXiv 1803.03963](https://arxiv.org/pdf/1803.03963) (search-snippet level).

### Inferences
- Compared with the winners, our starting set's **geometry is stronger** (±45° on top of D4 at p 0.5, scale 0.75–1.33) than SpaceNet 3 (±30°, ±10 %) and DeepGlobe (0°, ±10 %). It is in the same range as nnU-Net (scale 0.7–1.4, any angle), but nnU-Net applies it at only p 0.2 each. A reasonable middle ground is to keep D4 at p 1, and to use Affine at p ≈ 0.3 with scale about 0.8–1.25.
- Our **colour jitter is milder** than both road winners. On OpenCV uint8 HSV (H in 0–179), DeepGlobe's hue ±30 is about ±60°, and SpaceNet's ±20 is about ±40° with sat and val ±35. This is my reading of OpenCV's convention, not stated by the authors. Those targets were roads (grey and brown asphalt against vegetation), where hue is not the class cue. For yellow paint, the strong hue shifts in these road pipelines should **not** be copied (see Section 3).
- Our degradation group (Downscale/Blur/JPEG at p 0.25) is close to nnU-Net's SimulateLowResolution (p 0.25, 0.5–1.0) and Blur (p 0.2, σ 0.5–1.0), so it is in line with practice.

### Gaps
- I did not find primary write-ups with augmentation code for the winners of **Airbus Ship Detection** or **Understanding Clouds**. The search returned nothing usable within the tool budget.
- I could not read the SenNet 1st-place write-up first-hand, nor the OmniCrack30k PDF (HTTP 403).
- I did not check whether the albu `DualTransform` routes the mask through the same `INTER_LINEAR` warp as the image. The base class was not inspected.

## 2. Thin structures under combined transforms

### Takeaway
nnU-Net resamples binary masks with a bilinear warp of the label indicator followed by a 0.5 threshold, which matches the earlier note's "linear + threshold at 128". Retinal-vessel work reports that thin structures are the first thing lost when resolution drops, mainly as lost recall and connectivity. I found **no published minimum-pixel-width rule**. That limit has to come from our own arithmetic on the chained scale factors.

### Cited Findings
- batchgeneratorsv2 `SpatialTransform` defaults to `mode_seg='bilinear'` with a per-label threshold at half the scaled value. Its docstring says an older `interpolated >= 0.5` rule was replaced because, with three or more labels, it could leave voxels unwritten. A binary mask still uses a 0.5 threshold — [spatial.py](https://raw.githubusercontent.com/MIC-DKFZ/batchgeneratorsv2/master/batchgeneratorsv2/transforms/spatial/spatial.py)
- D-LinkNet thresholds the warped mask at 0.5 after dividing by 255 — [data.py](https://raw.githubusercontent.com/zlckanata/DeepGlobe-Road-Extraction-Challenge/master/data.py). The SpaceNet 3 winner's warp function uses `INTER_LINEAR` throughout — [functional.py](https://github.com/SpaceNetChallenge/RoadDetector/blob/master/albu-solution/src/augmentations/functional.py).
- Albumentations, torchvision v2 and kornia default to nearest for masks. Albumentations allows `mask_interpolation` — as compiled in the earlier note, [data_augmentation.md §2.1](../../data_augmentation.md).
- A retinal-vessel resolution study (master's thesis, VU Lithuania) reports that "Recall is identified as the primary metric impacted by resolution reduction, indicating loss of vessel connectivity rather than boundary distortion". It also reports that "linear interpolation methods (bilinear, bicubic and distance transform) best preserve vessel structural information during mask downscaling" — [epublications.vu.lt](https://epublications.vu.lt/object/elaba:277679122/277679122.pdf). **2nd-hand:** search snippet only, because the PDF is over 10 MB and I could not fetch it, so the numbers are not verified.
- Thin vessels are "one of the hardest regions to segment" and most errors occur there. Uysal et al. added shift, zoom and crop specifically for thin vessels — [arXiv 2105.09365](https://ar5iv.labs.arxiv.org/html/2105.09365)
- CoLeTra deliberately **breaks** thin structures in the input image as an augmentation, to teach the network to bridge gaps, and reports better topology for vessels and axons — [arXiv 2503.05541](https://arxiv.org/html/2503.05541v1). This is evidence that breaks in the *image* can be useful when the *label* stays connected. Breaks in the *label* are the harmful case.
- A 2026 polygon-augmentation paper says that transforming polygon vertices directly "can break connectivity when vertices are clipped by the image boundary". It therefore applies geometric transforms in mask space and then repairs connectivity — [arXiv 2603.14764](https://arxiv.org/pdf/2603.14764.pdf) (search-snippet level).
- Liu et al. (aerial lane markings) report no resampling and no line-width statement — [arXiv 2410.05717](https://arxiv.org/html/2410.05717)

### Inferences
- **Mask resampling:** use a soft warp and threshold at 0.5 (or 128 on 0/255) for every non-D4 geometric transform. This is what nnU-Net does by default. Nearest-neighbour on a 1–2 px diagonal line gives staircase gaps. Linear + 0.5 also has a failure mode: a 1 px line scaled below about 1.0 drops under 0.5 coverage and **vanishes**. Where markings are 1–2 px, a threshold of about 0.3–0.4, or rasterising the polygons after the transform, keeps them. This is my reasoning; I found no ablation of it.
- **Chained shrink:** the factors multiply. In the starting set, a 3 px marking at Affine scale 0.75 becomes about 2.25 px. A Downscale of 0.5 then brings it to about 1.1 px at the low resolution, before it is upsampled back. Blur σ 1.0 on top spreads that over about 3 px at low contrast. nnU-Net's worst case is similar: scale 1.4 is a zoom-out, so ×0.71, then SimLowRes ×0.5, giving ×0.36 overall. **Proposed rule (inference):** keep `marking_width_px × affine_scale × downscale_factor ≥ 2`, and never apply blur and downscale together (keep them in one `OneOf`, as the starting set already does). Measure the narrowest annotated markings first. If they are 3–4 px, cap Affine zoom-out at 0.85 or exclude Downscale on tiles that contain such markings.
- **Rotation:** non-90° rotation is the main source of jagged or broken thin masks, and D4 has no such issue. Since nnU-Net applies rotation at only p 0.2, a lower p for the ±45° Affine (about 0.3) is defensible.

### Gaps
- I found no paper that directly ablates nearest vs. linear+threshold mask interpolation for thin-structure augmentation, and no published "minimum 2 px" rule.
- No vessel, crack or road paper I found quantifies label loss under combined rotation + scale + blur + downscale.
- I tried a quick OpenCV simulation, but no Python with `cv2` was available, so it was not run.

## 3. Colour-defined targets

### Takeaway
There is no remote-sensing ablation that isolates hue or saturation jitter for colour-defined thin classes. The road winners used strong HSV jitter, but on targets where hue is not the cue, and nnU-Net uses no colour transform at all. For white or yellow paint, brightness, contrast and gamma are well supported; hue should stay small. Protecting hard negatives is not documented anywhere and needs our own ablation.

### Cited Findings
- DeepGlobe winner: hue ±30, sat ±5, val ±15 at p 0.5 — [data.py](https://raw.githubusercontent.com/zlckanata/DeepGlobe-Road-Extraction-Challenge/master/data.py). SpaceNet 3 winner: hue ±20, sat ±35, val ±35 at p 0.5 — [transforms.py](https://github.com/SpaceNetChallenge/RoadDetector/blob/master/albu-solution/src/augmentations/transforms.py). These are the only aerial road pipelines I found with explicit colour jitter, and neither includes an ablation of it.
- nnU-Net uses only intensity transforms: multiplicative brightness 0.75–1.25, contrast 0.75–1.25, gamma 0.7–1.5 (plus an inverted variant), noise and blur — [nnUNetTrainer.py](https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
- The Severstal near-winner used CLAHE, blur and sharpen instead of colour jitter (greyscale data) — [README](https://github.com/khornlund/severstal-steel-defect-detection). For retinal vessels, Owler & Rockett found CLAHE preprocessing had a larger positive effect than augmentation — [White Rose eprint](https://eprints.whiterose.ac.uk/179382/1/OwlerRockett-final.pdf) (search-snippet level). Sun et al. propose gamma correction plus a "channel-wise random vessel augmentation" — [arXiv 2007.15883](https://arxiv.org/pdf/2007.15883) (snippet level).
- Albumentations: "If color *is* the primary task signal, these transforms corrupt the label". Planckian jitter keeps colour discrimination — via [data_augmentation.md §2.2](../../data_augmentation.md) (not re-fetched).

### Inferences
- **Safe:** brightness, contrast and gamma at about nnU-Net strength (×0.75–1.25, γ 0.7–1.5). They keep the ordering "paint brighter than asphalt" and cover shadow and wear. An *inverted*-gamma transform (nnU-Net p 0.1) would turn white paint dark. It works for MRI, but **do not port it** to RGB paint.
- **Unsafe or limited:** hue shifts large enough to move yellow towards orange, green or white. DeepGlobe's about ±60° would do that. Keep hue at ±5 to 10 OpenCV units or fewer, or use Planckian jitter. Strong *negative* saturation shifts move yellow paint towards white or grey. That is still a marking, so the label is not corrupted, but it removes a cue. Strong *positive* saturation and value shifts can push white concrete and white spray paint further towards the "marking" look.
- **Hard negatives:** no source documents a "protect the hard negatives" policy. **Recommendation:** do not exclude them from photometric augmentation. If they are never brightened, the model learns a shortcut from the augmentation statistics. Instead, make sure hard-negative tiles get the same augmentation distribution and are over-sampled. Ablate this through false positives on `spray_mark` and curb tiles.

### Gaps
- I found no remote-sensing study that measures the effect of hue or saturation jitter on colour-defined classes such as lane paint.
- I found no study on protecting hard negatives from augmentations.

## 4. Copy-paste for thin structures

### Takeaway
There is no direct study of copy-paste for marking or crack segmentation. The closest evidence says naive random-location cut-and-paste of road damage works poorly, and that context (on the road) and perspective must be respected. Synthetic crack generation (GAN, diffusion, procedural) is widespread and reports gains, but mostly in lower-tier venues.

### Cited Findings
- Siripathitti, Forest and Fink (ESREL 2024 extended abstract): standard cut-and-paste at a "random location onto the target image ... has demonstrated limited effectiveness for road damage detection". It "overlooks the location of the road" and "disregards the difference in perspective", producing "unrealistic augmented images". They propose content-aware and perspective-aware pasting. The abstract gives no numbers — [arXiv 2406.18586](https://arxiv.org/abs/2406.18586)
- Ghiasi et al.: blending made no difference to copy-paste for COCO instance segmentation — via [data_augmentation.md §2.4](../../data_augmentation.md). That is natural-image instances, not thin paint.
- Synthetic crack generation (all search-snippet level, not verified): Syncrack (2022), a procedural tool for synthetic pavement and concrete cracks with exact pixel labels — [scitepress](https://www.scitepress.org/Papers/2022/108373/108373.pdf); a semantic diffusion model that generates crack images from masks (Results in Engineering, Sep 2024) — [DOAJ](https://doaj.org/article/fe368c2e8bb0435abb56ecd66d3b367e); a 2025 study where adding synthetic images "up to 2000%" of dataset size reached IoU 0.92 — [TU Wien repositum](https://repositum.tuwien.at/bitstream/20.500.12708/219307/1/Talaghat-2025-Improving%20pavement%20distress%20segmentation%20with%20diffusion-bas...-vor.pdf).

### Inferences
- **Constraints for marking copy-paste:** paste only onto asphalt pixels of another tile, which needs an asphalt mask or at least "not on vegetation or roofs". Match the scale (similar GSD), and match brightness to the target region, for example by scaling the pasted paint's V channel by the ratio of the local asphalt mean. A thin-paint paste with a hard edge leaves a visible seam that the model can learn as a shortcut, so feather 1–2 px. In Ghiasi's result blending did not matter, but those were large objects.
- **Hard-negative paste** (spray paint and white concrete with mask 0) carries the same shortcut risk. It is still the most direct way to attack the known false positives, but it should be its own ablation arm.

### Gaps
- I found no peer-reviewed copy-paste or synthetic study for **road markings** specifically, and none that quantifies the effect of lighting mismatch.

## 5. Is there an upper bound? One-by-one ablations

### Takeaway
I found no thin-structure or aerial ablation that adds transforms one at a time *with numbers* and shows a plateau or harm. The practical signal is that winners kept pipelines short (3–5 transforms). Where an ablation exists, the gain came from one domain-matched transform, not from adding many.

### Cited Findings
- Uysal et al. added transforms step by step on 20 DRIVE images, but report **no per-step metrics** and no negative result, despite exploring "excessive" augmentation — [arXiv 2105.09365](https://ar5iv.labs.arxiv.org/html/2105.09365)
- The SenNet 1st place gained 0.682 → 0.835 private from a single domain-matched geometric transform, 3D random-axis rotation — [zenn.dev, 2nd-hand](https://zenn.dev/yume_neko/articles/5bc998cfd8cd05)
- Severstal (near-winner): "worked better than simple crops/flips", with no numbers; he could not explore more because training was slow — [README](https://github.com/khornlund/severstal-steel-defect-detection)
- Winning pipelines are short. SpaceNet 3 had 4 transforms (flip, transpose, shift-scale-rotate, HSV) — [train_eval.py](https://github.com/SpaceNetChallenge/RoadDetector/blob/master/albu-solution/src/train_eval.py). DeepGlobe had 5 (HSV, shift-scale, hflip, vflip, rot90) — [data.py](https://raw.githubusercontent.com/zlckanata/DeepGlobe-Road-Extraction-Challenge/master/data.py). nnU-Net uses about 9, but most at p 0.1–0.3 — [nnUNetTrainer.py](https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py).
- Aerial LaneNet: flips added only +1.8 mIoU on 20 images, less than fine-tuning or a weighted loss gave — via [data_augmentation.md §2.7](../../data_augmentation.md).

### Inferences
- With about 860 training images (many 512 px tiles each), the expected marginal gain beyond D4 + mild scale + brightness/contrast/gamma is small. Each additional transform should earn its place in the A0–A5 ablation plan already in `data_augmentation.md`.
- To limit the *total* distortion on thin markings, use low per-transform p, as nnU-Net does, rather than many transforms at p 0.5.

### Gaps
- I found no published plateau or "too much augmentation" curve for thin or aerial segmentation at about 1k images.
- I found no per-transform ablation for crack, vessel or road segmentation with numbers in a primary source.
