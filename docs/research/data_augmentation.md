# Data augmentation for binary road-marking segmentation

Research note for the "augmentations" item under "Preprocessing / tiling" in `docs/02_data.md`.
Written 2026-11-18. Every claim is cited [n]; sources are listed at the end. Text marked
**Recommendation** is our own reasoning, not a sourced fact.

> **Correction (2026-11-18).** Orthophotos are out of scope. We train,
> validate and test on the individual drone images only. Treat the advice on
> the drone-photo-to-orthophoto gap (GSD resampling, white no-data borders,
> orthophoto test tiles) as not applicable. The rest of the note stands.

## 1. Answer

**Recommendation.** Augment online, per sample, on the training split only. Start from this set:

| Step | Transform | p | Range | Why |
|---|---|---|---|---|
| 1 | Marking-centred crop with ±18 % shift, plus random and hard-negative crops (`spray_mark`, `evidence_marker`, curbs) | always | as now | sampling, not augmentation; keep it |
| 2 | `SquareSymmetry` (D4: 4 rotations × flip) | 1.0 | 8 elements | nadir images have no "up"; exact, no resampling [6][9] |
| 3 | `Affine` | 0.5 | scale 0.75–1.33, rotate ±45°, reflect border, same border for mask | GSD gap and in-between angles [18][6] |
| 4 | `RandomBrightnessContrast` | 0.5 | ±0.15 / ±0.15 | lighting [2][26] |
| 5 | `RandomGamma` | 0.3 | 85–115 | exposure |
| 6 | `PlanckianJitter` **or** `HueSaturationValue` (hue ±5, sat ±15, val ±10) | 0.2 | mild | colour-temperature change that keeps yellow yellow [28] |
| 7 | One of `Downscale` (0.5–0.9) / `GaussianBlur` (σ 0.3–1.0) / `ImageCompression` (q 60–95) | 0.25 | | resampling and compression of orthophotos [6] |
| 8 | `GaussNoise` | 0.15 | std 0.005–0.02 | sensor noise (same as before) |

- **Keep mild or leave out at first:** strong hue shift, `ToGray`, `ChannelShuffle` and
  `ChannelDropout` (they remove the white/yellow cue [6]), elastic and grid distortion
  (markings are rigid and straight), `Perspective`, `CLAHE`, fog, CutMix, mixup and GAN or
  diffusion data.
- **Next step once the baseline exists:** copy-paste of marking instances and of hard
  negatives. This has the strongest evidence of the "advanced" methods for small data [18].
- **Never** augment validation or test data. Use D4 flip TTA at inference only if it wins on val.

## 2. Findings

### 2.1 Geometric augmentation

- **Label safety depends on the domain.** Rotations and flips are safe for cat vs dog but not
  for 6 vs 9 [2, p. 7]. The test is "would a human annotator give the same label to the
  transformed image?" [6]. A road marking stays a road marking under any flip or rotation of a
  top-down view. The one thing that changes is the direction of an arrow, and for a binary
  marking/background mask that does not matter. **Recommendation:** all of D4 is label-safe here.
- **Aerial imagery has no canonical up.** Albumentations recommends `SquareSymmetry` for
  "Aerial/satellite imagery (no canonical "up")". Its 8 operations are exact, with no
  interpolation, unlike arbitrary-angle rotation [6][9]. The aerial lane-marking papers we found
  use only flips: horizontal and vertical flips on 512 × 512 crops (SkyScapes, Sec. 5) [23],
  "random flipping patches" (Aerial LaneNet, experiments) [24], and "flipped and cropped" (Liu et al.,
  Sec. IV-A) [25]. None of them tests arbitrary rotation.
- **Arbitrary angles.** Real roads appear at every angle, so rotations between the D4 steps add
  realistic variety. They cost a resampling of the image and the mask, and they create empty
  corners. The safety of rotation "is heavily determined by the rotation degree parameter" [2, p. 8].
  With D4 already in the pipeline, ±45° covers the whole circle.
- **Scale and crop.** Ghiasi et al. call scale jittering "a powerful data augmentation". The
  standard range is 0.8–1.25; their large range of 0.1–2.0 helped more on COCO [18, Sec. 3, Fig. 3].
  Aggressive crops can remove small objects entirely, and zooming out can shrink them below
  what the model can see [6].
- **Elastic deformation.** U-Net used it for tissue, where "deformation used to be the most
  common variation" [1, Sec. 1]. Painted markings do not deform. **Recommendation:** leave it out.
  An exception is the label-only variant: NSegment applies elastic transforms only to the
  labels, to model annotation noise in remote-sensing masks, and reports gains (GRSL) [31].
  That could be an ablation later.
- **Perspective.** The training photos are roughly nadir and the orthophotos are fully
  rectified. **Recommendation:** perspective warps move the training data away from the
  deployment domain, so skip them.
- **Mask interpolation and thin lines.** Every library resamples masks with nearest neighbour
  by default, so the mask never gets values that do not exist: Albumentations [5][7][8],
  torchvision v2 (hard-coded `NEAREST` in `rotate_mask` and `affine_mask`, and forced in
  `resize_mask`) [15], and kornia [16]. Albumentations warns that crops can remove small objects
  entirely and that heavy distortion blurs fine boundaries; this implies thin lines are fragile [6]. It allows
  `mask_interpolation=cv2.INTER_LINEAR` [5][8]. Kornia warns that inverse warps "can only
  approximately restore resampled pixels" [16].
  **Recommendation:** with nearest neighbour, a 1–3 px line rotated or scaled below 1.0 gets
  jagged edges and can break. Two fixes: (a) store the mask as 0/255, warp it with
  `INTER_LINEAR` and threshold at 128, which is close to area-correct; or (b) transform the COCO
  polygons and rasterise after the transform. D4 needs neither, because it is exact.
- **Borders.** If the image border is reflected but the mask border is filled with background,
  the corners hold reflected markings labelled as background. Albumentations `Affine` uses the
  same `border_mode` for image and mask, with `fill_mask` for constant borders (2.0.8 source,
  `apply_to_mask`) [8].

### 2.2 Photometric augmentation

- **Lighting is a main source of variation.** Shorten & Khoshgoftaar list lighting biases
  among "the most frequently occurring challenges", which colour-space augmentation targets
  [2, p. 9]. AlexNet's PCA colour shift rests on the idea that identity is invariant to the
  intensity and colour of the light (Sec. 4.1) [3].
- **When colour is the signal, colour augmentation corrupts the label.** Albumentations: "If
  color *is* the primary task signal, these transforms corrupt the label." It suggests `ToGray` or
  `ChannelDropout` at only 5–15 % even when colour is not the signal [6]. Standard colour jitter
  "negatively impacts the quality of the color features". Planckian jitter changes colour along
  the black-body (illuminant) curve instead and keeps colour discrimination (ICLR 2023) [28].
  Converting to grayscale cost about 3 % accuracy on ImageNet and VOC (Chatfield et al., via
  [2, p. 10]). **Recommendation:** white vs grey is mostly a brightness and contrast cue, and
  yellow is a hue cue. Keep hue shifts at ±5 or fewer, use Planckian jitter for colour
  temperature, and never use grayscale or channel-shuffle transforms.
- **Keep it moderate for segmentation.** Heavy photometric distortion can blur the fine
  boundary details that segmentation depends on [6].
- **Blur, noise, JPEG, fog, shadow.** Albumentations lists `Downscale` for resolution
  differences between platforms and `AtmosphericFog` for haze in aerial work [6]. We found no
  aerial ablation that isolates blur, noise, JPEG or shadows. **Recommendation:** fog is
  implausible at drone altitude. Shadows on markings are real (Aerial LaneNet names washed-out
  markings as a challenge [24]), so `RandomShadow` at low p is worth an ablation, not
  a default.
- **Evidence from remote sensing.** The aerial lane-marking papers report no photometric
  augmentation [23][24][25]. The strongest controlled evidence for colour augmentation comes
  from pathology. Across 9 labs, "any type of stain color augmentation, i.e. HSV or HED
  transformation, should always be used" (Tellez et al., Sec. 6) [26]. That is a different domain.

### 2.3 Augmentation for the domain shift (drone photos → 2 cm/px orthophotos)

- **Scale/GSD.** The marking width in pixels depends on GSD. Aerial LaneNet notes that a sign
  can be 5 × 5 px depending on GSD [24]. SkyScapes' "tiny dash lines" average about
  9 px in area [23, Sec. 2]. **Recommendation:** measure the line width in pixels in the drone
  photos (from EXIF altitude, or from annotated line widths) and in the orthophotos. A 12.5 cm
  line is about 6 px at 2 cm/px. Resample training images towards that, then jitter the scale
  ±25–33 %. Fixing the scale beats a huge random range.
- **Resolution and compression.** Orthophotos are resampled mosaics. `Downscale`, blur and JPEG
  simulate this; Albumentations recommends `Downscale` for cross-platform resolution gaps [6].
  A GAN/diffusion super-resolution pipeline reported more than 50 % IoU gain on low-resolution
  tree images (arXiv preprint, not peer reviewed) [32].
- **Style/colour as domain generalisation.** Colour augmentation is what made pathology models
  hold up on unseen labs [26]. Randomising image style made synthetic-to-real segmentation work
  without target data (ICCV 2019) [27]. Synthetic overhead imagery helped most "when CNNs are
  tested on novel geographic locations or conditions" (WACV 2020) [29].
- **Pre-training plus fine-tuning on the target domain** helped lane-marking models more than
  anything else reported in Liu et al. (SkyScapes → Waterloo) [25, Sec. V-A2]. **Recommendation:**
  a few annotated orthophoto tiles in training will likely beat any augmentation for the domain gap.
- **The white no-data border** is a hard negative specific to orthophotos. **Recommendation:**
  occasionally paste a white (255) region with mask 0 at a tile edge.

### 2.4 Advanced and synthetic methods

- **Copy-Paste** [18]: paste the objects of one image into another. It gave +6.9 box AP on top
  of standard scale jitter at 10 % of COCO, and helped at every data fraction (Sec. 4, Fig. 5).
  Blending made no difference (Table 10). COCO pre-training with Copy-Paste improved PASCAL VOC
  semantic segmentation by +2.7 mIoU (Table 6). Instance segmentation only, natural images.
  **Recommendation:** for us, paste marking polygons onto asphalt regions of other tiles, and paste
  `spray_mark` and `evidence_marker` crops with mask 0 as hard negatives. Risks: markings pasted
  off-road or with a lighting mismatch teach shortcuts.
- **mixup** [20] blends two images and their labels; its paper evaluates classification only.
  Copy-Paste found that mixup "is only helpful in a low data regime" and does not help on top of
  large scale jitter [18, Sec. 4, Fig. 5]. **CutMix** [19] was evaluated on classification,
  localisation and detection, not segmentation. For segmentation it has been used as a
  mask-based perturbation in semi-supervised training (BMVC 2020) [21]. **Recommendation:**
  a blended image of half-transparent markings has no clear binary label. Skip mixup; CutMix only
  as a later ablation.
- **Synthetic markings, GAN and diffusion.** We found no peer-reviewed study that paints
  synthetic markings on empty aerial asphalt. Synthetic overhead data helps when mixed with real
  data [29]. GAN and diffusion augmentation exists for aerial segmentation but the evidence is
  mostly preprints [32]. Costs: generator training, realism checks, label noise.
- **AutoAugment/RandAugment** [22] search over policies, and the best strength depends on model
  and dataset size. They were evaluated on classification and detection. Not worth the compute
  here.

### 2.5 Implementation

- **Online vs offline.** Online means on the fly; offline means stored on disk [2, p. 40].
  AlexNet generated transforms on the CPU while the GPU trained, so "the transformed images do
  not need to be stored on disk" and the augmentation was "computationally free" (Sec. 4.1) [3].
  Offline is mainly a throughput trick for distributed systems (Chilimbi et al., via [2, p. 40]).
  The Albumentations guides apply the transform inside the dataset loader [5]. U-Net's
  random elastic deformations are also sampled per training pass [1, Sec. 3.1].
  **Recommendation:** go online. An offline cache gives each tile one fixed augmentation for all
  epochs, which wastes most of the benefit. The old binary pipeline did exactly that.
  Keep a cache only for the un-augmented tiles, if loading the large originals is slow.
- **Same geometry on image and mask.** Pass both in one call: `transform(image=image,
  mask=mask)` [5]. Spatial transforms change both; pixel transforms leave the mask alone [7].
  In torchvision v2, wrap the mask in `tv_tensors.Mask`. A plain tensor is treated as an image
  or passed through untouched, depending on the input [14].
- **No augmentation on val/test.** The Albumentations validation pipeline has "No random
  cropping or geometric transforms". Model selection should "always be based on your single,
  clean validation pipeline". Augmented validation is "for analysis and diagnostics only" [5][6].
- **TTA.** Predict on transformed copies, map each prediction back with the inverse transform,
  then average the logits or probabilities. Each view costs a full forward pass (D4 = 8×) [10].
  Moshkov et al. used flips and 90° rotations with U-Net, averaged the probability maps and
  thresholded at 0.5. TTA improved results on most datasets and epochs [30]. AlexNet
  already averaged predictions over 10 crops (Sec. 4.1) [3]. **Recommendation:** re-tune the
  0.45 threshold on val if TTA is used, because averaging changes the probability distribution.
- **Seeds.** `A.Compose(..., seed=n)` uses its own random state, so global `random.seed` or
  `np.random.seed` do not affect it. With a seeded `torch.Generator` on the DataLoader,
  Albumentations gives each worker its own stream. Changing `num_workers` changes which samples
  get which augmentation [11]. PyTorch's recipe: `worker_init_fn=seed_worker` plus `generator=g` [17].

### 2.6 Libraries

- **Albumentations.** Call with `transform(image=..., mask=...)`. The mask is resampled with
  `cv2.INTER_NEAREST` by default; set `mask_interpolation` per transform, or once on `Compose`,
  which overrides all [5][8]. `Affine` takes `interpolation` (default linear),
  `mask_interpolation` (default nearest), `fill`, `fill_mask` and `border_mode` [8]. The
  "Supported Targets by Transform" table lists which transforms accept masks [7].
  **Licence:** the MIT `albumentations` package stopped at 2.0.8 (May 2025) and was archived.
  The maintained fork `albumentationsx` is AGPL-3.0 or commercial [12]. Every transform in our
  sketch exists in 2.0.8 (checked in the 2.0.8 source).
- **torchvision.transforms.v2** is the recommended API, and new features go only to v2 [13].
  It takes `tv_tensors.Mask` together with the image [14] and always uses nearest for masks [15].
- **kornia `AugmentationSequential`** runs on the GPU on batches. It uses
  `data_keys=["input", "mask"]`, resamples masks with nearest by default and has `.inverse()` for
  TTA [16].

### 2.7 How much augmentation helps

- **U-Net** (Sec. 1, 3.1) [1]: "excessive data augmentation by applying elastic deformations"
  was described as "the key concept to train a segmentation network with very few annotated
  images". The deformations were random displacements on a 3 × 3 grid, Gaussian with σ = 10 px,
  and bicubic per-pixel interpolation. They say microscopy needs shift and rotation invariance and robustness to
  grey-value variation, and "Drop-out layers ... perform further implicit data augmentation". The training set was
  30 images of 512 × 512 px. **The paper has no ablation without augmentation**, so it gives no
  number for the gain.
- **Aerial LaneNet** (20 images at 13 cm GSD, Table II) [24]: random flips alone raised
  FCN-AlexNet from 51.08 to 52.92 mIoU (+1.8). Adding fine-tuning gave 55.23, and adding a
  weighted loss gave 59.06. Fine-tuning and the loss mattered more than flips.
- **Copy-Paste** [18]: +6.9 box AP at 10 % of COCO; most helpful in the low-data regime.
- **Colour augmentation for unseen domains** [26]: the controlled multi-center study found it
  essential.
- **Remote-sensing benchmarks.** We found no ISPRS Potsdam/Vaihingen paper that ablates single
  augmentations. They list flips, rotations and crops but do not measure them separately.
  The size of the effect for our data is therefore unknown and needs our own ablation.

## 3. Comparison with the previous author's setup

| Item | Paper model | Rejected binary model | Verdict |
|---|---|---|---|
| Horizontal flip | p 0.5 | p 0.5 | **Keep**, as part of D4 |
| Vertical flip | p 0.5 | p 0.15 | **Change** to D4. The p 0.15 asymmetry has no basis for nadir images [6] |
| 90° rotations / transpose | none | none | **Add** (D4) [6][9] |
| Shift ±18 % around markings | yes | yes ("shifted" crops) | **Keep.** It is a sampling choice |
| Rotation ±10°, scale 0.96–1.04, p 0.85 | none | yes | **Change:** ±45° and scale 0.75–1.33 at p 0.5; the scale range is too narrow for the GSD gap |
| Mask interpolation for rotation | – | nearest | **Keep or improve:** nearest is the standard [5][15]; use linear+threshold for thin lines (Recommendation) |
| Border: image `REFLECT_101`, mask constant 0 | – | yes (lines 190–197) | **Fix.** Reflected markings in the corners are labelled background. Use the same border mode for both [8] |
| Contrast 0.80–1.22, brightness ±0.08, p 0.8 | none | yes | **Keep, lower p** to 0.5, add gamma |
| Gaussian blur k 3/5, p 0.18 | none | yes | **Keep**, in a one-of group with Downscale and JPEG |
| Gaussian noise σ 0.006–0.018, p 0.18 | none | yes | **Keep** (`std_range=(0.005, 0.02)`) |
| Colour/hue | none | none | **Add mild** (Planckian or hue ±5) [28] |
| Offline, baked once into a tile cache | – | yes | **Drop.** One fixed draw per tile; go online [2][3] |
| Val/test augmentation | – | off (`train=False`) | **Keep off** [5][6] |

## 4. Minimal code sketch

Albumentations 2.0.8 API (also valid in `albumentationsx` 2.x). The image is HWC `uint8`; the
mask is HW `uint8` with values {0, 255}.

```python
import cv2
import numpy as np
import albumentations as A

train_tf = A.Compose([
    A.SquareSymmetry(p=1.0),                          # exact D4, no resampling
    A.Affine(scale=(0.75, 1.33), rotate=(-45, 45),
             interpolation=cv2.INTER_LINEAR,
             mask_interpolation=cv2.INTER_LINEAR,     # thin lines; threshold below
             border_mode=cv2.BORDER_REFLECT_101,      # same border for image and mask
             p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    A.RandomGamma(gamma_limit=(85, 115), p=0.3),
    A.PlanckianJitter(p=0.2),
    A.OneOf([
        A.Downscale(scale_range=(0.5, 0.9),
                    interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}),
        A.GaussianBlur(sigma_limit=(0.3, 1.0)),
        A.ImageCompression(quality_range=(60, 95)),
    ], p=0.25),
    A.GaussNoise(std_range=(0.005, 0.02), p=0.15),
], seed=41)

def augment(image: np.ndarray, mask255: np.ndarray):
    out = train_tf(image=image, mask=mask255)        # one call -> same geometry
    return out["image"], (out["mask"] >= 128).astype(np.uint8)

# val/test: no transform at all (tiles are already cut at native resolution)
```

The same idea in torchvision v2: `v2.Compose([...])(tv_tensors.Image(img), tv_tensors.Mask(mask))`.
Masks always use nearest there [14][15]. For DataLoader seeding, see [11][17].

## 5. Open questions and ablation plan

Only our own data can settle these:

1. Do arbitrary rotations add anything beyond D4, and does nearest vs linear+threshold matter
   for thin-line recall?
2. What scale range matches the drone-photo vs orthophoto GSD gap, and should we resample to a
   fixed GSD first?
3. Do degradation transforms (Downscale, JPEG, blur) close the orthophoto gap, or only add noise?
4. Does mild colour augmentation hurt yellow-marking recall?
5. Does copy-paste of markings and hard negatives reduce false positives on spray paint, curbs
   and the white border?

**Plan (Recommendation).** Fix the split (by batch, see `dataset_splits.md`), the model, the
epochs and the threshold-tuning procedure. Run each arm with 2–3 seeds. Score on (a) val tiles
and (b) the orthophoto test2 + `OK1.dxf`. Report IoU/F1, plus recall on thin markings and
false positives on hard negatives. Add one block at a time [6]:

| Arm | Augmentation |
|---|---|
| A0 | Paper baseline: H+V flip, ±18 % shift |
| A1 | A0 → D4 |
| A2 | A1 + Affine (scale and rotate) |
| A3 | A2 + photometric (steps 4–6) |
| A4 | A3 + degradation (step 7) + noise |
| A5 | A4 + copy-paste (markings + hard negatives) |
| T | Best arm + D4 TTA, threshold re-tuned on val |

Keep a block only if it improves the orthophoto score without lowering val.

## 6. Sources

All accessed 2026-11-18.

1. Ronneberger, Fischer, Brox. U-Net. MICCAI 2015. https://arxiv.org/abs/1505.04597 (Sec. 1, 3.1)
2. Shorten, Khoshgoftaar. A survey on Image Data Augmentation for Deep Learning. J. Big Data 6:60, 2019. https://doi.org/10.1186/s40537-019-0197-0 (pp. 7–10, 36, 40)
3. Krizhevsky, Sutskever, Hinton. ImageNet Classification with Deep CNNs. NIPS 2012. https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html (Sec. 4.1)
4. Buslaev et al. Albumentations: fast and flexible image augmentations. Information 11(2):125, 2020. https://doi.org/10.3390/info11020125 (preprint https://arxiv.org/abs/1809.06839)
5. Albumentations docs, Semantic Segmentation. https://albumentations.ai/docs/3-basic-usage/semantic-segmentation/
6. Albumentations docs, Choosing Augmentations for Model Generalization. https://albumentations.ai/docs/3-basic-usage/choosing-augmentations/
7. Albumentations docs, Working with Multiple Data Targets. https://albumentations.ai/docs/2-core-concepts/targets/
8. Albumentations `Affine` docs https://albumentations.ai/explore/transform/Affine/docs/ and 2.0.8 source https://github.com/albumentations-team/albumentations/tree/2.0.8/albumentations
9. Albumentations API, `D4` / `SquareSymmetry`. https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/flip/
10. Albumentations docs, Test Time Augmentation. https://albumentations.ai/docs/4-advanced-guides/test-time-augmentation/
11. Albumentations docs, Reproducibility. https://albumentations.ai/docs/4-advanced-guides/reproducibility/
12. Albumentations docs, License. https://albumentations.ai/docs/license/
13. torchvision docs, Transforming and augmenting images. https://docs.pytorch.org/vision/stable/transforms.html
14. torchvision docs, Getting started with transforms v2. https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html
15. torchvision source, `transforms/v2/functional/_geometry.py` (`resize_mask`, `rotate_mask`, `affine_mask`). https://github.com/pytorch/vision/blob/main/torchvision/transforms/v2/functional/_geometry.py
16. kornia docs, `AugmentationSequential`. https://kornia.readthedocs.io/en/latest/augmentation.container.html
17. PyTorch docs, Reproducibility (DataLoader). https://docs.pytorch.org/docs/stable/notes/randomness.html
18. Ghiasi et al. Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation. CVPR 2021. https://arxiv.org/abs/2012.07177 (Sec. 3, 4.3; Fig. 3, 5; Tables 6, 10)
19. Yun et al. CutMix. ICCV 2019. https://arxiv.org/abs/1905.04899
20. Zhang et al. mixup: Beyond Empirical Risk Minimization. ICLR 2018. https://arxiv.org/abs/1710.09412
21. French et al. Semi-supervised semantic segmentation needs strong, varied perturbations. BMVC 2020. https://arxiv.org/abs/1906.01916
22. Cubuk et al. RandAugment. 2019. https://arxiv.org/abs/1909.13719
23. Azimi et al. SkyScapes. ICCV 2019. https://openaccess.thecvf.com/content_ICCV_2019/html/Azimi_SkyScapes__Fine-Grained_Semantic_Understanding_of_Aerial_Scenes_ICCV_2019_paper.html (Sec. 2, 5)
24. Azimi et al. Aerial LaneNet. IEEE TGRS 2018. https://arxiv.org/abs/1803.06904 ("Challenges", experiments; Table II)
25. Liu et al. Advancements in Road Lane Mapping: Comparative Fine-Tuning Analysis ... Aerial Imagery. 2024. https://arxiv.org/abs/2410.05717 (Sec. IV-A, V-A2)
26. Tellez et al. Quantifying the effects of data augmentation and stain color normalization ... Medical Image Analysis 58, 2019. https://arxiv.org/abs/1902.06543 (Sec. 6)
27. Yue et al. Domain Randomization and Pyramid Consistency. ICCV 2019. https://arxiv.org/abs/1909.00889
28. Zini et al. Planckian Jitter. ICLR 2023. https://arxiv.org/abs/2202.07993
29. Kong et al. The Synthinel-1 dataset. WACV 2020. https://arxiv.org/abs/2001.05130
30. Moshkov et al. Test-time augmentation for deep learning-based cell segmentation on microscopy images. Sci. Rep. 10, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7081314 (correction: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7854706/)
31. Kim et al. NSegment: Label-specific Deformations for Remote Sensing Image Segmentation. IEEE GRSL 2025. https://arxiv.org/abs/2504.19634
32. dos Santos Ferreira et al. Data Augmentation and Resolution Enhancement using GANs and Diffusion Models for Tree Segmentation. arXiv preprint 2025. https://arxiv.org/abs/2505.15077
