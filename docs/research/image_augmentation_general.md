# Image data augmentation: general toolbox and evidence

Research note, general and not tied to any domain. Written 2026-11-18. Every claim is
cited [n], and sources are listed at the end. The domain-specific choices for road
markings in aerial images are in `data_augmentation.md`. Splitting is in `dataset_splits.md`.
Numbers are quoted from the original papers and tables. **Recommendation** marks my own synthesis.

## 1. Summary

- **Flips, crops and random scaling are the evidence-backed core for segmentation.**
  DeepLabv3 trains with random scale 0.5–2.0 plus left-right flip [5]. U-Net adds
  elastic deformation for very small data [4]. nnU-Net uses rotation, scaling, elastic,
  gamma and mirroring with fixed parameters across datasets [6].
- **Most "named" methods were proven on classification.** Cutout, Mixup, AutoAugment,
  RandAugment, TrivialAugment and AugMix report CIFAR or ImageNet results [7][10][16][18][19][20].
  Dense-prediction evidence exists for GridMask (Cityscapes +0.8 mIoU) [9], for Copy-Paste
  (COCO, and PASCAL VOC segmentation via pre-training) [13], and for CutMix or ClassMix in
  *semi-supervised* segmentation [14][15].
- **Small data benefits most, but not from the strongest settings.** RandAugment finds that
  the optimal magnitude *grows* with training-set size, and that small sets gain more from
  augmentation [18, §4.1, Fig. 3]. Diverse but "inconsistent" policies help most at small
  sizes and fade at scale [26, §3.1].
- **Augmentation beats explicit regularisation when data is scarce** (classification
  evidence) [25, Tables 2–3].
- **Segmentation mechanics are not optional.** Geometric transforms must be applied
  jointly to image and mask. The mask uses nearest-neighbour interpolation. Padded areas
  are filled with a known mask value or an ignore index [31][33][37][38][42].
- **Tune by ablation, one family at a time, on a clean validation set.** Hand-picked and
  searched policies end up close together, and TrivialAugment matches the searched
  policies with no tuning [19, Table 2].

## 2. Taxonomy

"Seg-safe": **yes** means label-preserving, and the mask is either unchanged or transformed
the same way. **With care** means it needs joint mask handling or can break label meaning.
**No** means it changes the label in a way that standard supervised segmentation cannot use
directly. The ratings are my synthesis.

| Family | Technique | What it does | Seg-safe? | Canonical source |
|---|---|---|---|---|
| Geometric | Horizontal/vertical flip | Mirror image (and mask) | yes (joint) | [3] (flip), [5] |
| Geometric | Random crop / scale jitter | Random scale then crop to fixed size | yes (joint, pad mask) | [3], [5], [13] (LSJ 0.1–2.0) |
| Geometric | Rotation, translation, affine, shear | Rigid/affine warp | with care (interp., border fill) | [6], [25] ("heavier") |
| Geometric | Perspective | Projective warp | with care | library op [30] |
| Geometric | Elastic / grid distortion | Smooth random displacement field | with care (thin structures) | [4] |
| Photometric | Brightness, contrast, gamma | Intensity changes | yes (image only) | [6] (gamma), [25] |
| Photometric | Hue/saturation, colour jitter, PCA colour | Colour shifts | yes (image only) | [3] (PCA colour) |
| Photometric | Equalize, autocontrast, posterize, solarize | Histogram/colour ops | yes (image only) | op list of [16] |
| Photometric | Grayscale, channel shuffle, CLAHE | Remove/permute colour, local equalisation | yes (image only) | library ops [30]; no canonical augmentation paper found |
| Noise/degradation | Gaussian noise, blur, motion blur, JPEG, downscale-upscale | Simulate sensor or compression degradation | yes (image only) | library ops [30]; [20] deliberately excludes them |
| Occlusion | Cutout | Zero a random square | with care (mask: keep or ignore?) | [7] |
| Occlusion | Random Erasing | Fill a random rectangle with noise | with care | [8] |
| Occlusion | GridMask | Drop a regular grid of squares | with care | [9] |
| Mixing | Mixup | Convex blend of two images and labels | no (soft labels) | [10] |
| Mixing | CutMix | Paste a box from image B, mix labels by area | with care (mix masks per pixel) | [11], seg: [14] |
| Mixing | Mosaic | Tile 4 images into one | with care (joint) | [12] |
| Mixing | Copy-Paste | Paste instance masks onto another image | with care (needs instance masks) | [13] |
| Mixing | ClassMix | Paste pixels of half the predicted classes | with care (semi-supervised) | [15] |
| Learned policy | AutoAugment | RL search over op/prob/magnitude | with care (photometric ops only on mask) | [16] |
| Learned policy | Population Based Augmentation | Learns a policy *schedule* | with care | [17] |
| Learned policy | RandAugment | N random ops at shared magnitude M | with care | [18] |
| Learned policy | TrivialAugment | 1 random op, random strength | with care | [19] |
| Learned policy | AugMix | Mix chains of ops + JS consistency loss | with care | [20] |
| Generative | Style transfer (Stylized-ImageNet) | Replace texture, keep shape | yes if geometry kept | [21] |
| Generative | GAN-generated labelled data | Generator + label decoder | with care (label quality) | [22] |
| Generative | Diffusion-generated data | Class-conditional samples added to training set | classification only | [23] |
| Feature space | Noise/interpolation in feature space | Augment hidden representations | untested for seg | [24]; Feature CutMix in [11] |
| Test time | TTA | Average predictions over flips/crops | yes (invert geometry) | [3], seg: [6] |

Surveys used for taxonomy and pointers only: [1], [2].

## 3. Findings

### 3.1 Evidence of what works

**Classification-only evidence (no dense-prediction test in the original paper):**
- **Cutout** reaches test errors of 2.56% on CIFAR-10, 15.20% on CIFAR-100 and 1.30% on SVHN [7, abstract].
- **Mixup** on ImageNet (Table 1): ResNet-50 at 90 epochs goes from 23.5 → 23.3 top-1 error,
  and at 200 epochs from 23.6 → 22.1. CIFAR-10 WRN-28-10 goes from 3.8 → 2.7, and
  CIFAR-100 PreAct ResNet-18 from 25.6 → 21.1 [10, Table 1, Fig. 3a]. The authors find
  that the gain grows with longer training and with bigger models [10, §3.1].
- **AutoAugment** reaches 83.5% ImageNet top-1, 0.4 points above the previous best. It
  reaches 1.5% error on CIFAR-10. The search costs 5000 GPU hours (CIFAR-10) and 15000
  (ImageNet) [16, abstract, Table 1].
- **PBA** matches AutoAugment on CIFAR-10 "while requiring 1,000x less GPU hours"
  (5000 vs 5) [17, §1, Table 1].
- **RandAugment** reaches 85.0% ImageNet top-1 with EfficientNet-B7, against 84.0
  baseline and 84.4 AutoAugment. Its search space is about 10^2, against about 10^32
  for AutoAugment [18, Table 1]. On detection it reports +1.0–1.3% over baseline
  augmentation [18, abstract].
- **TrivialAugment**: ResNet-50 ImageNet goes from 77.20 to 78.07 (RandAugment 77.6) and
  CIFAR-100 WRN-28-10 from 82.22 to 84.33 [19, Table 2]. The search overhead is 0 [19, Table 1].
- **AugMix** on ResNet-50 ImageNet-C cuts mCE from 80.6% to 68.4% (64.9% with Stylized-
  ImageNet), and clean error goes from 23.9 to 22.4 [20, Table 2]. It is a robustness
  method. Noise and blur are excluded on purpose so that ImageNet-C stays unseen [20, §3].
- **Diffusion-generated data** lifts ResNet-50 from 76.39 to 78.17 top-1 with 1.2M extra
  images [23, Table 3]. Adding more synthetic data then *hurts*: with 12M total images the
  score is 75.04 (−1.35) [23, Table 4].

**Evidence that transfers to detection or segmentation:**
- **Random Erasing**: CIFAR-10 WRN-28-10 goes from 3.80 to 3.08 error, and CIFAR-100 from
  18.49 to 17.73 [8, Table 1]. The paper also reports gains on PASCAL VOC detection and on
  person re-ID [8, abstract, §5]. No semantic-segmentation test.
- **GridMask**: PSPNet50 on Cityscapes goes from 77.3 to **78.1 mIoU (+0.8)**. ResNet-50 on
  ImageNet goes from 76.5 to 77.9, against 77.1 for Cutout and 77.6 for AutoAugment.
  Faster R-CNN-50-FPN on COCO goes from 37.4 to 39.2 AP [9, Tables 1–2].
- **CutMix**: ResNet-50 ImageNet top-1 error goes from 23.68 to 21.40 (Mixup 22.58, Cutout
  22.93) [11, Table 3]. PyramidNet-200 on CIFAR-100 goes from 16.45 to 14.47 [11, Table 5].
  Detection gains come **only through the pre-trained backbone**: Faster R-CNN on VOC goes
  from 75.6 to 76.7 mAP, while Mixup-pre-trained (73.9) and Cutout-pre-trained (75.0)
  backbones *lose* [11, Table 10].
- **Copy-Paste**: COCO reaches 49.1 mask AP and 57.3 box AP (+0.6 / +1.5 over the previous
  best) [13, abstract]. The gain is largest with little data: "+6.9 box AP on top of SSJ
  and +4.8 box AP on top of LSJ" at 10% of COCO, and "mixup is only helpful in a low data
  regime" [13, §4.3, Fig. 5]. PASCAL VOC 2012 semantic segmentation rises from 83.9 to
  86.6 mIoU, but only via Copy-Paste COCO pre-training [13, Table 6].
- **Mosaic** is introduced in YOLOv4 for detection [12, §3.3]. It is ablated only inside a
  "bag of freebies", and I could not reliably extract its isolated effect from Table 4.
- **Stylized-ImageNet** pre-training lifts PASCAL VOC 2007 detection from 70.7 to 75.1
  mAP50, and COCO from 52.3 to 55.2 [21, Table 2]. This *implies* that texture
  randomisation can help dense tasks downstream.
- **DatasetGAN** reports results "on par with fully supervised methods, which in some cases
  require as much as 100x more annotated data" for part segmentation of faces, cars and
  similar objects [22, abstract].
- **Feature-space augmentation** was tested by its authors mainly on sequence and static
  classification [24, abstract]. In CutMix, *feature-level* CutMix (21.80) is worse than
  input-level CutMix (21.40) [11, Table 3].

### 3.2 Segmentation specifics

- **Label-preserving vs label-changing.** Pixel-level ops "modify the image while leaving
  masks, boxes, and keypoints unchanged". Spatial ops "update the image and supported
  annotation targets together" [30]. Albumentations' targets table lists, for each
  transform, whether it supports `mask` [30]. Mixup produces soft labels [10]. CutMix,
  ClassMix and Copy-Paste build the new mask by mixing the source masks per pixel [13][14][15].
- **Joint transforms.** Albumentations: call `transform(image=image, mask=mask)` [31].
  torchvision v2 dispatches on the type: wrap the mask as `tv_tensors.Mask`. "Pure
  `torch.Tensor` objects are, in general, treated as images" [36]. Kornia's
  `AugmentationSequential` "samples its parameters once per call and applies them to every
  input named in `data_keys`" [40].
- **Nearest-neighbour for masks.** Masks hold discrete class IDs. Linear interpolation
  blends neighbours and risks "incorrectly introducing a class that wasn't originally
  present". Albumentations defaults to `cv2.INTER_NEAREST` for `mask` [31]. In torchvision
  v2 source, resize, affine, rotate, perspective and elastic kernels for masks use or force
  `NEAREST` ("Any other mode is silently coerced to NEAREST") [37]. Kornia resamples masks
  with nearest by default [40]. DeepLabv3 adds that downsampling ground truth "removes the
  fine annotations". It keeps labels at full size and upsamples logits instead [5, §4.1].
- **Ignore index for padding and borders.** Padding, rotation and LSJ downscaling create
  pixels with no true label. LSJ pads images "with gray pixel values" [13, Fig. 3].
  Albumentations has `fill_mask` for the mask pad value [33]. torchvision v2 accepts a
  per-type fill, e.g. `fill={tv_tensors.Image: 127, tv_tensors.Mask: 0}` [38].
  `CrossEntropyLoss(ignore_index=...)` ignores a target value, with default −100 [42].
  **Recommendation:** fill padded mask pixels with the ignore value, not with background,
  unless the padded area really is background.
- **Class imbalance and crops.** nnU-Net enforces "that more than a third of the samples in
  a batch contain at least one randomly chosen foreground class" [6, §2.3]. Albumentations'
  `CropNonEmptyMaskIfExists` crops "a region containing non-empty mask pixels; if mask
  empty or missing, fall back to random crop" [34]. U-Net handles the same imbalance in the
  loss with a weight map, not through augmentation [4, §3]. **Recommendation:** biased crop
  sampling changes the class prior the model sees. Validate on unbiased full tiles.
- **Mixing for segmentation.** French et al. show that semi-supervised segmentation needs
  "strong, varied perturbations". On Cityscapes with 100 labels, consistency with CutMix
  gives 51.20 mIoU, against 47.21 with Cutout and a 44.41 baseline. With 372 labels it
  gives 60.34 against 55.25 [14, Table 1]. On PASCAL VOC with 1/100 labels, "Std.
  augmentation" consistency gives 32.40 against 33.09 baseline, while CutMix gives 53.79
  [14, Table 2]. With full labels the gain vanishes (67.68 vs 67.53) [14, Table 1].
  ClassMix pastes half the predicted classes. Cityscapes 1/8 goes from 54.84 to 61.35. As
  ablations, CutMix gives 59.12 and CowMix 60.37 [15, Tables 1, 3]. Copy-Paste needs
  instance masks; see §3.1 [13].

### 3.3 Small-data regime

- **U-Net** trained on 30 EM images and on 35 and 20 partially annotated microscopy sets.
  It reports 92% and 77.5% IoU [4, §4]. It calls elastic deformation "the key concept to
  train a segmentation network with very few annotated images": a 3×3 grid of random
  displacements, Gaussian with 10 px standard deviation, bicubic per-pixel interpolation
  [4, §3.1]. **Caveat:** U-Net reports no ablation without augmentation, so its importance
  is asserted, not measured.
- **RandAugment** (WRN-28-10, CIFAR-10 subsets of 1K, 4K and 10K): "models trained on
  smaller training sets may gain more improvement from data augmentation (e.g. 3.0% versus
  1.5%)", and "the optimal distortion magnitude increases monotonically with training set
  size". The suggested reason is a "low signal-to-noise ratio in small datasets"
  [18, §4.1, Fig. 3c–d]. Larger networks also want larger magnitudes [18, Fig. 3b]. So
  *strong* augmentation is not automatically right for small data.
- **Hernández-García & König** (CIFAR-10/100 and ImageNet, three architectures, so
  classification only): light augmentation (flips plus 10% translation) adds 8.46 points
  on average, against 3.02 for weight decay plus dropout [25, Table 2]. With 10% of the
  data, models keep 68.69% of their full-data accuracy with heavier augmentation and no
  explicit regularisation, against 58.72% with neither [25, Table 3]. The gap widens as
  data shrinks [25, §5.2].
- **Geiping et al.** (CIFAR-10 scaling laws): diverse but inconsistent policies such as
  TrivialAugment "provide large gains for smaller sizes but are hindrances at scale".
  Flips are weaker at small sizes but "beneficial even for large dataset sizes"
  [26, §3.1]. This is direct evidence of diminishing returns.
- **Copy-Paste** gains most at 10% of COCO [13, §4.3]. Semi-supervised CutMix gains most at
  the fewest labels [14, Table 1].
- **Diminishing returns from synthetic data:** see Azizi, Table 4 (§3.1) [23].

### 3.4 Implementation best practice

- **Online vs offline.** AlexNet generated augmentations on the CPU "while the GPU is
  training on the previous batch", so they were "in effect, computationally free" [3, §4.1].
  Geiping et al. show that replacing each sample with *one* fixed augmented view is
  "detrimental to performance". Fixed 2× or 4× augmented copies do help [26, §3.1.1,
  Fig. 2]. **Recommendation:** use online (fresh per-epoch) sampling. Offline copies are a
  weaker approximation.
- **Augment the training split only.** Albumentations' guide: "Keep a clean validation
  pipeline for model selection". Separate augmented validation sets are only for probing
  robustness [32]. Its example validation pipeline uses a deterministic resize and centre
  crop [31].
- **Reproducibility.** PyTorch: use `worker_init_fn` (seeding `numpy` and `random` per
  worker) and a seeded `generator` in the `DataLoader`. "Completely reproducible results are
  not guaranteed across PyTorch releases ... or different platforms" [41].
- **CPU cost.** Augmentation runs on the CPU, so the GPU can sit idle "while CPUs are
  preparing the next mini-batch" [29, §1]. Kornia "applies random augmentations to batches
  of float tensors on the CPU or the GPU". In its own benchmark, compiled GPU kornia is
  "2.2–19.4× faster than the fastest CPU uint8 library". At batch 1 on the CPU,
  "albumentations or OpenCV is faster" [39]. torchvision advises `uint8` and tensors for
  speed [35].
- **Order and normalisation.** torchvision's example pipeline ends with
  `ToDtype(float32, scale=True)` and then `Normalize` [35]. Albumentations' example goes
  crop → flips → colour → `Normalize` → `ToTensorV2`, and "Normalize applies only to the
  image" [31]. **Recommendation:** run geometry first (crop early to save CPU), then
  photometric, noise and occlusion, then normalise last.
- **Visual check.** Albumentations calls this a "Crucial Debugging Step": visualise
  image–mask pairs side by side before normalisation [31], and "Render 20–50 augmented
  samples with all targets overlaid" [32].
- **Ablation.** Add one transform family at a time, retrain, compare, and read per-class
  metrics [32]. TrivialAugment's authors ask for equal training budgets and confidence
  intervals "to discern 'outperforming' from 'performing comparably'" [19, §6].
- **Pitfalls.**
  (a) *Leakage:* augmented copies of one image are "highly inter-dependent" [3, §4.1]. If
  augmentation (or tiling) happens before the split, near-duplicates land on both sides.
  **Recommendation:** split first, by group, as in `dataset_splits.md`.
  (b) *Label semantics:* "the label must remain unambiguous after transformation". Flips
  break b/d, a 180° rotation turns 6 into 9, and vertical flips are invalid for driving
  scenes [32].
  (c) *Over-augmentation:* signs are loss that does not converge and validation metrics that
  "oscillate without trending". The fix order is magnitude, then probability, then remove
  the last addition [32]. Augmentations can drop some classes sharply even while the
  average improves: ResNet-50 "barn spider" falls from 68% to 46% with random-crop
  augmentation [28, abstract]. Affinity (the accuracy shift of a clean model on augmented
  validation data) measures how far a policy moves data off-distribution [27, Def. 1].

### 3.5 How to choose and tune

- **Hand-designed vs searched.** The searched policies (AutoAugment, Fast AA, PBA, RA) all
  sit within about 0.1–0.5 points of each other on CIFAR and ImageNet [18, Table 1]
  [19, Table 2]. All of these are classification results. **Recommendation:** for
  segmentation, start from the hand-designed defaults of strong segmentation baselines
  [5][6], not from classification policies.
- **RandAugment.** Two parameters: N ops per image and a shared magnitude M. "Larger
  values of N and M increase regularization strength", and "naive grid search is quite
  effective" [18, §3]. Tune on the real task, not on a proxy, because the optimum shifts
  with model and data size [18, §4.1].
- **TrivialAugment** is "parameter-free and only applies a single augmentation to each
  image" with uniformly sampled strength [19, abstract, §3]. It is parameter-free only
  once the *augmentation space* is fixed, and the authors ablate that choice [19, §4].
- **Schedules.** PBA learns schedules, not fixed policies [17]. Switching augmentation
  off late in training can give a "slingshot" boost [27, Fig. 5a].
- **Affinity and Diversity.** Performance "is predicted not by either of these alone but
  by jointly optimizing the two" [27, abstract].
- **Practical procedure (Recommendation):**
  1. baseline with flips and random crop or scale;
  2. add one family at a time (affine/elastic, photometric, noise/blur, occlusion, mixing);
  3. sweep magnitude on a coarse grid (RandAugment-style) at the full data size;
  4. keep a change only if it beats noise across seeds;
  5. then try probability and schedule (late switch-off).

## 4. Practical checklist (generic, ordered)

1. Split the data first (grouped, no augmentation) and freeze the val/test splits.
2. List the invariances that hold in the domain: which flips, rotations and colour shifts
   keep the label. Drop the rest [32].
3. Build the pipeline: spatial transforms jointly on image and mask, then photometric
   and noise on the image only, then normalise last [31][35].
4. Set mask interpolation to nearest, and set the mask pad/fill to the ignore index; set
   `ignore_index` in the loss to the same value [31][33][38][42].
5. If foreground is rare, use foreground-aware crop sampling, and record the ratio [6][34].
6. Seed everything, including DataLoader workers [41].
7. Render 20–50 augmented image–mask overlays and inspect alignment, borders and
   thin structures [31][32].
8. Check throughput: if the GPU is idle, add workers, crop earlier, or move ops to
   GPU (kornia or torchvision v2) [29][39].
9. Train a no-augmentation run and a flip+crop baseline. Add families one at a time and
   use ≥2–3 seeds per config [19, §6][32].
10. Tune magnitude and probability. Watch for over-augmentation signs and per-class drops
    [28][32].
11. Optionally evaluate flip-TTA on validation [3][6], and invert the geometry before
    averaging.
12. Score the test split once, with the frozen pipeline.

## 5. Relevance to our project

Our task is tiled binary segmentation, about 1.2k top-down photos at 256–512 px, with
thin structures. The evidence here points to a modest, joint-geometric core: flips and
90° rotations where orientation does not carry meaning, plus scale jitter and crop
[5][6]. Add mild photometric and noise ops on the image only. Nearest-neighbour mask
interpolation and an ignore index for padding matter extra for thin structures [31][37].
Elastic deformation and heavy occlusion can erase or bend thin lines, so ablate them;
do not assume they help [4][32]. At ~1.2k images, RandAugment and Geiping suggest
moderate, not maximal, strength [18][26]. Use foreground-aware crops if positives are
sparse [6][34]. Which transforms suit road markings is decided in `data_augmentation.md`.

## 6. Open questions and disagreements

- **Strong augmentation with small data.** RandAugment finds that the optimal magnitude
  *rises* with data size [18]. Geiping finds that diverse policies help *more* at small
  sizes [26]. Hernández-García finds that heavier beats light on CIFAR but not on ImageNet
  [25, §5.1]. These differ in what "strong" means. None tests segmentation.
- **Transfer from classification policies to segmentation is mostly untested.** The only
  direct segmentation numbers found are GridMask (+0.8 mIoU) [9], Copy-Paste via
  pre-training [13], and semi-supervised mixing [14][15]. A survey's own PASCAL VOC
  experiment reports +0.53 to +2.61 IoU from a combined policy, with few details [2, §4.1,
  Table 2]. Treat that as weak evidence.
- **Mixup and Cutout as pre-training hurt detection transfer** [11, Table 10], yet Mixup
  helps Copy-Paste in low-data detection [13]. Whether label-mixing helps fully supervised
  segmentation is unresolved.
- **Class-dependent harm** [28]: an average mIoU gain can hide losses on a rare class.
- **Synthetic data has a sweet spot**, and past it accuracy drops [23, Table 4]. For
  segmentation, label quality of generated masks is the open issue [22].
- **Reproducibility of augmentation research**: many methods are hard to reimplement, and
  they perform close to TrivialAugment under equal setups [19, §6].

## 7. Sources (all accessed 2026-11-18)

1. Shorten & Khoshgoftaar, "A survey on Image Data Augmentation for Deep Learning", J. Big Data 2019 (taxonomy only). https://journalofbigdata.springeropen.com/articles/10.1186/s40537-019-0197-0
2. Yang et al., "Image Data Augmentation for Deep Learning: A Survey", 2022 (taxonomy; §4.1 Table 2). https://arxiv.org/abs/2204.08610
3. Krizhevsky, Sutskever & Hinton, "ImageNet Classification with Deep CNNs", NeurIPS 2012, §4.1. https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
4. Ronneberger, Fischer & Brox, "U-Net", MICCAI 2015, §3.1, §4. https://arxiv.org/abs/1505.04597
5. Chen et al., "Rethinking Atrous Convolution for Semantic Image Segmentation" (DeepLabv3), 2017, §4.1. https://arxiv.org/abs/1706.05587
6. Isensee et al., "nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation", 2018, §2.3–2.4. https://arxiv.org/abs/1809.10486
7. DeVries & Taylor, "Improved Regularization of CNNs with Cutout", 2017. https://arxiv.org/abs/1708.04552
8. Zhong et al., "Random Erasing Data Augmentation", AAAI 2020, Table 1. https://arxiv.org/abs/1708.04896
9. Chen et al., "GridMask Data Augmentation", 2020, Tables 1–2. https://arxiv.org/abs/2001.04086
10. Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018, Table 1, Fig. 3. https://arxiv.org/abs/1710.09412
11. Yun et al., "CutMix", ICCV 2019, Tables 3, 5, 10. https://arxiv.org/abs/1905.04899
12. Bochkovskiy, Wang & Liao, "YOLOv4", 2020, §3.3, Table 4. https://arxiv.org/abs/2004.10934
13. Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation", CVPR 2021, Fig. 3, 5, Table 6. https://arxiv.org/abs/2012.07177
14. French et al., "Semi-supervised semantic segmentation needs strong, varied perturbations", BMVC 2020, Tables 1–2. https://arxiv.org/abs/1906.01916
15. Olsson et al., "ClassMix", WACV 2021, Tables 1, 3. https://arxiv.org/abs/2007.07936
16. Cubuk et al., "AutoAugment", CVPR 2019, Table 1. https://arxiv.org/abs/1805.09501
17. Ho et al., "Population Based Augmentation", ICML 2019, Table 1. https://arxiv.org/abs/1905.05393
18. Cubuk et al., "RandAugment", 2020, §3, §4.1, Fig. 3, Table 1. https://arxiv.org/abs/1909.13719
19. Müller & Hutter, "TrivialAugment", ICCV 2021, Tables 1–2, §6. https://arxiv.org/abs/2103.10158
20. Hendrycks et al., "AugMix", ICLR 2020, §3, Table 2. https://arxiv.org/abs/1912.02781
21. Geirhos et al., "ImageNet-trained CNNs are biased towards texture", ICLR 2019, Table 2. https://arxiv.org/abs/1811.12231
22. Zhang et al., "DatasetGAN", CVPR 2021. https://arxiv.org/abs/2104.06490
23. Azizi et al., "Synthetic Data from Diffusion Models Improves ImageNet Classification", 2023, Tables 3–4. https://arxiv.org/abs/2304.08466
24. DeVries & Taylor, "Dataset Augmentation in Feature Space", ICLR-W 2017. https://arxiv.org/abs/1702.05538
25. Hernández-García & König, "Data augmentation instead of explicit regularization", 2018 (v5 2020), Tables 2–3, §5.2. https://arxiv.org/abs/1806.03852
26. Geiping et al., "How Much Data Are Augmentations Worth?", ICLR 2023, §3.1, Fig. 2. https://arxiv.org/abs/2210.06441
27. Gontijo-Lopes et al., "Affinity and Diversity: Quantifying Mechanisms of Data Augmentation", 2020, Def. 1–2, Fig. 5. https://arxiv.org/abs/2002.08973
28. Balestriero, Bottou & LeCun, "The Effects of Regularization and Data Augmentation are Class Dependent", NeurIPS 2022. https://arxiv.org/abs/2204.03632
29. Buslaev et al., "Albumentations: fast and flexible image augmentations", Information 2020, §1. https://arxiv.org/abs/1809.06839
30. Albumentations docs, "Supported targets by transform". https://albumentations.ai/docs/reference/supported-targets-by-transform/
31. Albumentations docs, "Semantic Segmentation". https://albumentations.ai/docs/3-basic-usage/semantic-segmentation/
32. Albumentations docs, "Choosing Augmentations for Model Generalization". https://albumentations.ai/docs/3-basic-usage/choosing-augmentations/
33. Albumentations API, `PadIfNeeded` (`fill`, `fill_mask`). https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/pad/
34. Albumentations API, crops (`CropNonEmptyMaskIfExists`). https://albumentations.ai/docs/api-reference/albumentations/augmentations/crops/transforms/
35. torchvision docs, "Transforming and augmenting images" (v2, performance). https://docs.pytorch.org/vision/stable/transforms.html
36. torchvision docs, "Getting started with transforms v2" (TVTensor dispatch). https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html
37. torchvision source, `transforms/v2/functional/_geometry.py` (`resize_mask` and mask kernels use NEAREST). https://github.com/pytorch/vision/blob/main/torchvision/transforms/v2/functional/_geometry.py
38. torchvision source, `transforms/v2/_geometry.py` (per-type `fill` dict). https://github.com/pytorch/vision/blob/main/torchvision/transforms/v2/_geometry.py
39. kornia docs, `kornia.augmentation` (GPU batches, benchmark). https://kornia.readthedocs.io/en/latest/augmentation.html
40. kornia docs, `AugmentationSequential` (`data_keys`, mask NEAREST). https://kornia.readthedocs.io/en/latest/augmentation.container.html
41. PyTorch docs, "Reproducibility" (DataLoader seeding). https://docs.pytorch.org/docs/stable/notes/randomness.html
42. PyTorch docs, `torch.nn.CrossEntropyLoss` (`ignore_index`, default −100). https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
