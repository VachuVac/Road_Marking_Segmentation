# Combining (stacking / composing) image augmentations for segmentation, and the limits of combining

Scope: how to combine transforms in one pipeline. The individual transforms are already covered in
`docs/research/data_augmentation.md` and `docs/research/image_augmentation_general.md`, so they are not
repeated here. All sources were accessed 2026-11-18. Code sources are the `master`/`main` branches as fetched
that day. **[CLS]** marks evidence from image classification or detection that is being transferred to
segmentation. Arithmetic marked "(our calculation)" is derived from the cited parameters and is not stated in
the source.

## Q1. How do established pipelines stack transforms?

### Takeaway
There are two families. Segmentation and medical pipelines (nnU-Net, mmsegmentation) chain a **fixed list** of
transforms, each gated by its own **independent, low probability** (0.1–0.3 in nnU-Net). Any number can fire
together, but the expected number per sample is small (about 1.65 random ops in nnU-Net 2D, plus mirroring).
Classification policies pick from a pool: AutoAugment uses 2-op sub-policies, RandAugment N ops at shared
magnitude M (N = 1–3), and TrivialAugment exactly 1 op. AugMix *mixes* short chains (depth 1–3) instead of
lengthening one chain.

### Cited Findings
**nnU-Net v2 default `get_training_transforms`, in order** (2D case, `do_dummy_2d_data_aug` = False) — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
1. `SpatialTransform`. Elastic deformation is **off** (`p_elastic_deform=0`). Rotation `p_rotation=0.2`, range ±180° for 2D patches with aspect ratio ≤ 1.5 (±15° otherwise). Scaling `p_scaling=0.2`, range (0.7, 1.4), synchronised across axes. Segmentation border is constant -1, later mapped to 0. No random crop inside this transform.
2. `GaussianNoiseTransform`: variance (0, 0.1), `apply_probability=0.1`.
3. `GaussianBlurTransform`: sigma (0.5, 1.0), `p_per_channel=0.5`, `apply_probability=0.2`.
4. `MultiplicativeBrightnessTransform`: (0.75, 1.25), `apply_probability=0.15`.
5. `ContrastTransform`: (0.75, 1.25), `preserve_range=True`, `apply_probability=0.15`.
6. `SimulateLowResolutionTransform`: scale (0.5, 1), `p_per_channel=0.5`, `apply_probability=0.25`.
7. `GammaTransform` on the **inverted** image: gamma (0.7, 1.5), retain stats, `apply_probability=0.1`.
8. `GammaTransform` (not inverted): gamma (0.7, 1.5), `apply_probability=0.3`.
9. `MirrorTransform` over all spatial axes. Then come mask handling, label remapping, and the cascade, region and deep-supervision transforms.
10. All of these are wrapped in a single `ComposeTransforms`, so every transform is evaluated on every sample, each with its own independent probability.

**nnU-Net details**
- The trainer has no `p_per_sample` parameter. Probabilities come from the `RandomTransform` wrappers and the `p_*` arguments — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
- (our calculation from the probabilities above) Expected number of randomly gated ops per sample = 0.2+0.2+0.1+0.2+0.15+0.15+0.25+0.1+0.3 = **1.65**, plus mirroring.
  - P(no intensity op at all) = 0.9·0.8·0.85·0.85·0.75·0.9·0.7 ≈ **0.25**.
  - P(no rotation and no scaling) = 0.8·0.8 = **0.64**.
  - P(blur and low-res simulation together) = 0.2·0.25 = **0.05** before the per-channel gates.
  - So degradations *can* stack, but they rarely do.

**mmsegmentation Cityscapes base pipeline** (used by SegFormer configs) — [cityscapes.py](https://github.com/open-mmlab/mmsegmentation/blob/main/configs/_base_/datasets/cityscapes.py)
- Train order: `RandomResize(scale=(2048,1024), ratio_range=(0.5,2.0), keep_ratio=True)` → `RandomCrop(crop_size, cat_max_ratio=0.75)` → `RandomFlip(prob=0.5)` → `PhotoMetricDistortion`.
- Test: a deterministic `Resize` only.

**mmsegmentation `PhotoMetricDistortion`** — [transforms.py](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/datasets/transforms/transforms.py)
- Docstring: "Apply photometric distortion to image sequentially, every transformation is applied with a probability of 0.5."
- Order: brightness → contrast (mode 0) → BGR→HSV → saturation → hue → HSV→BGR → contrast (mode 1). "The position of random contrast is in second or second to last."
- Defaults: `brightness_delta=32`, `contrast_range=(0.5,1.5)`, `saturation_range=(0.5,1.5)`, `hue_delta=18`.

**AutoAugment [CLS]** — [Cubuk et al. 2018](https://arxiv.org/abs/1805.09501)
- A policy has 5 sub-policies. Each sub-policy is "two image operations to be applied in sequence", and each operation has a probability (11 discrete values) and a magnitude (10 discrete values).
- "For every image in a mini-batch, we choose a sub-policy uniformly at random." The final policy concatenates the best 5 policies into 25 sub-policies.
- Order on CIFAR: "we first apply the baseline augmentation provided by the existing baseline methods, then apply the AutoAugment policy, then apply Cutout."
- The learned CIFAR-10 and ImageNet policies are "mostly color-based".
- The search cost (Table 1, P100 GPU-hours) was 5000 for CIFAR-10, 1000 for SVHN and 15000 for ImageNet.

**RandAugment [CLS]** — [Cubuk et al. 2020](https://arxiv.org/abs/1909.13719)
- Selects N transforms "with uniform probability" (code: `np.random.choice(transforms, N)`) from 14 ops, including identity. One shared magnitude M: "a single global distortion M may suffice for parameterizing all transformations".
- Chosen settings: CIFAR-10 N=3; CIFAR-100 WRN-28-2 N=1, M=2 and WRN-28-10 N=2, M=14; SVHN N=3; ImageNet ResNet-50 N=2, M=9 and EfficientNet-B7 N=2, M=28; COCO detection N=1, M=5–6.
- **Inconsistency:** the text describes a 0–10 magnitude scale, but reports M=14, 17 and 28. Section 4.2 also says N was selected from {1}, which conflicts with N=3 in Appendix A.2.1. Treat M values as comparable only within the paper.

**TrivialAugment [CLS]** — [Müller & Hutter 2021](https://arxiv.org/abs/2103.10158)
- "TA only applies a single augmentation to each image". The op is sampled uniformly, and the strength uniformly from {0,…,30}.
- "Unlike previous work, we do not generate complex distributions out of stochastic combinations of augmentation methods."

**AugMix [CLS]** — [Hendrycks et al. 2020](https://arxiv.org/abs/1912.02781)
- k=3 chains. Each chain is "composing from one to three randomly selected augmentation operations".
- Chains are mixed with Dirichlet weights, then skip-mixed with the original using a Beta weight.

**Albumentations containers** — [Albumentations pipelines docs](https://albumentations.ai/docs/2-core-concepts/pipelines/)
- `Compose(p)`: "If a random check (`< p`) fails, the input data is returned unchanged". This differs from the `p` of the children.
- `OneOf`: the child is "chosen randomly based on their individual `p` values", normalised within the block. The block's `p` decides whether any child runs.
- `SomeOf(n, replace=False)`: selects exactly n children uniformly, "regardless of their individual `p` values". Then "Each selected transform is only applied if its own individual `p` value passes."
- `Sequential`: runs its children in order, each still checking its own `p`.

**torchvision v2** — [torchvision transforms docs](https://docs.pytorch.org/vision/stable/transforms.html)
- `RandomApply`: "Apply randomly a list of transformations with a given probability". `RandomChoice`: "Apply single transformation randomly picked from a list". `RandomOrder`: "Apply a list of transformations in a random order."
- CutMix and MixUp are "meant to be used on batches rather than on individual images".

### Inferences
- The segmentation baselines most relevant to our candidate models (nnU-Net; SegFormer via mmseg) do **not** use RandAugment-style policy search. They use a fixed chain with independent gates. Geometry comes first, with scale-jitter → crop → flip. Intensity ops come after, at p ≈ 0.1–0.5 each. This is the direct precedent for our pipeline.
- In Albumentations, `SomeOf(n=1–2)` over a photometric group with child `p=1` reproduces the RandAugment N-op idea. `OneOf` reproduces TrivialAugment's one-op-per-image idea.
- Remember that `SomeOf` multiplies the child `p` after selection. A child with `p=0.5` inside `SomeOf(n=2)` fires about half as often as one might expect.
- nnU-Net applies elastic and photometric ops to grayscale/medical intensities. Its gamma and inverted-gamma ops have no direct RGB analogue for white/yellow paint. The *structure* (low independent probabilities) transfers better than the specific ops.

### Gaps
- I did not re-verify the nnU-Net v1 (batchgenerators) `default_2D_augmentation_params` file. The values above are from v2 (`nnunetv2`). The default `MirrorTransform` per-axis probability was not quoted in the fetched excerpt.
- No source states an "optimal expected number of ops per sample" for segmentation.

## Q2. Does stacking more augmentations help or hurt?

### Takeaway
Evidence is mostly classification. More ops (larger N) and stronger magnitude help more as the model and dataset
grow. Long composed chains "drift off the data manifold" (AugMix). Stronger augmentation raises average accuracy
while silently hurting some classes (Balestriero). Strong or inconsistent augmentation helps most on *small* data
but fades at scale (Geiping). Small models want weaker augmentation (YOLOX). Our case (≈860 images, but many
tiles; a large pretrained encoder) sits in the middle, so the right strength must be found on validation, not
copied.

### Cited Findings
**RandAugment [CLS]** — [Cubuk et al. 2020](https://arxiv.org/abs/1909.13719)
- "larger networks demand larger data distortions for regularization", and "the optimal distortion magnitude increases monotonically with training set size".
- Optimal M on CIFAR-10 grows with model size: WRN-28-2 = 4, WRN-28-10 = 5, Shake-Shake = 9, PyramidNet = 7.
- Smaller training sets gain more from augmentation ("3.0% versus 1.5%").
- "the median validation accuracy due to RandAugment improves as the number of transformations is increased", and "even with only two transformations, RandAugment leads to more than 1% improvement".
- Per-op average gains (Table 5, %): rotate 1.3, shear-x 0.9, shear-y 0.9, translate-x/y 0.4, autoContrast 0.1, sharpness 0.1, identity 0.1, contrast 0.0, color 0.0, brightness 0.0, equalize -0.0, solarize -0.1, posterize -0.3. "posterize seems to hurt all subsets of all sizes."
- "a small proxy task may provide a sub-optimal indicator of performance on a larger task."
- ImageNet ResNet-50 baseline → RA: 76.3 → 77.6 top-1. COCO detection ResNet-101, baseline / AA / RA: 38.8 / 40.4 / 40.1 mAP.

**TrivialAugment [CLS]** — [Müller & Hutter 2021](https://arxiv.org/abs/2103.10158)
- One op per image matches or beats multi-op searched policies. CIFAR-100 WRN-28-10: TA 84.33±.17 vs RA 83.3 vs AA 82.9. ImageNet ResNet-50: TA 78.07±.27 vs RA/AA 77.6. SVHN is the exception, where RA is slightly better: 99.0 vs 98.9.
- A bigger op pool is not automatically better: "TA performs worse on the full augmentation space than on all other augmentation spaces". On SVHN Core / CIFAR-10 the full space scores 97.63 / 97.24 vs Wide 98.11 / 97.46.
- "We can throw away 4 of 14 augmentations and still obtain performance close to the original performance".
- Strength randomness matters: "randomness in the chosen strengths appears to be very important", which points to "a mixture of strong and weak augmentations".
- "TA does not work out-of-the-box for object detection setups and also needs tuning to work for this task."

**AugMix [CLS]** — [Hendrycks et al. 2020](https://arxiv.org/abs/1912.02781)
- "directly composing augmentation primitives in a chain … can cause the image to quickly degrade and drift off the data manifold". Mixing several short chains mitigates this.
- Ablation (WRN, CIFAR-10-C / CIFAR-100-C mean corruption error):
  | Variant | CIFAR-10-C | CIFAR-100-C |
  |---|---|---|
  | Standard | 26.9% | 53.3% |
  | Random AutoAugment chains | 17.0% | 43.6% |
  | + JSD consistency loss | 14.7% | 40.8% |
  | AugmentAndMix, no JSD | 13.1% | 39.8% |
  | AugMix | 11.2% | 35.9% |
- Clean CIFAR-10 error: 5.4% → 5.1%.
- AugMix deliberately excludes ops that overlap the test corruptions (contrast, color, brightness, sharpness, Cutout, noise, blur).

**Affinity and Diversity [CLS]** — [Gontijo-Lopes et al. 2020](https://arxiv.org/abs/2002.08973)
- Multi-factor policies ("FlipLR+Crop+Cutout and RandAugment") "greatly improve performance".
- Several low-Affinity (off-distribution) augmentations still help: FlipLR+Crop(32)+Cutout(16) has Affinity below −15% and is still >2% above the clean CIFAR-10 baseline (89.7±0.1%). "Diversity is complementary".

**Class-dependent harm [CLS]** — [Balestriero, Bottou & LeCun 2022](https://arxiv.org/abs/2204.03632)
- ResNet-50 on ImageNet: "barn spider" falls from 68% to 46% "only by introducing random crop DA". "Academic gown" goes from 62% to 40% "steadily as τ decreases", where τ is the crop lower bound.
- Per-class accuracy is not improved by DA for 4.4% of the 1000 classes (95% confidence).
- Random crop "seems to loose its label-preserving property when less than 30% of the image is kept".
- ColorJitter and CutOut "exhibit the same per-class behaviors".

**Data size [CLS]** — [Geiping et al. 2023](https://arxiv.org/abs/2210.06441)
- "diverse but inconsistent augmentations provide large gains for smaller sizes but are hindrances at scale" (CINIC-10, ResNet-18).
- "at 50 000 base samples TrivialAug generates effectively 100 000 extra samples".
- Exchange rate (Table 1, CINIC-10, ResNet-18): Flips&Crops 0.99 vs TrivialAug&Flips&Crops 0.70 at 1× repetition, and 3.72 vs 2.86 at 8×.

**Model size [Detection]** — [Ge et al. 2021, YOLOX](https://arxiv.org/abs/2107.08430)
- "it is better to weaken the augmentation for small models like YOLOX-Nano". For small models they remove MixUp and narrow mosaic scale from [0.1, 2.0] to [0.5, 1.5], which takes YOLOX-Nano from 24.0 to 25.3 AP.
- "For large models, we also found that stronger augmentation is more helpful": MixUp takes YOLOX-L from 48.6 to 49.5 AP.

**Train/test gap from strong geometric augmentation [CLS]** — [Touvron et al. 2019, FixRes](https://arxiv.org/abs/1906.06423)
- RandomResizedCrop at train vs centre crop at test creates an apparent object-size mismatch. ResNet-50 on ImageNet: train 224 / test 224 = 77.0%, test 288 (no fine-tune) = 78.4%.
- Fine-tuning at test resolution reaches 79.0% (test 384).

### Inferences
- **Transfer caveat:** all the N/M and "more ops" evidence is classification or detection. No paper I found sweeps N or M for semantic segmentation.
- Segmentation adds a risk classification does not have. Pixel labels of thin markings can be destroyed by aggressive geometry, for example through interpolation or by a crop that keeps only a sliver of a line. This argues for conservative stacking of *geometric* ops.
- Our DINOv3, SegFormer and pretrained-U-Net encoders are large, which favours somewhat stronger augmentation (RandAugment, YOLOX). The labelled set is small (≈860 images), which also favours augmentation (Geiping, RandAugment). Neither argues for *many simultaneous* photometric ops; TrivialAugment shows one op per image is competitive.
- Balestriero's result transfers as a warning about *sub-populations*. Monitor IoU per marking type (thin lines vs arrows vs zebra) and per colour (yellow vs white), not only global IoU, when adding augmentations.
- FixRes applies directly to the scale range. If training uses random scale and inference runs at native tile scale, the scale distribution should be centred on 1.0 (e.g., 0.75–1.33 as already proposed). Otherwise apparent marking width differs between training and test.

### Gaps
- No segmentation-specific "over-augmentation" study with numbers was found within budget.
- I did not obtain Fig. 3 magnitude values for the RandAugment dataset-size sweep (they are not in the text).

## Q3. Order of operations and why to compose geometry into one warp

### Takeaway
The established order is geometry (scale/rotate/crop) first, then flips, then photometric ops, then degradations,
then normalisation. nnU-Net and Albumentations both fold rotation, scale, shear, translation (and in nnU-Net also
elastic and crop) into **one** sampling grid or matrix, so each pixel is interpolated once. Stacking separate
`Rotate`, `RandomScale` and `ElasticTransform` calls resamples the image several times. For few-pixel-wide markings
this is avoidable blur. Exact D4 ops (90° rotations, flips) are lossless and can be added freely.

### Cited Findings
**nnU-Net v2 `SpatialTransform`: one grid, one resampling** — [batchgeneratorsv2 spatial.py](https://github.com/MIC-DKFZ/batchgeneratorsv2/blob/master/batchgeneratorsv2/transforms/spatial/spatial.py)
- The affine matrix is built once (`affine = create_affine_matrix_3d(angles, scales)`). Elastic offsets are added to the same grid (`grid += offsets`), and the affine is applied to that grid (`grid = torch.matmul(grid, …affine.T…)`).
- The crop centre is also folded into the grid (`grid += (new_center - mn)`).
- The image is then resampled once with `grid_sample`, mode `bilinear` by default. When no spatial op is sampled, a plain crop is used instead.
- The segmentation is resampled with the same grid by per-label linear interpolation followed by argmax (`mode_seg='bilinear'` default, scale factor 1000, `seg_tiebreak='nearest'`), not by nearest-neighbour.

**Albumentations `Affine`: one matrix, one warp** — [Albumentations geometric transforms source](https://github.com/albumentations-team/albumentations/blob/main/albumentations/augmentations/geometric/transforms.py)
- Builds one matrix with `fgeometric.create_affine_transformation_matrix(` from translate, shear, scale and rotate. `apply` calls `fgeometric.warp_affine(` once. The mask is warped with the same matrix and `mask_interpolation`.
- `ShiftScaleRotate` is now a subclass of `Affine` and warns: "ShiftScaleRotate is a special case of Affine transform. Please use Affine transform instead."
- API defaults: `interpolation=1` (linear), `mask_interpolation=0` (nearest), `border_mode=0` (constant), `p=0.5` — [Albumentations Affine API](https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/transforms/)
- The docs page itself does not explicitly state "single interpolation". That fact comes from the source code.

**torchvision**
- `RandomAffine` takes degrees, translate, scale and shear in one transform ("Random affine transformation the input keeping center invariant"). The docs do not explicitly say it is a single resampling. The docs advise uint8 tensors and bilinear/bicubic resize, and the example pipeline ends with `ToDtype(float32, scale=True)` → `Normalize` — [torchvision transforms docs](https://docs.pytorch.org/vision/stable/transforms.html)

**Order in reference pipelines**
- mmseg: `RandomResize` → `RandomCrop` → `RandomFlip` → `PhotoMetricDistortion` — [cityscapes.py](https://github.com/open-mmlab/mmsegmentation/blob/main/configs/_base_/datasets/cityscapes.py)
- nnU-Net: `SpatialTransform` (rotation + scale + crop in one grid) → noise → blur → brightness → contrast → low-res → gamma → mirror — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
- nnU-Net extracts a *larger* initial patch so rotation and scaling do not pull border padding into the final patch. `initial_patch_size` is computed by `get_patch_size` from the rotation range and a scale range of (0.85, 1.25) — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
- AutoAugment [CLS]: baseline (flip/crop) → policy → Cutout — [Cubuk et al. 2018](https://arxiv.org/abs/1805.09501)

### Inferences
- **Crop vs rotation.** Crop an *oversized* window first (for 512 px output, ≥ 512·√2 ≈ 725 px for arbitrary rotation, plus scale headroom). Then apply one `Affine` (rotate + scale + translate), then centre-crop to 512. Alternatively, do it nnU-Net-style in one grid. This avoids constant-fill corners that would be labelled background and wastes less CPU than warping the full 8000 px image. This is our design reasoning, following nnU-Net's enlarged-patch approach.
- Use exact `SquareSymmetry`/D4 for the 90° part of rotation. Then the `Affine` rotation range only needs to cover ±45°, which reduces interpolation and corner loss.
- **Repeated interpolation.** Each bilinear resampling is a low-pass filter. Chaining k warps compounds the smoothing on 2–5 px lines and on yellow/white edges. For the mask, chained nearest-neighbour warps accumulate jagged, shifted boundaries, which can break 1–2 px lines. This is our reasoning; the sources here only establish that the reference libraries deliberately use one warp.
- Do not put a separate `Downscale`/blur step *before* geometry. Photometric and degradation ops should run after the single warp so their magnitude is not altered by resampling.
- Mask interpolation: Albumentations uses nearest by default. nnU-Net uses per-label linear + argmax, which gives smoother boundaries. For binary thin lines, nnU-Net's approach (or warping a soft mask and thresholding at 0.5) is a candidate worth comparing visually.

### Gaps
- I found no primary-source quantitative study of how repeated resampling erodes thin structures or degrades segmentation IoU. This is a reasoning-only claim and should be checked with a quick visual or IoU test (warp a mask k times and measure IoU against a single warp).
- Albumentations' elastic implementation (`ElasticTransform`) was not in the fetched file, so whether it can share a grid with `Affine` is unverified. As far as the fetched code shows, it is a separate transform and therefore a second resampling.

## Q4. Incompatible or redundant combinations

### Takeaway
The clearest documented harms are long composed chains (AugMix) and degradation stacking. Reference pipelines keep
blur, low-res and noise as separate low-p gates (nnU-Net joint probability ≈ 5%), and AugMix excludes the ops that
would duplicate the test corruptions. Mixup on top of large scale jitter did not help in Copy-Paste. Copy-Paste
itself used only scale-jitter + flip (no rotation, no photometric) and was additive to large scale jitter. For our
task, colour-removing ops (grayscale, strong hue) and elastic deformation conflict with the label semantics
(colour cue; rigid straight paint).

### Cited Findings
- **Compounded chains degrade images [CLS]:** composing primitives "can cause the image to quickly degrade and drift off the data manifold". The fix is to mix several short chains (depth 1–3) — [AugMix](https://arxiv.org/abs/1912.02781)
- **Degradation ops in nnU-Net** are independent low-probability gates: noise 0.1, blur 0.2 (×0.5 per channel), low-res 0.25 (×0.5 per channel). They can co-occur but rarely do — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
- **Overlapping ops removed [CLS]:** AugMix removed "contrast, color, brightness, sharpness, and Cutout" and uses no noise or blur, so that test corruptions are "encountered only at test time" — [AugMix](https://arxiv.org/abs/1912.02781)
- **Copy-Paste combined with scale jitter** (Mask R-CNN EfficientNet-B7 FPN, COCO) — [Ghiasi et al. 2021](https://arxiv.org/abs/2012.07177)
  - "Copy-Paste is additive to large scale jittering augmentation" (LSJ = resize 0.1–2.0; SSJ = 0.8–1.25). On 10% of COCO: +6.9 box AP over SSJ and +4.8 over LSJ.
  - Full COCO with LSJ: 48.5/42.7 → 50.0/43.7 box/mask AP. Jitter combos (box/mask AP): SSJ+SSJ 48.1/42.1, SSJ main+LSJ pasted 47.7/41.8, LSJ main+SSJ pasted 49.7/43.5, LSJ+LSJ 50.0/43.7.
  - Pre-pasting transforms: "random scale jittering and random horizontal flipping on each of them", applied independently. "We do not use geometric transformations" such as rotation. **No photometric pre-pasting augmentation is described.**
  - Blending: a Gaussian filter on the alpha mask, but "simply composing without any blending has similar performance" (50.0/43.7 both ways).
  - "mixup data augmentation does not help when it is used with large scale jittering."
  - Additive with self-training: baseline 48.5/42.7, self-training 50.0/44.0, Copy-Paste 50.0/43.7, both 51.4/45.0.
  - PASCAL VOC 2012 semantic segmentation with Copy-Paste pre-training: 83.9 → 86.6 mIoU.
- **Colour-removing ops:** Balestriero et al. report that ColorJitter produces the same class-dependent harm pattern as random crop (figures only, no numbers in text) — [Balestriero et al. 2022](https://arxiv.org/abs/2204.03632)
- **Auto-augment policies in torchvision v2:** the docs do not state mask support for AutoAugment, RandAugment, TrivialAugmentWide or AugMix. CutMix and MixUp are batch-level ops described for "images and labels" — [torchvision transforms docs](https://docs.pytorch.org/vision/stable/transforms.html)
- **Elastic + affine:** nnU-Net v2 composes them in one grid but sets `p_elastic_deform=0` by default — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py); [spatial.py](https://github.com/MIC-DKFZ/batchgeneratorsv2/blob/master/batchgeneratorsv2/transforms/spatial/spatial.py)

### Inferences
- **Blur + Downscale + JPEG:** put them in one `OneOf` (as already proposed in `data_augmentation.md`) rather than independent gates. Each is a low-pass or quantising loss, and stacking them can erase a 2–3 px line, which then becomes a positive label with no visible evidence. That teaches the model to hallucinate. This follows AugMix's manifold-drift argument and nnU-Net's low joint probability.
- **Colour jitter + grayscale:** a `ToGray` sample discards the white-vs-yellow cue, and colour jitter on top is wasted. If grayscale is used at all, put it in a `OneOf` with the colour ops at low p, never both.
- **CutMix/Mixup + heavy geometry for segmentation:** Mixup blends two label maps, and soft labels on 2-px lines are of doubtful value. The Copy-Paste paper found mixup no help on top of LSJ (instance segmentation, [CLS-like]). There is no evidence for our binary task. Lowest priority, and if tried, run it alone, not on top of strong geometry.
- **Copy-paste and photometric order:** Ghiasi's protocol transforms source and destination geometrically before pasting, with no photometric step. For drone photos with varied lighting, applying photometric ops *after* pasting (to the composite) keeps pasted markings consistent with the background illumination. Applying them before pasting (to the source only) would create lighting mismatches that act as a shortcut cue. This is our inference; the paper does not test it.
- **Elastic + affine:** if elastic is used, use a library that folds both into one grid (batchgeneratorsv2 `SpatialTransform`) to avoid two resamplings. For rigid straight paint, keep elastic off by default (nnU-Net also defaults it off).

### Gaps
- No primary source quantifies blur+downscale+JPEG stacking harm, or photometric-before vs after pasting.
- No segmentation-specific CutMix-on-top-of-geometry study was found within budget. Semi-supervised CutMix and ClassMix are covered in `image_augmentation_general.md`.

## Q5. Fixed strength, schedule, or switch-off at the end?

### Takeaway
Switching off the strong augmentations for the last part of training is supported in classification (He et al.
2019: +0.2 to +2.1 points) and detection (YOLOX: last 15 of 300 epochs). Standard augmentation (crop/flip) is kept
on. Strength itself should be tuned on the real task at full data size, not on a proxy (RandAugment). Random
per-sample strength is preferable to one fixed magnitude (TrivialAugment). nnU-Net uses a fixed pipeline and no
schedule.

### Cited Findings
- **YOLOX [Detection]:** "We adopt the MixUp and Mosaic implementation in our model and close it for the last 15 epochs", out of 300 epochs with 5 warm-up epochs. It also reports that "ImageNet pre-training is no more beneficial" with strong augmentation — [Ge et al. 2021](https://arxiv.org/abs/2107.08430)
- **He et al. 2019 [CLS + detection]:** strong augmentation causes "a considerable gap between clean and augmented data". Fix: "switch off these intensive data augmentation methods at the last few training epochs", while preserving "the standard data augmentation during refinement" — [He et al. 2019](https://arxiv.org/abs/1909.09148)
  | Setting | Mixup | AutoAugment | Standard aug |
  |---|---|---|---|
  | CIFAR-100, PreActResNet-18 (400 epochs + 50 refinement) | 78.95 → 80.85 | 79.33 → 80.09 | 75.79 → 76.06 |
  | CIFAR-10, PreActResNet-18 | | | 94.63 → 94.48 (slight drop) |
  | ImageNet, ResNet-50 (20 refinement epochs) | 77.47 → 77.69 | 77.83 → 77.98 | |
  | PASCAL VOC 2007 detection (mAP; standard = 72.0) | 67.4 → 73.3 | 70.5 → 73.1 | |
- **Slingshot [CLS]:** turning augmentation off can improve accuracy "quite rapidly" (Rotate 20°, switched off at 55k steps, CIFAR-10 WRN-28-2; no numeric gain given). FlipUD(100%) "decreases test accuracy by almost 50%", but used "for only the first third of training, final test accuracy is above the baseline" — [Gontijo-Lopes et al. 2020](https://arxiv.org/abs/2002.08973)
- **Proxy tasks:** "a small proxy task may provide a sub-optimal indicator of performance on a larger task", and a fixed magnitude learned on a proxy is "clearly sub-optimal" — [RandAugment](https://arxiv.org/abs/1909.13719)
- **Random strength:** "randomness in the chosen strengths appears to be very important for good performance" — [TrivialAugment](https://arxiv.org/abs/2103.10158)
- **Test resolution:** a cheap fine-tune at test resolution closes the train/test gap from random-resize augmentation. ResNet-50 77.0% → 79.0% — [FixRes](https://arxiv.org/abs/1906.06423)
- **nnU-Net:** a single fixed `ComposeTransforms` is used for all epochs. No schedule appears in the default trainer — [nnUNetTrainer.py](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)

### Inferences
- A cheap, low-risk experiment for our setup: train with the full pipeline, then train the final ~5–10% of epochs with only D4 + mild scale (the "standard" augmentation) and compare val IoU. He et al. show the gain is largest for the strongest or most off-distribution ops and can be zero or negative for standard augmentation.
- Sample magnitudes uniformly within a range per sample (Albumentations already does this) rather than fixing one value. Tune the upper bound of each range on val at the full training-set size, one family at a time.
- Selection must be done on the clean, un-augmented validation split by place (already the plan). The gaps between train-loss curves on augmented data and val loss are expected (He et al.'s "gap") and are not by themselves a sign of overfitting.

### Gaps
- No segmentation-specific study of augmentation switch-off or curricula was found within budget. All schedule evidence is classification or detection.
- The YOLOX paper gives no ablation number for the "last 15 epochs" switch-off alone (42.0% AP is reported for the configuration).
