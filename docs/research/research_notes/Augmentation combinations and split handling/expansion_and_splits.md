# Growing the dataset with augmentation (online vs offline) and where augmented variants belong in train/val/test

Context: binary segmentation of thin road markings in drone orthophotos of accident sites; 1227 images (1920-8000 px), split by place (GPS within 300 m, all visits grouped) into about 860 train / 180 val / 180 test images; training on 512 px tiles; ~60 GB VRAM. Notes current as of 2026-11-18.

## Q1. Online (on the fly) vs offline (pre-generated N copies) augmentation for enlarging the training set

### Takeaway
The primary sources and official tooling describe augmentation as stochastic and applied every time a sample is drawn: a fresh random variant each epoch, nothing written to disk. Pre-generating N fixed copies only ever shows the model N variants per image. With online augmentation, "dataset size" is not a meaningful number. The number of distinct images (and places) stays at about 860; what grows is the number of distinct views the model sees, which is (epochs x tiles per epoch).

### Cited Findings
- PyTorch's official data-loading tutorial reads images and applies transforms inside `__getitem__`: "An image is read from the file on the fly" and "Transforms are applied on the read image". It notes "This is memory efficient because all the images are not stored in the memory at once but read as required", and that "Since one of the transforms is random, data is augmented on sampling". DataLoader can "Load the data in parallel using `multiprocessing` workers." — [PyTorch data loading tutorial](https://docs.pytorch.org/tutorials/beginner/data_loading_tutorial.html)
- Albumentations describes the online model: "You don't enumerate all possible variants." "Every time the data loader serves an image, the pipeline generates a fresh random variant." The page does not explicitly compare this with pre-generating copies offline. — [Albumentations, "What Is Image Augmentation?"](https://albumentations.ai/docs/1-introduction/what-are-image-augmentations/)
- Fort et al. (arXiv 2105.13343, 2021/2022) state that "it is standard practice to draw a single sample from the data augmentation procedure" for each image in a minibatch, i.e. a new random sample each time an image is visited. They also argue that "variance which arises from the data augmentation process harms generalization" (see Q2). — [Fort et al., arXiv:2105.13343](https://arxiv.org/abs/2105.13343)
- Multigrain (Berman et al. 2019) notes that with standard sampling, augmented versions of the same image appear only in different epochs. This is the online default that "repeated augmentation" modifies. — [Berman et al., arXiv:1902.05509 (ar5iv HTML)](https://ar5iv.labs.arxiv.org/html/1902.05509)

### Inferences
- Offline pre-generation draws a finite sample (N copies per image) from the same random augmentation distribution that online augmentation resamples every epoch. Online covers a strict superset of that diversity, and it costs no disk. With 512 px random crops from 1920-8000 px images, the number of distinct crop positions alone is enormous, so a fixed N-copy set throws most of that away.
- Offline copies have two practical uses: (a) very expensive transforms that bottleneck the dataloader (not the case for flips, rotations or color jitter on a 60 GB VRAM server), and (b) bit-exact reproducibility of the training data. Reproducibility of online augmentation is normally achieved by seeding (worker seeds, a fixed generator) rather than by freezing copies. That is an inference: no primary source comparing the two on reproducibility was found.
- The right way to report "augmentation enlarged the data" in an academic write-up: state the number of source images and places, the tiles per epoch, the number of epochs, and the augmentation pipeline with its probabilities. Do not claim an "N-fold larger dataset". Augmented views are correlated with their source and are not independent samples.
- If the user still wants offline copies, generate them from training-split images only, after the place-based split (see Q3-Q5).

### Gaps
- I found no peer-reviewed primary study that directly benchmarks "pre-generate N fixed copies" against "resample each epoch" for segmentation with identical compute. The Shorten & Khoshgoftaar 2019 survey (Journal of Big Data), which discusses offline vs online augmentation, could not be fetched (Springer redirect/login). Its wording is therefore not quoted here.
- Goodfellow et al., *Deep Learning*, ch. 7.4: the online HTML page could not be parsed by the fetch tool, so no verbatim quote is included.

## Q2. Is an offline-enlarged dataset equivalent to more epochs of online augmentation? Evidence from repeated or batch augmentation

### Takeaway
Roughly yes, in compute terms: showing each image N times (as N stored copies, or as N epochs of online augmentation) gives the model about the same number of augmented views. Offline copies are just a frozen, less diverse version of that. Three primary papers show a related but distinct effect: placing several different augmentations of the same image in the same batch (repeated or batch augmentation) can beat the one-sample-per-image default, even at equal numbers of parameter updates. That is a batch-composition choice, not a reason to store copies on disk.

### Cited Findings
- **Hoffer et al., "Augment Your Batch" (arXiv 1901.09335; CVPR 2020).** Batch augmentation (BA) means "replicating instances of samples within the same batch with different data augmentations". It uses M copies per sample, "effectively using a larger M⋅B batch at each step". The paper states "Batch augmentation acts as a regularizer and an accelerator, increasing both generalization and performance scaling." — [arXiv abstract](https://arxiv.org/abs/1901.09335); [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1901.09335)
  - Control for "just training longer": the paper compares BA with regime adaptation (RA), where "the number of epochs is increased so that the number of iterations is fixed when using a larger batch". Table 4 results (baseline / RA / BA): ResNet44 CIFAR10 (M=10) 93.07% / 93.07% / 93.48%; ResNet50 ImageNet (M=4) 76.3% / 75.7% / 76.86%; AlexNet ImageNet (M=8) 58.25% / 57.6% / 62.31%. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09335)
  - Table 3 (baseline → BA): ResNet44 CIFAR10 93.07% → 93.78% (M=40); ResNet44+cutout 93.7% → 95.43% (M=40); VGG+cutout 93.82% → 95.32% (M=32); DARTS 97.11% → 97.64% (M=10); AlexNet ImageNet 58.25% → 62.31% (M=8); ResNet50 ImageNet 76.3% → 76.86% (M=4). ResNet44+cutout with BA reached 94.15% in 23 epochs, against 93.07% for the baseline over 100 epochs. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09335)
  - Venue note: the arXiv page lists no venue. The CVPR 2020 open-access PDF exists (CVF URL `openaccess.thecvf.com/content_CVPR_2020/papers/Hoffer_Augment_Your_Batch_...pdf`) but returned HTTP 403 to the fetch tool.
- **Berman et al., "MultiGrain" (arXiv 1902.05509, 2019).** Section 3.3, "Batching with repeated augmentation (RA)", forms batches by "sampling ⌈|ℬ|/m⌉ different images from the dataset" and transforming them "up to m times by a set of data augmentations to fill the batch". The paper says "We use m = 3 data-augmented repetitions per batch". RA batch sampling improves ImageNet classification by about +0.6%, and the reference model with RA reaches 76.9% top-1, 0.7 points above the non-RA baseline. The authors note that RA outperforms standard sampling at larger batch sizes but can hurt when the batch is small. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1902.05509); [arXiv abstract](https://arxiv.org/abs/1902.05509)
- **Fort, Brock, Pascanu, De, Smith, "Drawing Multiple Augmentation Samples Per Image During Training Efficiently Decreases Test Error" (arXiv 2105.13343, v2 Feb 2022; the arXiv page lists no venue).** "drawing multiple samples per image consistently enhances the test accuracy achieved for both small and large batch training". "This benefit arises even if different numbers of augmentations per image perform the same number of parameter updates". "variance which arises from the data augmentation process harms generalization". Applied to NFNet-F5, the method reaches 86.8% top-1 on ImageNet without extra data. — [arXiv:2105.13343](https://arxiv.org/abs/2105.13343)

### Inferences
- All three methods resample the augmentations online and only change how many views of an image share a batch. None of them supports storing fixed offline copies. Hoffer's RA control shows that simply training more epochs did not match BA, so "more views of the same image" is not automatically the same as "more data".
- A cheap version for this project: in the training Dataset, return k random 512 px crops/augmentations of the same source image per `__getitem__` (k=2-4, à la MultiGrain m=3). That gives repeated augmentation without any disk cost. The ~60 GB VRAM leaves room for the larger effective batch. MultiGrain's warning about small batches applies.
- None of these papers evaluates dense segmentation. Transferring the findings to thin-structure segmentation is plausible but untested.

### Gaps
- No primary source quantifying repeated/batch augmentation for semantic segmentation or remote-sensing tiles was found.

## Q3. Is it leakage to put augmented copies or overlapping tiles of a training image into val/test? Quantified inflation

### Takeaway
Yes. Augmented copies, overlapping tiles and slices of one source unit placed across splits are a well-documented leakage pattern. Measured inflation ranges from about 28% (drone segmentation, random vs spatial holdout) to 41% (pathology tiles) and 29-55% (MRI slices). One study got ~95% accuracy on randomly labelled data purely from the leak.

### Cited Findings
- **Yagis et al. 2021, Scientific Reports 11:22544, "Effect of data leakage in brain MRI classification using 2D convolutional neural networks".** Slice-level CV "erroneously boosted the average slice level accuracy on the test set by 30%" on OASIS, "29% on Alzheimer's Disease Neuroimaging Initiative (ADNI)", "48% on Parkinson's Progression Markers Initiative (PPMI)" and "55% on a local de-novo PD Versilia dataset". On a randomly labelled OASIS-derived dataset, slice-level splitting "produced about 96% of (erroneous) accuracy (slice-level split) and 50% accuracy (subject-level split)". — [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/)
  - Table 4 differences (slice-level minus subject-level test accuracy, percentage points, VGG16-v1 / VGG16-v2 / ResNet-18): OASIS-200 28.18 / 30.86 / 30.1; OASIS-34 44.84 / 44.99 / 41.47; OASIS-random 42.56 / 45.56 / 42.94; ADNI 25.19 / 28.75 / 30.19; PPMI 45.75 / 47.44 / 44.06; Versilia 42.11 / 54.83 / 41.27. With random labels the slice-level test accuracy was 92.6-95.9%, against 49.3-53.4% at subject level. — [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/)
  - On augmentation specifically, the introduction warns that "when the data augmentation step is performed before dividing the test set from the training data", augmented images from the same original image can appear in both sets and inflate performance. Their literature table flags a prior study for "Wrong split and augmentation before split" (reported 90.60%). The authors did not themselves measure augmentation-before-split. — [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/)
- **Bussola et al., "AI slipping on tiles: data leakage in digital pathology" (arXiv 1909.06539; ICPR 2020 workshops, Springer LNCS 12661, pp. 167-182).** "predictive scores can be inflated up to 41% when tiles from the same subject are used both in training and validation sets". This held across "4 classification tasks on 3 histopathological datasets, for a total of 374 subjects, 556 slides and more than 27,000 tiles". The fix is a patient-wise split. — [arXiv:1909.06539](https://arxiv.org/abs/1909.06539); venue per [University of Bristol research portal](https://research-information.bris.ac.uk/en/publications/ai-slipping-on-tiles-data-leakage-in-digital-pathology/) and [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-030-68763-2_13)
- **Kattenborn et al. 2022, ISPRS Open Journal of Photogrammetry and Remote Sensing 5:100018 (closest analogue: drone imagery segmentation).** For a tree-species segmentation problem with "multiple, spatially distributed drone image acquisitions", "a validation with randomly sampled holdouts overestimated the model performance by up to 28%" compared with spatially blocked holdouts. The optimism grew with smaller training samples, and autocorrelation was higher within acquisitions than between them. The authors recommend that "model performance should be tested with spatial cross-validation strategies" and "multiple independent remote sensing acquisitions". — [rsc4earth publication page (abstract)](https://rsc4earth.de/publication/kattenborn-spatially-2022/); [KIT repository record](https://publikationen.bibliothek.kit.edu/1000156879)
  - A search summary attributes to the same paper the finding that more than 90% of CNN studies in the authors' 2021 review did not ensure spatial independence. I did not verify this in the full text, so treat it as unconfirmed.

### Inferences
- An augmented copy (flip, rotation, color change) of a training image in val/test is a near-duplicate. Overlapping tiles from one image share pixels outright. Both are strictly worse than the MRI-slice and pathology-tile cases above, where the leaked units were merely correlated.
- Kattenborn's drone result shows that even non-overlapping, spatially nearby data inflates scores. That supports the user's existing 300 m place grouping. It also means repeat visits to the same place must stay grouped, as the user already does.

### Gaps
- No study was found that measures inflation specifically from "augment-then-split" in segmentation (Dice/IoU). The quantified numbers above come from slice-, tile- and spatial-autocorrelation leakage in classification or segmentation, and the accuracy-based figures are not Dice.

## Q4. Which Kapoor & Narayanan (2023, Patterns) leakage type covers this?

### Takeaway
Augmenting before splitting is L1.2, "Pre-processing on training and test set". Exact or near-exact copies across splits fall under L1.4, "Duplicates in datasets". Different tiles, crops or visits of the same place across splits are L3.2, "Non-independence between train and test samples".

### Cited Findings
- Taxonomy (Section 2.4): L1 "Lack of clean separation of training and test dataset", with L1.1 "No test set", L1.2 "Pre-processing on training and test set", L1.3 "Feature selection on training and test set" and L1.4 "Duplicates in datasets". L2 is "Model uses features that are not legitimate". L3 is "Test set is not drawn from the distribution of scientific interest", with L3.1 "Temporal leakage", L3.2 "Nonindependence between train and test samples" and L3.3 "Sampling bias in test distribution". — [Kapoor & Narayanan, arXiv 2207.07048 (ar5iv HTML)](https://ar5iv.labs.arxiv.org/html/2207.07048)
- L1.2 example: "using oversampling before splitting the data into training and test sets leads to an imperfect separation". Oversampling is the tabular analogue of offline augmentation before splitting. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048)
- L1.4: with duplicates, "the same data could exist in the training as well as test set". — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048)
- L3.2: "In the extreme (but unfortunately common) case, train and test samples come from the same people or units." The paper cites a histopathology study (Oner et al. 2020) where training and test sets held different observations from the same patient. It mentions "block cross-validation" as a remedy. The section does not mention data augmentation. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048)
- Publication: Patterns 4(9):100804, 2023. Scale figures conflict between versions: the arXiv/ar5iv text says pitfalls in "20 papers from 17 fields" "collectively affecting 329 papers", while the PMC record of the published version is summarised as "at least 294 papers across 17" fields. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048); [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [project site](https://reproducible.cs.princeton.edu/)

### Inferences
- Cite L1.2 for "do not augment before splitting", L1.4 for "an augmented copy in test is a near-duplicate", and L3.2 for "the place-based split exists because tiles and visits of one place are not independent".

### Gaps
- The 294 vs 329 discrepancy was not resolved against the Patterns PDF. Use the figure from whichever version is cited.

## Q5. Official guidance for the rule "split first, then augment only the training split"

### Takeaway
scikit-learn's official "Common pitfalls" guide states the general rule: split first, before any preprocessing, and learn transforms from training data only. Albumentations states the image-specific corollary: never augment validation or test data.

### Cited Findings
- scikit-learn, §12.2.1 "How to avoid data leakage": "Always split the data into train and test subsets first, particularly before any preprocessing steps." "Never include test data when using the `fit` and `fit_transform` methods." — [scikit-learn Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- scikit-learn, §12.2: "Data leakage occurs when information that would not be available at prediction time is used when building the model. This results in overly optimistic performance estimates". "Test data should never be used to make choices about the model. The general rule is to never call `fit` on the test data." Train and test "should receive the same preprocessing transformation", but "these transformations are only learnt from the training data". — [scikit-learn Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- Albumentations has a section headed "Never augment validation or test data": "Validation and test pipelines should apply only deterministic transforms: resize, pad, normalize — nothing stochastic." — [Albumentations docs](https://albumentations.ai/docs/1-introduction/what-are-image-augmentations/)
- Yagis et al. explicitly name "augmentation before split" as a leakage source in published MRI work. — [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/)

### Inferences
- For this project, normalisation statistics (mean/std), if computed from the data, must also come from train-split images only (scikit-learn §12.2).

### Gaps
- No verbatim textbook statement (Goodfellow et al. ch. 7.4) could be retrieved; see Q1 gaps.

## Q6. Should val/test be augmented? Test-time augmentation (TTA) vs augmenting the evaluation set

### Takeaway
Never enlarge or alter the val/test set with random augmented copies. Each place should be scored once on its real pixels, with deterministic preprocessing only. TTA is a different thing: an inference procedure (predict on several transformed views of one test image, invert the transforms, merge into a single prediction) that still yields one prediction per real image. It is legitimate if it is fixed in advance, used identically for validation/model selection and the final test, and reported, ideally with and without TTA.

### Cited Findings
- Albumentations: "Never augment validation or test data … only deterministic transforms". It describes TTA as follows: "instead of making a single prediction on the test image, apply several augmentations", and "TTA increases inference cost linearly with the number of augmentation variants." — [Albumentations docs](https://albumentations.ai/docs/1-introduction/what-are-image-augmentations/)
- Moshkov et al. 2020, Scientific Reports, "Test-time augmentation for deep learning-based cell segmentation on microscopy images" (DOI 10.1038/s41598-020-61808-3). Even simple TTA (rotations or flips with proper merging) can significantly improve accuracy for U-Net and Mask R-CNN segmentation. Applying TTA to the top Data Science Bowl 2018 method raised its score from 0.633 to 0.644. A 2021 Author Correction (DOI 10.1038/s41598-021-81801-8) fixed Figure 4 and related U-Net Jaccard tables. — [PMC7081314](https://pmc.ncbi.nlm.nih.gov/articles/PMC7081314); [Author Correction](https://www.nature.com/articles/s41598-021-81801-8.pdf). These numbers came via a search summary; check them against the corrected paper before quoting.

### Inferences
- Augmenting the evaluation set (adding flipped or rotated copies as extra test items) changes the test distribution, inflates n, and weights each place unequally. Avoid it. If robustness to, say, illumination is a research question, report it as a separate, clearly labelled stress test on the same held-out places, not as the headline metric.
- For thin road markings, flips and 90° rotations are exact, label-preserving inverses, so they make the safest TTA set. Selecting the TTA configuration on the test set would itself be L1-type leakage. Choose it on validation.

### Gaps
- No primary source formally defining "legitimate TTA" (fixed a priori, same for validation and test, reported) was retrieved. That rule is inferred from scikit-learn's "Test data should never be used to make choices about the model".

## Q7. Tiling val/test: overlapping tiles vs whole-image sliding-window inference

### Takeaway
Evaluate each val/test image as a whole. Run sliding-window inference with overlapping 512 px windows, blend the overlaps (Gaussian weighting reduces edge artefacts), stitch the full-resolution mask, and compute Dice/IoU per image or per place. Do not score random or overlapping tiles as independent samples. Overlapping tiles double-count pixels, and random tiles make the metric depend on the sampling.

### Cited Findings
- MONAI `sliding_window_inference`: "Sliding window inference on `inputs` with `predictor`". `roi_size` is "the spatial window size for inferences". `overlap` is the "Amount of overlap between scans along each spatial dimension, defaults to ``0.25``". `mode` ∈ {"constant", "gaussian"} sets "How to blend output of overlapping windows": "constant" "gives equal weight to all predictions", while "gaussian" "gives less weight to predictions on edges of windows". — [MONAI source docstring](https://raw.githubusercontent.com/Project-MONAI/MONAI/dev/monai/inferers/utils.py)
- nnU-Net (Isensee, Jäger et al., Nature Methods 2020/2021, arXiv 1904.08128) is the standard self-configuring patch-based segmentation framework. Its abstract does not detail its inference scheme. — [arXiv:1904.08128](https://arxiv.org/abs/1904.08128)

### Inferences
- Overlap during inference is fine and recommended: it is a prediction-quality choice, not leakage, because all windows come from the same held-out image. The metric is computed once on the stitched mask, so each pixel counts once.
- Overlapping tiles during training are also fine, as long as every tile comes from train-split images. Random crops are the online version of this.
- Report metrics per image and aggregated per place (mean ± sd over places), since place is the independent unit. Pixel-pooled Dice is dominated by the 8000 px images.

### Gaps
- The nnU-Net full text (Gaussian-weighted sliding window with mirroring TTA) was not fetched, so its specific inference settings are not quoted here.

## Q8. The place-based split: every variant and tile inherits its source image's split

### Takeaway
Answer to the user's question "separate variants of each scene into other splits, or keep them in one?": keep them in one. Every augmented variant, every tile and every repeat visit belongs to the split of its source place. Cross-split variants are exactly the leakage measured in Q3 (L1.2/L1.4/L3.2). The existing split-by-place-then-augment-train-only design is correct.

### Cited Findings
- Subject- or patient-level grouping is the remedy in every quantified study: Yagis (subject-level split; ~50% chance accuracy on random labels vs ~96% with slice-level) — [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922/); Bussola (patient-wise split; up to 41% inflation otherwise) — [arXiv:1909.06539](https://arxiv.org/abs/1909.06539); Kattenborn (spatial blocking; up to 28% overestimate otherwise, drone segmentation) — [rsc4earth](https://rsc4earth.de/publication/kattenborn-spatially-2022/).
- Kapoor & Narayanan name non-independence (same "people or units") across splits as L3.2 and point to block cross-validation. — [ar5iv 2207.07048](https://ar5iv.labs.arxiv.org/html/2207.07048)
- "Always split the data into train and test subsets first, particularly before any preprocessing steps." — [scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html)

### Inferences
- Concrete pipeline: (1) assign each image to a split by place group (done). (2) Train: online random 512 px crops plus augmentation in the Dataset, resampled every epoch, optionally k views per image per batch (repeated augmentation). (3) Val/test: no stochastic augmentation; full-image sliding-window inference with overlap and Gaussian blending; optional fixed flip/rotate TTA chosen on validation, used identically on test and reported. (4) Never write augmented copies into val/test folders. If offline copies are produced at all, derive them only from train images and keep the split ID in the filename or manifest, with an assert that no source-image ID appears in two splits.
- Kattenborn's finding that autocorrelation is higher within an acquisition than between acquisitions supports keeping all visits to a place together. The 300 m threshold is a reasonable but unvalidated choice. An assert or check on minimum inter-split GPS distance would document it.

### Gaps
- No source validates 300 m specifically as a sufficient independence distance for accident-site imagery. It is a project design choice.
