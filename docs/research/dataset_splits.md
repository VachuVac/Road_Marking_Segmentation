# Dataset splits: train/val or train/val/test?

Research note for the "Our split (to decide)" items in `docs/02_data.md`.
Written 2026-11-18. Every claim is cited [n]; sources are listed at the end.

> **Correction (2026-11-18, after talking with the project owner).** Two
> premises below are wrong:
> 1. **Batches are not scenes.** Images are mixed randomly across batches, so
>    splitting "by batch" does **not** stop leakage between photos of the same
>    scene. Group by **scene**, rebuilt from EXIF GPS and capture time, which
>    every image sampled has.
> 2. **Orthophotos are out of scope.** Train, validation and test all come
>    from the individual drone images in `data/raw/`, the photos orthophotos
>    are assembled from. Ignore the "separate orthophoto test set" advice.
>
> The rest still holds: three splits, a test set used only once, and
> tuning on validation only.

## 1. Answer

**Use three splits, grouped by batch, and add a separate orthophoto test set.**

- **Train / val / test, about 70 / 15 / 15 by batch.** With 48 batches that is about
  34 / 7 / 7 batches. Every photo of a batch, and every tile cut from it, goes to one
  split only. We pick the checkpoint, the threshold (now 0.45) and the hyperparameters
  on **val** only. **Test** is scored once, at the end [1][4][5][6].
- **Why not two splits:** a score on the data we picked the checkpoint and threshold
  on is biased upward [3][4][5][7][8]. The published IoU 0.801 is that kind of score,
  and its random per-photo split may also have leaked same-scene photos [1][9][10].
- **Why group by batch:** we can't split by scene yet because we have no scene IDs.
  The batch is the coarsest group we know of, and it probably keeps all photos of a
  scene together. Benchmarks also split by group: by city [11], video sequence [15]
  or region [14].
- **Orthophoto test set (test2 + `OK1.dxf`, plus any new ones):** this is the score
  for the real target, so it is never used for tuning [10]. With one image, report
  it as a single case study, not as an estimate with known uncertainty [5].
- **Optional, if GPU time allows:** grouped 5-fold CV on the train+val batches
  (`GroupKFold`) [1]. It shows how much the score depends on which batches land in
  val. Nested CV would cost about K×K trainings, so it isn't worth it for a U-Net
  when a fixed test set is kept [6][7].

## 2. Findings

### Q1. Is a separate test set needed, or is train/val enough?

- ESL separates two goals: **model selection** (pick the best model) and **model
  assessment** (estimate the error of the chosen model). With enough data it
  recommends three parts: train, validation, and a test set "kept in a vault"
  and used only at the end. If you choose the model with the smallest test error,
  that test error "will underestimate the true test error, sometimes
  substantially" [4, §7.2, p. 222].
- Goodfellow et al.: because the validation set is used to "train" the
  hyperparameters, "the validation set error will underestimate the generalization
  error". The generalization error is then measured on the test set. Test examples
  must not be used "in any way to make choices about the model" [5, §5.3,
  pp. 118–119].
- scikit-learn: tuning on a set lets "knowledge about the test set 'leak' into the
  model", so a separate validation set is held out. "A test set should still be
  held out for final evaluation", even when you use CV [1, §3.1]. Its general rule
  is that test data "should never be used to make choices about the model" [2, §12.2].
- The bias is real, not only theoretical:
  - **Varma & Simon:** on random "null" data where the true error is 50%, the CV
    error of the tuned classifier was below 30% for 18.5% (shrunken centroids) and
    38% (SVM) of the datasets. On independent test data the same classifiers did
    no better than chance [8, Abstract].
  - **Cawley & Talbot:** over-fitting the selection criterion is "often of
    comparable magnitude to differences in performance between learning
    algorithms". Model selection must be "performed afresh" every time a model is
    fitted [7, Abstract and p. 2080].
  - **scikit-learn nested-CV example:** non-nested CV gives "an overly-optimistic
    score". How large the effect is depends "on the size of the dataset and the
    stability of the model" [3].
- Kapoor & Narayanan list "No test set" as leakage type **L1.1** in their
  taxonomy [10, "A taxonomy of data leakage"].
- **For us:** picking the epoch and the threshold on val counts as selection, so
  val IoU is biased upward. None of these sources measures how large the bias is
  for one early-stopped U-Net. The direction is clear; the size is not.

### Q2. Grouped vs random per-image or per-tile splits

- scikit-learn: "The i.i.d. assumption is broken if the underlying generative
  process yields groups of dependent samples" (e.g. several samples per patient).
  To test generalization to new groups, the validation fold must contain only
  groups that are not in the training fold. `GroupKFold` makes "it possible to
  detect this kind of overfitting" [1, §3.1.2.4]. `GroupShuffleSplit` does the same
  for a single random split [1, §3.1.2.4.5].
- Roberts et al.: if structure in the data is ignored, random CV gives "serious
  underestimation of predictive error". They recommend block CV "wherever
  dependence structures exist in a dataset". They also warn that blocking can
  cause extrapolation and **overestimate** error when the goal is interpolation
  [9, Abstract].
- Kapoor & Narayanan **L3.2**: "Nonindependence between training and test samples
  constitutes leakage". Their example is different observations of the same
  patient in train and test. They point to block CV as the fix [10]. **L1.4**:
  duplicates can end up in both train and test [10; 10a].
- **For us:** overlapping tiles from one photo, or photos of one scene, are this
  kind of non-independence. The sources don't discuss image tiles specifically.
  They imply that the split must be made at the photo level or higher, before
  tiling.

### Q3. Small data: k-fold or nested CV instead of one fixed split?

- Goodfellow: a small fixed test set means "statistical uncertainty around the
  estimated average test error". k-fold uses all the data "at the price of
  increased computational cost" [5, §5.3.1, p. 120].
- Raschka: the holdout method is "not recommended when working with small
  datasets" [6, Abstract]. In deep learning, though, a three-way holdout is
  "the method of choice" because it is cheap, and it is "fine … if the dataset is
  relatively large" [6, §3.8, p. 30]. A "good alternative" is k-fold CV plus an
  independent test set [6, §3.11 Summary, pp. 32–33]. He recommends nested CV for
  comparing algorithms on small datasets [6, Abstract; §4.14, p. 45].
- Cawley & Talbot: rigorous evaluation needs "multiple randomised partitionings"
  with model selection repeated in each, which costs "a substantial investment of
  processor time" [7, §6, p. 2103]. Varma & Simon: nested CV gives "an almost
  unbiased estimate" [8].
- **Trade-off for us:** 1227 images is not tiny, but 48 independent groups is. With
  about 7 test batches, the test score comes mostly from 7 groups, so expect a
  wide spread. Grouped k-fold costs K trainings and nested CV about K×K. A
  practical middle path: a fixed grouped test set, plus grouped K-fold over
  train+val only if we need to know how much val depends on which batches land
  in it.

### Q4. Distribution shift: where should the test set come from?

- Goodfellow describes the test set as coming "from the same distribution as the
  training set" [5, §5.3]. That measures in-domain generalization only.
- Kapoor & Narayanan **L3**: leakage happens when the "test set is not drawn from
  the distribution of scientific interest". **L3.3** gives spatial bias as an
  example: testing in one place and claiming results for others [10]. The
  preprint adds that best practice under distribution shift "currently include[s]
  testing the ML models on the data from the distribution we want to make claims
  about" [10a, §2.4].
- LoveDA uses the domain gap on purpose: whole regions are assigned to
  train/val/test, and the domain-adaptation task trains on rural and tests on
  urban (or the reverse) [14, App. A.1, Table 8; Table 6].
- **For us:** the drone-photo test set answers "does it work on photos like the
  training data?". Only orthophotos answer "does it work on VDBDig?". The drop
  from 0.80 to 0.29 is that gap. The sources imply we need **both** test sets and
  should report them separately.

### Q5. What do segmentation benchmarks do?

| Dataset | Split unit | Ratios / counts | Test ground truth |
|---|---|---|---|
| Cityscapes [11, §2.3] | by **city**; "a city is completely within a single split" | 2975 / 500 / 1525 | "withheld for benchmarking" |
| UAVid [15, §2.6] | by **video sequence**, each a different place | 15 / 5 / 10 sequences (3:1:2) | "withheld" |
| SkyScapes (includes lane markings) [13, §2.2] | by image; larger images are not split | 50 / 12.5 / 37.5 % | "undisclosed", online benchmark |
| LoveDA [14] | by **region** | 2522 / 1669 / 1796 images | scored on an online server (Codabench); the README implies labels are held back |
| ISPRS Vaihingen/Potsdam [12] | by tile | labels for "approximately half" of the tiles | "will remain unreleased and stays with the benchmark test organizers" |

- All five use a fixed train/val/test split (ISPRS releases only train labels;
  users split those into train/val themselves). Four of them split by a
  geographic or recording group rather than at random.
- Cityscapes' own baseline picks the stopping point on val, then retrains on
  train+val for the same number of epochs [11, §4 and Supplement].

## 3. What this means for our split (maps to `02_data.md` → "Our split (to decide)")

- [ ] **Unit of the split** → by **batch** for now [1][9][10]. Also check
      `project.json` `source`: if a scene spans two batches, merge those batches
      into one group. Split before tiling, so no tile or overlap crosses splits.
- [ ] **Ratios, fixed seed** → about 70/15/15 by batch (about 34/7/7). Use
      `GroupShuffleSplit` or a hand-made stratified list [1]. Fix the seed and
      commit the lists. ESL's "typical" 50/25/25 [4] gives up too much training
      data at 48 groups; this is a judgement call, not a sourced number.
- [ ] **A test set that is never used for picking** → checkpoint, threshold,
      tile size and augmentations are chosen on val only. Score test once [2][4][5].
      Don't report val IoU as the result [7][8].
- [ ] **Orthophotos in the test set?** → yes, as a **separate** test set,
      reported on its own [10]. test2 is never used for tuning, including the
      threshold. If we need a threshold for orthophotos, annotate a second
      orthophoto as orthophoto-val.
- [ ] **Balance** → when choosing batches, check that each split has a similar
      share of `road_marking` images and of `spray_mark` / `evidence_marker`
      hard negatives (Cityscapes and UAVid balance their splits the same way
      [11][15]).
- [ ] **Store the split** → `data/splits/{train,val,test}.txt` plus a
      `groups.csv` (`batch/file_name,batch,scene`) so the grouping can be audited.
- [ ] **Optional** → grouped 5-fold CV over train+val, if GPU time allows, to
      see how much val varies [1][5][6].

## 4. Open questions and disagreements

- **Ratios differ by source.** ESL suggests 50/25/25 but gives no general rule
  [4]. Goodfellow uses about 80/20 train/val within the training data [5]. None
  of them counts in groups. Our 70/15/15 is a judgement call.
- **Holdout vs CV for deep learning.** Raschka says a three-way holdout is fine
  for deep learning because datasets are "relatively large" [6, §3.8]. Cawley &
  Talbot and Varma & Simon argue for repeated or nested resampling [7][8]. Our
  case falls between the two: many pixels, few independent groups.
- **Blocking can be too strict.** Roberts et al. warn that blocking can
  overestimate error when the deployment target is like the training data [9].
  Here the target (orthophotos) differs anyway, so a pessimistic in-domain score
  costs little.
- **"Same distribution" vs "distribution of interest".** Goodfellow defines the
  test set as same-distribution [5]. Kapoor & Narayanan say the test set must
  match the claim [10]. Both apply if we report two test scores.
- **One orthophoto is n = 1.** No source makes a single scene a reliable estimate
  [5]. More annotated orthophotos are the real fix.
- **Not verified:**
  - Whether scenes really sit inside one batch.
  - Whether ISPRS later released the full test reference (the page as read
    doesn't say so).
  - The Roberts et al. full text (paywalled; only the abstract was read).

## 5. Sources (all accessed 2026-11-18)

1. scikit-learn, "3.1 Cross-validation: evaluating estimator performance" (§3.1 intro; §3.1.2.4 grouped data, GroupKFold, GroupShuffleSplit). https://scikit-learn.org/stable/modules/cross_validation.html
2. scikit-learn, "12. Common pitfalls and recommended practices", §12.2 Data leakage. https://scikit-learn.org/stable/common_pitfalls.html
3. scikit-learn example, "Nested versus non-nested cross-validation". https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
4. Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., 12th printing, ch. 7: §7.2 p. 222; §7.10.2 p. 245. https://hastie.su.domains/ElemStatLearn/
5. Goodfellow, Bengio & Courville, *Deep Learning*, ch. 5, §5.3 and §5.3.1, pp. 118–120. https://www.deeplearningbook.org/contents/ml.html
6. Raschka, S. (2018/2020), "Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning", arXiv:1811.12808v3: Abstract; §3.3 p. 22; §3.8 p. 30; §3.11 pp. 32–33; §4.14 p. 45. https://arxiv.org/abs/1811.12808
7. Cawley, G. C. & Talbot, N. L. C. (2010), "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation", JMLR 11:2079–2107: Abstract; p. 2080; §6 p. 2103. https://www.jmlr.org/papers/v11/cawley10a.html
8. Varma, S. & Simon, R. (2006), "Bias in error estimation when using cross-validation for model selection", BMC Bioinformatics 7:91, Abstract. https://doi.org/10.1186/1471-2105-7-91
9. Roberts, D. R. et al. (2017), "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", Ecography 40(8):913–929, Abstract (read via Crossref metadata; full text not accessed). https://doi.org/10.1111/ecog.02881
10. Kapoor, S. & Narayanan, A. (2023), "Leakage and the reproducibility crisis in machine-learning-based science", Patterns 4(9):100804, section "A taxonomy of data leakage" (L1.1, L1.4, L3, L3.2, L3.3). https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/
    - 10a. Preprint version, arXiv:2207.07048v1, §2.4 (quote on testing under distribution shift). https://arxiv.org/abs/2207.07048
11. Cordts, M. et al. (2016), "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR; arXiv:1604.01685, §2.3 Dataset splits; §4 baselines. https://arxiv.org/abs/1604.01685
12. ISPRS WG III/4, "2D Semantic Labeling Contest", Introduction. https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx
13. Azimi, S. M. et al. (2019), "SkyScapes – Fine-Grained Semantic Understanding of Aerial Scenes", ICCV, §2.2. https://openaccess.thecvf.com/content_ICCV_2019/papers/Azimi_SkyScapes__Fine-Grained_Semantic_Understanding_of_Aerial_Scenes_ICCV_2019_paper.pdf
14. Wang, J. et al. (2021), "LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation", NeurIPS Datasets & Benchmarks; arXiv:2110.08733, App. A.1, Table 8. https://arxiv.org/abs/2110.08733 ; official repo README (test via Codabench): https://github.com/Junjue-Wang/LoveDA
15. Lyu, Y. et al. (2020), "UAVid: A Semantic Segmentation Dataset for UAV Imagery", ISPRS J. Photogramm. Remote Sens.; arXiv:1810.10438, §2.6 Dataset Splits. https://arxiv.org/abs/1810.10438
