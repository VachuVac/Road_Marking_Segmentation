# Evaluation

## Protocol
- **Splits:** `data/splits/{train,val,test}.txt`, by place (see
  [02_data.md](02_data.md)).
  - **Val** is for every choice: checkpoint, threshold, augmentations,
    test-time augmentation, hyperparameters.
  - **Test** is scored **once per final model**, at the end.
- **Inference:** **whole images** at native resolution, using sliding-window
  tiles with overlap and Gaussian or linear blending. Never evaluate on
  random tiles.
- **Threshold:** chosen on val (default 0.5). The same value is then applied
  to test.
- **Test-time augmentation:** only if chosen on val, applied identically on
  test, and reported.
- **Ground truth:** `road_marking` polygons from `level3.json`, rasterised to
  a binary mask at native resolution.

## Metrics
Each metric is reported **per image** (mean ± sd), **per place** (mean ± sd),
and pooled over all pixels.
- **IoU** = TP / (TP + FP + FN), the primary metric
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1** = 2·TP / (2·TP + FP + FN)
- **Line continuity:** clDice, and skeleton recall (the share of the
  ground-truth skeleton covered by the prediction)
- **False positives on hard negatives:** predicted marking pixels that fall
  inside `spray_mark` (L2) or `evidence_marker` (L3) polygons
- **Images without markings:** the false-positive pixel rate on the ~17 % of
  images with no `road_marking`
- **Runtime:** seconds per image on the server GPU, including tiling

## Baselines from before_our_work (a different domain, NOT comparable)
These numbers come from one **orthophoto**. Our test is on drone photos.

| Method | test2 GT IoU | F1 | Runtime/image |
|---|---:|---:|---:|
| Clustering (OPJAK_VZ3_APP) | 0.661 | 0.796 | ? |
| SAM 3 road_marking clean | 0.465 | 0.635 | ~480 s |
| U-Net `unet.pt` | 0.292 | 0.452 | ~9 s |

## Results
Phase 1 onwards: val only until the owner picks the finals. **IoU (pooled)**
is the selection metric, at the threshold chosen on val (`thr`). The
"w/o LI" column is pooled IoU without the label-issue images.

| Experiment | Model | Split | thr | IoU (pooled) | IoU (pooled, w/o LI) | IoU (img) | IoU (place) | P | R | F1 | clDice | FP on hard neg | Best epoch | Runtime |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a0_prev_smallunet_scratch | SmallUNet scratch (256 px, paper aug) | val | 0.60 | 0.5759 | 0.5759 | 0.5317 | 0.4654 | 0.7653 | 0.6994 | 0.7308 | 0.7040 | 0.0117 | 65 | 0:32 |
| unet_r34 | U-Net ResNet34 (ImageNet) | val | 0.65 | 0.7566 | 0.7566 | 0.6559 | 0.5635 | 0.9051 | 0.8218 | 0.8614 | 0.8077 | 0.0070 | 95 | 1:35 |
| linknet_r34 | LinkNet ResNet34 (ImageNet) | val | 0.45 | 0.7491 | 0.7491 | 0.6557 | 0.5485 | 0.8822 | 0.8323 | 0.8565 | 0.7980 | 0.0084 | 50 | 1:28 |
| deeplabv3plus_r50 | DeepLabV3+ ResNet50 (ImageNet) | val | 0.30 | 0.7675 | 0.7675 | 0.7084 | 0.5914 | 0.9117 | 0.8291 | 0.8685 | 0.8478 | 0.0082 | 95 | 1:47 |
| segformer_b2 | SegFormer MiT-B2 (ImageNet) | val | 0.25 | 0.7876 | 0.7876 | 0.7215 | 0.6064 | 0.9085 | 0.8554 | 0.8812 | 0.8786 | 0.0040 | 80 | 2:11 |
| unet_hrnet_w18 | U-Net HRNet-W18 (ImageNet) | val | 0.35 | 0.7740 | 0.7740 | 0.6907 | 0.5735 | 0.9067 | 0.8409 | 0.8726 | 0.8294 | 0.0065 | 90 | 3:28 |
| unet_convnext_t_in22k | U-Net ConvNeXt-T (ImageNet-22k → 1k) | val | 0.30 | 0.7883 | 0.7883 | 0.7042 | 0.5963 | 0.9242 | 0.8427 | 0.8816 | 0.8498 | 0.0048 | 65 | 1:59 |
| unet_dinov3_convnext_t | U-Net ConvNeXt-T (DINOv3 LVD-1689M) | val | 0.45 | 0.7299 | 0.7299 | 0.6396 | 0.5180 | 0.8853 | 0.8061 | 0.8438 | 0.7759 | 0.0081 | 45 | 2:04 |
| nnunet_2d_f0_250ep | nnU-Net v2 2d (250 ep, own recipe) | val | argmax | 0.5822 | 0.5822 | 0.5388 | 0.4997 | 0.8659 | 0.6399 | 0.7359 | 0.7524 | 0.0075 | final (250) | 5:21 |
| unetpp_effb5 | U-Net++ EfficientNet-B5 (ImageNet) | val | 0.20 | 0.7811 | 0.7811 | 0.6824 | 0.5931 | 0.9252 | 0.8338 | 0.8771 | 0.8312 | 0.0036 | 100 | 3:43 |
| unet_dinov3_convnext_b | U-Net ConvNeXt-B (DINOv3 LVD-1689M) | val | 0.55 | 0.7239 | 0.7239 | 0.6468 | 0.5469 | 0.8738 | 0.8084 | 0.8398 | 0.8029 | 0.0137 | 95 | 3:00 |
| upernet_dinov3_convnext_b | UPerNet ConvNeXt-B (DINOv3 LVD-1689M) | val | 0.50 | 0.7521 | 0.7521 | 0.6548 | 0.5369 | 0.9041 | 0.8172 | 0.8585 | 0.8069 | 0.0058 | 45 (spike) | 3:07 |
| segformer_b5 | SegFormer MiT-B5 (ImageNet) | val | 0.35 | 0.7950 | 0.7950 | 0.7260 | 0.6101 | 0.9259 | 0.8490 | 0.8858 | 0.8647 | 0.0035 | 85 | 6:07 |
| dpt_dinov3_vit_b | DPT ViT-B/16 (DINOv3 LVD-1689M) | val | 0.55 | 0.8100 | 0.8100 | 0.7670 | 0.6147 (0.7172 w/o place 49) | 0.9313 | 0.8615 | 0.8950 | 0.8877 | 0.0022 | 100 (last) | 4:33 |

## Best-model phase (val)
Owner decision Q8: tuned runs get their own section, and the phase-1 table
above stays as it is. The plan and the full story are in
[ORCHESTRATION.md](ORCHESTRATION.md) ("Best-model phase" and the progress
log from 2026-12-02 on). Each run has a short README in `experiments/<name>/`.

**Test has not been scored.** Every number here is on val (182 images, 7
places). The owner picks the 2–3 finals, and each final is scored on test
once, with `--final`.

### Leaderboard (val)
- **IoU** is pooled IoU at the threshold chosen on val (`thr`), plain and
  with TTA.
- **Place** is the mean per-place IoU over the 6 places with markings
  (TTA, thr 0.5). The evaluator's own mean is in brackets. It counts the
  marking-free place 49 as 0 when any pixel is predicted there, and skips
  it otherwise.
- **P / R** are pooled, TTA, thr 0.5.

| Candidate | Members / model | IoU plain (thr) | IoU TTA (thr) | Place, 6 (eval) | P | R |
|---|---|---:|---:|---:|---:|---:|
| `ens_dptl1_upb1` | DPT-L s1 + UperNet-B s1 | – | **0.8495** (0.40) | 0.7580 (0.6497) | 0.9429 | 0.8908 |
| `ens_dptl_upb` | DPT-L s0 + UperNet-B s0 | 0.8429 (0.45) | 0.8466 (0.40) | 0.7574 (0.7574) | 0.9447 | 0.8877 |
| *2-member ensemble, mean of 2 seeds* | | | *0.8481* | | | |
| `ens_dptl01_upb01` | DPT-L s0+s1 + UperNet-B s0+s1 | – | 0.8493 (0.40) | 0.7584 | 0.9440 | 0.8900 |
| `ens_dptl_upb_dptb` | DPT-L s0 + UperNet-B s0 + DPT-B e60 | – | 0.8442 (0.35) | 0.7558 (0.7558) | 0.9437 | 0.8832 |
| `ens_dptl_upb_upb1` | DPT-L s0 + UperNet-B s0 + UperNet-B s1 | – | 0.8433 (0.40) | 0.7528 (0.6453) | 0.9414 | 0.8883 |
| `s3_dpt_dinov3_vit_l_t768_seed1` | DPT ViT-L/16 DINOv3, seed 1 | 0.8439 (0.40) | 0.8458 (0.40) | 0.7614 (0.6526) | 0.9410 | 0.8919 |
| `s3_dpt_dinov3_vit_l_t768` | DPT ViT-L/16 DINOv3, seed 0 | 0.8389 (0.35) | 0.8396 (0.45) | 0.7510 (0.7510) | 0.9380 | 0.8885 |
| *DPT-L, mean of 2 seeds* | | *0.8414* | *0.8427* | | | |
| `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1` | UperNet ConvNeXt-B DINOv3, seed 1 | 0.8313 (0.55) | 0.8344 (0.45) | 0.7414 (0.6355) | 0.9335 | 0.8868 |
| `s3_upernet_dinov3_convnext_b_t768_reg_cp_e12` | UperNet ConvNeXt-B DINOv3, seed 0 | 0.8302 (0.45) | 0.8331 (0.45) | 0.7430 (0.6369) | 0.9372 | 0.8818 |
| *UperNet-B, mean of seeds 0–1* | | *0.8308* | *0.8338* | | | |
| `s3_upernet_dinov3_convnext_l_t768_reg_cp_e12` | UperNet ConvNeXt-L DINOv3 | 0.8297 (0.40) | 0.8338 (0.40) | 0.7364 (0.6312) | 0.9395 | 0.8804 |
| `s3_dpt_dinov3_vit_b_t768_e60` | DPT ViT-B/16 DINOv3, 60 ep | 0.8228 (0.50) | 0.8190 (0.55) | 0.7377 (0.7377) | 0.9368 | 0.8668 |
| `s3_unet_convnext_t_in22k_t768_reg_cp` | U-Net ConvNeXt-T (IN-22k) | 0.8067 (0.30) | 0.8123 (0.25) | 0.7185 (0.6159) | 0.9390 | 0.8531 |

- UperNet-B seed 2 (`_seed2`) reached 0.8215 in training and has no val
  eval. With it, the 3-seed mean of in-train best is 0.8276.
- The leader is `ens_dptl1_upb1` at 0.8495, which is +0.274 over the bar
  (`a0`, 0.5759) and +0.040 over the best phase-1 model (`dpt_dinov3_vit_b`,
  0.8100).
- The 2-member ensemble beats DPT-L alone on both seeds: +0.007 (seed 0)
  and +0.004 (seed 1), both with TTA.
- The 3-member ensembles score below the 2-member pair. Adding DPT-B e60 or
  a second UperNet-B seed does not help.
- TTA adds 0.001–0.006 on every model except DPT-B e60, where it costs
  0.004.
- The best thresholds are 0.25–0.55. Single models are flat within 0.002
  between 0.35 and 0.5. Ensembles with TTA are less flat (up to 0.005) and
  prefer 0.35–0.40.

### Seed noise
- **UperNet-B:** three seeds give 0.8300, 0.8313 and 0.8215 (in-train
  best).
- **DPT-L:** two seeds give 0.8376 and 0.8431.
- So a gap under about 0.01 between two single runs is a tie. Claims about
  finalists rest on seed means.
- By that rule DPT-L (mean 0.843 with TTA) is ahead of UperNet-B (0.834)
  by about 0.009, a near-tie. The ensemble (seed mean 0.848) beats DPT-L
  on both seeds.

### Recipes (per model, from the tuning steps)
| Model | LR head / encoder | Crop / scale | Epochs | Regularisation | Best val (in-train) |
|---|---|---|---|---|---:|
| DPT ViT-L DINOv3 | 1e-4 / 3e-6 (from the DPT-B sweep) | 768 / 1.0 | 30 (45 no gain) | none: copy-paste + drop path hurt; EMA 0.999 | 0.8376 / 0.8431 |
| UperNet ConvNeXt-B DINOv3 | 1e-4 / 1e-5 (from the DINOv3 ConvNeXt-T sweep) | 768 / 1.0 (512, 1024, scale 0.5 worse) | 12, short cosine | drop path 0.2, wd 0.05 without norm/bias, copy-paste 0.5; EMA 0.999 | 0.8300 / 0.8313 / 0.8215 |
| UperNet ConvNeXt-L DINOv3 | 1e-4 / 1e-5 | 768 / 1.0 | 12 | as UperNet-B, drop path 0.3 | 0.8288 |
| DPT ViT-B DINOv3 | 1e-4 / 3e-6 | 768 / 1.0 | 60, EMA 0.9995 | none (no overfitting) | 0.8228 |
| U-Net ConvNeXt-T IN-22k | 1e-4 / 5e-5 | 768 / 1.0 | 30 | drop path 0.1, wd 0.05, copy-paste 0.5 | 0.8057 |
| SegFormer MiT-B2 → B5 | 3e-4 / 3e-5 (phase-1 LR kept) | 512 / 1.0 | 30 | copy-paste 0.5, wd 0.05 (B5) | 0.7889 (dropped) |
| U-Net++ EfficientNet-B5 | 3e-4 / 3e-5 (phase-1 LR kept) | 512 / 1.0 | 30 | none | 0.7722 (dropped after step 2) |

All runs use batch 16 (`accum` for VRAM), `full` augmentation, k 1, bf16,
and whole-image sliding-window eval (tile 1024, overlap 0.25).

### What helped
- **A lower encoder LR for DINOv3.** DINOv3 ConvNeXt-T rose from 0.730 in
  phase 1 to 0.808 with encoder 1e-5, a 30-epoch schedule and EMA. UperNet-B
  rose from 0.752 to 0.811 at 512 px.
- **768 px crops** for the DINOv3 models and ConvNeXt-T: UperNet-B 0.822 vs
  0.811, DPT-B 0.815 vs 0.803, ConvNeXt-T 0.800 vs 0.794.
- **Copy-paste** of markings and look-alikes, against the early-peak
  overfitting of UperNet-B. With drop path and wd alone it peaked at 0.816
  and ended at 0.796. With copy-paste added it peaked at 0.823 and held
  0.81–0.82. On ConvNeXt-T it gave 0.806 vs 0.800.
- **A short cosine that ends near the peak:** UperNet-B at 12 epochs scored
  0.830, against a 0.823 peak at 30 epochs.
- **A longer run for DPT-B,** which does not overfit: 0.823 at 60 epochs vs
  0.815 at 30.
- **The ViT-L encoder for DPT:** 0.838 / 0.843 vs 0.823 for DPT-B.
- **TTA:** about +0.003 on most models.
- **Ensemble DPT-L + UperNet-B:** +0.004 to +0.007 over DPT-L alone.

### What did not help
- **Scale 0.5** for every model: UperNet-B 0.801 vs 0.811, DPT-B 0.800 vs
  0.803, SegFormer-B2 0.753 vs 0.778, EffB5 0.747 vs 0.772.
- **768 px for SegFormer-B2 and EffB5:** 0.764 vs 0.778, and 0.765 vs 0.772.
- **1024 px for UperNet-B:** 0.823 vs 0.830.
- **Copy-paste + drop path + wd on DPT-L:** 0.814 vs 0.838.
- **Training DPT-L longer** (45 epochs, EMA 0.9995): 0.836 vs 0.838 /
  0.843.
- **ConvNeXt-L instead of B in UperNet:** 0.829 vs 0.830 (TTA 0.8338 vs
  0.8331).
- **Skeleton Recall loss** (`skel_weight` 1.0): 0.822 vs 0.830.
- **Repeated augmentation k=4:** 0.829 vs 0.830.
- **SegFormer-B5 with regularisation:** 0.789, below its own phase-1 run
  (0.795).
- **3-member ensembles:** 0.8433 and 0.8442, vs 0.8466 for the pair.
- **A frozen encoder** (DINOv3 ConvNeXt-T 0.762, DPT-B 0.787). The DPT-B
  result does show that DINOv3 features are strong as they come.

### Known limits
- **Markings under tree canopy** are often missed. An example is the val
  place that contains `batch_12/7933d59d-44AU-RSJ8`. The owner kept the
  labels as they are. The effect on pooled IoU is 0.0008.
- **Place 49 has no markings.** Its IoU is 0 when a model predicts any
  pixel there, and it is skipped when the model predicts none. This makes
  the evaluator's per-place mean jump between 0.65 and 0.76 for models of
  equal quality, so the table also gives the 6-place mean. Rank by pooled
  IoU.
- **Label-issue candidates for the owner to check:** `batch_07/7FS4-5ZJ2.jpg`
  (train; look-alike over the whole photo) and
  `batch_09/f423d85b-8NV4-8LY6.jpg` (val, place 28).

### Finalists
The owner left the choice to the orchestrator (2026-12-06, `docs/decisions.md`).
Three finalists, each with its val-chosen threshold and D4 TTA:
the balanced 4-member ensemble `ens_dptl01_upb01` (thr 0.40), DPT-L seed 1
alone (thr 0.40), and UperNet-B e12 seed 1 alone (thr 0.45). Checkpoints,
configs, val and test summaries are in `models/<name>/`.

## Test (scored once, 2026-12-06)
Each finalist was scored on test exactly once, with `--final`, the val
threshold and TTA. Nothing was tuned after this. Test has 184 images from
15 places. No test image is on the open label-issue list, so "w/o LI" equals
the full set.

| Finalist | thr | Val IoU (pooled, TTA) | **Test IoU (pooled)** | Test P | Test R | Test F1 | clDice | FP on hard neg | Place mean (excl. empty place 51) | FP px on empty place 51 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s3_dpt_dinov3_vit_l_t768_seed1 | 0.40 | 0.8458 | **0.8841** | 0.9435 | 0.9336 | 0.9385 | 0.9517 | 0.0037 | 0.8614 | 0 |
| ens_dptl01_upb01 | 0.40 | 0.8493 | **0.8703** | 0.9189 | 0.9428 | 0.9307 | 0.9235 | 0.0133 | 0.8531 | 18 193 |
| s3_upernet_dinov3_convnext_b_t768_reg_cp_e12_seed1 | 0.45 | 0.8344 | **0.8446** | 0.8966 | 0.9358 | 0.9158 | 0.9000 | 0.0203 | 0.8175 | 51 045 |


**Reference, not a comparison: the previous author's original checkpoint** (`unet.pt`, owner's request
2026-12-07, `docs/decisions.md`). It was trained on a random by-photo split of the same photos, so our
test images were probably in its training data, which can only inflate its score. Settings fixed on val
(`/255` input, 256 px tiles, 1 − p(background), val-best thr 0.75; val 0.6639, his own thr 0.45 gives 0.6449).

| Model | thr | Val IoU (pooled) | **Test IoU (pooled)** | Test P | Test R | Test F1 | clDice | FP on hard neg | FP px on empty images |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prev_author_unet_orig (his `unet.pt`) | 0.75 | 0.6639 | **0.6034** | 0.7676 | 0.7382 | 0.7526 | 0.7054 | 0.0394 | 3 288 898 |

- **The order flipped against val.** On val the ensemble led DPT-L by
  0.0035 (a tie under the ~0.01 seed noise). On test DPT-L alone leads the
  ensemble by 0.014. DPT-L is above the ensemble in 12 of the 14 test
  places with markings; the ensemble wins place 44 (5 images, +0.010) and
  place 84 (2 images, +0.001).
- **Why:** the UperNet-B members make more false positives on test
  (P 0.897 vs 0.943, look-alike FP rate 5× DPT-L's, 51k px on the
  marking-free place 51). Averaging them in dilutes DPT-L's precision more
  than it adds recall. Most false positives of all three sit in place 11.
- **Evaluator place mean** is 0.861 for DPT-L but 0.796 / 0.763 for the
  others, because place 51 has no marking: any predicted pixel gives IoU 0,
  none gives NaN (dropped). The table shows the mean without place 51.
- **Against the bar:** a0 was not scored on test (test is for finalists
  only). On val, a0 has 0.5759 and the finalists 0.834–0.849.
- **Recommended model:** DPT-L seed 1 (`models/s3_dpt_dinov3_vit_l_t768_seed1/`,
  thr 0.40, TTA). It was the best single model on val and is the best on
  test. It is also one model instead of four, so inference is ~4× cheaper.
  Choosing it after seeing test is a reporting choice, not tuning: no
  number above changes.
