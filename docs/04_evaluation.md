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
