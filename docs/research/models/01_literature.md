# Literature review: models for thin road-marking segmentation (VDZ)

Source type: peer-reviewed papers, arXiv preprints and benchmark tables only. Accessed 2026-11-18.
Reading depth is marked per source in section 6: **[full]** means the result tables were read, **[abstract]** means only the abstract, and **[snippet]** means only a search-engine summary because the publisher blocked automated access. Numbers from [snippet] sources are unverified.

---

## 1. Summary

- **Aerial lane markings.** The only head-to-head study of modern architectures for lane markings in aerial images, Liu et al. 2024 [2], ranks **SegFormer** first and **SegNeXt** second. On Waterloo, 12 cm GSD, SegFormer scores 76.11 mIoU, SegNeXt 65.77, DeepLabV3+ 51.03 and U-Net 44.64. Transformer and attention models beat the classic CNNs by 10–30 mIoU points.
- **Resolution matters.** SkyScapes [1] found that context modules with large dilation hurt tiny markings. Its full-resolution or dense-skip models (FC-DenseNet, FRRN, encoder-decoder with skips) beat a pretrained DeepLabv3+ by about 10 mIoU on lane markings: 48.42 vs 37.14. Plain U-Net scored only 8.97.
- **Thin structures in general.** For cracks, roads and vessels, a **well-configured U-Net (the nnU-Net recipe)** is the strongest or near-strongest baseline:
  - OmniCrack30k: nnU-Net leads by at least 10 points [13].
  - Roads and DRIVE: nnU-Net beats ImageNet-pretrained HRNet [19].
  - Vessels: a 34k-parameter U-Net matches the state of the art [16].
- **SegFormer on cracks.** SegFormer is also the best fully fine-tuned model in a 2025 crack benchmark [14].
- **Small spread on roads.** On satellite road benchmarks, architectures differ by only about 1–2 IoU points under one protocol [11]: DeepLabV3+, Swin-UperNet, SegFormer and VMamba all score 70–72 IoU on DeepGlobe. Loss and recipe matter as much as architecture.
- **Topology losses.** clDice [18] and Skeleton Recall [19] work with any architecture. They give small but consistent Dice/clDice gains and fewer breaks. Skeleton Recall costs about 8% extra time and 2% extra VRAM; clDice costs about 88% and 52%.
- **Generalisation is the real gap.** It shows up for vessels [16] (Dice 82.8 falls to 38–79 on other datasets) and for foundation models [25]. Our own U-Net drop on a new location (0.80 to 0.29) matches this pattern.
- **Where pretrained models help.** Pretrained or foundation-model encoders help most for cross-domain robustness:
  - A SAM model with only its LayerNorms tuned had the best zero-shot crack transfer [14].
  - D-LinkNet's win came from a pretrained encoder [10].

---

## 2. Evidence table

| Architecture | Task / dataset | Metric: result | Baseline compared | Thin-structure notes | Src |
|---|---|---|---|---|---|
| SegFormer (Base, ImageNet-1K) | Aerial lane markings, Waterloo, 15 cls, 12 cm GSD | mIoU 76.11, F1 85.35 (Tab. III) | DeepLabV3+ 51.03, U-Net 44.64, SegNeXt 65.77, Swin 60.22 | Lines "finer and closer to GT"; dash and long lines still improve least | [2] |
| SegFormer | SkyScapes-Lane, 12 cls, trained from SkyScapes | mIoU 33.56, F1 44.34 (Tab. II) | SegNeXt 32.26, Swin 30.51, DeepLabV3+ 18.08, U-Net 14.98 | Best precision, 64.33 | [2] |
| SegNeXt (Base, 27.6 M, 34.5 GFLOPs) | Waterloo / SkyScapes-Lane | mIoU 65.77 / 32.26 | as above | Convolutional attention; cheapest strong model in the study | [2] |
| Swin (Base, 120 M) | Waterloo | mIoU 60.22, mRecall 98.96 | as above | Recovers some line continuity; small dashes "somewhat indistinct" | [2] |
| SkyScapesNet (FC-DenseNet variant + edge branches, 137 M) | SkyScapes-Lane, 13 cls, 512 px crops | mIoU 51.93 (Tab. 4) | FC-DenseNet-103 48.42, Enc-Dec* 48.87, FRRN-B 47.02, DeepLabv3+ (Xception65) 37.14, PSPNet 35.85, U-Net 8.97 | Binary + multi-class lane branches cut false positives; "larger atrous rates deteriorate" tiny-object features | [1] |
| D-LinkNet (ResNet34 ImageNet + dilated centre) | DeepGlobe roads | IoU 0.6466 val / 0.6342 test | (not read) | Dilated centre enlarges receptive field without losing resolution | [10] snippet |
| SegFormer / Swin-UperNet / DeepLabV3+ | DeepGlobe roads | IoU 71.94 / 70.29 / 70.35 (Tab. 4) | PathMamba 72.19, VMamba 72.08 | APLS 78.82 / 75.74 / 75.38; from scratch hurts APLS most | [11] |
| same | Massachusetts roads | IoU 66.94 / 68.20 / 67.51 (Tab. 3) | PathMamba 68.20 | SegFormer weakest here but cheapest (239 G vs about 1000 G FLOPs on DeepGlobe) | [11] |
| nnU-Net (from scratch) | Roads / DRIVE / Cracks | Dice 78.99 / 80.87 / 94.59 (Tab. 2) | HRNet (ImageNet) 77.91 / 80.34 / 94.09 (Tab. 3) | Beats pretrained HRNet on all three 2D sets | [19] |
| nnU-Net | OmniCrack30k, about 30k images | mean clIoU4px 64% | "all other approaches" by at least 10 pts | Abstract only | [13] |
| SegFormer (3.7 M) | OmniCrack30k, full fine-tune | F1 59.98, IoU 42.85 (Tab. 6) | DeepLabv3+ R101 56.52/39.41, U-Net 54.28/37.27, CrackFormer 48.45/31.98, DeepCrackZ 58.19/41.05 | Best full-tuned model | [14] |
| SAM + LayerNorm tuning (SAC, 41 K trainable) | OmniCrack30k | F1 61.22, IoU 44.13 (Tab. 5/7) | Decoder fine-tune 57.97/40.83, LoRA best 58.69/41.55 | Zero-shot avg F1 67.20 vs U-Net 63.38, DeepLabv3+ 62.56 (Tab. 9) | [14] |
| U-Net + ConvNeXt V2 Huge (IN-22k) | OmniCrack30k | mIoU 0.666, Dice 0.865 (Tab. 3) | ResNet-50 0.652, ResNet-101 0.645, ConvNeXt V2 Base 0.662 | "Superior in fine hairline cracks"; blur aug can erase finest cracks | [15] |
| DeepLabV3+ R101 (ImageNet) + DINO prior | CrackSeg9k, 9255 imgs, 400 px | mIoU 0.7712, F1 0.7238 (Tab. 4) | Swin-UNet 0.6426, U-Net Pix2Pix 0.6666, DeepCrack 0.5813 (Tab. 5) | DINO features help every CNN (+1 to +14 mIoU) but sometimes over-thicken | [12] |
| Little U-Net (34 k params) / W-Net (68 k) | DRIVE vessels, 20 train imgs | Dice 82.41 / 82.79, AUC 97.98 / 98.10 (Tab. 2) | Best prior Dice 82.70 | Cross-dataset Dice drops to 38.29–79.48 (Tab. 4) | [16] |
| U-Net + soft-clDice | Massachusetts roads (120-img subset) | Dice 76.23 to 76.66, clDice 86.83 to 88.17 (Tab. 1) | soft-Dice | FCN: Dice 64.84 to 67.42, clDice 70.79 to 76.92; Betti errors drop | [18] |
| + Skeleton Recall | Roads (nnU-Net) | Dice 79.25, clDice 89.06, β0 4.846 | Default 78.99 / 88.79 / 5.769; clDice loss 79.15 / 89.00 / 6.539 | +8% time, +2% VRAM vs clDice +88% / +52% | [19] |
| DSCNet (dynamic snake conv) + TCLoss | DRIVE / Roads | Dice 82.06 / 78.21, clDice 82.07 / 87.64 (Tab. 1) | U-Net 80.73 / 76.90 | Plain deformable conv "drifts off" thin structures | [20] |
| SegFormer MiT-B1 (single frame) | ApolloScape lane marks, vehicle camera | 18-cls mIoU 52.3 (Tab. 1) | IntRA-KD R101 42.1; HomoFusion (4 frames) 59.3 | Strong single-frame baseline; video fusion adds +7 | [9] |
| UNetFormer (ResNet18 + global-local attn) | UAVid urban UAV scenes | mIoU 67.8, 322 FPS at 512 px | (abstract only) | Light hybrid built for UAV imagery | [32] |
| STDC + boundary-aware loss | UAV highway lanes | lane-marking IoU 74.03 | (not read) | Unverified | [4] snippet |

---

## 3. Findings by topic

### 3.1 Road markings from aerial / UAV imagery

- **SkyScapes [1] (ICCV 2019), read in full.**
  - Data: 16 images of 5616×3744 px at about 13 cm/px, with 12 lane-marking classes. The smallest instances ("tiny dash lines") cover about 9 px on average.
  - Training: 512×512 crops with 50% overlap, 8820 training tiles. Inference used 10% overlap.
  - Ranking on SkyScapes-Lane (Tab. 4):
    - Methods that keep full resolution or dense skips lead: FC-DenseNet-103 48.42, Encoder-Decoder with skips 48.87, FRRN-B 47.02.
    - Pretrained context-pooling models trail: DeepLabv3+ 37.14, PSPNet 35.85, DeepLabv3 16.15.
  - The authors say context aggregation "is often performed at the expense of fine-grained details". Larger atrous rates hurt "very small objects such as lane-markings".
  - SkyScapesNet reaches 51.93. It adds separable dense blocks, a full-resolution residual stream, large-kernel boundary refinement, and auxiliary binary and multi-class edge branches. Its loss is cross-entropy plus Soft-IoU/Dice with scheduled class weights.
  - Ablation: most of the gain came from the edge branches (Tab. 3, dense task).
  - Note: U-Net scored 8.97 here (from scratch, 60 epochs, LR 1e-4, batch 1).
- **Liu et al. 2024 [2] (arXiv 2410.05717v2), read in full.** Twelve models on lane markings, mostly with ImageNet-1K backbones, using MMSegmentation-style losses. Ranking by mIoU:

  | Rank | Waterloo (Tab. III) | SkyScapes-Lane (Tab. II) |
  |---|---|---|
  | 1 | SegFormer 76.11 | SegFormer 33.56 |
  | 2 | SegNeXt 65.77 | SegNeXt 32.26 |
  | 3 | Twins 62.86 | Swin 30.51 |
  | 4 | Swin 60.22 | Twins 30.11 |
  | 5 | DeepLabV3+ 51.03 | ANN 20.94 |
  | 6 | FastFCN 50.48 / PSPNet 50.48 | DeepLabV3+ 18.08 |
  | 7 | DeepLabV3 47.55 | FastFCN 16.33 |
  | 8 | ANN 46.50 | U-Net 14.98 |
  | 9 | U-Net 44.64 | MobileNetV3 11.74 |
  | 10 | FCN 44.40 | FCN 10.68 |
  | 11 | MobileNetV3 34.94 | DeepLabV3 10.24 |
  | 12 | (none) | PSPNet 8.68 |

  - Setup: an RTX 3080 (10 GB), batch 2, about 20 epochs, AdamW with LR 6e-5 for the transformers, and SGD with LR 0.01 for the CNNs.
  - Caveats: tile size is not stated, and the abstract's ranges mix values from the two datasets. Very high mAcc/aAcc (99%+) show how much background dominates.
- **Aerial LaneNet [3] (TGRS 2018), abstract only.** A symmetric FCN with wavelet-enhanced features and a cost-sensitive loss for binary lane markings. The abstract gives no numbers.
- **Newer UAV work, 2023–2026 (weak evidence; MDPI and Wiley blocked automated access):**
  - An STDC network with a boundary-aware loss reports 74.03 lane-marking IoU on UAV highway images [4].
  - The qAicedrone-Roads tool (2025) trains two binary U-Nets, one for roads and one for markings [7].
  - A 2026 Drones paper detects markings with YOLOv9 and then segments the crops with a VGG16-U-Net [7].
  - ACapsFPN (JAG 2022) handles worn and occluded UAV markings [6].
  - None of these compare many architectures under one protocol. Treat them as "U-Net-family works", not as rankings.

### 3.2 Vehicle-camera road and lane markings

- **CeyMo [8], abstract only.** 2887 images at 1920×1080, 11 classes, with polygon and mask labels. Its baselines are instance segmentation and detection models, so it says little about semantic segmentation.
- **ApolloScape lane-mark segmentation, HomoFusion [9] (ICCV 2023), Tab. 1.** All models were retrained at 272×848.
  - A single-frame SegFormer MiT-B1 scores 52.3 mIoU (18 classes), against 42.1 for the ResNet-101 IntRA-KD.
  - The 4-frame HomoFusion reaches 59.3, but it needs video and homography, so it does not transfer to our single drone photos.
- **What transfers:** a hierarchical transformer encoder with a light decoder (SegFormer). The video-fusion parts do not.

### 3.3 Analogous thin-structure tasks

- **Cracks.**
  - On OmniCrack30k, nnU-Net leads by 10 points or more [13].
  - Among fully fine-tuned general models, SegFormer beats DeepLabv3+ and U-Net. Specialised crack networks (CrackFormer, DeepCrack) do not win [14].
  - On CrackSeg9k (400 px images), an ImageNet DeepLabV3+ R101 beats Swin-UNet and U-Net, and DINO features added as a prior help every CNN [12].
  - Larger pretrained encoders (ConvNeXt V2) help hairline cracks a little: +0.014 mIoU over ResNet-50 [15].
- **Satellite roads.**
  - D-LinkNet won DeepGlobe 2018 with a pretrained ResNet34 LinkNet plus a dilated centre [10].
  - Under one modern protocol [11], SegFormer, Swin-UperNet and DeepLabV3+ are within about 2 IoU of each other and of Mamba models.
  - Strip convolutions in four directions (CoANet [22]) target long, thin roads. We did not read its numbers.
- **Retinal vessels.**
  - Galdran et al. [16] show a tiny U-Net is enough on in-domain benchmarks. The hard part is domain shift: training on DRIVE and testing on HRF gives Dice 70.39; on UoA-DR it gives 38.29.
  - FR-UNet [17], which keeps full resolution through multi-resolution interaction, claims the best F1 and IoU on most vessel sets. Abstract only.
- **Why the winners win:**
  1. They keep high-resolution features: full-resolution streams [1, 17], U-Net skips [16, 19], and SPD-Conv instead of strided convolutions [24].
  2. They avoid large dilation at the end of the network [1].
  3. They add long-range context cheaply: SegFormer's attention, strip pooling or strip convolution [21, 22], and snake convolution [20].
  4. They use pretrained encoders for robustness [10, 14].

### 3.4 Topology-aware losses and modules

| Method | Architecture-agnostic? | Evidence |
|---|---|---|
| soft-clDice [18] | Yes (loss) | Roads U-Net clDice 86.83 to 88.17; FCN Dice +2.6. Costs +88% time and +52% VRAM [19] |
| Skeleton Recall [19] | Yes (loss, skeleton precomputed on CPU) | Small Dice/clDice gains on Roads/DRIVE/Cracks for nnU-Net and HRNet. HRNet-DRIVE Dice fell 80.34 to 76.08. Cheap: +8% time, +2% VRAM |
| Boundary loss [23] | Yes (loss, added to Dice/CE) | Built for highly unbalanced segmentation. Abstract only, no numbers |
| SkyScapesNet edge branches [1] | Mostly (auxiliary head) | Main source of gain in ablation |
| Strip pooling [21] | Plug-in module | ADE20K/Cityscapes SOTA claim. Abstract only, no thin-structure numbers |
| Deformable conv / DSConv [20] | Module, replaces convs | DSCNet +1.1 to +1.3 Dice over U-Net on DRIVE/Roads. Plain DCN reported to drift |

Losses are the cheapest add-on to any backbone. Skeleton Recall is the most affordable on 6 GB.

### 3.5 Small data, pretrained vs scratch

- **Vessels with tiny data:** with 20 training images, a 34k-parameter scratch U-Net matches the state of the art in-domain [16].
- **nnU-Net vs pretrained HRNet:** nnU-Net from scratch beats ImageNet-pretrained HRNet on Roads (804 samples) and DRIVE [19].
- **Lane markings with ImageNet backbones:** in Liu et al. [2], every ImageNet-backboned model except MobileNetV3 and PSPNet beats the backbone-free U-Net. The authors also used SkyScapes pretraining for Waterloo.
- **Pretraining and generalisation:**
  - He et al. [29]: ImageNet pretraining mainly speeds up convergence. Scratch training still matches it with 10% of COCO. Abstract only.
  - PathMamba [11]: training from scratch hurts road connectivity (APLS) most.
  - SAC [14]: the pretrained SAM gives the best zero-shot transfer.
  - PANGAEA [25]: geospatial foundation models "do not consistently outperform" a supervised UNet, including with limited labels.
- **Recipe vs architecture:** in 3D medical segmentation, a well-scaled CNN U-Net inside nnU-Net beats Transformer and Mamba models, and many reported "new architecture wins" come from weak baselines [31]. Abstract only.
- **Takeaway for about 1k images:** a pretrained encoder is a safe default for cross-site robustness. It is not guaranteed to raise in-domain IoU over a well-tuned U-Net.

---

## 4. Shortlist from the literature (besides U-Net and DINOv3)

The 6 GB figures are **my estimates**, not measured. They assume mixed precision (AMP), 512 px tiles, and gradient checkpointing where noted.

1. **SegFormer (MiT-B2, maybe B3)**
   - Why: first on both aerial lane-marking sets [2]. Best full fine-tune on cracks [14]. Strong single-frame lane-mark model [9]. Light decoder, robust to resolution changes [33].
   - 6 GB (estimate): B2 at 512 px, batch 4–8, fits. B5 likely needs batch 1–2 or the 24 GB GPU.
2. **SegNeXt (MSCAN-S/B)**
   - Why: second for aerial lanes [2], at 27.6 M params and 34.5 GFLOPs, the cheapest strong model in that study. Convolutional attention suits long thin shapes.
   - 6 GB (estimate): comfortable at 512 px, batch 4–8.
3. **nnU-Net 2D recipe, or a U-Net with a pretrained ResNet/ConvNeXt encoder (e.g. `segmentation_models_pytorch`)**
   - Why: the strongest thin-structure baseline across cracks, roads and vessels [13, 16, 19]. It isolates whether our gap is the recipe or the architecture. A pretrained encoder adds robustness [10, 15].
   - Overlap: it is U-Net-family, so treat it as "U-Net done right" rather than a new family.
   - 6 GB (estimate): a 2D configuration fits, with nnU-Net picking a smaller patch or batch. ResEnc-L presets need more memory.
4. **UperNet + Swin-T or ConvNeXt-T**
   - Why: on par with the best on roads [11]. Swin is mid-pack in [2]. ConvNeXt V2 helps hairline cracks [15].
   - 6 GB (estimate): Tiny versions at 512 px, batch 2–4, fit. Base needs batch 1 or 24 GB.
5. **DeepLabV3+ (ResNet-50/101, output stride 8)**
   - Why: best CNN in [2] on Waterloo (51.03). Best cross-dataset CNN on cracks [14]. Wins CrackSeg9k [12]. Cheap and well understood.
   - Caveat: SkyScapes [1] warns that large dilation hurts tiny markings.
   - 6 GB (estimate): R50 at output stride 16 fits easily. Output stride 8 is tight at batch 2.
6. **SAM / SAM2 encoder with parameter-efficient tuning (norm-only or LoRA), as an optional robustness candidate**
   - Why: best zero-shot transfer on cracks [14]. Directly targets our new-location drop. CrackSAM (adapters/LoRA) reports the same robustness, including under road markings and shadows [28, abstract]. SAM-Road fine-tunes the SAM encoder for road masks [26, abstract].
   - Caveats: the evidence is crack-only, and SAM has known failure cases on overhead imagery [27].
   - 6 GB (estimate): ViT-B at 1024 px is borderline even when frozen. Better suited to the 24 GB GPU.

**Add-ons to test on any of the above:** Skeleton Recall loss [19] (cheap) and a binary edge or boundary auxiliary head [1, 23].

---

## 5. Open questions and conflicting results

- **U-Net ranks very differently by source.** It is near the bottom in [1] (8.97) and [2] (44.64), but at or near the top in [13, 16, 19]. The likely cause is recipe (scratch training, LR, epochs, loss) rather than architecture. In [1], scratch FC-DenseNet beat pretrained DeepLabv3+. We cannot settle this from the papers.
- **Scale differs from our data.** [1] and [2] use 12–13 cm GSD, where a marking is a few pixels wide. Our drone photos are probably much finer (not verified), so markings are wider in pixels. Their "tiny-object" conclusions may matter less for us than shadows, wear and hard negatives.
- **Odd metrics in Liu et al. [2].** They report mRecall near 99% with mPrecision near 50% on Waterloo. The abstract's mIoU and recall ranges mix values from the two datasets. Tile size is missing. Treat the ranking as indicative, not exact.
- **Roads show no clear winner.** Within one paper [11], SegFormer is best on DeepGlobe and worst on Massachusetts. Differences of about 1–2 IoU points are within the run-to-run noise these papers do not report.
- **Topology losses are not always positive.** Skeleton Recall lowered HRNet Dice on DRIVE (80.34 to 76.08) [19]. clDice weighting is dataset-specific [18].
- **No paper tests binary road-marking vs hard negatives** (spray paint, curbs, white concrete) on accident-site drone images. Cross-site generalisation is the gap [16, 25], and no architecture paper addresses it directly.
- **Unread numbers:** MDPI, Wiley, CVF and ScienceDirect blocked automated access. These numbers come only from abstracts or search summaries: [4], [6], [7], [10], [13], [17], [22]. They should be checked by hand before being cited.

---

## 6. Sources (all accessed 2026-11-18)

1. Azimi et al., "SkyScapes – Fine-Grained Semantic Understanding of Aerial Scenes", ICCV 2019. https://arxiv.org/abs/2007.06102 [full: Tab. 1–5, Sec. 3–5]
2. Liu et al., comparative fine-tuning of segmentation models for road-lane mapping from aerial imagery, arXiv 2410.05717v2. https://arxiv.org/html/2410.05717v2 [full: Tab. I–III]
3. Azimi et al., "Aerial LaneNet", IEEE TGRS 2018. https://arxiv.org/abs/1803.06904 [abstract]
4. Vision-Based Highway Lane Extraction from UAV Imagery, Electronics 14(17):3554, 2025. https://doi.org/10.3390/electronics14173554 [snippet; publisher blocked]
5. Lane Line Semantic Segmentation … Based on UAV Edge Computing, Remote Sensing 18(11):1820. https://doi.org/10.3390/rs18111820 [title only; not used for numbers]
6. Guan et al., "Road marking extraction in UAV imagery using attentive capsule feature pyramid network", JAG 2022, art. 102677. https://uwaterloo.ca/geospatial-sensing/sites/default/files/uploads/documents/road-marking-extraction-in-uav-imagery-using-attentive-capsule-feature-pyramid-network.pdf [not read; file too large]
7. Barbero-García et al., qAicedrone-Roads, Photogrammetric Record 2025. https://onlinelibrary.wiley.com/doi/10.1111/phor.70024 ; also UAV road-marking condition assessment, Drones 10(2):77, 2026. https://www.preprints.org/manuscript/202511.2296 [snippet only]
8. Jayasinghe et al., "CeyMo", WACV 2022. https://arxiv.org/abs/2110.11867 [abstract]
9. Wang et al., "Homography Guided Temporal Fusion for Road Line and Marking Segmentation", ICCV 2023. https://arxiv.org/html/2404.07626v1 [full: Tab. 1]
10. Zhou et al., "D-LinkNet", CVPRW 2018. https://openaccess.thecvf.com/content_cvpr_2018_workshops/w4/html/Zhou_D-LinkNet_LinkNet_With_CVPR_2018_paper.html [abstract via search snippet; CVF blocked]
11. PathMamba, arXiv 2511.21298v1. https://arxiv.org/html/2511.21298v1 [full: Tab. 3–4]
12. Kulkarni et al., "CrackSeg9k", ECCVW 2022. https://ar5iv.labs.arxiv.org/html/2208.13054 [full: Tab. 1, 3–5]
13. Benz & Rodehorst, "OmniCrack30k", CVPRW 2024. https://openaccess.thecvf.com/content/CVPR2024W/VAND/html/Benz_OmniCrack30k_A_Benchmark_for_Crack_Segmentation_and_the_Reasonable_Effectiveness_CVPRW_2024_paper.html (abstract read via https://mlanthology.org/cvprw/2024/benz2024cvprw-omnicrack30k) [abstract]
14. Rostami et al., "Segment Any Crack", arXiv 2504.14138. https://arxiv.org/html/2504.14138 [full: Tab. 5–9]
15. Ranieri et al., arXiv 2511.20541. https://arxiv.org/html/2511.20541v1 [full: Tab. 3–4]
16. Galdran et al., "State-of-the-art retinal vessel segmentation with minimalistic models", Sci. Rep. 12:6174, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9007957/ [full: Tab. 2, 4]
17. Liu et al., "Full-Resolution Network and Dual-Threshold Iteration…" (FR-UNet), IEEE JBHI 26(9), 2022. https://www.pubmed.gov/35788455/ [abstract via snippet]
18. Shit et al., "clDice", CVPR 2021. https://arxiv.org/abs/2003.07311 [full: Tab. 1, App. D]
19. Kirchhoff et al., "Skeleton Recall Loss", ECCV 2024. https://arxiv.org/html/2404.03010v2 [full: Tab. 1–3, overhead section]
20. Qi et al., "Dynamic Snake Convolution", ICCV 2023. https://arxiv.org/html/2307.08388 [full: Tab. 1–2]
21. Hou et al., "Strip Pooling", CVPR 2020. https://arxiv.org/abs/2003.13328 [abstract]
22. Mei et al., "CoANet", IEEE TIP 30, 2021. https://mmcheng.net/coanet [snippet; numbers not read]
23. Kervadec et al., "Boundary loss for highly unbalanced segmentation", MIDL 2019 / MedIA 2021. https://arxiv.org/abs/1812.07032 [abstract]
24. Sunkara & Luo, "SPD-Conv", ECML PKDD 2022. https://arxiv.org/abs/2208.03641 [abstract]
25. Marsocci et al., "PANGAEA", arXiv 2412.04204. https://arxiv.org/abs/2412.04204 [abstract]
26. Hetang et al., "SAM-Road", CVPRW 2024. https://arxiv.org/abs/2403.16051 [abstract]
27. Ren et al., "Segment anything, from space?", WACV 2024. https://arxiv.org/abs/2304.13000 [abstract]
28. Ge et al., "CrackSAM", arXiv 2312.04233. https://arxiv.org/abs/2312.04233 [abstract]
29. He et al., "Rethinking ImageNet Pre-training", ICCV 2019. https://arxiv.org/abs/1811.08883 [abstract]
30. Iglovikov & Shvets, "TernausNet", arXiv 1801.05746. https://arxiv.org/abs/1801.05746 [abstract; no numbers used]
31. Isensee et al., "nnU-Net Revisited", MICCAI 2024. https://arxiv.org/abs/2404.09556 [abstract]
32. Wang et al., "UNetFormer", ISPRS JPRS 190, 2022. https://arxiv.org/abs/2109.08937 [abstract]
33. Xie et al., "SegFormer", NeurIPS 2021. https://arxiv.org/abs/2105.15203 [abstract]
