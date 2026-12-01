# 02 — Segmentation architectures from primary sources (papers, official repos, model cards)

Scope: models to fine-tune for **binary road-marking segmentation** on drone imagery (1–3 cm/px; markings a few to tens of px wide). The project has already chosen U-Net and DINOv3. All facts come from papers, authors' repos and authors' model cards, and `[n]` points to the source list. Anything marked **(est.)** is my own estimate, not a published figure. Accessed 2026-11-18.

## 1. Summary

- **Resolution is the main constraint.** Every plain ViT here (DINOv2/v3, RADIO, SAM, EoMT, most remote-sensing foundation models) has a 14- or 16-px patch. The best transformer decoders predict at **1/4 resolution** (SegFormer, Mask2Former, EoMT, HRNet, DeepLabV3+). For a 3-px line, only a U-Net-style decoder with skips at full or 1/2 resolution keeps the line, unless the tile is upsampled before it goes into the model.
- **DINOv3 has the strongest frozen dense features in its paper.** Linear-probe ADE20K is 55.9 mIoU for ViT-7B, against 49.5 for DINOv2-g and 53.0 for AM-RADIOv2.5-g [3, Tab. 3]. The distilled ViT-B reaches 51.8 and ViT-L 54.9 [3, Tab. 14]. The paper itself says 16-px patches give coarse predictions, which is why it adds ViT-Adapter + Mask2Former [3, §6.3.2].
- **DINOv3 ConvNeXt (T/S/B/L, 29–198M) is the most practical DINOv3 option for 6 GB** (est.). It is a hierarchical CNN, so it plugs into a U-Net / UperNet / FPN decoder with 1/4-resolution skips. Linear ADE20K is 42.7–47.8 [3, Tab. 15].
- **Best non-foundation candidates:** SegFormer (MiT-B2: 27.5M, 46.5 ADE20K / 81.0 Cityscapes) [11]; HRNetV2-W48 (+OCR), which keeps a high-resolution branch throughout (81.1 / 81.6 Cityscapes val) [14]; UperNet + ConvNeXt (46.0–53.2 single-scale ADE20K) [16]; DeepLabV3+ (output stride 4 after its decoder) [13].
- **EoMT (CVPR 2025) is the simplest strong ViT segmenter.** Official DINOv3 configs exist, reaching 59.5 ADE20K with EoMT-L [5][7]. It needs a large ViT, though: the gap to ViT-Adapter + M2F grows for ViT-S/B, and small objects lose the most [6].
- **SAM-family models are a poor fit for this binary semantic task.** They are prompt-driven or instance-oriented. SAM 3 (848M) reaches only 65.2 Cityscapes mIoU zero-shot [32, Tab. 1]. MobileSAM / EfficientSAM fit 6 GB but have no semantic head.
- **Remote-sensing foundation models mostly target the wrong sensor or scale.** Prithvi uses 6-band HLS at 30 m [37]. SpectralGPT and SatMAE target spectral satellite imagery [42][43]. Clay and DOFA mix sensors, from NAIP down to Sentinel [39][40]. DINOv3-SAT uses Maxar RGB at **0.6 m**, which is still about 20–60x coarser than our drone data [3, §8.1]. In the paper's own tables, the web-trained DINOv3-7B beats the SAT-7B on LoveDA, iSAID and DIOR [3, Tab. 19].
- **Shortlist besides U-Net and DINOv3:** SegFormer-B2/B3, HRNetV2-W18/W48 (+OCR), UperNet or U-Net with a ConvNeXt encoder (DINOv3-distilled ConvNeXt weights where possible), DeepLabV3+ (as a control), nnU-Net 2D (a self-configuring baseline), and EoMT-DINOv3 for the 24 GB GPU.

## 2. Candidate table

Params are model totals unless marked "backbone". "OS" means output stride of the prediction before the final upsample. The 6 GB and 24 GB columns are **my estimates** for fine-tuning at 512x512 tiles, with mixed precision and batch size 2 or more.

| Model | Family | Params | OS / patch | Official pretrained weights | Best reported seg result (exact) | Thin-structure suitability (reasoned) | 6 GB? (est.) | 24 GB? (est.) | Src |
|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+ (Xception / R101) | CNN | not stated in fetched text | OS 4 after decoder (encoder OS 16/8) | authors' TF release; many ports | VOC12 test 87.8 (Xception), 89.0 (Xception-JFT); Cityscapes test 82.1 | Medium: one 1/4 low-level skip; ASPP is good at context, weak on 1–3 px | Yes (R50/R101, bs 4) | Yes | [13] |
| HRNetV2-W48 / +OCR | CNN, high-res | 65.9M / 70.3M | 1/4, with a high-res stream kept throughout | authors' repos (ImageNet, Cityscapes) | Cityscapes val 81.1 / 81.6; test 81.6 / 82.5 | High: never drops below 1/4; fuses high-res features repeatedly | W18 yes; W48 tight (bs 2) | Yes | [14] |
| U-Net++ | CNN | depends on encoder | full resolution (nested skips) | none from authors (medical) | 6 medical datasets (no general benchmark) | High: dense skips at every scale | Yes | Yes | [22] |
| nnU-Net v2 (2D) | CNN, self-configuring | auto-planned | full resolution | none (trains from scratch by design) | not applicable here | High: full-res U-Net, strong augmentation; supports RGB PNG natively | Borderline (default planner measured 7.70 GB VRAM; ResEnc M targets 9–11 GB) | Yes (ResEnc L targets 24 GB) | [19][20][21] |
| D-LinkNet (ResNet34) | CNN, roads | not stated | full resolution (LinkNet decoder) | authors' challenge code | DeepGlobe road IoU 0.6466 val / 0.6342 test | High for long, thin, connected linear structures (designed for roads) | Yes | Yes | [23] |
| SegFormer MiT-B0…B5 | Transformer | 3.8 / 13.7 / 27.5 / 47.3 / 64.1 / 84.7M | 1/4 (stem 7x7, stride 4) | NVlabs Google Drive / OneDrive (ImageNet-1K, ADE, Cityscapes); non-commercial licence | ADE20K SS 37.4 / 42.2 / 46.5 / 49.4 / 50.3 / 51.0; Cityscapes SS 76.2 / 78.5 / 81.0 / 81.7 / 82.3 / 82.4 | Medium: 1/4 output, light MLP decoder; overlapping patch embed helps | B0–B3 yes; B5 bs 1–2 | Yes | [10][11][12] |
| Mask2Former (R50…Swin-L) | Transformer, mask classification | 44 / 47 / 107 / 215M | 1/4 per-pixel embedding | FAIR repo checkpoints | ADE20K SS: R50 47.2, Swin-T 47.7, Swin-B† 53.9, Swin-L† 56.1; Cityscapes Swin-L† 83.3 SS / 84.3 MS | Medium: 1/4 masks; query machinery is overkill for 1 class | R50/Swin-T tight | Yes | [15] |
| UperNet + ConvNeXt (T/S/B/L) | CNN backbone, PPM+FPN head | 60 / 82 / 122 / 235M | 1/4 | ConvNeXt IN-1K/22K; DINOv3-ConvNeXt weights also fit | ADE20K SS: T 46.0, S 48.7, B 49.1 (IN-1K), B 52.6 and L 53.2 (IN-22K, 640) | Medium–High: FPN at 1/4; ConvNeXt stem is stride 4 | T yes; S/B tight | Yes | [16] |
| UperNet + Swin | Transformer backbone | 60 / 81 / 121 / 234M | 1/4 | Swin repo | ADE20K MS: T 45.8, S 49.5, B 49.7, B-22K 51.7, L 53.5 | Medium | T tight | Yes | [16] |
| SegNeXt T/S/B/L | CNN attention | 4.3 / 13.9 / 27.6 / 48.9M | Ham head on 1/8–1/32 stages (OS 1/8, inferred) | authors' repo | ADE20K SS 41.1 / 44.3 / 48.5 / 51.0; Cityscapes SS 79.8 / 81.3 / 82.6 / 83.2; iSAID 68.3–70.3 | Low–Medium: decoder skips the 1/4 stage | Yes | Yes | [17] |
| OneFormer (Swin-L / ConvNeXt-L / DiNAT-L) | Transformer, universal | 219 / 220 / 223M | 1/4 | authors' repo | ADE20K SS 57.0 / 56.6 / 58.3; Cityscapes SS 83.0 / 83.0 / 83.1 | Medium; heavy for a binary task | No | Tight | [18] |
| EoMT (ViT-L, DINOv2 or DINOv3) | Plain ViT + queries | 319M (ViT-L) | patch 16 → 1/4 via 2 transposed-conv upscale blocks | `tue-mps/*` on HF; DINOv3 configs in repo | ADE20K 58.4 (DINOv2-L, 512); 59.5 (DINOv3-L, 512); Cityscapes 84.2 (DINOv2-L, 1024) | Medium: 1/4 masks; small-object AP drops 3.1 vs ViT-Adapter+M2F | ViT-S/B maybe; L no | L yes (repo: ~26 GB/GPU at bs 4, 640) | [5][6][7][8][9] |
| DINOv3 ViT S/S+/B/L/H+/7B | SSL foundation (ViT) | 21 / 29 / 86 / 300 / 840 / 6716M | patch 16, RoPE, 4 registers | `facebook/dinov3-*` (gated); torch.hub; timm ≥ 1.0.20 | Linear ADE20K: S 47.0, B 51.8, L 54.9, H+ 54.8, 7B 55.9; 7B + ViT-Adapter + M2F 62.6 SS / 63.0 MS | Low with linear head (1/16); Medium–High with a high-res decoder or skip path | S/B frozen or fine-tuned yes; L frozen yes | L fine-tune yes; 7B no | [1][3] |
| DINOv3 ConvNeXt T/S/B/L | SSL, distilled CNN | 29 / 50 / 89 / 198M | hierarchical 1/4…1/32 | `facebook/dinov3-convnext-*` | Linear ADE20K (512): 42.7 / 44.8 / 46.3 / 47.8 (supervised: 24.8 / 22.6 / 26.5 / 33.3) | High when paired with a U-Net / UperNet decoder | T/S yes; B tight | Yes | [1][3] |
| DINOv3 ViT-L SAT-493M | SSL, satellite | 300M | patch 16 | `facebook/dinov3-vitl16-pretrain-sat493m` (gated) | GEO-Bench seg mean 74.5; LoveDA 54.4 / iSAID 62.9 / DIOR 72.7 | As DINOv3-L, but pretrained at 0.6 m GSD | Frozen yes | Yes | [3][4] |
| DINOv2 ViT S/B/L/g | SSL foundation | 21 / 86 / 300 / 1100M | patch 14, learned pos. emb. | Apache-2.0; linear, +ms and M2F heads | ADE20K lin / +ms: S 44.3 / 47.2, B 47.3 / 51.3, L 47.7 / 53.1, g 49.0 / 53.0; g + ViT-Adapter + M2F 60.2 | Low (linear) to Medium (DPT) | S/B yes | Yes | [24][25] |
| C-RADIOv3 B/L/H/g; C-RADIOv4 SO400M/H | Agglomerative distillation | 90 / 320 / 653M / 1.1–1.2B; 431 / 653M | patch 16, 256–2048 px | `nvidia/C-RADIO*` (commercial-friendly licence) | ADE20K linear: v3-B 49.79, v3-L 51.87, v3-H 52.75, v4-SO400M 55.14, v4-H 55.20 | Low–Medium (as other ViT/16) | B yes | L/H yes | [26][27][28] |
| SAM 2.1 (Hiera T/S/B+/L) | Promptable segmentation | 38.9 / 46 / 80.8 / 224.4M | hierarchical (Hiera) | Apache-2.0, training code | no semantic benchmark | Medium: needs a semantic head or prompts | T/S yes (est.) | Yes | [29] |
| SAM 3 / 3.1 | Promptable concept segmentation | 848M (HF: 0.9B) | PE backbone | gated HF, SAM licence; fine-tune code | Zero-shot text-prompted: ADE-847 13.8, PC-59 60.8, Cityscapes 65.2 mIoU | Unknown for 3-px lines; 1-class concept prompt possible | No | LoRA / adapter maybe | [30][31][32][33] |
| MobileSAM / EfficientSAM | Light SAM | 9.66M total (5M encoder) / not stated | as SAM | Apache-2.0 | none for semantic | Low: decoder made for prompted objects | Yes | Yes | [35][36] |

† marks ImageNet-22K pretraining. "SS" means single-scale and "MS" multi-scale testing.

## 3. Per-family findings

### 3.1 CNN encoder–decoders
- **DeepLabV3+** [13]. An ASPP encoder at OS 16 or 8 gives context. The decoder upsamples 4x, concatenates with Conv2 low-level features, refines them, then upsamples 4x again, so the effective OS is 4. Its best test numbers used OS 8 in training. The only fine detail comes from that one 1/4 skip. A 3-px line is under one output cell, so expect blurred, broken lines unless the input is upsampled (est.). It is still a useful, well-understood control.
- **HRNetV2 / HRNet-OCR** [14]. It keeps a high-resolution stream throughout and outputs at 1/4, then bilinearly upsamples 4x. HRNetV2-W48 has 65.9M params and scores 81.1 on Cityscapes val; adding OCR (70.3M) gives 81.6 val and 82.5 test (Tab. III–IV). Of the classic CNNs, this design best fits "thin and needs context". W18 variants should fit on 6 GB (est.).
- **U-Net++** [22]. Nested, redesigned skip connections plus deep supervision, with pruning at inference. It was evaluated only on medical CT, MRI and EM data. Choose it when the U-Net baseline under-segments faint, worn paint. It costs more memory than U-Net.
- **nnU-Net v2** [19][20][21]. It does fit our data. The docs say "nnU-Net now also natively supports 2D input images", and RGB `.png` files can keep all three channels in one file (`NaturalImage2DIO`). The docs' example is `Dataset120_RoadSegmentation`. Images must be lossless, so **JPEG is not allowed** and our JPEGs would need converting. The README warns that nnU-Net is built for training from scratch and that natural-image pretrained models "are often a poor fit". It is a strong baseline with nothing to configure, but it does not use ImageNet or DINO pretraining. VRAM: the default configuration measured 7.70 GB, ResEnc M targets 9–11 GB, and ResEnc L needs 24 GB. On 6 GB it needs a smaller planner target (est.).
- **D-LinkNet** [23]. LinkNet with a ResNet34 encoder and dilated convolutions in the centre. It won the DeepGlobe road challenge (IoU 0.6466 val / 0.6342 test). It was built for thin, long, connected structures in overhead imagery, which matches road lines in shape. The CVF page returned 403 to the fetcher, so these numbers come from the CVF listing's abstract text.

### 3.2 Transformer and hybrid segmenters
- **SegFormer** [10][11][12] (NeurIPS 2021). A hierarchical MiT encoder with an overlapping 7x7, stride-4 stem, and an all-MLP decoder that predicts at H/4 x W/4. Single-scale results by variant:

  | Variant | ADE20K mIoU | Cityscapes mIoU |
  |---|---|---|
  | B0 | 37.4 | 76.2 |
  | B1 | 42.2 | 78.5 |
  | B2 | 46.5 | 81.0 |
  | B3 | 49.4 | 81.7 |
  | B4 | 50.3 | 82.3 |
  | B5 | 51.0 | 82.4 |

  The NVlabs licence is **non-commercial (research or evaluation)** [12]. It is efficient, and its tiled-inference behaviour is well known. The 1/4 output is the main weakness for 3-px lines.
- **Mask2Former** [15]. A pixel decoder to 1/4 plus masked-attention queries. ADE20K single-scale: R50 47.2 (44M params), Swin-L† 56.1 (215M). Cityscapes Swin-L† scores 83.3 SS. Point-sampled mask loss cut training memory "from 18GB to 6GB per image" (COCO setting). The query-based design adds little for one foreground class.
- **UperNet + ConvNeXt / Swin** [16]. ConvNeXt-T scores 46.0 SS / 46.7 MS on ADE20K (60M params), against 45.8 MS for Swin-T. ConvNeXt is a pure CNN with a stride-4 stem, so it also works as a U-Net encoder. **The DINOv3-distilled ConvNeXt weights [1] load into this exact architecture.** That gives a "DINOv3 inside a CNN decoder" option.
- **SegNeXt** [17]. Very efficient: the 4.3M-param T model gets 41.1 ADE20K and 79.8 Cityscapes. It also has a remote-sensing result, 68.3–70.3 on iSAID, against 66.9 for PointFlow. But its Ham decoder only uses stages 2–4 (H/8 to H/32), so thin lines are at risk (reasoned).
- **OneFormer** [18]. Universal panoptic, instance and semantic segmentation with roughly 220M-param backbones. DiNAT-L scores 58.3 ADE20K SS. It is too heavy for 6 GB and its features are not needed for a binary task.
- **EoMT** [5][6][7][9] (CVPR 2025 Highlight, arXiv 2503.19108). A plain ViT: queries join the patch tokens for the last 4 blocks (ViT-L), and masks come from the 1/16 features upscaled to 1/4 by transposed convolutions. With DINOv2-L, Table 5 reports 58.4 ADE20K at 92 FPS, against 58.9 at 21 FPS for ViT-Adapter + M2F, and 84.2 against 84.5 on Cityscapes. With DINOv3-L it reaches **59.5 ADE20K at 512** [7]. Caveats: it relies on a large ViT and strong pretraining; ViT-S trails ViT-Adapter + M2F by 5.8 PQ and ViT-B by 3.8 PQ (Tab. 3). Small-object AP drops by 3.1 (Tab. B). The repo's COCO ViT-L recipe used about 26 GB per GPU on 4xH100. HF `transformers` ships `EomtForUniversalSegmentation` with built-in sliding-window semantic inference [9].

### 3.3 DINOv3 (dedicated section)
**Release and models.** arXiv 2508.10104 (13 Aug 2025); weights on the HF Hub from 2025-08-14 [1][2]. The backbones are:

| Group | Models (params) |
|---|---|
| LVD-1689M ViTs | S 21M, S+ 29M, B 86M, L 300M, H+ 840M, 7B 6,716M |
| LVD-1689M ConvNeXts | T 29M, S 50M, B 89M, L 198M |
| SAT-493M ViTs | L 300M, 7B |

Weights are under the **DINOv3 License** and gated on HF [1][4]. HF `transformers` supports them from 4.56.0 and timm from 1.0.20 [1]. Repo updates: linear segmentation and depth probing code (2025-10-13), ConvNeXt distillation code (2025-11-20), CHMv2 canopy height with a DPT head on SAT ViT-L (2026-03-10), and metadata-guided training recipes (2026-06-12) [1].

**Architecture facts** [3, Tab. 2, §4.3, §5.1]:
- Patch 16 (DINOv2 used 14), RoPE positions, 4 registers.
- The main training ran at 256 px, followed by high-resolution adaptation with 512 and 768 crops.
- Gram anchoring keeps the dense features clean over long training. It raises ADE20K from 50.3 to 55.7 in the ablation (Fig. 9b).
- Features stay stable at very large inputs. ViT-S+ holds up to 3584x2048, ViT-L "barely starts drifting" at 7168x4096, and ViT-H+ is stable across the tested range (§7.1, Fig. 17).
- The model card says inputs should be multiples of 16, otherwise the image is cropped [4].

**Reported dense results** [3]:
- **Linear probe, Tab. 3.** ADE20K 55.9, Cityscapes 81.1, VOC 86.6 for 7B. DINOv2-g gets 49.5 / 75.6 / 83.1 and AM-RADIOv2.5-g gets 53.0 / 78.4 / 85.4.
- **Distilled ViTs, ADE20K, Tab. 14.**

  | Size | DINOv3 | DINOv2 |
  |---|---|---|
  | S | 47.0 | 45.5 |
  | S+ | 48.8 | — |
  | B | 51.8 | 48.4 |
  | L | 54.9 | 48.8 |
  | H+ | 54.8 | — |

- **ConvNeXt, ADE20K at 512, Tab. 15.** T 42.7, S 44.8, B 46.3, L 47.8, against 24.8 / 22.6 / 26.5 / 33.3 for supervised weights. I could not confirm that the Tab. 14 and Tab. 15 numbers use the same linear protocol.
- **Full system, Tab. 11.** A frozen 7B with ViT-Adapter (injector removed) and Mask2Former (927M decoder) at 896 px, pre-trained on COCO-Stuff and Hypersim. It scores 62.6 single-scale and 63.0 with TTA, equal to ONE-PEACE.
- **Satellite, Tab. 18–19.** GEO-Bench segmentation mean: Sat-L 74.5, Sat-7B 75.0, **Web-7B 75.9**, against Prithvi-v2 72.8 and DOFA 68.3. LoveDA / iSAID / DIOR: Sat-L 54.4 / 62.9 / 72.7 and **Web-7B 56.2 / 71.4 / 80.5**. On these overhead benchmarks the web-trained model beats the satellite one.

**Official segmentation heads** [1]:
- (a) A **linear head** on patch features. Training code is in `dinov3/eval/segmentation/run.py` with `config-ade20k-linear-training.yaml`.
- (b) A **ViT-7B + Mask2Former** ADE20K segmentor (`dinov3_vit7b16_ms`), released for inference only.
- (c) A **DPT head** for depth, and for the SAT CHMv2 canopy-height model.
- The README gives no recipe for custom segmentation datasets.

**How to attach a segmentation head for our task** (reasoned options, cheapest first):
1. **Frozen ViT-S/B with a linear or light conv head on 1/16 tokens.** Quick to test, but each output cell covers 16x16 px, so a 3-px line becomes a partial-cell signal. Expect thick, blobby masks and missed faint paint (est.).
2. **DPT-style head** (as in the depth and CHMv2 heads). It reassembles 4 intermediate layers and upsamples progressively, which is better for edges.
3. **ViT-Adapter + Mask2Former / UperNet.** The paper's choice: the conv adapter adds 1/4 to 1/8 features. Heavy; needs 24 GB for ViT-L (est.).
4. **EoMT with DINOv3 weights.** Official configs exist [5][7]. Best with ViT-L (24 GB).
5. **DINOv3-ConvNeXt as the encoder of a U-Net or UperNet.** It gives native 1/4 features and fits 6 GB. A shallow full-resolution conv stem can be added for 1–2 px detail (est.).
6. **Hybrid:** frozen DINOv3 ViT features fused into a U-Net decoder with a small CNN high-resolution branch, or the tile fed at 2x upsampling so the effective patch is 8 px. Both trade compute for detail (est.).

**Expected weaknesses on thin lines** (reasoned):
- Patch 16 means a 512 tile becomes 32x32 tokens. A line 3–5 px wide covers under a third of a token's width, so its signal mixes with the asphalt around it.
- The paper itself calls 16-px predictions "coarse" [3, §6.3.2].
- The pretraining domain (web or 0.6 m satellite) has few top-down, centimetre-scale paint textures. Fine-tuning, not a frozen probe, will probably be needed to separate paint from spray marks, curbs and white concrete (est.).
- Positives: RoPE and the stable high-resolution features [3, §7.1] suit tiled inference at native resolution, and the strong semantics should help reject hard negatives (est.).

### 3.4 DINOv2
Patch 14, learned positional embeddings, Apache-2.0 [24]. The official heads are linear and "+ms" for ADE20K/VOC, plus Mask2Former for ViT-g, and DPT heads for depth [24]. ADE20K results (Table 10 [25]):

| Model | Linear | +ms |
|---|---|---|
| ViT-S/14 | 44.3 | 47.2 |
| ViT-B/14 | 47.3 | 51.3 |
| ViT-L/14 | 47.7 | 53.1 |
| ViT-g/14 | 49.0 | 53.0 |

ViT-g with ViT-Adapter + M2F reaches 60.2 (§7.4). DINOv3 beats it at every matched size [3, Tab. 14]. Keep DINOv2 only as a fallback if the DINOv3 licence or gating is a problem.

### 3.5 SAM family
- **SAM 2 / 2.1** [29]. Hiera image encoders: tiny 38.9M, small 46M, base+ 80.8M, large 224.4M. Apache-2.0, with training code released in Sept 2024. No semantic-segmentation head; its decoder needs prompts.
- **SAM 3** [30][31][32][33] (arXiv 2511.16719, 20 Nov 2025; SAM 3.1 released 27 Mar 2026). 848M params, a Perception Encoder backbone, open-vocabulary concept prompts, fine-tuning code, and gated weights. Zero-shot semantic results are weak for dense stuff classes: ADE-847 13.8, PC-59 60.8, Cityscapes 65.2. A text prompt such as "road marking" works out of the box and could serve as a quick pseudo-labeller or baseline, but it is not a 6 GB model.
- **SAM-Adapter** [34] (ICCV 2023). Evaluated on camouflage, shadow and polyp tasks; the authors trained on 4xA100. A SAM2-Adapter branch exists (2024-08-08), and a SAM3-Adapter branch was added 2025-11-25.
- **MobileSAM** [35]: 5M TinyViT encoder, 9.66M total, Apache-2.0. **EfficientSAM** [36]: ViT-Ti/S checkpoints, Apache-2.0, released Dec 2023.
- Verdict: none of them improves on a dense semantic decoder for one-class thin lines (reasoned).

### 3.6 RADIO (NVIDIA)
AM-RADIO, C-RADIOv3 (3 Jun 2025) and C-RADIOv4 (27 Jan 2026). C-RADIOv4 is distilled from SigLIP2-g, DINOv3-7B and SAM3 [26][27]:
- Patch 16, inputs 256–2048 px in steps of 16 [27][28].
- C-RADIO models use the NVIDIA Open Model License, which allows commercial use. The older RADIO and E-RADIO models are non-commercial [26].
- ADE20K linear: v3-B (90M) 49.79, v3-L (320M) 51.87, v4-SO400M (431M) 55.14, v4-H (653M) 55.20 [27].

C-RADIOv3-B is a credible alternative to DINOv3 ViT-B at the same size, with similar thin-line limits because of the 16-px patch.

### 3.7 Remote-sensing foundation models: do they fit RGB drone imagery at 1–3 cm/px?
- **Prithvi-EO-2.0** [37]: 300M params, 6 HLS bands, **30 m**, multi-temporal. **Not suitable.**
- **SatMAE** [42] (NeurIPS 2022): temporal and multispectral satellite data. **Not suitable.**
- **SpectralGPT** [43] (TPAMI): over 600M params, spectral RS images. **Not suitable.**
- **SkySense** [44] (CVPR 2024): a "billion-scale" model on optical and SAR time series. The abstract only promises the weights. **Not suitable or available.**
- **Scale-MAE** [41]: ViT-L/16 on fMoW RGB (GSD 0.3 m in Tab. 10). SpaceNet v1 buildings 78.9 mIoU with UperNet. The RGB input is right but the scale is about 10–30x coarser than ours. Low priority.
- **Clay v1.5** [38][39]: 632M total (311M encoder), **patch 8**, input 256. Trained on Sentinel-2, Landsat, NAIP, LINZ, S1 and MODIS data, about 70M chips. Apache-2.0. Its finest sources are aerial RGB/RGBN (NAIP, LINZ), which come closest of the RS models, but they are still decimetre-to-metre scale (est.). The patch-8 design is attractive for thin lines.
- **DOFA** [40]: patch 16, one model for many modalities (S1, S2, NAIP RGB…), MIT licence, weights at `XShadow/DOFA`. It trails DINOv3 on GEO-Bench segmentation (68.3 against 74.5–75.9) [3, Tab. 18].
- **RemoteCLIP** [45]: CLIP RN50 / ViT-B-32 / ViT-L-14, built for retrieval and zero-shot classification. Coarse patches and global alignment make it **not suitable** for dense thin-line segmentation.
- **DINOv3 SAT-493M** [3][4]: Maxar RGB at 0.6 m. RGB is right but the scale gap is about 20–60x. The paper's own results favour the web model on high-resolution overhead benchmarks (Tab. 19).

**Verdict (reasoned):** at 1–3 cm/px a drone image looks more like a close-up natural photo than satellite imagery. Prefer **web-pretrained** backbones (DINOv3 LVD, ConvNeXt, SegFormer, ImageNet CNNs). Treat DINOv3-SAT as an optional ablation only.

## 4. Shortlist (besides U-Net and DINOv3)

1. **SegFormer-B2 (27.5M), and B3 if VRAM allows.** It has the best accuracy for its size of the efficient transformers (B2: 81.0 Cityscapes, 46.5 ADE20K) and a 1/4 output from an overlapping stride-4 stem. It fits 6 GB (est.) and is easy to tile. The licence is non-commercial, so check that it fits the project [11][12].
2. **HRNetV2-W18/W48 (+OCR).** Its high-resolution stream is kept end to end, which directly targets thin structures. W48+OCR scores 82.5 on Cityscapes test. W18 fits 6 GB; W48 is better on 24 GB (est.) [14].
3. **UperNet or U-Net decoder on ConvNeXt-T/S, initialised from the DINOv3-distilled ConvNeXt.** This is the cheapest way to get DINOv3-quality features with CNN-style 1/4 skips. Distillation helps a lot: linear ADE20K 42.7 against 24.8 supervised for T. It also gives a clean A/B test against ImageNet ConvNeXt (46.0 ADE20K with UperNet-T) [1][3][16].
4. **DeepLabV3+ (ResNet-50/101).** A well-understood control with an OS-4 decoder. It shows whether ASPP context helps reject spray paint and curbs [13].
5. **nnU-Net v2 (2D, RGB PNG).** A self-configuring baseline with heavy augmentation and full-resolution output. Converting the tiles to PNG is required, and VRAM needs tuning down on 6 GB [19][20][21].
6. **EoMT with DINOv3-L (24 GB only)** or C-RADIOv3-B as a cheaper ViT. This is the strongest "plain ViT" segmenter (59.5 ADE20K). Run it only if a decoder that recovers 1/4 detail proves good enough for the lines [5][7][27].
- Honourable mention: **D-LinkNet**, a road-specific design for long, thin, connected structures [23]. It is cheap to try as an additional CNN baseline.

## 5. Open questions

- Is the SegFormer (NVlabs) non-commercial licence and the gated DINOv3 License acceptable for this project? Is the C-RADIO commercial licence a reason to prefer it?
- Is a 1/4-OS decoder (SegFormer, HRNet, EoMT, M2F) enough for lines 3–5 px wide at native resolution, or must tiles be upsampled 2x? This needs a quick experiment comparing boundary or line-wise IoU (e.g. clDice or skeleton recall).
- Do the DINOv3 ConvNeXt Tab. 15 numbers use the same linear protocol as the ViT numbers? This was not confirmed in the fetched text.
- How much VRAM does DINOv3 ViT-B fine-tuning actually use at 512 tiles with AMP and gradient checkpointing on the RTX 3060? All 6 GB entries here are estimates.
- Is SAM 3 text-prompted ("road marking") output good enough to pseudo-label more drone images?
- Would DINOv3-SAT help at all at 1–3 cm/px? The paper's Tab. 19 suggests not, but it was never tested at drone GSD.
- Primary-source gaps: SAM 3 input resolution and patch size, DeepLabV3+ parameter count, and EfficientSAM parameter counts were not stated on the fetched pages. The D-LinkNet CVF page returned 403.

## 6. Sources (all accessed 2026-11-18)

1. DINOv3 official repo, README ("Pretrained models", "Pretrained heads", dated updates): https://github.com/facebookresearch/dinov3
2. DINOv3 paper, arXiv abstract (submitted 13 Aug 2025): https://arxiv.org/abs/2508.10104
3. DINOv3 paper, HTML v1 (Tab. 2, 3, 11, 14, 15, 17–19; §4.3, 5.1, 6.1.2, 6.3.2, 7.1, 8.1): https://arxiv.org/html/2508.10104v1
4. DINOv3 ViT-L SAT-493M model card: https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m
5. EoMT official repo, README: https://github.com/tue-mps/eomt
6. EoMT paper, arXiv 2503.19108 (Tab. 1, 3, 5, B): https://ar5iv.labs.arxiv.org/html/2503.19108
7. EoMT model zoo, DINOv3: https://github.com/tue-mps/eomt/blob/master/model_zoo/dinov3.md
8. EoMT model zoo, DINOv2: https://github.com/tue-mps/eomt/blob/master/model_zoo/dinov2.md
9. HF Transformers EoMT docs: https://huggingface.co/docs/transformers/model_doc/eomt
10. SegFormer, arXiv abstract (NeurIPS 2021): https://arxiv.org/abs/2105.15203
11. SegFormer paper (Tab. 1–2, method section): https://ar5iv.labs.arxiv.org/html/2105.15203
12. SegFormer official repo (licence, weights): https://github.com/NVlabs/SegFormer
13. DeepLabV3+ paper, arXiv 1802.02611: https://ar5iv.labs.arxiv.org/html/1802.02611
14. HRNet (TPAMI) paper, arXiv 1908.07919 (Tab. III–VI): https://ar5iv.labs.arxiv.org/html/1908.07919
15. Mask2Former paper, arXiv 2112.01527 (Tab. 3, 6): https://ar5iv.labs.arxiv.org/html/2112.01527
16. ConvNeXt paper, arXiv 2201.03545 (Tab. 4, Tab. 7): https://ar5iv.labs.arxiv.org/html/2201.03545
17. SegNeXt paper, arXiv 2209.08575 (Tab. 9, iSAID table): https://ar5iv.labs.arxiv.org/html/2209.08575
18. OneFormer paper, arXiv 2211.06220: https://ar5iv.labs.arxiv.org/html/2211.06220
19. nnU-Net official repo, README ("Scope"): https://github.com/MIC-DKFZ/nnUNet
20. nnU-Net dataset format docs: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md
21. nnU-Net Residual Encoder presets: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md
22. UNet++ paper, arXiv 1912.05074 (IEEE TMI): https://arxiv.org/abs/1912.05074
23. D-LinkNet, CVPR 2018 Workshops (CVF open access; page returned 403 to the fetcher, so numbers are from the listing abstract): https://openaccess.thecvf.com/content_cvpr_2018_workshops/w4/html/Zhou_D-LinkNet_LinkNet_With_CVPR_2018_paper.html
24. DINOv2 official repo, README: https://github.com/facebookresearch/dinov2
25. DINOv2 paper, arXiv 2304.07193 (Tab. 10, §7.4): https://ar5iv.labs.arxiv.org/html/2304.07193
26. RADIO official repo, README ("Latest Models", licences): https://github.com/NVlabs/RADIO
27. C-RADIOv4-H model card: https://huggingface.co/nvidia/C-RADIOv4-H
28. C-RADIOv3-B model card: https://huggingface.co/nvidia/C-RADIOv3-B
29. SAM 2 official repo: https://github.com/facebookresearch/sam2
30. SAM 3 official repo ("Model", "Latest updates"): https://github.com/facebookresearch/sam3
31. SAM 3 paper, arXiv abstract (20 Nov 2025): https://arxiv.org/abs/2511.16719
32. SAM 3 paper, HTML v1 (Tab. 1): https://arxiv.org/html/2511.16719v1
33. SAM 3 model card: https://huggingface.co/facebook/sam3
34. SAM-Adapter official repo: https://github.com/tianrun-chen/SAM-Adapter-PyTorch
35. MobileSAM official repo: https://github.com/ChaoningZhang/MobileSAM
36. EfficientSAM official repo: https://github.com/yformer/EfficientSAM
37. Prithvi-EO-2.0-300M model card: https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M
38. Clay model docs: https://clay-foundation.github.io/model/
39. Clay v1.5 specification: https://clay-foundation.github.io/model/release-notes/specification.html
40. DOFA official repo: https://github.com/zhu-xlab/DOFA
41. Scale-MAE paper, arXiv 2212.14532: https://ar5iv.labs.arxiv.org/html/2212.14532
42. SatMAE, arXiv abstract (NeurIPS 2022): https://arxiv.org/abs/2207.08051
43. SpectralGPT, arXiv abstract (TPAMI): https://arxiv.org/abs/2311.07113
44. SkySense, arXiv abstract (CVPR 2024): https://arxiv.org/abs/2312.10115
45. RemoteCLIP official repo: https://github.com/ChenDelong1999/RemoteCLIP

Note on venues: the arXiv pages did not state the venues for DeepLabV3+ (ECCV 2018), HRNet (TPAMI), Mask2Former (CVPR 2022), ConvNeXt (CVPR 2022), SegNeXt (NeurIPS 2022) or OneFormer (CVPR 2023). Those venues come from general knowledge, not from the fetched pages.
