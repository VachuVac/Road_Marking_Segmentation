# Hugging Face Hub popularity of segmentation models and backbones

All figures were fetched from the public Hub API on **2026-11-18**. In every table, "dl 30d" means **downloads in the last 30 days** (the API `downloads` field) and "dl all-time" means **cumulative downloads since the repo was created** (`downloadsAllTime`). Both definitions come from the `ModelInfo` / `DatasetInfo` docs: "Number of downloads of the model over the last 30 days" and "Cumulated number of downloads of the model since its creation" — [HF Hub API reference](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api). Likes are all-time totals. Numbers are copied exactly as the API returned them. The Hub has no "forks" metric for models, so forks are not reported here.

Method: I queried `https://huggingface.co/api/models` with `pipeline_tag`, `sort`, `author`, `search` and `filter`, and with `expand[]=downloads,downloadsAllTime,likes,lastModified,cardData,library_name`. Fine-tune and adapter counts were read from the "Finetunes / Adapters / Quantizations / Merges — N models" panel on each model page (for example [nvidia/mit-b0](https://huggingface.co/nvidia/mit-b0)).

## Q1. Top image-segmentation and mask-generation models by downloads and likes

### Takeaway
The `image-segmentation` task tag is led by **background-removal and matting models** (BiRefNet, RMBG, BEN2, MODNet) and **clothes/face parsers**, followed by **SegFormer, Mask2Former, OneFormer and UperNet** ADE20K/Cityscapes checkpoints. The `mask-generation` tag is led by **SAM 3**: 1,955,213 downloads in 30 days and 6,954 likes, the most liked segmentation model on the Hub. Pure backbones (DINOv2/v3, mit-b*, ConvNeXt, Swin) carry other task tags, so they do not appear in these lists (see Q2).

### Cited findings

**image-segmentation, sorted by downloads (top 50; 2026-11-18)** — [API query](https://huggingface.co/api/models?pipeline_tag=image-segmentation&sort=downloads&direction=-1&limit=50)

| # | model | dl 30d | dl all-time | likes | library | licence (Hub tag) | last modified |
|---|---|---|---|---|---|---|---|
| 1 | ZhengPeng7/BiRefNet | 1,005,824 | 21,409,876 | 680 | birefnet | mit | 2026-02-04 |
| 2 | briaai/RMBG-2.0 | 393,629 | 11,116,065 | 1655 | transformers | other: bria-rmbg-2.0 (CC BY-NC 4.0, **non-commercial**, gated) | 2026-11-16 |
| 3 | CIDAS/clipseg-rd64-refined | 374,134 | 153,269,279 | 142 | transformers | apache-2.0 | 2024-12-11 |
| 4 | facebook/mask2former-swin-large-ade-semantic | 364,646 | 5,410,188 | 33 | transformers | other | 2023-09-11 |
| 5 | mattmdjaga/segformer_b2_clothes | 351,150 | 33,215,549 | 515 | transformers | other | 2025-09-19 |
| 6 | shi-labs/oneformer_cityscapes_swin_large | 340,671 | 1,082,077 | 3 | transformers | mit | 2023-01-20 |
| 7 | nvidia/segformer-b0-finetuned-ade-512-512 | 287,580 | 9,900,659 | 211 | transformers | other (NVIDIA, **non-commercial**) | 2024-01-14 |
| 8 | briaai/RMBG-1.4 | 240,963 | 18,055,764 | 2064 | transformers | other: bria-rmbg-1.4 (**non-commercial**) | 2026-11-16 |
| 9 | Xenova/segformer-b0-finetuned-ade-512-512 | 203,622 | 18,131,424 | 3 | transformers.js | (none) | 2025-07-01 |
| 10 | nvidia/segformer-b2-finetuned-ade-512-512 | 196,252 | 2,418,209 | 16 | transformers | other (NVIDIA) | 2022-08-06 |
| 11 | facebook/mask2former-swin-tiny-coco-instance | 151,311 | 4,906,565 | 23 | transformers | other | 2023-09-11 |
| 12 | jonathandinu/face-parsing | 147,071 | 10,705,942 | 231 | transformers | (none) | 2026-02-18 |
| 13 | nvidia/segformer-b3-finetuned-ade-512-512 | 136,542 | 991,339 | 18 | transformers | other (NVIDIA) | 2022-08-06 |
| 14 | ZhengPeng7/BiRefNet-portrait | 128,102 | 905,074 | 19 | birefnet | mit | 2026-08-29 |
| 15 | Xenova/modnet | 123,055 | 778,678 | 88 | transformers.js | apache-2.0 | 2025-10-26 |
| 16 | PramaLLC/BEN2 | 120,460 | 1,216,520 | 255 | ben2 | mit | 2025-12-31 |
| 17 | fashn-ai/fashn-human-parser | 77,262 | 966,406 | 33 | transformers | other: nvidia-segformer | 2026-01-10 |
| 18 | facebook/mask2former-swin-large-cityscapes-semantic | 76,717 | 11,151,511 | 42 | transformers | other | 2023-09-07 |
| 19 | shi-labs/oneformer_ade20k_swin_large | 68,452 | 2,962,161 | 40 | transformers | mit | 2023-01-19 |
| 20 | nvidia/segformer-b5-finetuned-ade-640-640 | 62,283 | 3,255,727 | 54 | transformers | other (NVIDIA) | 2022-08-06 |
| 21 | shi-labs/oneformer_coco_swin_large | 52,401 | 9,421,838 | 8 | transformers | mit | 2023-01-19 |
| 22 | ZhengPeng7/BiRefNet_HR | 51,393 | 1,427,214 | 84 | birefnet | mit | 2026-02-04 |
| 23 | PaddlePaddle/PP-DocLayoutV3 | 48,712 | 312,780 | 128 | PaddleOCR | apache-2.0 | 2026-09-30 |
| 24 | openmmlab/upernet-swin-small | 47,623 | 1,200,216 | 5 | transformers | mit | 2023-06-23 |
| 25 | onnx-community/ormbg-ONNX | 46,224 | 141,811 | 13 | transformers.js | apache-2.0 | 2026-04-14 |
| 26 | facebook/mask2former-swin-large-mapillary-vistas-semantic | 45,707 | 1,154,958 | 14 | transformers | other | 2023-09-11 |
| 27 | ZhengPeng7/BiRefNet_HR-matting | 44,078 | 2,627,613 | 21 | birefnet | mit | 2026-02-04 |
| 28 | nvidia/segformer-b4-finetuned-ade-512-512 | 41,304 | 694,633 | 11 | transformers | other (NVIDIA) | 2022-08-06 |
| 29 | ZhengPeng7/BiRefNet-matting | 38,764 | 605,443 | 32 | birefnet | mit | 2026-08-29 |
| 30 | nvidia/segformer-b5-finetuned-cityscapes-1024-1024 | 38,295 | 1,771,692 | 49 | transformers | other (NVIDIA) | 2022-08-09 |
| 31 | tue-mps/coco_panoptic_eomt_large_640 | 37,361 | 573,357 | 14 | transformers | mit | 2025-09-18 |
| 33 | nvidia/segformer-b1-finetuned-ade-512-512 | 35,363 | 9,774,054 | 19 | transformers | other (NVIDIA) | 2022-08-06 |
| 35 | ZhengPeng7/BiRefNet_lite | 32,509 | 1,143,714 | 24 | birefnet | mit | 2026-08-29 |
| 36 | facebook/mask2former-swin-large-mapillary-vistas-panoptic | 30,731 | 311,217 | 8 | transformers | other | 2023-09-07 |
| 40 | shi-labs/oneformer_ade20k_swin_tiny | 20,495 | 1,790,871 | 17 | transformers | mit | 2023-01-19 |
| 41 | MykolaL/DelineateAnything (field boundaries from remote sensing) | 18,206 | 242,973 | 11 | ultralytics | **agpl-3.0** | 2026-09-21 |
| 42 | tue-mps/eomt-dinov3-ade-semantic-large-512 | 17,666 | 59,538 | 1 | transformers | mit (DINOv3 weights inside, see Q2) | 2026-01-28 |
| 45 | openmmlab/upernet-convnext-small | 15,070 | 1,784,729 | 34 | transformers | mit | 2023-01-19 |
| 48 | facebook/mask2former-swin-base-coco-panoptic | 14,855 | 2,980,247 | 20 | transformers | other | 2023-09-06 |

Ranks 32, 34, 37–39, 43, 44, 46, 47, 49 and 50 are omitted. They are minor variants: studioludens/birefnet-lite-512, BiRefNet_dynamic, onnx-community BiRefNet_lite, sayeed99/segformer_b3_clothes, mask2former-swin-small-coco-instance, Xenova segformer-b2, finloop/yolov8s-seg-solar-panels, facebook/maskformer-swin-tiny-coco, mask2former-swin-large-coco-instance, egeorcun/lucida and mask2former-swin-base-ade-semantic. Rank 50 has 14,174 downloads in 30 days. — [API query](https://huggingface.co/api/models?pipeline_tag=image-segmentation&sort=downloads&direction=-1&limit=50)

**image-segmentation, sorted by likes (top entries; 2026-11-18)** — [API query](https://huggingface.co/api/models?pipeline_tag=image-segmentation&sort=likes&direction=-1&limit=50)
- briaai/RMBG-1.4 2064 · briaai/RMBG-2.0 1655 · ZhengPeng7/BiRefNet 680 · mattmdjaga/segformer_b2_clothes 515 · PramaLLC/BEN2 255 · jonathandinu/face-parsing 231 · nvidia/segformer-b0-finetuned-ade-512-512 211 · facebook/detr-resnet-50-panoptic 144 (9,591 dl 30d, apache-2.0) · CIDAS/clipseg-rd64-refined 142 · PaddlePaddle/PP-DocLayoutV3 128 · briaai/RMBG-3.0 97 (42 dl; created 2026-11-17) · PramaLLC/BEN 96 · Xenova/modnet 88 · BiRefNet_HR 84 · facebook/maskformer-swin-large-ade 61 · skytnt/anime-seg 59 · ibm-nasa-geospatial/Prithvi-EO-1.0-100M-sen1floods11 58 (terratorch, apache-2.0, 0 dl 30d) · egeorcun/lucida 57 · nvidia/segformer-b5-finetuned-ade-640-640 54 · Prithvi-EO crop-classification 51 · wanglab/MedSAM2 50 · segformer-b5-cityscapes 49 · mask2former-swin-large-cityscapes-semantic 42 · sayeed99/segformer_b3_clothes 42 · oneformer_ade20k_swin_large 40 · nvidia/NV-Segment-CT 37 · mask2former-swin-large-coco-panoptic 36 · upernet-convnext-small 34 · Roboflow/rf-detr-segmentation 29 (152 dl 30d, apache-2.0).

**mask-generation, sorted by downloads (2026-11-18)** — [API query](https://huggingface.co/api/models?pipeline_tag=mask-generation&sort=downloads&direction=-1&limit=20)

| model | dl 30d | dl all-time | likes | library | licence | last modified |
|---|---|---|---|---|---|---|
| facebook/sam3 | 1,955,213 | 24,643,463 | 6954 | transformers | other (SAM License, **custom**, gated=manual) | 2025-11-20 |
| facebook/sam-vit-base | 509,914 | 17,548,811 | 179 | transformers | apache-2.0 | 2024-01-11 |
| facebook/sam2.1-hiera-large | 276,922 | 3,446,722 | 155 | transformers | apache-2.0 | 2025-08-15 |
| Comfy-Org/BiRefNet | 253,943 | 660,580 | 64 | diffusion-single-file | mit | 2026-10-28 |
| facebook/sam-vit-huge | 248,989 | 11,516,581 | 206 | transformers | apache-2.0 | 2024-01-11 |
| facebook/sam2.1-hiera-small | 170,754 | 590,951 | 27 | transformers | apache-2.0 | 2025-08-15 |
| facebook/sam2.1-hiera-tiny | 163,702 | 997,280 | 35 | transformers | apache-2.0 | 2025-08-15 |
| facebook/sam3.1 | 152,916 | 985,428 | 1563 | checkpoint | other (SAM License) | 2026-03-27 |
| Xenova/slimsam-77-uniform | 89,008 | 594,542 | 31 | transformers.js | apache-2.0 | 2026-03-18 |
| facebook/sam2.1-hiera-base-plus | 45,902 | 594,165 | 27 | transformers | apache-2.0 | 2025-08-15 |
| facebook/sam-vit-large | 37,097 | 3,938,772 | 43 | transformers | apache-2.0 | 2024-01-11 |
| facebook/sam2-hiera-large | 22,141 | 5,589,839 | 151 | transformers | apache-2.0 | 2025-08-15 |
| Zigeng/SlimSAM-uniform-77 | 20,644 | 785,750 | 32 | transformers | apache-2.0 | 2024-11-08 |
| finegrain/finegrain-box-segmenter | 16,733 | 320,430 | 132 | refiners | mit | 2024-09-11 |

- Sorted by likes, mask-generation goes: sam3 6954, sam3.1 1563, sam-vit-huge 206, sam-vit-base 179, tiiuae/Falcon-Perception 156 (2,383 dl 30d, apache-2.0), sam2.1-hiera-large 155, sam2-hiera-large 151, finegrain-box-segmenter 132, yonigozlan/EdgeTAM-hf 72, mit-han-lab/efficientvit-sam 45 — [API query](https://huggingface.co/api/models?pipeline_tag=mask-generation&sort=likes&direction=-1&limit=20)

### Inferences
- Among models a user would fine-tune for **semantic** segmentation, the most downloaded are SegFormer (nvidia/segformer-b0…b5), Mask2Former (facebook/mask2former-swin-*), OneFormer and UperNet. EoMT is the newest entrant: 37,361 downloads in 30 days for its top checkpoint.
- BiRefNet/RMBG/BEN2 are binary foreground-mask models. They are relevant because the task is binary, but they target salient objects, not thin structures. RMBG is non-commercial.
- Most of the 30-day downloads of old checkpoints are probably automated pipeline and CI pulls. For example, shi-labs/oneformer_cityscapes_swin_large has 340,671 downloads but only 3 likes, so likes are the better signal of human interest.

### Gaps
- The Hub does not expose per-model "forks". GitHub stars and forks are outside this note's scope.
- Downloads are counted per file request (HF counts specific config/weight file pulls), so they cannot be compared across libraries such as transformers, birefnet and ultralytics. I did not re-verify the counting rules per library.

## Q2. Popularity of backbone families commonly fine-tuned for segmentation

### Takeaway
On 30-day downloads, **DINOv2** is by far the most downloaded official backbone family: 7.41M in 30 days and 216.8M all-time across 25 facebook repos. Next come **SAM 3** (2.14M), **DINOv3** (1.47M), BiRefNet (1.35M), SegFormer (0.84M fine-tuned plus 0.22M mit-b* encoders), Mask2Former (0.82M) and SAM v1 (0.80M). On likes, **SAM 3** (10,740 summed) and **DINOv3** (6,031) lead by a wide margin. The DINOv3 **SAT-493M** satellite weights are a niche: the ViT-L has 12,366 downloads in 30 days and 126 likes. The timm encoders used by segmentation_models_pytorch (resnet, efficientnet, mobilenet) are the most downloaded backbones of all, but they serve every task, not only segmentation.

### Cited findings

**Family totals (official publisher repos only, matched by `author` + `search` substring; 2026-11-18)** — e.g. [DINOv3 query](https://huggingface.co/api/models?author=facebook&search=dinov3&sort=downloads&direction=-1&limit=1000)

| family (query) | repos | dl 30d (sum) | dl all-time (sum) | likes (sum) | licence |
|---|---|---|---|---|---|
| DINOv2 (facebook, "dinov2") | 25 | 7,406,378 | 216,835,294 | 632 | apache-2.0 |
| SAM 3 (facebook, "sam3"; includes sam-3d repos) | 5 | 2,135,468 | 25,784,859 | 10,740 | SAM License (custom, gated) |
| DINOv3 (facebook, "dinov3") | 14 | 1,468,595 | 26,300,598 | 6,031 | DINOv3 License (custom, gated) |
| BiRefNet (ZhengPeng7) | 16 | 1,351,295 | 28,897,379 | 908 | mit |
| SegFormer fine-tuned (nvidia, "segformer") | 15 | 839,420 | 31,916,041 | 447 | NVIDIA Source Code Licence (**non-commercial**) |
| Mask2Former (facebook) | 29 | 820,729 | 32,112,802 | 306 | Hub: other; code repo MIT (see Q2 licence notes) |
| SAM v1 (facebook, "sam-vit") | 4 | 797,899 | 33,015,401 | 631 | apache-2.0 |
| SAM 2 / 2.1 (facebook, "sam2") | 12 | 692,318 | 13,267,517 | 487 | apache-2.0 |
| ConvNeXt (facebook, "convnext"; includes 2 dinov3-convnext) | 40 | 576,177 | 47,635,828 | 484 | apache-2.0 (DINOv3 ones custom) |
| Swin (microsoft, "swin") | 25 | 533,950 | 25,351,051 | 349 | apache-2.0 |
| OneFormer (shi-labs) | 7 | 485,309 | 15,683,623 | 88 | mit |
| smp-hub (segmentation_models_pytorch encoder weights) | 140 | 280,029 | 6,035,718 | 7 | other |
| DPT (Intel; mostly depth models) | 9 | 249,043 | 34,542,665 | 349 | apache-2.0 / mit |
| SegFormer encoders mit-b0…b5 (nvidia) | 6 | 218,723 | 12,774,261 | 102 | NVIDIA (**non-commercial**) |
| UperNet (openmmlab) | 9 | 94,705 | 3,943,015 | 54 | mit |
| EoMT (tue-mps) | 29 | 76,565 | 889,670 | 32 | mit |
| BEiT (microsoft) | 11 | 38,991 | 49,355,116 | 214 | apache-2.0 |
| MaskFormer (facebook) | 16 | 23,347 | 3,162,861 | 161 | other |
| DeepLabV3-MobileViT (apple) | 5 | 1,434 | 129,836 | 40 | other / apple-amlr |
| timm org, all models (not segmentation-specific) | 1827 | 41,479,925 | 2,409,554,223 | 1,747 | mostly apache-2.0 |
| library tag `segmentation-models-pytorch`, all publishers | 647 | 296,945 | — | 31 | mixed |

**Key individual backbones (2026-11-18)**

| model | pipeline tag | dl 30d | dl all-time | likes | licence |
|---|---|---|---|---|---|
| facebook/dinov3-vitl16-pretrain-lvd1689m | image-feature-extraction | 702,559 | 8,913,800 | 2481 | DINOv3 License |
| facebook/dinov3-vitb16-pretrain-lvd1689m | image-feature-extraction | 332,284 | 8,555,365 | 606 | DINOv3 License |
| facebook/dinov3-vits16-pretrain-lvd1689m | image-feature-extraction | 171,329 | 3,875,367 | 518 | DINOv3 License |
| facebook/dinov3-convnext-tiny-pretrain-lvd1689m | image-feature-extraction | 73,808 | 663,923 | 93 | DINOv3 License |
| facebook/dinov3-vith16plus-pretrain-lvd1689m | image-feature-extraction | 60,136 | 1,500,329 | 259 | DINOv3 License |
| facebook/dinov3-vits16plus-pretrain-lvd1689m | image-feature-extraction | 43,703 | 953,974 | 52 | DINOv3 License |
| facebook/dinov3-convnext-small-pretrain-lvd1689m | image-feature-extraction | 30,325 | 607,049 | 53 | DINOv3 License |
| facebook/dinov3-vitl16-pretrain-sat493m | image-feature-extraction | 12,366 | 326,664 | 126 | DINOv3 License |
| facebook/dinov3-vit7b16-pretrain-lvd1689m | image-feature-extraction | 7,287 | 280,875 | 331 | DINOv3 License |
| facebook/dinov3-vit7b16-pretrain-sat493m | image-feature-extraction | 671 | 97,428 | 54 | DINOv3 License |
| facebook/dinov2-base | image-feature-extraction | 3,635,896 | 109,976,908 | 224 | apache-2.0 |
| facebook/dinov2-small | image-feature-extraction | 2,466,759 | 63,693,534 | 92 | apache-2.0 |
| facebook/dinov2-large | image-feature-extraction | 630,829 | 30,600,698 | 128 | apache-2.0 |
| facebook/dinov2-with-registers-base | image-feature-extraction | 276,105 | 2,840,591 | 16 | apache-2.0 |
| nvidia/mit-b2 | image-classification | 97,615 | 6,368,408 | 13 | NVIDIA (non-commercial) |
| nvidia/mit-b0 | image-classification | 91,339 | 3,947,806 | 47 | NVIDIA (non-commercial) |
| nvidia/mit-b5 | image-classification | 11,376 | 988,872 | 19 | NVIDIA (non-commercial) |
| microsoft/swinv2-tiny-patch4-window16-256 | image-classification | 410,421 | 11,782,142 | 23 | apache-2.0 |
| facebook/convnextv2-base-22k-384 | image-classification | 205,494 | 1,648,968 | 11 | apache-2.0 |
| microsoft/beit-base-patch16-224-pt22k-ft22k | image-classification | 11,259 | 44,131,954 | 88 | apache-2.0 |
| microsoft/beit-large-finetuned-ade-640-640 | image-segmentation | 10,130 | 143,353 | 20 | apache-2.0 |
| tue-mps/eomt-dinov3-ade-semantic-large-512 | image-segmentation | 17,666 | 59,538 | 1 | mit |
| timm/mobilenetv3_small_100.lamb_in1k | image-classification | 8,149,224 | 1,189,630,817 | 160 | apache-2.0 |
| timm/resnet18.a1_in1k | image-classification | 1,897,842 | 83,453,396 | 32 | apache-2.0 |
| timm/resnet50.a1_in1k | image-classification | 1,638,813 | 340,603,887 | 55 | apache-2.0 |
| timm/vit_small_patch14_dinov2.lvd142m | image-feature-extraction | 1,116,010 | 10,589,959 | 17 | apache-2.0 |
| timm/efficientnet_b0.ra_in1k | image-classification | 696,572 | 23,631,436 | 14 | apache-2.0 |
| smp-hub/resnet34.imagenet | image-classification | 79,014 | 741,744 | 0 | other |
| smp-hub/resnet18.imagenet | image-classification | 57,931 | 612,614 | 1 | other |
| smp-hub/efficientnet-b3.imagenet | image-classification | 37,871 | 358,074 | 0 | other |
| smp-hub/resnet50.imagenet | image-classification | 36,951 | 379,644 | 0 | other |
| smp-hub/mit_b3.imagenet | image-classification | 9,646 | 395,249 | 1 | other |

Sources: [facebook DINOv3 query](https://huggingface.co/api/models?author=facebook&search=dinov3&sort=downloads&direction=-1&limit=100), [facebook DINOv2 query](https://huggingface.co/api/models?author=facebook&search=dinov2&sort=downloads&direction=-1&limit=100), [nvidia mit-b query](https://huggingface.co/api/models?author=nvidia&search=mit-b&sort=downloads&direction=-1), [timm org](https://huggingface.co/api/models?author=timm&sort=downloads&direction=-1&limit=20), [smp-hub org](https://huggingface.co/api/models?author=smp-hub&sort=downloads&direction=-1&limit=20), [EoMT query](https://huggingface.co/api/models?author=tue-mps&sort=downloads&direction=-1).

**Licence notes (verified 2026-11-18)**
- SegFormer (`nvidia/mit-b*`, `nvidia/segformer-*`): the Hub tag is `other`, and the card points to the NVlabs licence. That licence says the work may be used "non-commercially", where "non-commercially" means "for research or evaluation purposes only". **This is a blocker for a commercial partner unless NVIDIA grants a licence.** — [nvidia/mit-b0 card](https://huggingface.co/nvidia/mit-b0); [NVlabs SegFormer LICENSE](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)
- DINOv3 (all variants, including SAT-493M): the Hub tag is `other: dinov3-license`, the repo is gated (`manual`), and the licence link is ai.meta.com/resources/models-and-libraries/dinov3-license. It grants a "non-exclusive, worldwide, non-transferable and royalty-free limited license … to use, reproduce, distribute, copy, create derivative works". This is a **custom licence, not OSI**. — [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m); [DINOv3 LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
- SAM 3 / 3.1: the Hub tag is `other`, the repo is gated (`manual`), and the licence is the custom "SAM License", worded the same as the DINOv3 grant. **This is a custom licence.** SAM v1 and SAM 2/2.1 are apache-2.0. — [facebook/sam3](https://huggingface.co/facebook/sam3); [sam3 LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE)
- Mask2Former: the HF checkpoints are tagged `other` with no licence name, while the upstream code repo shows MIT. I did not resolve which applies to the weights. — [facebook/mask2former-swin-large-ade-semantic](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic); [Mask2Former LICENSE](https://github.com/facebookresearch/Mask2Former/blob/main/LICENSE)
- UperNet (openmmlab), OneFormer (shi-labs), EoMT (tue-mps) and BiRefNet are `mit` on the Hub. DINOv2, BEiT, ConvNeXt, Swin and timm are `apache-2.0`. The smp-hub encoder repos are `other`. — API queries above
- EoMT-DINOv3 checkpoints are tagged `mit` but contain DINOv3 weights, so the DINOv3 licence plausibly still applies (this is an inference, see below).

### Inferences
- For a commercial partner, the strongest popularity-plus-permissive-licence candidates are DINOv2 (apache-2.0), SAM 1/2 (apache-2.0), UperNet/OneFormer/EoMT heads (mit) and timm/smp encoders (apache-2.0 / other). SegFormer is very popular but its weights are research-only.
- DINOv3 likes per download are far higher than DINOv2's: 2481 likes for ViT-L against 224 for dinov2-base. That points to strong current community interest, but DINOv2 still has about 5x more 30-day downloads as a family.
- The SAT-493M weights are lightly used (ViT-L: 12,366 downloads in 30 days). They were trained on satellite imagery (~0.6 m GSD per Meta), which differs from the cm-level drone GSD in this project. That second point is my inference and was not checked on the Hub.

### Gaps
- Family sums depend on substring search within one publisher. Community re-uploads (for example onnx-community, Xenova, timm mirrors of DINOv2/v3) are not included. "ConvNeXt (facebook)" double-counts the two dinov3-convnext repos.
- The timm figures cover all uses, not only segmentation. There is no Hub metric that isolates segmentation use of an encoder.
- The licence status of the Mask2Former HF weights is unclear (`other` with no text).

## Q3. Fine-tune counts (models declaring the base model)

### Takeaway
By declared fine-tunes, **SegFormer's mit-b0 (430)** and **Swin-tiny (648)** stand out. Most of these come from the official HF tutorials, which use exactly these checkpoints. **DINOv2-base (120 fine-tunes, 25 adapters)** and **DINOv3-ViT-B (66)** are next. Mask2Former, UperNet, OneFormer and EoMT checkpoints have very few declared fine-tunes (1–20). SAM 3 has 44 fine-tunes and 34 quantizations.

### Cited findings
Counts come from each model page's model-tree panel on 2026-11-18. They only count repos whose card metadata declares `base_model` — [example: nvidia/mit-b0 page shows "Finetunes 430 models", "Adapters 4 models"](https://huggingface.co/nvidia/mit-b0)

| base model | finetunes | adapters | quantizations | dl 30d | likes | licence |
|---|---|---|---|---|---|---|
| microsoft/swin-tiny-patch4-window7-224 | 648 | 0 | 5 | 19,864 | 58 | apache-2.0 |
| nvidia/mit-b0 | 430 | 4 | 1 | 91,339 | 47 | NVIDIA non-commercial |
| facebook/dinov2-base | 120 | 25 | 9 | 3,635,896 | 224 | apache-2.0 |
| facebook/dinov3-vitb16-pretrain-lvd1689m | 66 | 1 | 5 | 332,284 | 606 | DINOv3 License |
| facebook/convnext-tiny-224 | 62 | 0 | 13 | 34,288 | 33 | apache-2.0 |
| nvidia/mit-b5 | 61 | 0 | 1 | 11,376 | 19 | NVIDIA |
| facebook/convnextv2-tiny-1k-224 | 61 | 0 | 3 | 74,335 | 11 | apache-2.0 |
| nvidia/segformer-b0-finetuned-ade-512-512 | 55 | 1 | 2 | 287,580 | 211 | NVIDIA |
| microsoft/beit-base-patch16-224-pt22k-ft22k | 55 | 20 | 1 | 11,259 | 88 | apache-2.0 |
| facebook/dinov2-large | 48 | 4 | 7 | 630,829 | 128 | apache-2.0 |
| facebook/sam3 | 44 | 5 | 34 | 1,955,213 | 6954 | SAM License |
| facebook/dinov3-vit7b16-pretrain-lvd1689m | 43 | 6 | 1 | 7,287 | 331 | DINOv3 License |
| facebook/dinov2-small | 42 | 3 | 15 | 2,466,759 | 92 | apache-2.0 |
| facebook/dinov3-vits16-pretrain-lvd1689m | 30 | 2 | 10 | 171,329 | 518 | DINOv3 License |
| facebook/dinov3-vitl16-pretrain-lvd1689m | 27 | 2 | 6 | 702,559 | 2481 | DINOv3 License |
| nvidia/mit-b1 | 25 | 0 | 1 | 6,866 | 8 | NVIDIA |
| nvidia/mit-b3 | 24 | 0 | 1 | 9,333 | 10 | NVIDIA |
| microsoft/swinv2-tiny-patch4-window16-256 | 24 | 0 | 0 | 410,421 | 23 | apache-2.0 |
| facebook/sam3.1 | 21 | 0 | 9 | 152,916 | 1563 | SAM License |
| facebook/mask2former-swin-tiny-coco-instance | 20 | 0 | 0 | 151,311 | 23 | other |
| facebook/sam-vit-base | 17 | 1 | 4 | 509,914 | 179 | apache-2.0 |
| nvidia/segformer-b2-finetuned-ade-512-512 | 16 | 0 | 2 | 196,252 | 16 | NVIDIA |
| nvidia/mit-b2 | 15 | 0 | 1 | 97,615 | 13 | NVIDIA |
| facebook/dinov2-with-registers-base | 13 | 0 | 2 | 276,105 | 16 | apache-2.0 |
| facebook/mask2former-swin-large-ade-semantic | 11 | 0 | 1 | 364,646 | 33 | other |
| facebook/dinov3-vith16plus-pretrain-lvd1689m | 9 | 0 | 2 | 60,136 | 259 | DINOv3 License |
| ZhengPeng7/BiRefNet | 9 | 0 | 11 | 1,005,824 | 680 | mit |
| facebook/sam2.1-hiera-large | 8 | 0 | 4 | 276,922 | 155 | apache-2.0 |
| CIDAS/clipseg-rd64-refined | 8 | 1 | 4 | 374,134 | 142 | apache-2.0 |
| nvidia/segformer-b5-finetuned-cityscapes-1024-1024 | 7 | 0 | 1 | 38,295 | 49 | NVIDIA |
| timm/resnet50.a1_in1k | 5 | 0 | 1 | 1,638,813 | 55 | apache-2.0 |
| facebook/sam2-hiera-large | 4 | 0 | 0 | 22,141 | 151 | apache-2.0 |
| timm/efficientnet_b0.ra_in1k | 3 | 0 | 4 | 696,572 | 14 | apache-2.0 |
| timm/convnext_tiny.fb_in22k | 3 | 0 | 0 | 61,057 | 6 | apache-2.0 |
| facebook/dinov3-vitl16-pretrain-sat493m | 2 | 1 | 2 | 12,366 | 126 | DINOv3 License |
| facebook/dinov3-vit7b16-pretrain-sat493m | 2 | 0 | 0 | 671 | 54 | DINOv3 License |
| facebook/dinov3-convnext-tiny-pretrain-lvd1689m | 2 | 0 | 3 | 73,808 | 93 | DINOv3 License |
| openmmlab/upernet-swin-small | 2 | 0 | 0 | 47,623 | 5 | mit |
| shi-labs/oneformer_ade20k_swin_tiny | 2 | 0 | 0 | 20,495 | 17 | mit |
| facebook/mask2former-swin-small-coco-instance | 2 | 0 | 0 | 21,315 | 12 | other |
| openmmlab/upernet-convnext-small | 1 | 0 | 0 | 15,070 | 34 | mit |
| tue-mps/coco_panoptic_eomt_large_640 | 1 | 0 | 0 | 37,361 | 14 | mit |
| facebook/sam-vit-huge | 1 | 1 | 1 | 248,989 | 206 | apache-2.0 |
| facebook/mask2former-swin-large-cityscapes-semantic | 1 | 0 | 0 | 76,717 | 42 | other |
| smp-hub/resnet34.imagenet | 1 | 0 | 0 | 79,014 | 0 | other |
| Intel/dpt-large-ade | 0 | 0 | 0 | 3,263 | 12 | apache-2.0 |

- The top declared fine-tune of mit-b0 is `nielsr/sidewalk-semantic-demo`, trained on `segments/sidewalk-semantic` (the HF blog tutorial dataset) — [API filter base_model:finetune:nvidia/mit-b0](https://huggingface.co/api/models?filter=base_model:finetune:nvidia/mit-b0&limit=3)

### Inferences
- High fine-tune counts track **tutorial coverage** more than model quality. mit-b0 is the checkpoint in the HF semantic-segmentation task guide and blog, and swin-tiny is in the image-classification guide. Even so, this is a real "ease of fine-tuning" signal: the path is well documented and the Trainer integration works.
- DINOv2-base has the most adapters (25) of the backbones listed. Together with 120 fine-tunes, this makes it the most commonly adapted modern backbone. DINOv3 is catching up quickly: 66 fine-tunes for ViT-B in about 15 months.
- Universal segmenters (Mask2Former/OneFormer/EoMT/UperNet) are downloaded heavily but rarely republished as fine-tunes. That is consistent with their more complex fine-tuning (mask/class query losses) — an inference.

### Gaps
- These counts undercount real fine-tunes. Many repos (for example most `segmentation-models-pytorch` uploads and every domain model in Q4 except two) do not declare `base_model`. Fine-tunes kept off the Hub, in GitHub or private storage, are invisible.

## Q4. Hub models and datasets for road markings, lanes, cracks and aerial/UAV/remote-sensing segmentation

### Takeaway
Road-marking and lane models on the Hub are **few and barely used** (≤160 downloads in 30 days). No Hub model targets **top-down/aerial road markings**. The useful finds are mostly **datasets**: RLMD (road line and marking segmentation, MIT, 25 classes, driving-view), crack-segmentation sets, and UAV semantic sets (UAVid, Aeroscapes, which are **non-commercial / share-alike**). Aerial segmentation models are dominated by **SegFormer fine-tunes** and **Ultralytics YOLO-seg (AGPL-3.0)**.

### Cited findings

**Models (2026-11-18; dl 30d / all-time / likes / licence / base where declared)** — [API search](https://huggingface.co/api/models?search=lane-seg&sort=downloads&direction=-1)
- Road markings / lanes:
  - `litert-community/Ultra-Fast-Lane-Detection-LiteRT`: 160 / 850 / 0 / mit
  - `8bits-ai/SegFormer-Lane-Marking`: 51 / 144 / 0 / mit, no base declared
  - `dlckdtjq153/road-lane-semantic-segmentation-unet-resnet50`: 47 / 144 / 0 / apache-2.0, keras
  - `Efferbach/segformer-finetuned-lane-10k-steps`: 35 / 18,061 / 0 / other
  - `yaraa11/road-lane-semantic-segmentation-unet-resnet50`: 21 / 487 / 4 / apache-2.0, keras
  - `lukasiktar11/road-line-segmentator`: 19 / 98 / 0 / **agpl-3.0**, ultralytics
  - `8bits-ai/YoloV8-Seg-Lane-Markings`: 0 / 0 / 0 / mit
  - Searches for "road-mark", "road_mark", "roadmark" and "road-marking" returned **no models**. — [API search road-mark](https://huggingface.co/api/models?search=road-mark)
- Road scene:
  - `kishan4444/upernet-swin-openearthmap-road-segmentation`: 236 / 1,062 / 0 / no licence
  - `Marco333/segformer-b0-road-scene-7class`: 136 / 793 / 1 / mit
  - `leeyunjai/yolo11-road-seg`: 73 / 410 / 4 / no licence
  - `commaai/comma10k-segnet` (smp): 2,171 / 5,200 / 0 / mit
- Pavement / cracks:
  - `reannayang/segformer-b0-pavement`: 13 / 1,354 / 0 / apache-2.0
  - Model search "crack" returns only unrelated LLM "CRACK" (abliterated) repos, so I found no crack-segmentation model with meaningful downloads. — [API search crack](https://huggingface.co/api/models?search=crack&sort=downloads&direction=-1)
- Aerial / UAV / remote sensing:
  - `MykolaL/DelineateAnything`: 18,206 / 242,973 / 11 / **agpl-3.0**, ultralytics
  - `giswqs/s2-water-unetplusplus-efficientnet-b4` (smp): 2,806 / 17,251 / 0 / cc-by-4.0
  - `wu-pr-gw/segformer-b2-finetuned-with-LoveDA`: 1,365 / 22,558 / 2 / no licence
  - `giswqs/whu-building-unetplusplus-efficientnet-b4` (smp): 1,258 / 4,965 / 7 / apache-2.0 (the most-liked model with the `segmentation-models-pytorch` library tag)
  - `chribark/segformer-b3-finetuned-UAVid`: 362 / 3,892 / 4 / other; base `nvidia/segformer-b3-finetuned-ade-512-512`
  - `dronefreak/uavid-yolo26{n,s,m,l,x}-sem`: 17–101 / 207–447 / 2–8 / **agpl-3.0**; base `Ultralytics/YOLO26`
  - `merve/rf-detr-seg-satellite-buildings`: 276 / 1,456 / 1 / apache-2.0
  - `Thalirajesh/Aerial-Drone-Image-Segmentation`: 97 / 5,845 / 14 / other; base `nvidia/mit-b0`
  - `ratnaonline1/segFormer-b4-city-satellite-segmentation-1024x1024`: 81 / 29,486 / 5 / openrail
  - `yuyijiong/segformer-b5-remote-sensing-quality`: 27 / 1,267 / 4 / **cc-by-nc-4.0**
  - IBM-NASA Prithvi-EO segmentation models (terratorch, apache-2.0): 32–58 likes but 0–8 downloads in 30 days. — [image-segmentation by likes](https://huggingface.co/api/models?pipeline_tag=image-segmentation&sort=likes&direction=-1&limit=50)

**Datasets (2026-11-18; dl 30d / all-time / likes / licence)** — [API datasets search](https://huggingface.co/api/datasets?search=road-mark)
- Road markings: `veetinator/Road_Line_Marking_Dataset` (RLMD): 383 / 1,148 / 4 / mit. The card describes 2,137 driving-scene images, manually annotated polygon masks with 25 categories (box junction, crosswalk, stop line, solid/dashed white/yellow …), and the IEEE paper "RLMD: A Dataset for Road Marking Segmentation". The images are **forward-facing driving views, not top-down**. — [dataset card](https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset)
- Crosswalks (aerial): `mandresyandri/gpso-crosswalks-20cm-dataset` (20 cm orthophoto crosswalks): 509 / 1,173 / 0 / etalab-2.0. Also `nicO1asFr/pedestrian-crosswalks-france-v1`: 267 / 4,025 / 0 / no licence, and `SightLinks/YOLO-OBB-Zebra-Crossings-Dataset`: 1,722 / 7,294 / 0 / unknown. — [API datasets search crosswalk](https://huggingface.co/api/datasets?search=crosswalk&sort=downloads&direction=-1)
- Lanes: `filipberanek/pandar128-lane-line-detection` (LiDAR): 292 / 876 / mit; `sungendary/carla-lane-segmentation`: 48 / 308 / mit.
- Cracks:
  - `lukepitstick/crack_segmentation`: 6,705 / 7,222 / mit
  - `shiweiluo99/tunnel-crack-segmentation-dataset`: 2,077 / 5,502 / cc-by-4.0
  - `rimvydasrub/crackseg9k`: 1,550 / 4,161 / no licence
  - `introvoyz043/CrackForest-dataset`: 635 / 850 / mit
  - `fcakyon/crack-instance-segmentation`: 477 / 6,083 / no licence
  - `kauevestena/deep_pavements_surface_patches`: 171 / 2,307 / mit
  - Source: [API datasets search crack](https://huggingface.co/api/datasets?search=crack&sort=downloads&direction=-1)
- Road damage (drone org): `dronefreak/RDD2022`: 56,849 / 121,949 / 3 / cc-by-sa-4.0.
- UAV / aerial segmentation:
  - `dronefreak/UAVid-2020`: 16,485 / 58,932 / 12 / **cc-by-nc-sa-4.0** (8 classes, YOLO-compatible)
  - `dronefreak/Aeroscapes`: 2,200 / 5,391 / 5 / cc-by-sa-4.0
  - `blanchon/INRIA-Aerial-Image-Labeling`: 3,164 / 29,226 / 17 / unknown
  - `chloechia/loveda`: 6,328 / 43,747 / 3 / no licence
  - `lammtfkday/deepglobe-roads`: 569 / 1,562 / 1 / **cc-by-nc-4.0**
  - `keremberke/satellite-building-segmentation`: 717 / 14,927 / 12 / no licence
  - Sources: [UAVid card](https://huggingface.co/datasets/dronefreak/UAVid-2020); [API datasets search uavid](https://huggingface.co/api/datasets?search=uavid&sort=downloads&direction=-1)

### Inferences
- No popular pretrained road-marking model exists on the Hub to start from. The community pattern for aerial and road segmentation is a SegFormer fine-tune or a YOLO-seg fine-tune, and both carry licence problems for the commercial partner (NVIDIA non-commercial and AGPL respectively). smp U-Net/U-Net++ with EfficientNet encoders (giswqs) are the permissive-licence aerial examples.
- RLMD (MIT) and the aerial crosswalk sets are candidates for auxiliary pre-training or validation, with a domain gap (driving view, or 20 cm GSD).

### Gaps
- The Hub `search` parameter matches repo-name substrings only. Repos with marking or aerial content under unrelated names are missed. I did not search card text.
- I did not open model cards to verify the training data or metrics of the domain models. Their reported quality is unknown.

## Q5. Spaces and official tutorials for fine-tuning on custom (binary) segmentation

### Takeaway
Official HF material for **custom-dataset semantic-segmentation fine-tuning** covers **SegFormer** (task guide plus blog) and **SAM** (Niels Rogge notebook, which effectively trains binary masks). DINOv2 has a linear-head semantic-segmentation notebook. DINOv3, EoMT, Mask2Former and SAM 3 have transformers model docs. I found no official fine-tuning notebook for Mask2Former (inference only in the tutorials repo). Spaces for these models are demos, not training tools, and none targets road markings.

### Cited findings
- The transformers task guide "Image Segmentation" (page titled "Image Segmentation · Hugging Face") is live and covers fine-tuning for semantic segmentation (HTTP 200 on 2026-11-18). — [HF docs task guide](https://huggingface.co/docs/transformers/tasks/semantic_segmentation)
- The HF blog "Fine-Tune a Semantic Segmentation Model with a Custom Dataset" (SegFormer on `segments/sidewalk-semantic`; its demo fine-tune `nielsr/sidewalk-semantic-demo` is the top declared mit-b0 fine-tune). — [HF blog](https://huggingface.co/blog/fine-tune-segformer)
- Niels Rogge's Transformers-Tutorials (by an HF staff author) contains:
  - SegFormer: `Fine_tune_SegFormer_on_custom_dataset.ipynb`, `Fine_tune_SegFormer_on_custom_dataset_[RUGD].ipynb`
  - SAM: `Fine_tune_SAM_(segment_anything)_on_a_custom_dataset.ipynb`
  - DINOv2: `Train_a_linear_classifier_on_top_of_DINOv2_for_semantic_segmentation.ipynb`
  - Mask2Former: `Inference_with_Mask2Former.ipynb` only
  - Source: [GitHub API listing](https://github.com/NielsRogge/Transformers-Tutorials)
- Transformers model docs exist for DINOv3, EoMT, SAM3 and Mask2Former. — [DINOv3](https://huggingface.co/docs/transformers/model_doc/dinov3), [EoMT](https://huggingface.co/docs/transformers/model_doc/eomt), [SAM3](https://huggingface.co/docs/transformers/model_doc/sam3), [Mask2Former](https://huggingface.co/docs/transformers/model_doc/mask2former)
- segmentation_models_pytorch documents saving and loading models to and from the HF Hub, and its pretrained encoder weights live in the `smp-hub` org (140 repos). There is **no** HF-side docs page for it (huggingface.co/docs/hub/segmentation-models-pytorch returned 404). The timm docs are hosted on HF. — [smp docs save/load](https://smp.readthedocs.io/en/latest/save_load.html), [timm docs](https://huggingface.co/docs/timm/index)
- Most-liked Spaces per keyword (2026-11-18) — [API spaces search](https://huggingface.co/api/spaces?search=dinov3&sort=likes&direction=-1):
  - dinov3: webml-community/dinov3-web 162, webml-community/DINOv3-video-tracking 92, merve/dinov3-viz 26, pszemraj/dinov3-viz-sat493m 4
  - sam3: merve/SAM3-video-segmentation 118, prithivMLmods/SAM3-Demo 91, akhaliq/sam3 89
  - mask2former: akhaliq/Mask2Former 33, shivalikasingh/mask2former-demo 21
  - segformer: sergiopaniego/segformer-b0-segments-sidewalk-finetuned 26 (a demo of the blog fine-tune), chansung/segformer-training-pipeline 1
  - lane: ibaiGorordo/Lane-Shape-Prediction-with-Transformers 4, nickpai/lane-detection-unet 3
  - road/crack: only road-damage and crack classification demos with ≤3 likes

### Inferences
- SegFormer has the smoothest documented HF fine-tuning path, which explains its fine-tune count, but its licence is non-commercial. For a permissively licensed path with HF tutorials, the options are the DINOv2 linear-seg notebook (apache-2.0 weights) and SAM v1/2 fine-tuning (apache-2.0).
- SAM fine-tuning in the tutorial is box-prompted mask learning, a closer match to "binary mask" than multi-class semantic segmentation. Thin road-marking lines may suit it poorly because SAM decodes masks at 256×256 (an inference, not verified here).

### Gaps
- I did not check whether the HF task guide's current version uses SegFormer mit-b0 specifically, because the page body was not parsed. The blog and the declared fine-tunes strongly suggest it does.
- I found no official HF tutorial for UperNet, OneFormer or EoMT fine-tuning, nor any binary-segmentation-specific tutorial. A multi-class guide adapts to binary by setting num_labels=2 (common practice, not cited).
