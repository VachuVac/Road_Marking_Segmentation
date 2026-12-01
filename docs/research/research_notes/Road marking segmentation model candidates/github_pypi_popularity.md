# GitHub and PyPI popularity and maintenance health of segmentation libraries and model repos

All numbers below were retrieved on **2026-11-18** from the GitHub REST API (authenticated `gh api`), GitHub web pages (dependents) and the pypistats.org / PyPI JSON APIs. Numbers are copied exactly as returned. "Open issues" is the GitHub API `open_issues_count`, which **includes open pull requests** (e.g. smp: API says 92; repo page shows 71 issues + 21 PRs). "Last commit" is the newest commit on the default branch (`/commits?per_page=1`); "pushed" is the API `pushed_at` (any branch), which can be newer.

## (a) Popularity and health of general segmentation libraries and model repos

### Takeaway
By raw numbers the field is dominated by huggingface/transformers (169,238 stars, ~119.8M PyPI downloads/month), ultralytics (63,563 stars, ~5.1M downloads/month) and timm (37,290 stars, ~11.7M downloads/month). segmentation_models.pytorch (smp) is the most popular *dedicated* semantic segmentation library: 11,813 stars, 471,419 downloads/month, release v0.6.0 on 2026-10-26, MIT. mmsegmentation still has many stars (9,992), but its main branch has had no commits since 2024-03-22. Several famous model repos are frozen or archived (Mask2Former, SegFormer, HRNet-Seg, segment-anything, sam2 main), and several carry non-commercial or custom licences.

### Cited Findings

**GitHub repo table (retrieved 2026-11-18)**

| Repo | Stars | Forks | Open issues+PRs | Last commit on default branch | Latest GitHub release | Licence (as on GitHub) | Archived |
|---|---|---|---|---|---|---|---|
| huggingface/transformers | 169,238 | 35,230 | 1,109 | 2026-11-18 | v5.23.0 (2026-11-13) | Apache-2.0 | no |
| ultralytics/ultralytics | 63,563 | 12,021 | 63 | 2026-11-18 | v8.4.215 (2026-11-16) | **AGPL-3.0** | no |
| facebookresearch/segment-anything | 55,153 | 6,407 | 598 | 2024-09-18 | none | Apache-2.0 | no (but stale >12 mo) |
| huggingface/pytorch-image-models (timm) | 37,290 | 5,229 | 18 | 2026-11-16 | v1.0.31 (2026-11-03) | Apache-2.0 | no |
| facebookresearch/detectron2 | 34,994 | 7,941 | 599 | 2026-10-27 | v0.6 (2021-11-15) | Apache-2.0 | no |
| open-mmlab/mmdetection | 33,041 | 9,835 | 1,967 | pushed 2024-08-21 | — | Apache-2.0 | no (stale) |
| facebookresearch/sam2 | 20,186 | 2,599 | 488 | 2024-12-16 (pushed 2026-05-30) | none | Apache-2.0 | no (main stale >12 mo) |
| WongKinYiu/yolov7 | 14,154 | 4,338 | 1,571 | pushed 2024-08-19 | — | **GPL-3.0** | no (stale) |
| facebookresearch/dinov2 | 13,556 | 1,294 | 305 | 2026-06-03 | none | Apache-2.0 | no |
| facebookresearch/sam3 | 12,334 | 1,876 | 387 | 2026-11-17 | none | **SAM License (custom)** | no |
| qubvel-org/segmentation_models.pytorch | 11,813 | 1,853 | 92 | 2026-11-09 | v0.6.0 (2026-10-26) | MIT | no |
| facebookresearch/dinov3 | 11,774 | 1,001 | 179 | 2026-07-15 (pushed 2026-11-02) | none | **DINOv3 License (custom)** | no |
| milesial/Pytorch-UNet | 11,772 | 2,771 | 126 | pushed 2024-08-11 | — | **GPL-3.0** | no (stale) |
| open-mmlab/mmsegmentation | 9,992 | 2,858 | 871 | 2024-03-22 (pushed 2024-08-13) | v1.2.2 (2023-12-14) | Apache-2.0 | no (stale >12 mo) |
| PaddlePaddle/PaddleSeg | 9,418 | 1,700 | 30 | 2025-11-21 | v2.10.0 (2024-11-05) | Apache-2.0 | no (borderline: ~12 mo) |
| MIC-DKFZ/nnUNet | 9,056 | 2,517 | 33 | 2026-11-18 | v2.4.1 (2024-04-21) on GitHub; PyPI is at 2.8.1 | Apache-2.0 | no |
| torchgeo/torchgeo (was microsoft/torchgeo) | 4,244 | 610 | 220 | 2026-11-16 | v0.10.1 (2026-09-29) | MIT | no |
| NVlabs/SegFormer | 3,716 | 463 | 110 | 2023-06-13 | none | **NVIDIA Source Code License (non-commercial)** | no (stale) |
| facebookresearch/Mask2Former | 3,413 | 533 | 164 | 2022-05-20 | none | MIT | **yes** |
| HRNet/HRNet-Semantic-Segmentation | 3,339 | 693 | 163 | 2021-05-04 | none | MIT (LICENSE file; API says NOASSERTION) | no (stale) |
| isl-org/DPT | 2,327 | 281 | 38 | pushed 2024-12-18 | — | MIT | **yes** |
| NVlabs/RADIO | 2,007 | 77 | 59 | 2026-10-06 | none | **NVIDIA Source Code License (non-commercial)** | no |
| SHI-Labs/OneFormer | 1,746 | 156 | 51 | pushed 2024-10-03 | — | MIT | no (stale) |
| facebookresearch/MaskFormer | 1,458 | 155 | 9 | pushed 2022-03-11 | — | NOASSERTION | **yes** |
| tue-mps/eomt | 648 | 67 | 2 | 2026-10-12 | none | MIT | no |

Sources: GitHub REST API `https://api.github.com/repos/{owner}/{repo}`, `/commits`, `/releases/latest`, `/license`, e.g. [smp](https://github.com/qubvel-org/segmentation_models.pytorch), [mmsegmentation](https://github.com/open-mmlab/mmsegmentation), [nnUNet](https://github.com/MIC-DKFZ/nnUNet), [ultralytics](https://github.com/ultralytics/ultralytics), [dinov3](https://github.com/facebookresearch/dinov3), [dinov2](https://github.com/facebookresearch/dinov2), [sam2](https://github.com/facebookresearch/sam2), [sam3](https://github.com/facebookresearch/sam3), [segment-anything](https://github.com/facebookresearch/segment-anything), [detectron2](https://github.com/facebookresearch/detectron2), [Mask2Former](https://github.com/facebookresearch/Mask2Former), [SegFormer](https://github.com/NVlabs/SegFormer), [HRNet-Seg](https://github.com/HRNet/HRNet-Semantic-Segmentation), [transformers](https://github.com/huggingface/transformers), [torchgeo](https://github.com/torchgeo/torchgeo), [RADIO](https://github.com/NVlabs/RADIO), [eomt](https://github.com/tue-mps/eomt), [timm](https://github.com/huggingface/pytorch-image-models), [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg)

**Other repos found that matter** (GitHub search "semantic segmentation", sorted by stars, 2026-11-18): ultralytics 63,563; smp 11,813; milesial/Pytorch-UNet 11,772 (GPL-3.0, last push 2024-08-11); mrgloom/awesome-semantic-segmentation 10,852 (a list, last push 2021-05-08); mmsegmentation 9,992; PaddleSeg 9,418; CSAILVision/semantic-segmentation-pytorch 5,088 (BSD-3, last push 2024-01-15); meetps/pytorch-semseg 3,403 (MIT, last push 2023-10-11). — [GitHub search API](https://api.github.com/search/repositories?q=semantic+segmentation&sort=stars)

**PyPI downloads (pypistats.org `/recent`, retrieved 2026-11-18)**

| Package | last_month | last_week | last_day | Latest PyPI version (upload date) |
|---|---|---|---|---|
| transformers | 119,775,783 | 27,846,781 | 4,308,744 | 5.23.0 (2026-11-13) |
| timm | 11,710,178 | 2,739,004 | 445,554 | 1.0.31 (2026-11-03) |
| ultralytics | 5,108,290 | 1,238,468 | 213,630 | 8.4.215 (2026-11-16) |
| segmentation-models-pytorch | 471,419 | 118,641 | 19,256 | 0.6.0 (2026-10-26) |
| segment-anything | 466,424 | 110,326 | 17,128 | 1.0 (2023-04-06) |
| nnunetv2 | 203,986 | 47,682 | 8,469 | 2.8.1 (2026-07-01) |
| mmdet | 130,921 | 32,157 | 5,296 | 3.3.0 (2024-01-05) |
| mmcv | 80,949 | 14,625 | 2,153 | 2.2.0 (2024-04-24) |
| sam3 | 57,784 | 14,106 | 2,053 | 0.1.4 (2026-05-26) |
| sam2 (**unofficial** — see below) | 42,695 | 10,392 | 2,343 | 1.1.0 (2024-12-21) |
| torchgeo | 40,862 | 13,776 | 1,404 | 0.10.1 (2026-09-29) |
| mmsegmentation | 33,511 | 7,051 | 1,236 | 1.2.2 (2023-12-14) |
| paddleseg | 1,528 | 287 | 54 | 2.8.0 (2023-04-11) |
| detectron2 | not on PyPI (no stats) | | | |
| dinov3 | not on PyPI (no stats) | | | |

Sources: [pypistats API](https://pypistats.org/api/packages/segmentation-models-pytorch/recent) (same URL pattern for each package); versions from [PyPI JSON API](https://pypi.org/pypi/segmentation-models-pytorch/json).
- The PyPI package `sam2` lists author "Jorge Insua" and homepage `github.com/JinsuaFeito-dev/segment-anything-2`, so it is **not** published by Meta. Its download numbers are not a clean signal for the official SAM 2. — [PyPI sam2 JSON](https://pypi.org/pypi/sam2/json)

**GitHub "Used by" / dependents (github.com/{repo}/network/dependents, 2026-11-18)**

| Repo | Dependent repositories | Dependent packages |
|---|---|---|
| huggingface/transformers | 429,802 | 14,091 |
| huggingface/pytorch-image-models | 66,046 | 1,575 |
| ultralytics/ultralytics | 59,558 | 1,074 |
| facebookresearch/detectron2 | 2,634 | 25 |
| open-mmlab/mmsegmentation | 1,769 | 20 |
| PaddlePaddle/PaddleSeg | 1,506 | 4 |
| torchgeo/torchgeo | 420 | 32 |
| qubvel-org/segmentation_models.pytorch, MIC-DKFZ/nnUNet, facebookresearch/segment-anything, sam2, sam3, dinov2, dinov3 | page shows 0 / not populated | 0 |

Source: e.g. [ultralytics dependents](https://github.com/ultralytics/ultralytics/network/dependents), [mmsegmentation dependents](https://github.com/open-mmlab/mmsegmentation/network/dependents). The "0" for smp and nnUNet conflicts with their 471,419 and 203,986 monthly PyPI downloads. GitHub's dependency graph is evidently not attributing dependents to these repos (smp was moved from `qubvel/` to `qubvel-org/`), so treat "0" as missing data, not as zero usage.

**Licences that need attention (commercial partner)**
- ultralytics: AGPL-3.0. The README says: "Request an Enterprise License for commercial use", and the Enterprise License "enables seamless integration of Ultralytics software and AI models into business products and services, including internal tools, automated workflows, and production deployments, bypassing the open-source requirements of AGPL-3.0." — [ultralytics README](https://github.com/ultralytics/ultralytics/blob/main/README.md)
- NVlabs/SegFormer: "NVIDIA Source Code License for SegFormer", §3.3: "The Work and any derivative works thereof only may be used or intended for use non-commercially… 'non-commercially' means for research or evaluation purposes only." — [SegFormer LICENSE](https://github.com/NVlabs/SegFormer/blob/master/LICENSE). (This applies to the NVlabs code. SegFormer reimplementations in smp (MIT) and transformers (Apache-2.0) are separate code, but the pretrained weights' terms were not checked here.)
- NVlabs/RADIO: "NVIDIA Source Code License for RADIO", the same §3.3 non-commercial clause. — [RADIO LICENSE](https://github.com/NVlabs/RADIO/blob/main/LICENSE)
- facebookresearch/dinov3: custom "DINOv3 License" (last updated August 19, 2025). It grants "a non-exclusive, worldwide, non-transferable and royalty-free limited license… to use, reproduce, distribute, copy, create derivative works of, and make modifications to the DINO Materials". It is not an OSI licence and has a litigation-termination clause. — [dinov3 LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
- facebookresearch/sam3: custom "SAM License" (last updated November 19, 2025), the same Meta custom-licence structure. — [sam3 LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE)
- GPL-3.0 (copyleft): milesial/Pytorch-UNet, WongKinYiu/yolov7. — GitHub API (table above)
- Permissive: smp (MIT), torchgeo (MIT), eomt (MIT), Mask2Former (MIT, archived), HRNet-Seg (MIT per LICENSE file), timm, transformers, mmsegmentation, nnUNet, detectron2, dinov2, sam2, segment-anything, PaddleSeg (Apache-2.0).

**Windows support (official statements)**
- nnU-Net: "nnU-Net has been tested on Linux (Ubuntu 18.04, 20.04, 22.04; centOS, RHEL), Windows and MacOS! It should work out of the box!" — [nnUNet installation_instructions.md](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/installation_instructions.md)
- mmsegmentation: "MMSegmentation works on Linux, Windows and macOS. It requires Python 3.7+, CUDA 10.2+ and PyTorch 1.8+." — [mmseg get_started.md](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/get_started.md). The latest mmcv on PyPI is 2.2.0 (2024-04-24). — [PyPI](https://pypi.org/pypi/mmcv/json)
- SAM 2: "If you are installing on Windows, it's strongly recommended to use Windows Subsystem for Linux (WSL) with Ubuntu." — [sam2 README](https://github.com/facebookresearch/sam2/blob/main/README.md)
- SAM 3 requires "Python 3.12 or higher", "PyTorch 2.7 or higher", "CUDA 12.6 or higher". The install steps include `flash-attn-3` and `cc_torch` from git. — [sam3 README](https://github.com/facebookresearch/sam3/blob/main/README.md)
- detectron2 INSTALL.md has a Windows section. It says detectron2 "is continuously built on windows with CircleCI" and "PRs that improves code compatibility on windows are welcome". — [detectron2 INSTALL.md](https://github.com/facebookresearch/detectron2/blob/main/INSTALL.md)

**Library scope facts**
- smp README: "12 encoder-decoder model architectures (Unet, Unet++, Segformer, DPT, ...)" and "800+ pretrained convolution- and transform-based encoders, including timm support". The architecture table lists Unet, Unet++, MAnet, Linknet, FPN, PSPNet, PAN, DeepLabV3, DeepLabV3+, UPerNet, Segformer, DPT. — [smp README](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/README.md)
- EoMT README: "NEW: DINOv3 Support… DINOv3-based EoMT models". "EoMT with DINOv2 is also available on Hugging Face Transformers." — [eomt README](https://github.com/tue-mps/eomt/blob/master/README.md)
- mmsegmentation README still states "v1.2.0 was released on 10/12/2023". There is no newer release than v1.2.2 (2023-12-14). — [mmseg README](https://github.com/open-mmlab/mmsegmentation/blob/main/README.md)

### Inferences
- smp is the strongest "other" library candidate on popularity *and* health. It is actively released (v0.6.0, 2026-10-26), MIT-licensed, ~0.47M downloads/month, and already contains U-Net plus UPerNet, Segformer, DPT, DeepLabV3+ and others on timm encoders. Many alternative candidates can therefore run in one framework.
- Popularity numbers for mmsegmentation (9,992 stars, 871 open issues+PRs) overstate its current health. Its main branch has been frozen since 2024-03-22, and the mmcv dependency stack (last release 2024-04) is a known pain point on new PyTorch/CUDA and Windows. This last point is an inference; no specific issue was checked.
- nnU-Net is very much alive (commit on 2026-11-18, 203,986 downloads/month, Windows officially tested). Its GitHub Releases page lags PyPI (v2.4.1 vs 2.8.1), so check activity via PyPI.
- For a commercial partner, avoid NVlabs SegFormer/RADIO original code (non-commercial). Ultralytics needs either AGPL compliance or an Enterprise licence. DINOv3 and SAM 3 have custom Meta licences that legal should review.
- Archived or stale (>12 months without a default-branch commit as of 2026-11-18): Mask2Former (archived), MaskFormer (archived), DPT (archived), SegFormer (2023-06), HRNet-Seg (2021-05), segment-anything (2024-09), sam2 main (2024-12), mmsegmentation (2024-03), mmdetection (push 2024-08), Pytorch-UNet (push 2024-08), OneFormer (push 2024-10). PaddleSeg is borderline (2025-11-21).

### Gaps
- GitHub dependents for smp, nnUNet, SAM/SAM2/SAM3, DINOv2/v3 show 0 or are not populated, so no usable "Used by" number exists for them.
- I did not check whether the HF Hub weights for SegFormer (nvidia/mit-b*) carry the NVIDIA non-commercial terms, or the licence of C-RADIO weights (which may differ from the code licence).
- pypistats `/recent` counts include CI/mirror downloads. They show relative popularity, not user counts.

## (b) Popularity of road-marking, lane, crack and aerial/UAV segmentation repos

### Takeaway
Domain-specific repos are small: the largest are a few hundred to ~2,500 stars, and most are unmaintained paper code. None comes close to the general libraries. Where architectures are visible, practitioners mostly build on U-Net variants, LinkNet/D-LinkNet, SegFormer (via mmsegmentation), SAM, UNetFormer and newer Mamba-based crack models. No widely used repo exists for road-marking segmentation from drone or top-down imagery.

### Cited Findings
All from the GitHub search API sorted by stars, retrieved 2026-11-18 (stars / forks / last push / licence):

**Road marking** ("road marking segmentation": 34 repos total; "road marking": 449 total)
- SeokjuLee/VPGNet — 503 / 159 / 2020-04-14 / MIT. "VPGNet: Vanishing Point Guided Network for Lane and Road Marking Detection and Recognition" (vehicle camera). — [search](https://api.github.com/search/repositories?q=road+marking&sort=stars)
- GREAT-WHU/RoadLib — 300 / 61 / 2025-03-17 / **GPL-3.0**. "A lightweight library for instance-level visual road marking extraction". README references SegFormer and mmsegmentation. — [repo](https://github.com/GREAT-WHU/RoadLib)
- YuePanEdward/RoadMarkingExtraction — 287 / 77 / 2021-04-22 / no licence. Road markings from MLS/ALS point clouds. — [search](https://api.github.com/search/repositories?q=road+marking&sort=stars)
- cardwing/Codes-for-IntRA-KD — 116 / 23 / 2020-04-14 / MIT. "Inter-Region Affinity Distillation for Road Marking Segmentation (CVPR 2020)". — [search](https://api.github.com/search/repositories?q=road+marking+segmentation&sort=stars)
- oshadajay/CeyMo — 86 / 7 / 2022-05-21 / MIT. Road marking detection benchmark dataset. — same search
- stu9113611/RLMD — 18 / 1 / 2024-08-29. "A Dataset for Road Line and Marking Segmentation". ShanWang-Shan/HomoFusion — 15 / 2 / 2024-10-13 (ICCV 2023, road line and marking segmentation). — [search](https://api.github.com/search/repositories?q=road+marking+segmentation&sort=stars)

**Lane detection / segmentation** ("lane detection": 11,263 repos)
- amusi/awesome-lane-detection — 3,065 / 766 / 2024-08-16 (paper list)
- MaybeShewill-CV/lanenet-lane-detection — 2,570 / 887 / 2023-12-08 / Apache-2.0. Unofficial LaneNet. README mentions TensorFlow and VGG16.
- cfzd/Ultra-Fast-Lane-Detection — 2,072 / 525 / 2022-12-14 / MIT. cfzd/Ultra-Fast-Lane-Detection-v2 — 863 / 155 / 2024-04-15 / MIT
- cardwing/Codes-for-Lane-Detection — 1,074 / 331 / 2022-06-21 / MIT
- voldemortX/pytorch-auto-drive — 953 / 150 / 2023-10-04 / BSD-3. "Segmentation models (ERFNet, ENet, DeepLab, FCN...) and Lane detection models"
- XingangPan/SCNN — 863 / 245 / 2026-01-16 / MIT; lucastabelini/LaneATT — 701 / 176 / 2022-10-09 / MIT
— [search lane detection](https://api.github.com/search/repositories?q=lane+detection&sort=stars), [search lane segmentation](https://api.github.com/search/repositories?q=lane+segmentation&sort=stars)

**Crack segmentation** ("crack segmentation": 848; "pavement crack": 256)
- khanhha/crack_segmentation — 459 / 135 / 2024-05-06 / no licence. README: U-Net with VGG16 and ResNet101 encoders, PyTorch. — [repo](https://github.com/khanhha/crack_segmentation)
- fyangneil/pavement-crack-detection — 429 / 83 / 2025-02-22 / no licence
- yhlleo/DeepCrack — 324 / 57 / 2023-05-08 / no licence
- Karl1109/SCSegamba — 297 / 25 / 2025-11-27 / Apache-2.0. "[CVPR 2025] Lightweight Structure-Aware Vision Mamba for Crack Segmentation"
- KangchengLiu/Crack-Detection-and-Segmentation-Dataset-for-UAV-Inspection — 272 / 33 / 2023-02-17 / MIT
- spiderforest/MixerCSeg — 140 / 10 / 2026-03-09 / MIT (Mamba/attention mixer)
— [search](https://api.github.com/search/repositories?q=crack+segmentation&sort=stars), [search pavement](https://api.github.com/search/repositories?q=pavement+crack&sort=stars)

**Aerial / UAV / road extraction**
- mapbox/robosat — 2,069 / 384 / 2026-06-29 / MIT. "Semantic segmentation on aerial and satellite imagery"
- WangLibo1995/GeoSeg — 1,122 / 154 / 2024-08-19 / **GPL-3.0**. "UNetFormer: A UNet-like transformer for efficient semantic segmentation of remote sensing" (PyTorch)
- zlckanata/DeepGlobe-Road-Extraction-Challenge — 681 / 196 / 2020-11-14 / MIT. D-LinkNet (LinkNet with pretrained encoder and dilated convolution)
- htcr/sam_road — 302 / 43 / 2024-08-10 / MIT. "Segment Anything Model for large-scale, vectorized road network extraction from aerial images"
- daveluo/zanzibar-aerial-mapping — 204 / 52 / 2020-01-16 / Apache-2.0
- orthoseg/orthoseg — 52 / 5 / 2026-11-17 / **GPL-3.0**. "Train your own neural networks to segment orthophotos" (actively pushed)
- RussRobin/VDD (Varied Drone Dataset) — 52 / 0 / 2026-10-27
— [search aerial road](https://api.github.com/search/repositories?q=road+segmentation+aerial&sort=stars), [search uav](https://api.github.com/search/repositories?q=uav+segmentation&sort=stars), [search drone](https://api.github.com/search/repositories?q=drone+segmentation&sort=stars), [search road extraction](https://api.github.com/search/repositories?q=road+extraction&sort=stars)

**Thin structures**
- MIC-DKFZ/Skeleton-Recall — 163 / 12 / 2026-10-05 / Apache-2.0. "Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin…" (from the nnU-Net group). — [search](https://api.github.com/search/repositories?q=thin+structure+segmentation&sort=stars)
- The "zebra crossing" search is dominated by the unrelated ZXing barcode library (34,209 stars). The top relevant hit is zhangzhengde0225/CDNet, 145 / 32 / 2022-04-01 (crosswalk detection). — [search](https://api.github.com/search/repositories?q=zebra+crossing&sort=stars)

### Inferences
- The domain repos signal *which architectures* practitioners reuse more than they offer drop-in candidates. These architectures are U-Net/LinkNet-style encoder-decoders (khanhha, D-LinkNet), SegFormer via mmsegmentation (RoadLib), UNetFormer (GeoSeg), SAM-based (sam_road) and Mamba-based crack nets (SCSegamba, MixerCSeg). Most of these exist in smp, or have been ported to it, which favours using smp as the experiment framework.
- Lane-detection repos (LaneNet, UFLD, LaneATT, SCNN) target forward-facing car cameras and often output lane curves or anchors, not pixel masks. They fit top-down drone tiles poorly.
- Crack segmentation is the closest in problem shape (thin, elongated, binary, class-imbalanced). Skeleton Recall loss (an nnU-Net add-on, Apache-2.0, pushed 2026-10-05) is directly relevant as a loss for thin-line connectivity.
- Copyleft flags among domain repos: RoadLib (GPL-3.0), GeoSeg (GPL-3.0), orthoseg (GPL-3.0). Several popular ones have no licence (khanhha, DeepCrack, fyangneil), which means no reuse rights by default.

### Gaps
- Architecture attribution for domain repos comes from descriptions and README keyword scans, not from reading the code. Treat it as indicative.
- I did not collect dependents or "Used by" counts for domain repos. They are small; the search API does not expose dependents.
- No repo specifically for top-down drone or accident-scene road-marking segmentation was found in these searches.

## (c) Is Ultralytics YOLO segmentation a realistic candidate for thin-line binary segmentation?

### Takeaway
Ultralytics now has two segmentation tasks: instance `segment` and a newer `semantic` task (YOLO26-sem, docs added around 2026-05-20). The instance head builds masks from 32 prototypes at 2x the P3 feature map, which is 1/4 of input resolution. The semantic head predicts at P3 (stride 8) and bilinearly upsamples x8. Ultralytics' own docs warn that thin structures "such as lane markings" can look stair-stepped. So it is possible, but its native output resolution is coarser than a U-Net decoder, and the AGPL-3.0 / Enterprise licence matters for the commercial partner.

### Cited Findings
- `TASKS = ("detect", "segment", "semantic", "depth", "classify", "pose", "obb")` in the current Ultralytics source. — [ultralytics/cfg/__init__.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/__init__.py)
- Instance-segment docs: "Instance segmentation with Ultralytics YOLO26… per-object mask models". Results expose `result.masks.data` as "binary masks, shape (N,H,W)". — [docs/en/tasks/segment.md](https://github.com/ultralytics/ultralytics/blob/main/docs/en/tasks/segment.md) / [docs.ultralytics.com/tasks/segment](https://docs.ultralytics.com/tasks/segment/)
- Instance head: `Segment` has `nm` (number of masks) and `npr` (number of protos), with `self.proto = Proto(ch[0], self.npr, self.nm)`, i.e. built on the first (P3) feature level. `Proto(c1, c_=256, c2=32)` applies one `ConvTranspose2d(c_, c_, 2, 2)`, and its docstring says: "Generate prototype masks from the input feature map, upsampled 2x". — [head.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py), [block.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py). So prototypes are at stride 8 / 2 = 1/4 input resolution (my inference from P3 = stride 8).
- Training config: `mask_ratio: 4 # (int) training mask downsample ratio (segment only), does not change predicted mask resolution`; `retina_masks: False # (bool) use high-resolution segmentation masks (segment)`; `overlap_mask: True`. — [default.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/default.yaml)
- Semantic task docs: "Semantic segmentation with Ultralytics YOLO26. Label every pixel with Cityscapes- and ADE20K-pretrained models." Dataset format: "single-channel mask images, typically PNG… Pixels with value 255 are treated as 'ignore'." For single-class datasets "training stays at 1 class — your declared class becomes 1 in the mask and uncovered pixels become 0". — [docs/en/tasks/semantic.md](https://github.com/ultralytics/ultralytics/blob/main/docs/en/tasks/semantic.md) (first commit to this file: 2026-05-20)
- Semantic docs tip: "Very thin structures, such as lane markings, court lines, poles, or wires, can therefore look stair-stepped when inference runs at a much lower `imgsz` than the original image resolution. If boundaries appear jagged, first retest… with a larger `imgsz`, such as 1024, 1280…" — [semantic.md](https://github.com/ultralytics/ultralytics/blob/main/docs/en/tasks/semantic.md)
- `SemanticSegment` head: takes "[P3, P4]", "use P3 channel width as intermediate dimension", and `F.interpolate(logits, scale_factor=8, mode="bilinear")`. — [head.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py)
- Licence: AGPL-3.0. The Enterprise License is needed to bypass AGPL requirements for "business products and services, including internal tools, automated workflows, and production deployments". — [README](https://github.com/ultralytics/ultralytics/blob/main/README.md)
- Popularity: 63,563 stars, 12,021 forks, 59,558 dependent repos, 5,108,290 PyPI downloads last month, release v8.4.215 on 2026-11-16 (all 2026-11-18). — tables above

### Inferences
- The instance `segment` task is a poor fit for binary thin-line segmentation. Markings are not countable objects (a long solid line or a zebra crossing would have to be polygon-annotated as instances), and masks come from 1/4-resolution prototypes. On a 512 px tile that is a 128x128 prototype grid, so a 2–5 px wide line is sub-prototype-pixel.
- The `semantic` task is the realistic Ultralytics route. It takes PNG binary masks directly and is easy to train. But at stride-8 logits a 512 px tile gives 64x64 logits upsampled x8, which is coarser than U-Net-style decoders at full resolution. The docs themselves flag lane markings. If tested, it should be a speed/baseline candidate rather than the accuracy favourite.
- Licence: an academic AGPL-3.0 use is fine. Any deployment by the commercial partner (including internal tools) needs AGPL compliance or a paid Enterprise licence.

### Gaps
- No published mIoU for YOLO26-sem on thin-structure benchmarks was found. The model-performance tables are in docs macros that were not fetched.
- I did not check Ultralytics GitHub issues for Windows-specific training problems (e.g. dataloader workers).
