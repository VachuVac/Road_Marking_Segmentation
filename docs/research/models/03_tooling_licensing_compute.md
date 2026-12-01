# 03 — Tooling, licensing and compute for road-marking segmentation

Scope: what we can actually train, under which licence, and on what hardware (Windows 10 laptop, RTX 3060 Laptop 6 GB; maybe a 24 GB GPU later).
Evidence: official docs, repos, licence files, PyPI and Hugging Face (HF) API metadata only. Everything was accessed on 2026-11-18. `[n]` refers to the Sources list.
**Not legal advice.** The licence readings below should be confirmed by ČVUT's legal / technology-transfer office before Aurel CZ uses anything commercially.

## 1. Summary

- **Best practical base:** segmentation_models_pytorch (smp 0.6.0, MIT, released 2026-10-26) + timm + Hugging Face transformers 5.x. All three are pure-Python wheels, actively released, and run on Windows [1][2][5][6].
- **DINOv3 is usable commercially and in publications, with conditions.** Its custom licence has no non-commercial clause. It does require: (a) acknowledging DINOv3 in any publication, (b) passing on derived models only under the same licence with a copy attached, (c) no military, ITAR, weapons or nuclear use, and (d) Meta may change the terms unilaterally [10].
- **SAM 3 uses the same Meta template** ("SAM License", 2025-11-19). **SAM 2 and DINOv2 are plain Apache 2.0** [12][13][14].
- **MMSegmentation is effectively unmaintained.** Its last release was v1.2.2 in Dec 2023. mmcv's prebuilt Windows wheels stop at torch 2.3 [3][4]. Avoid it.
- **detectron2 has no official Windows support** and no release since v0.6 (2021) [17].
- **6 GB is enough** for the CNN family (U-Net, DeepLabV3+, HRNet-W18, UPerNet-ConvNeXt-T) and for DINOv3 ViT-S/B or ConvNeXt with AMP. It is **not enough** for nnU-Net's documented minimum (10 GB), EoMT-L (~26 GB per GPU officially), SAM 2 training (80 GB A100 assumed), SAM 3 (848M params), or full fine-tuning of DINOv3 ViT-L [8][15][19][21].

**Licence red flags (non-commercial or restrictive):**
1. **SegFormer weights and code from NVIDIA** (NVIDIA Source Code License: "research or evaluation purposes only"). This covers HF `nvidia/mit-*` / `nvidia/segformer-*`, smp's `mit_b*` encoders and `smp-hub/segformer-*` checkpoints [11][1].
2. **Mask2Former model zoo weights** are CC BY-NC 4.0 (the repo is also archived), and the HF `facebook/mask2former-*` cards say "other" [16].
3. **ImageNet-pretrained weights in general**: timm warns that the ImageNet terms may carry over to the weights and advises "legal advice" for commercial products. FB WSL/SSL weights are explicitly CC-BY-NC [6].
4. **torchgeo**: some aerial RGB weights (e.g. `OAM_RGB_RESNET*_TCD`, Swin Cityscapes) are CC-BY-NC-4.0 [20].
5. **AlbumentationsX** (the maintained successor of albumentations) is **AGPL-3.0** or commercial. The MIT-licensed albumentations is frozen at 2.0.8 [28].
6. **DINOv3 / SAM 3** are not open source in the OSI sense. They are a gated, Meta-controlled licence with a no-military clause and a "share-alike" redistribution clause [10][13].

## 2. Library table

| Library | Models / encoders | Binary seg | Windows | Maintained (last release) | Licence | Source |
|---|---|---|---|---|---|---|
| **segmentation_models_pytorch** | 12 archs: Unet, Unet++, MAnet, Linknet, FPN, PSPNet, PAN, DeepLabV3, DeepLabV3+, UPerNet, Segformer, DPT. "800+ pretrained" encoders incl. all timm (`tu-` prefix). v0.6 adds `freeze_encoder()`; weights come only from HF Hub | Yes (`classes=1`, losses have `BINARY_MODE`) | Yes (pure-Python wheel) | **Yes**: 0.6.0, 2026-10-26 | MIT, **but** `mix_transformer.py` (SegFormer encoder) is NVIDIA non-commercial; MobileOne is under an Apple licence | [1] README, `licenses/LICENSES.md`, release notes; PyPI |
| **MMSegmentation** | Very broad (SegFormer, Mask2Former, UperNet, HRNet, ...) | Yes | Painful: mmcv must be compiled ("Building MMCV on Windows is a bit more complicated"); prebuilt Windows wheels only up to torch 2.3.x / CUDA 12.1 | **No**: v1.2.2 on 2023-12-14; last push 2024-08; mmcv 2.2.0 2024-04 | Apache 2.0 | [3][4] GitHub API, PyPI, mmcv `build.md`, `version.json` |
| **HF transformers** | SegFormer, Mask2Former, UperNet, DINOv2, **DINOv3** (`DINOv3ViTModel/Backbone`, `DINOv3ConvNextModel/Backbone`), **EoMT** (`EomtForUniversalSegmentation`) | Via a 2-class head or your own 1-channel head | Yes | **Yes**: 5.23.0, 2026-11-13; needs Python ≥ 3.11 | Apache 2.0 (code); weights vary per card | [5] model docs, PyPI |
| **timm** | Hundreds of backbones incl. ConvNeXt, Swin, HRNet, ViT, **DINOv3 ViT and ConvNeXt** (`*.dinov3_lvd1689m`) | Backbone only (use with smp) | Yes | **Yes**: 1.0.31, 2026-11-03 | Apache 2.0 (code); weights per card | [6] README "Licenses", PyPI, HF API |
| **nnU-Net v2** | Self-configuring U-Net / ResEnc U-Net, 2D and 3D | Yes | "tested on Linux ..., Windows and MacOS" | **Yes**: 2.8.1, 2026-07-01; pushed 2026-11-18 | Apache 2.0 | [8] installation docs, PyPI |
| **DINOv3 official repo** | ViT S/S+/B/L/H+/7B, ConvNeXt T/S/B/L, SAT-493M ViT-L/7B. Released dense heads: **ViT-7B** Mask2Former ADE20K segmentor, linear-probe training code | Not built in (linear head is trainable) | "expects a Linux environment"; torch ≥ 2.7.1 | Active (news 2026-06-12, push 2026-11) | DINOv3 License | [9] README |
| **SAM 2 repo** | SAM 2.1 Hiera T/S/B+/L, image + video predictor, training code | Prompted masks; fine-tune decoder | "strongly recommended to use ... WSL" | pip `sam2` 1.1.0 2024-12; repo push 2026-05 | Apache 2.0 (code + checkpoints) | [12] README |
| **SAM 3 repo** | SAM 3 / 3.1 (848M params), text/exemplar prompts, fine-tuning code (`README_TRAIN.md`) | Prompted / concept masks | Not mentioned; Python ≥ 3.12, torch ≥ 2.7, CUDA ≥ 12.6 | Active (3.1 on 2026-03-27; push 2026-11-17) | SAM License (custom) | [13] README, LICENSE |
| **torchgeo** | Geo datasets, samplers, timm/smp-based models, many multispectral weights | Yes (via smp) | Pure Python; needs **Python ≥ 3.12** | **Yes**: 0.10.1, 2026-09-29 | MIT (code); weights per table, some CC-BY-NC | [20] README, docs, PyPI |
| **detectron2** | Mask R-CNN, Panoptic FPN, base of Mask2Former | Indirect | "we do not provide official support for it" (Windows) | No release since v0.6 (2021-11); commits continue | Apache 2.0 (code); model zoo CC BY-SA 3.0 | [17] INSTALL.md, MODEL_ZOO.md |

## 3. Weights-licence table

| Model / weights | Licence | Commercial use? | Conditions | Source |
|---|---|---|---|---|
| **DINOv3** (all LVD-1689M and SAT-493M; HF `facebook/dinov3-*` gated "manual"; timm copies ungated but tagged `dinov3-license`) | DINOv3 License (2025-08-19) | **Not prohibited.** §1a grants a licence "to use, reproduce, distribute, copy, create derivative works of, and make modifications". No non-commercial clause exists | §1b.i: "If you distribute ... DINO Materials, or any derivative works thereof ... you may only do so under the terms of this Agreement and you shall provide a copy of this Agreement". §1b.ii: "If you submit for publication the results of research ... you must acknowledge the use of DINO Materials in your publication." §1b.iv: no reverse engineering. §1b.v: no "ITAR ... military or warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons". §5a: you own your derivatives. §6: Meta may terminate on breach. §8: "Meta may modify this Agreement from time to time ... effective immediately". California law | [10] LICENSE.md; HF API |
| **DINOv2** | Apache 2.0: "DINOv2 code and model weights are released under the Apache License 2.0." | **Yes** | Apache notice. Exceptions: Cell-DINO / XRay-DINO weights are "FAIR Noncommercial Research License" | [14] README |
| **SAM 2 / 2.1** | Apache 2.0: "The SAM 2 model checkpoints, SAM 2 demo code ... and SAM 2 training code are licensed under Apache 2.0" | **Yes** | Apache notice (demo fonts are under the OFL) | [12] README |
| **SAM 3 / 3.1** | "SAM License", last updated 2025-11-19, gated on HF | **Not prohibited** (same template as DINOv3) | Same §1b clauses as DINOv3: redistribute only under the licence with a copy, acknowledge in publications, trade-controls / no-military clause | [13] LICENSE (diffed against DINOv3's: same clauses) |
| **SegFormer** (`nvidia/mit-b*`, `nvidia/segformer-*`, `smp-hub/segformer-*`, smp `mit_b*` encoder code) | NVIDIA Source Code License for SegFormer | **NO** | §3.3: "The Work and any derivative works thereof only may be used or intended for use non-commercially. ... 'non-commercially' means for research or evaluation purposes only." Business use goes through NVIDIA Research Licensing | [11] LICENSE, README; [1] LICENSES.md |
| **Mask2Former** original zoo + HF `facebook/mask2former-*` (card licence "other") | Code: MIT ("majority"). Weights: "Creative Commons Attribution-NonCommercial 4.0" | **NO** (weights) / yes (code) | Repo archived (2024). The HF transformers re-implementation is Apache 2.0 code, so training from a permissive backbone avoids the NC weights | [16] MODEL_ZOO.md, README |
| **detectron2 model zoo** | "Creative Commons Attribution-ShareAlike 3.0" | Yes, with share-alike | Attribution; derivatives under the same licence | [17] MODEL_ZOO.md |
| **EoMT** weights | DINOv2-based: MIT (HF card). DINOv3-based: "deltas with respect to DINOv3 weights. Users need to obtain access to the original DINOv3 weights" | DINOv2 versions: yes. DINOv3 versions: under the DINOv3 terms (my reading) | Code MIT | [18] README, model_zoo; HF API |
| **UperNet (HF `openmmlab/upernet-convnext-*`)** | MIT (card metadata) | Yes, subject to the ImageNet caveat | — | HF API [5] |
| **timm ImageNet weights** | Per model card (mostly Apache/MIT). README: "one should assume that the original dataset license applies to the weights. It's best to seek legal advice if you intend to use the pretrained weights in a commercial product." FB WSL/SSL/SWSL: "explicit non-commercial license (CC-BY-NC 4.0)" | **Grey zone** | Pick weights with a permissive card and record the tags used | [6] README "Pretrained Weights" |
| **HRNet** | Code MIT ("Copyright (c) [2019] [Microsoft]"); `timm/hrnet_w18.ms_aug_in1k` card MIT | Yes, plus the ImageNet caveat | — | [7] LICENSE; HF API |
| **torchgeo weights** | Per weight: CC-BY-4.0, CC-BY-NC-4.0, Apache, MIT, CC0, OpenRAIL, ODC-BY, ... | **Mixed**: e.g. `Unet OAM_RGB_RESNET34/50_TCD`, `Swin_* CITYSCAPES_SEMSEG`, `ScaleMAE FMOW_RGB` are NC | Check the table row before use | [20] docs "models" |
| **Prithvi-EO 1.0 / 2.0** (IBM-NASA) | Apache 2.0 (HF card) | Yes | Pre-trained on HLS "30m granularity", 6 bands, so a big domain gap from cm-scale drone RGB | [22] HF card |
| **Clay** | "Apache. This applies to the source code as well as the trained model weights." | Yes | Satellite multispectral pre-training | [23] README, HF card |

## 4. Fitting each candidate in 6 GB

The RTX 3060 Laptop GPU is Ampere (sm86). sm86 appears in the bitsandbytes Windows build targets [25], and bf16 autocast should work.
Generic tricks, all officially documented:
- **AMP:** `torch.autocast` + `GradScaler` for fp16 [24]. Gradient values "may not be representable in float16" without scaling.
- **Gradient checkpointing:** "reduces activation memory", but "training is typically slower" [26]. HF `gradient_checkpointing_enable()`; `supports_gradient_checkpointing = True` is set in the transformers source for DINOv3-ViT and SegFormer. timm offers `set_grad_checkpointing()`.
- **Gradient accumulation:** gives a larger effective batch than fits in memory [26].
- **Freeze the backbone:** smp `model.freeze_encoder()` "also stops BatchNorm running-stat updates" [1].
- **LoRA (PEFT):** works on any `nn.Linear`/`nn.Conv2d`, including timm models [27]. The official SegFormer LoRA guide trains "only 14% of the original trainable parameters" [27].
- **8-bit optimisers (bitsandbytes):** Windows x86-64 CUDA wheels exist, and 8-bit optimisers need CC ≥ 6.0 [25]. The docs warn that "convolutional networks, don't really benefit", because the savings scale with parameter count, not activations [25]. So it only helps the large ViTs.

Rule of thumb (**my estimate**): plain AdamW in fp32 costs ~16 bytes per trainable parameter (weights + gradients + 2 moments), plus activations, which dominate for CNN decoders at 512 px.

| Candidate | Batch ≥ 4 at 512² on 6 GB? | How | Basis |
|---|---|---|---|
| **U-Net (smp, ResNet-34 / EfficientNet / ConvNeXt-T encoder)** | **Yes** | AMP; batch 4–8 | Estimate (~25–35M params) |
| **DeepLabV3+ (smp, ResNet-50)** | **Yes** | AMP | Estimate |
| **HRNet-W18 (smp `tu-hrnet_w18`)** | **Likely** | AMP; W48 needs checkpointing or batch 2 + accumulation | Estimate (high-res branches are activation-heavy) |
| **UPerNet + ConvNeXt-T / Swin-T** (smp or HF) | **Likely** | AMP + checkpointing in the timm encoder | Estimate (~60M params) |
| **SegFormer B0–B2** | Yes technically | AMP | Estimate. **Licence makes it research-only** |
| **Mask2Former Swin-T (HF)** | **Borderline** (batch 2–4) | AMP, fewer queries, accumulation. HF source does not set the checkpointing flag | Estimate. Zoo weights are NC |
| **DINOv3 ViT-S/16 or B/16 + light head (HF or timm)** | **Yes** | Frozen backbone: easy. Full FT of ViT-B: AMP + checkpointing. 512² gives 1024 patch tokens | Estimate (21M / 86M params [9]) |
| **DINOv3 ConvNeXt-T/S as U-Net encoder (smp `tu-convnext_tiny.dinov3_lvd1689m`)** | **Likely** | AMP | Estimate. Smp `tu-` support for this tag is not yet tested by us |
| **DINOv3 ViT-L/16 (incl. SAT-493M)** | Frozen: yes. Full FT: **no** | Full FT ≈ 300M × 16 B ≈ 4.8 GB before activations, so freeze it or use LoRA + checkpointing + 8-bit AdamW | Estimate from the param count [9] |
| **EoMT-L** | **No** | Official: "~26GB VRAM" per GPU at batch 4, 640² [18] | Official |
| **SAM 2.1 (Hiera-T/S)** | Decoder-only fine-tune: likely. Full: no | Freeze the image encoder. The official trainer "assume[s] ... A100 GPUs with 80 GB" [12]. WSL recommended | Official + estimate |
| **SAM 3 (848M)** | **No** (needs the 24 GB GPU or more) | Inference only on 6 GB at most (fp16 weights ≈ 1.7 GB, estimate) | Official param count [13] |
| **nnU-Net v2 (2D)** | Officially no | Docs: "a GPU with at least 10 GB ... is required". The default planner targets 8 GB (`gpu_memory_target_in_gb: float = 8`), and the docs say "You can easily adapt the GPU memory target" (gives a smaller patch/batch) | Official [8] |
| **Prithvi / Clay** | Frozen: likely | 300M-class ViT; LoRA or a frozen encoder | Estimate |

## 5. Inference speed for 8000 × 6000 px images

Official throughput numbers found (measured on datacentre GPUs; none for a laptop):
- **EoMT-L, 512²:** 92 FPS (DINOv2, H100, torch.compile). The DINOv3 variant reaches 137 / 200 FPS (default / max-autotune). The authors say the two sets "are not directly comparable" [18].
- **SAM 2.1:** Hiera-T 91.2, S 84.8, B+ 64.1, L 39.5 FPS on an A100 (video setting, 1024 input) [12].
- **SAM 3.1:** "significantly faster", with no numbers given [13]. No official FPS was found for DINOv3 heads, smp models, SegFormer (README), HRNet or nnU-Net.

Tile arithmetic (**estimate**) for one 8000×6000 image at 512² tiles:
- No overlap: 16 × 12 = 192 tiles.
- 25 % overlap (stride 384): 21 × 16 = 336 tiles.
- 50 % overlap (stride 256): 31 × 23 = 713 tiles.

At the official EoMT-L H100 rate, 336 tiles take ≈ 3.7 s. A laptop 3060 will be many times slower, so measure it ourselves with `torch.inference_mode()` + fp16.

## 6. Model-agnostic training kit

- **Losses:** smp has `DiceLoss`, `JaccardLoss`, `FocalLoss`, `LovaszLoss`, `TverskyLoss`, `MCCLoss`, `SoftBCEWithLogitsLoss`, all with `BINARY_MODE` [1].
- **clDice:** MONAI `SoftclDiceLoss` / `SoftDiceclDiceLoss` (Apache 2.0, monai 1.6.2) [29], or the authors' reference code `jocpae/clDice` (MIT) [30]. clDice suits thin, elongated structures such as lane lines.
- **Metrics:** torchmetrics 1.9.0 (Apache 2.0): `segmentation.DiceScore`, `MeanIoU`, `HausdorffDistance`, plus classification `BinaryJaccardIndex` / F1 [31].
- **Experiment tracking:** MLflow 3.18 (Apache 2.0, runs locally with no account), TensorBoard 2.21 (Apache 2.0), or the W&B client 0.31 (MIT; the hosted service has its own terms) [31].
- **Augmentation:** albumentations 2.0.8 is MIT, but "no longer actively maintained". AlbumentationsX is AGPL-3.0 or commercial [28]. torchvision v2 transforms are a permissive fallback.

## 7. Recommended stack (RECOMMENDATION)

1. **Environment:** conda, **Python 3.12**. That is the highest minimum among transformers (≥ 3.11), torchgeo and SAM 3 (≥ 3.12). Use PyTorch ≥ 2.7.1 with CUDA 12.x wheels (the DINOv3 repo needs 2.7.1). Use native Windows for smp/timm/transformers, and WSL2 only if we try SAM 2 / SAM 3 code.
2. **Core:** `segmentation_models_pytorch` 0.6 for U-Net / U-Net++ / DeepLabV3+ / UPerNet / HRNet (`tu-hrnet_w18`) baselines. `timm` for encoders. One training loop serves every candidate.
3. **DINOv3 track:** load the backbone through **transformers** (`DINOv3ViTBackbone`) or timm. Start with ViT-S/B or ConvNeXt-T/S plus a light head (linear, then UPerNet/DPT-style). For ViT-L, freeze it or use **PEFT LoRA** with checkpointing. Request gated access early. Cite DINOv3 in the thesis/paper (§1b.ii). Ship the licence text with any model given to Aurel (§1b.i).
4. **Memory toolkit:** AMP (bf16 or fp16) by default; gradient checkpointing for ViTs; gradient accumulation to reach an effective batch of 16; bitsandbytes 8-bit AdamW only for ViT-L-sized models.
5. **Losses and metrics:** BCE + Dice (smp) as the baseline; add clDice (MONAI) as an ablation. Track Dice/IoU with torchmetrics and log runs to MLflow.
6. **Avoid for the commercial track:** NVIDIA SegFormer weights and smp `mit_b*` encoders, Mask2Former zoo weights, NC torchgeo weights, AlbumentationsX (unless AGPL is acceptable), MMSegmentation/mmcv and detectron2 (Windows and maintenance problems).
7. **24 GB GPU queue:** SAM 3 fine-tuning, EoMT, DINOv3 ViT-L full fine-tune, nnU-Net with its default plans.

## 8. Open questions

- Will a trained model (a derivative of DINOv3 or SAM 3) be **handed to Aurel**? That triggers the "redistribute only under this Agreement" clause. Legal should confirm it is acceptable for their product.
- How should the ImageNet-weights grey zone be handled for commercial deployment? Do we document the weight tags, or prefer self-supervised or permissively licensed weights?
- Actual peak VRAM and step time on the 3060 Laptop. Every non-official number above is an estimate and needs a 10-minute profiling run per candidate.
- Does smp 0.6 accept `tu-convnext_*.dinov3_lvd1689m` and timm DINOv3 ViTs as encoders (UPerNet/DPT) without patches?
- Does SAM 2 install on native Windows, or do we need WSL2? The README only says WSL is "strongly recommended".
- Is Meta's unilateral right to amend the licence (§8) acceptable to Aurel?

## 9. Sources (all accessed 2026-11-18)

1. smp: https://github.com/qubvel-org/segmentation_models.pytorch (README; `licenses/LICENSES.md`; `segmentation_models_pytorch/losses/__init__.py`; release v0.6.0 notes) and https://pypi.org/pypi/segmentation-models-pytorch/json
2. smp encoders docs: https://smp.readthedocs.io/en/latest/encoders_timm.html (linked from the README)
3. MMSegmentation: https://github.com/open-mmlab/mmsegmentation (README, LICENSE, releases via api.github.com) and https://pypi.org/pypi/mmsegmentation/json
4. mmcv: https://github.com/open-mmlab/mmcv/blob/main/docs/en/get_started/build.md ("Build on Windows"); https://github.com/open-mmlab/mmcv/blob/main/docs/en/_static/version.json; https://pypi.org/pypi/mmcv/json
5. transformers: https://huggingface.co/docs/transformers/model_doc/dinov3 ; https://huggingface.co/docs/transformers/model_doc/eomt ; https://pypi.org/pypi/transformers/json ; HF API https://huggingface.co/api/models/openmmlab/upernet-convnext-tiny ; source `src/transformers/models/*/modeling_*.py` (`supports_gradient_checkpointing`)
6. timm: https://github.com/huggingface/pytorch-image-models (README "Licenses" / "Pretrained Weights"; LICENSE); https://pypi.org/pypi/timm/json ; HF API `timm/vit_small_patch16_dinov3.lvd1689m`, `timm/convnext_tiny.dinov3_lvd1689m`
7. HRNet: https://github.com/HRNet/HRNet-Semantic-Segmentation/blob/HRNet-OCR/LICENSE ; HF API `timm/hrnet_w18.ms_aug_in1k`
8. nnU-Net: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/installation_instructions.md ; `documentation/resenc_presets.md` ; `nnunetv2/experiment_planning/experiment_planners/default_experiment_planner.py` ; https://pypi.org/pypi/nnunetv2/json
9. DINOv3 repo README: https://github.com/facebookresearch/dinov3
10. DINOv3 licence: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md ; HF API `facebook/dinov3-*` (gated "manual", `license_name: dinov3-license`)
11. SegFormer: https://github.com/NVlabs/SegFormer/blob/master/LICENSE and README "License"; HF https://huggingface.co/nvidia/mit-b0 (card "License"); https://huggingface.co/smp-hub/segformer-b2-512x512-ade-160k
12. SAM 2: https://github.com/facebookresearch/sam2 (README License, installation, checkpoint table) ; `training/README.md`
13. SAM 3: https://github.com/facebookresearch/sam3 (README, LICENSE, README_TRAIN.md) ; HF API `facebook/sam3`
14. DINOv2: https://github.com/facebookresearch/dinov2 (README License); HF API `facebook/dinov2-small`
15. SAM 2 training hardware: https://github.com/facebookresearch/sam2/blob/main/training/README.md
16. Mask2Former: https://github.com/facebookresearch/Mask2Former (README "License", MODEL_ZOO.md "License", archived status via GitHub API)
17. detectron2: https://github.com/facebookresearch/detectron2 (INSTALL.md "Any issue on windows", MODEL_ZOO.md "License", releases)
18. EoMT: https://github.com/tue-mps/eomt (README, LICENSE, `model_zoo/dinov2.md`, `model_zoo/dinov3.md`); HF API `tue-mps/ade20k_semantic_eomt_large_512`
19. nnU-Net hardware: same as [8], "Hardware requirements for Training"
20. torchgeo: https://github.com/microsoft/torchgeo (README, LICENSE); https://docs.torchgeo.org/en/stable/api/models.html (weights tables with licence column); https://pypi.org/pypi/torchgeo/json
21. EoMT VRAM: same as [18], README training note
22. Prithvi: https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M (card)
23. Clay: https://github.com/Clay-foundation/model (README "License"); https://huggingface.co/made-with-clay/Clay
24. PyTorch AMP: https://docs.pytorch.org/docs/2.15/amp.html
25. bitsandbytes: https://huggingface.co/docs/bitsandbytes/main/en/installation ; https://huggingface.co/docs/bitsandbytes/main/en/optimizers ; https://pypi.org/pypi/bitsandbytes/json
26. HF memory guides: https://huggingface.co/docs/transformers/grad_checkpointing ; https://huggingface.co/docs/transformers/grad_accumulation
27. PEFT: https://huggingface.co/docs/peft/main/en/task_guides/semantic_segmentation_lora ; https://huggingface.co/docs/peft/main/en/developer_guides/custom_models
28. albumentations: https://github.com/albumentations-team/albumentations (README notice); https://pypi.org/pypi/albumentationsx/json
29. MONAI: https://github.com/Project-MONAI/MONAI/blob/dev/monai/losses/__init__.py ; https://pypi.org/pypi/monai/json
30. clDice reference code: https://github.com/jocpae/clDice/blob/master/LICENSE
31. torchmetrics: https://github.com/Lightning-AI/torchmetrics/blob/master/src/torchmetrics/segmentation/__init__.py ; PyPI JSON for torchmetrics, mlflow, tensorboard, wandb
