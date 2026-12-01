# Models

## Ranking for the server, 2026-11-18 (written for ~60 GB; the server has 4× 24 GB, and every config fits on one card)
GPU memory is no longer a constraint: the laptop is only for setup. The
ranking weighs two things: **generalising to new places** (the old model's
failure, which pretrained features help with) and **thin-line resolution**
(full-resolution decoder or skip connections). Licence matters too
(commercial partner). This is a judgement call from the research, to be
settled by experiment.

**The project is academic and non-commercial** (decided 2026-11-18), so
licence is no longer a ranking factor. See [decisions](decisions.md).

1. **DINOv3 encoder + U-Net-style decoder** (ConvNeXt-L, or ViT-L with a
   high-resolution adapter and skips). This combines the two chosen
   candidates.
2. **nnU-Net v2 (2D):** the baseline to beat.
3. **SegFormer-B5:** best published aerial lane-marking result. Its output
   is at quarter resolution, so very thin lines are a risk.
4. **U-Net / U-Net++ with a pretrained ConvNeXt-B or EfficientNet-B5
   encoder:** cheap and safe.
5. **DINOv3 ViT-L/H+ as-is, with a DPT or Mask2Former head:** needs tiles
   enlarged 2× or more if the markings are 2–4 px wide.
6. **HRNet-W48 + OCR**
7. **UPerNet + Swin-L / ConvNeXt-L**
8. **EoMT with DINOv3-L**
9. **DeepLabV3+:** control.
10. **SAM 2/3:** for pseudo-labelling only.
11. **YOLO26-sem**

**The order of #1 vs #4 depends on marking width in pixels. Measure it
first.** DINOv3-7B fits only frozen or with LoRA, even on 60 GB.

## Candidates (from the report, written for the 6 GB laptop)
Source: [model candidates report](research/reports/Road%20marking%20segmentation%20model%20candidates.md).
Every 6 GB fit is an estimate until we profile memory.

| # | Model | Type | Why consider it | Licence | Status |
|---|---|---|---|---|---|
| — | U-Net (smp) | CNN encoder-decoder | Chosen. Rerun the old scratch U-Net, then add a pretrained ResNet34 encoder | MIT + ImageNet weights | planned |
| — | DINOv3 (ConvNeXt variants in a U-Net/UPerNet decoder, or ViT with a frozen backbone) | foundation backbone | Chosen. Strongest frozen features; ViT patch 16 is a risk for thin lines | Meta DINOv3 licence: commercial OK with conditions | planned |
| 1 | ConvNeXt-T + U-Net / UPerNet | CNN | Modern encoder, and the clean comparison point for DINOv3-ConvNeXt | Apache / MIT | planned |
| 2 | LinkNet or U-Net++ on ResNet34 / EfficientNet-B3 | CNN | Won the DeepGlobe roads, SpaceNet 3 and Airbus Ship competitions; cheap on 6 GB | MIT | planned |
| 3 | HRNet-W18 | CNN, high-resolution branch | Keeps full resolution throughout, suited to thin lines | MIT | planned |
| 4 | nnU-Net v2 (2D) | self-configuring U-Net | Strongest published thin-structure baseline; needs ≥ 10 GB | Apache-2.0 | 24 GB GPU |
| 5 | DeepLabV3+ R50 | CNN, dilated | Control | MIT | planned |
| 6 | SegFormer-B2 | transformer | Best published aerial lane-marking result | **NVIDIA weights research/evaluation only: cannot go to Aurel** | research only |

**Not recommended:**
- YOLO-seg: AGPL licence and 1/8-resolution output.
- Mask2Former and OneFormer: non-commercial weights, and too heavy for one class.
- SegNeXt: only available through MMSegmentation, which is frozen.
- The SAM family: no semantic head. SAM 3 is at most a pseudo-labelling tool.
- Remote-sensing foundation models: trained on imagery far coarser than drone photos.

## Current best
<!-- Checkpoint path, experiment link, score on the GT test set. -->

## Inference settings
<!-- Tile size, overlap, threshold, post-processing. -->
