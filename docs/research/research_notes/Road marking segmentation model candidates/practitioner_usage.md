# Practitioner usage and competition wins for thin-structure / aerial binary segmentation

Scope: what winning teams and applied tools actually use for tasks resembling ours: binary segmentation of thin road markings in high-resolution drone tiles, about 1.2k images, 6 GB GPU now and maybe 24 GB later. U-Net and DINOv3 are already chosen. Researched 2026-11-18.

Source caveat: Kaggle discussion pages render client-side, so WebFetch only gets their titles. Where Kaggle write-ups are cited, the text comes from the `Abirate/all_write_ups` Hugging Face dataset. It is a verbatim scrape of the winners' own Kaggle posts, read through the HF datasets-server API. The scrape has no author field. Rank lists come from the Albumentations "adoption" pages, which link to the original Kaggle posts. One Japanese roundup (zenn.dev) is used for SenNet. It is a secondary source and is marked as such.

## Q1. What did top solutions use in thin-structure, aerial and binary segmentation competitions?

### Takeaway
In every competition where the winners' write-ups could be read (SpaceNet 3 roads, DeepGlobe roads, Airbus Ship, Understanding Clouds, SenNet+HOA), the winners used CNN encoder-decoders: U-Net, LinkNet, FPN or U-Net++-style decoders on ResNet34, EfficientNet-B1 to B5 or SE-ResNeXt encoders. They usually combined BCE with Dice or Lovász loss, used flip TTA and fold or model ensembles, and in thin-structure tasks added boundary or skeleton losses or post-processing. None of the winning write-ups I could read used a transformer as the main model, but most of these competitions ran from 2018 to 2020.

### Cited Findings

**SpaceNet 3 Roads (2017–18, aerial, thin roads, binary mask then graph)**
- Final ranking: 1st albu (0.6663), 2nd= cannab (0.6661), 3rd= pfr (0.666), 4th selim_sef (0.6567), 5th fbastani (0.6284) — [SpaceNetChallenge/RoadDetector README](https://github.com/SpaceNetChallenge/RoadDetector)
- albu (1st) used a U-Net-style network with a **ResNet34** encoder. The decoder is conv-ReLU-upsample-conv-ReLU blocks, with skip connections from every encoder stage. He also tried ResNet50 and InceptionV3 but kept ResNet34. Input was RGB only — [albu-solution write-up](https://github.com/SpaceNetChallenge/RoadDetector/tree/master/albu-solution)
- albu's loss was **0.8·BCE + 0.2·(1 − Dice)** with Adam. He trained on **512×512 crops at batch 11** with a step LR schedule (1e-4 → 2e-5 → 4e-6) over 4 folds. Inference ran on full padded 1344×1344 images, and the 4 folds were averaged. The write-up does not mention TTA — [albu-solution](https://github.com/SpaceNetChallenge/RoadDetector/tree/master/albu-solution)
- albu's post-processing for thin structures: threshold, remove objects and holes under 300 px, replicate borders before **skeletonize** to avoid tile-edge artefacts, convert to a graph with `sknw`, then prune or join short and collinear segments — [albu-solution](https://github.com/SpaceNetChallenge/RoadDetector/tree/master/albu-solution)

**DeepGlobe 2018 Road Extraction (CVPRW 2018, satellite, binary road masks)**
- The repo `zlckanata/DeepGlobe-Road-Extraction-Challenge` describes itself as the "1st place solution in DeepGlobe Road Extraction Challenge". The default model is **D-LinkNet34** with a pretrained encoder. The code is MIT-licensed but old (Python 2.7, PyTorch 0.2, CUDA 8) — [GitHub repo](https://github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge)
- The DeepGlobe challenge paper describes three competitions (segmentation, detection, classification) on satellite images. The abstract page gives no per-team details — [arXiv 1805.06561](https://arxiv.org/abs/1805.06561)

**Airbus Ship Detection (2018, aerial/satellite, small objects, many empty tiles)**
- 1st place (also the Algorithm Speed Prize): a classifier (SE-ResNet50 in the write-up, ResNet-18 at 224 px in the submitted kernel) gates empty images. A **modified LinkNet** does the segmentation, trained with **Lovász hinge (ELU+1)**. No TTA — [winner's Kaggle write-up via HF scrape](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=ship%20segmentation&length=10)
- 4th: U-Net variants carried over from TGS. **ResNet34** was the best single model. Dice-based loss gave better shapes and BCE-based loss gave more separable objects. 6th: ResNet34 or ResNet152 U-Net plus Mask R-CNN. 11th: 3× ResNet34 and 1× SE-ResNeXt50 U-Nets with scSE and hypercolumns, Lovász loss and flip TTA. 14th: fast.ai ResNet34 U-Net — [same scrape](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=ship%20segmentation&length=10)

**Understanding Clouds from Satellite Images (2019, satellite, large fuzzy masks)**
- 1st (code under the handle pudae): U-Net with a classification head, plus FPN or U-Net segmenters. Encoders were **resnet34, efficientnet-b1, resnext101_32x8d/32x16d_wsl**. Loss was **BCE×0.75 + Dice×0.25**, with 4-way flip TTA and classifier-gated seg models in the ensemble — [write-ups via HF scrape](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=Understanding%20Clouds%20from%20Satellite%20Images)
- 2nd: U-Net with **efficientnet-b1** and **seresnext50** from the `segmentation_models` library, focal loss. 4th: **EfficientNet-B4-FPN** and ResNet34-ASPP, BCE then **Symmetric Lovász**, flip TTA, RAdam. 5th: EfficientNet-B1 U-Net, EfficientNet-B3 FPN, BCE+Dice, flips and multi-scale. 6th: single **EfficientNet-B4** U-Net/FPN with pre-training on thresholded masks. 7th: EfficientNet-B5/B7-FPN, SE-ResNet101-FPN/LinkNet — [same](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=Understanding%20Clouds%20from%20Satellite%20Images)

**SenNet + HOA – Hacking the Human Vasculature in 3D (2023–24, thin vessels, binary)**
- Gold ranks: 1st Clevert, 3rd ForcewithMe, 4th Igor Krashenyi, 5th Ivan Panshin, 6th Volodymyr, 8th ynhuhu, 9th tereka, with links to each Kaggle post (1st = discussion/475522). There were 1,401 competitors in 1,149 teams — [Albumentations adoption page](https://albumentations.ai/adoption/competitions/kaggle/blood-vessel-segmentation/)
- Secondary summary of the winners' posts: 1st used **2.5D input (3–7 stacked slices as channels) into a U-Net with extra conv layers**. Its loss was a **Surface-Dice-style custom loss** (reported +0.148 private) plus 3D-rotation augmentation (private 0.682 → 0.835). 4th and 6th used **BoundaryLoss**. 3rd and 5th used pseudo-labelling. Many teams used multi-view (XY/ZY/XZ) TTA and rescaling to the training resolution — [zenn.dev roundup (secondary; Japanese)](https://zenn.dev/yume_neko/articles/5bc998cfd8cd05)
- The 13th-place repo also used 2.5D inputs (consecutive slices) — [Menno-Meijer/SenNet repo](https://github.imc.re/Menno-Meijer/SenNet_VasculatureSegmentation_Competition)

**Severstal Steel Defect (2019, thin scratches)**
- 1st place team "开冲！！！" (write-up at discussion/114254). Gold also went to 10th [ods.ai] Alexey Rozhkov, 12th [ods.ai] DIP and 14th GeSnow — [Albumentations adoption page](https://albumentations.ai/adoption/competitions/kaggle/severstal-steel-defect-detection/). I could not retrieve the 1st-place write-up text (see Gaps).

**Tooling used by winners**
- `segmentation_models.pytorch` (MIT) offers Unet, Unet++, MAnet, Linknet, FPN, PSPNet, PAN, DeepLabV3/V3+, **UPerNet, Segformer, DPT**, with "500+/800+" timm encoders (ResNet, EfficientNet, MobileOne, ConvNeXt, Swin, MiT). It says it is "widely used in image segmentation competitions" and keeps a HALLOFFAME list — [SMP README](https://github.com/qubvel-org/segmentation_models.pytorch)
- The Clouds 2nd-place team explicitly used the `segmentation_models` library — [HF scrape](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=Understanding%20Clouds%20from%20Satellite%20Images)

### Inferences
- The recurring winning recipe: **U-Net / LinkNet / FPN decoder + ResNet34 or EfficientNet-B1..B5 encoder + (BCE + Dice) or Lovász loss + flip TTA + fold ensemble**. ResNet34 keeps showing up as the "small but best" encoder (albu SpaceNet, Airbus 4th, 11th, 14th). That fits a 6 GB GPU.
- For thin structures in particular, winners added **topology or boundary-aware terms** (Surface Dice and boundary loss in SenNet, skeletonisation in SpaceNet) on top of a standard CNN rather than switching architectures.
- Airbus 1st and Clouds 1st both used a classifier head or gate against empty tiles. This matters for us because many 256–512 px tiles will contain no marking.

### Gaps
- Could not read the Severstal 1st-place, HuBMAP (2020/2021/2023) or crack-segmentation challenge write-ups. Kaggle renders client-side and the HF datasets-server search returned HTTP 500 for these queries. Their architectures are **not** reported here.
- Could not open the D-LinkNet CVPRW paper (403), so its winning IoU and the exact dilated-centre design are unverified here. Only "1st place" and "D-LinkNet34" are confirmed, from the authors' repo.
- The SenNet 1st-place details come from a secondary Japanese roundup, not the winner's post itself. The exact encoder of the 1st place is unknown.
- ISPRS Potsdam/Vaihingen leaderboard entries and SpaceNet 5 were not checked. No primary source was retrieved within the budget.

## Q2. DeepGlobe road extraction: D-LinkNet and its successors. What is the current reference for road and thin-line extraction from aerial imagery?

### Takeaway
D-LinkNet34 (a LinkNet with a ResNet34 encoder, MIT code) is the confirmed DeepGlobe 2018 winner, and LinkNet won Airbus Ship 2018. For aerial **lane and road marking** extraction, the only applied fine-tuning comparison I found ranks **SegFormer** clearly first among 12 MMSegmentation-style models. U-Net came close to last.

### Cited Findings
- D-LinkNet34: "1st place solution in DeepGlobe Road Extraction Challenge", pretrained encoder, MIT licence — [zlckanata repo](https://github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge)
- SpaceNet 3 winner: ResNet34 U-Net + skeleton/graph post-processing — [albu-solution](https://github.com/SpaceNetChallenge/RoadDetector/tree/master/albu-solution)
- *Advancements in Road Lane Mapping: Comparative Fine-Tuning Analysis…Aerial Imagery* (arXiv 2410.05717): the authors pre-trained on SkyScapes and fine-tuned on Waterloo Urban Scene. Waterloo results (mIoU / F1, all classes): **SegFormer 76.11 / 85.35**, SegNeXt 65.77 / 77.60, Twins 62.86 / 76.01, Swin 60.22 / 72.48, DeepLabV3+ 51.03 / 63.74, PSPNet 50.48, FastFCN 50.48, DeepLabV3 47.55, ANN 46.50, **U-Net 44.64 / 56.62**, FCN 44.40, MobileNetV3 34.94 — [arXiv 2410.05717](https://arxiv.org/html/2410.05717v2)
- Same paper: SkyScapes 12-class mIoU was highest for SegFormer (33.56%). Training ran on **one RTX 3080 (10 GB), batch size 2, ~20 epochs**, with AdamW for transformers and SGD for CNNs. Backbones were ResNet101 for the CNNs and Base size for the transformers. U-Net had no pretrained backbone listed — [arXiv 2410.05717](https://arxiv.org/html/2410.05717v2)
- AerialLaneNet (ICASSP 2024) is a two-stage method that predicts point-level results and then links vertices into lane instances. It was proposed with the AErial Lane (AEL) dataset — [arXiv 2312.13449](https://arxiv.org/abs/2312.13449v1)

### Inferences
- The lane-mapping study's U-Net appears to have **no pretrained encoder**, while the others used ResNet101 or Base-size backbones. Its weak U-Net result therefore says little against an SMP U-Net with an ImageNet encoder. It is still a credible, task-specific data point for **SegFormer (MiT)** on aerial markings, run on a 10 GB card.
- For drone road markings, the practical "reference" pair is a **LinkNet/U-Net with a ResNet34 encoder** (competition-proven on thin roads) plus **SegFormer** (best in the one aerial lane-marking fine-tune study).

### Gaps
- No primary 2023–2026 road-extraction leaderboard (e.g. DeepGlobe or Massachusetts SOTA by reproducible code) was retrieved. Successors such as CoANet and SGCN-style topology models are not verified here.
- The lane-mapping paper does not report lane-only IoU, the training crop size, or SegFormer's exact MiT variant beyond "Base".

## Q3. Which segmentation models do annotation and applied-tooling ecosystems offer for custom training?

### Takeaway
Of the tools checked, only Roboflow trains semantic-segmentation models end-to-end, and it offers one architecture: **RF-DETR** (Nano to 2XL). Commercial self-hosting of that model needs Roboflow's Enterprise add-on. CVAT and Label Studio offer SAM/SAM2/YOLO for **assisted labelling**, not for training segmentation models.

### Cited Findings
- Roboflow Train: for **semantic segmentation, RF-DETR is the only architecture named**, "available in Nano through 2XL", with one ImageNet checkpoint and Neural Architecture Search. It uses the Roboflow Platform Model License: "commercial self-hosting requires the Enterprise add-on". For instance segmentation, **RF-DETR Seg (Preview)** "offers the best accuracy" — [Roboflow docs](https://docs.roboflow.com/train/train/train-from-scratch)
- The open-source RF-DETR package trains detection, segmentation or keypoint models with one `model.train(dataset_dir=...)` call and accepts COCO or YOLO format — [rfdetr docs](https://rfdetr.roboflow.com/latest/learn/train/)
- Roboflow blog tutorials cover training Ultralytics YOLO11 and YOLO26 `-seg` instance segmentation on custom data. These are vendor tutorials, not docs — [Roboflow blog, YOLO26-seg](https://blog.roboflow.com/train-yolo26-instance-segmentation-custom-data/)
- Label Studio ML backend examples: `segment_anything_model`, `segment_anything_2_image` and `grounding_sam` are interactive-only with **no training**. `yolo` is pre-annotation only. No image-segmentation example supports training — [label-studio-ml-backend README](https://github.com/HumanSignal/label-studio-ml-backend)
- CVAT AI tools have three categories: interactors (point/box → mask), detectors (auto-labelling) and trackers (e.g. Segment Anything 2 Tracker). There is an "Add your own model" agent option. The page does not describe CVAT training models — [CVAT docs](https://docs.cvat.ai/docs/annotation/auto-annotation/ai-tools/)

### Inferences
- These tools are useful to us for **labelling speed** (SAM/SAM2 interactors in CVAT or Label Studio), not as a source of trainable architectures. Roboflow's one-click option, RF-DETR, comes with a licence restriction for commercial self-hosting and is not a thin-structure specialist.
- Instance-segmentation YOLO-seg and RF-DETR-Seg are a mismatch for thin, long, binary masks. Their mask heads output low-resolution masks (an inference from typical design; not verified in these docs).

### Gaps
- Did not retrieve Roboflow's full "Supported Models" table, so other trainable segmentation architectures in Roboflow are not confirmed or excluded. CVAT's AI models list page and Encord, V7 and Supervisely were not checked.

## Q4. Public road-marking and lane-marking drone or aerial datasets (licence, size, baselines)

### Takeaway
Two good aerial road-marking sources exist, and both carry restrictions: **SkyScapes** (12 marking classes, 13 cm GSD, **CC BY-NC-ND 3.0**) and **Waterloo Urban Scene** (12 cm, marking classes added in 2024, licence not found). AEL has aerial lane polylines from Google Maps. **UAVid** (CC BY-NC-SA 4.0) and **LoveDA** (CC BY-NC-SA 4.0, academic only) have no road-marking class. Roboflow Universe has small marking sets, mostly not drone imagery.

### Cited Findings
- **SkyScapes (DLR)**: 16 nadir RGB images of 5616×3744 px, ~13 cm GSD (~1000 m altitude), a 275 MB zip. 31 classes including **12 lane-marking types** (dash-line, long-line, crosswalk, stop-line, zebra zone, turn sign, plus sign, etc.). Benchmarks: SkyScapes-Dense (20), SkyScapes-Lane (13). Split 50/12.5/37.5%, with the test ground truth withheld. Image credit "DLR (**CC BY-NC-ND 3.0**)". Users should cite Azimi et al., ICCV 2019 — [DLR SkyScapes page](https://www.dlr.de/en/eoc/about-us/remote-sensing-technology-institute/photogrammetry-and-image-analysis/public-datasets/dlr-skyscapes)
- **Waterloo Urban Scene**: 205.8 km² at 12 cm/pixel. The 2024 authors added 14 classes including road and lane markings, crosswalks, vehicles and sidewalks. Licence not stated in the paper — [arXiv 2410.05717](https://arxiv.org/html/2410.05717v2)
- Per the search-result snippet, a 2025 ICA abstract lists 907 well-annotated, 775 roughly annotated and 23,172 unlabelled patches of 512×512 at 0.12 m — [ICA abstract 2025](https://ica-abs.copernicus.org/articles/10/104/2025/ica-abs-10-104-2025.pdf) (not opened directly)
- **AErial Lane (AEL)** (ICASSP 2024): ~80 km of road with polyline lane annotations. Images come from Google Maps, labelled in QGIS. Search snippets cite the authors' slides for 7,763 images, 11 regions and 150k+ lane lines, but the paper's table shows 7 regions. Code and data are said to be at github.com/Jiawei-Yao0812/AerialLaneNet — [arXiv 2312.13449](https://arxiv.org/abs/2312.13449v1). The GitHub URL returned **404** when fetched on 2026-11-18.
- **UAVid**: 42 sequences of 4K UAV video (20 train, 7 val, 15 test). 8 classes (building, road, car, tree, vegetation, human, moving car, clutter), with **no road-marking class**. **CC BY-NC-SA 4.0** — [uavid.nl](https://uavid.nl/)
- **LoveDA**: 5,987 images at 0.3 m with 7 land-cover classes including road. **CC BY-NC-SA 4.0, "academic purposes only"**, plus Google Earth terms. Hosted Codabench segmentation and UDA challenges — [LoveDA GitHub](https://github.com/Junjue-Wang/LoveDA)
- **Roboflow Universe** (from search listings; pages not opened): `road_marking_seg_data` (210 images, CC BY 4.0, instance seg), `road_segmentation 2` (14 classes incl. arrow-marking, crosswalk, dashed lines), `segmentation_road_lines`, `pavement-marking-segmentation`. None was confirmed as drone or top-down imagery — [Universe: road_marking_seg_data](https://universe.roboflow.com/train-auoqo/road_marking_seg_data), [road_segmentation 2](https://universe.roboflow.com/name-o0fb0/road_segmentation-2)

### Inferences
- **SkyScapes is the closest public match** (nadir, ~13 cm, zebra, stop-line and arrow classes). If all 12 marking classes are merged into one binary mask, it could pre-train or validate our models. CC BY-NC-ND 3.0 means **non-commercial only, and no distribution of derivatives**. Weights pre-trained on it are a legal grey area for commercial use. Its GSD (13 cm) is probably coarser than our low-altitude drone photos, so rescaling or augmentation is needed.
- UAVid and LoveDA have no markings and are non-commercial, so they add little.

### Gaps
- Waterloo Urban Scene licence and download location: not found.
- AEL licence: not confirmed (repo 404).
- No public drone dataset with **accident-scene** road markings was found.

## Q5. Most practical 4–6 setups besides U-Net and DINOv3, for a 6 GB GPU and ~1k images

### Takeaway
Ranked by real-world evidence and fit. All but #6 are available in SMP (MIT), so they can share one training script.

### Cited Findings (evidence base for the ranking)
- LinkNet/D-LinkNet34 won DeepGlobe roads and Airbus Ship — [D-LinkNet repo](https://github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge); [Airbus 1st write-up](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=ship%20segmentation&length=10)
- FPN + EfficientNet-B3/B4/B5 placed 4th–7th in Understanding Clouds — [Clouds write-ups](https://datasets-server.huggingface.co/search?dataset=Abirate/all_write_ups&config=default&split=train&query=Understanding%20Clouds%20from%20Satellite%20Images)
- SegFormer was best of 12 models for aerial lane marking (76.1 mIoU vs U-Net 44.6), on a 10 GB GPU at batch size 2 — [arXiv 2410.05717](https://arxiv.org/html/2410.05717v2)
- SMP provides Unet++, Linknet, FPN, UPerNet, Segformer and DPT with timm encoders (ConvNeXt, Swin, MiT, EfficientNet) — [SMP README](https://github.com/qubvel-org/segmentation_models.pytorch)
- Recipes that won: BCE+Dice (albu, Clouds 1st), Lovász (Airbus 1st, Clouds 4th), boundary or Surface-Dice losses for thin vessels (SenNet 1st, 4th, 6th), flip TTA, skeleton post-processing — sources above.

### Inferences (recommended candidates)
1. **U-Net++ (or FPN) + EfficientNet-B3/B4 (SMP)**. This is the Kaggle default family for binary masks from 2019 to 2020. B3/B4 at 512 px with mixed precision should fit 6 GB at a small batch (not measured).
2. **LinkNet / D-LinkNet34 (ResNet34 encoder)**. It won DeepGlobe roads and Airbus, is lightweight and fast, and its dilated centre suits long, thin, connected structures. Use the SMP `Linknet` or port D-LinkNet's centre block; the original code is PyTorch 0.2.
3. **SegFormer (MiT-B2, possibly B0/B1 for 6 GB)**. It is the strongest applied evidence specific to aerial road markings, ran on a 10 GB GPU, and is in SMP and HF Transformers. Its 1/4-resolution output may blur 1–3 px lines, so check thin-line recall.
4. **UPerNet + ConvNeXt-T (or Swin-T)**. This is the modern CNN/transformer hybrid from the ISPRS/LoveDA-style benchmarks, available in SMP and MMSeg. It is probably better kept for the 24 GB GPU.
5. **Any of 1–3 with thin-structure training tricks**, treated as a "setup" rather than a new architecture: BCE+Dice or Lovász, plus a boundary or clDice-type term (SenNet winners), a tile-emptiness classifier gate (Airbus and Clouds 1st), flip/rot90 TTA and fold averaging, and skeleton-based cleanup for lines (albu).
6. **Optional, only if Roboflow hosting is acceptable: RF-DETR (semantic segmentation)**. It is the easiest one-click fine-tune in a labelling tool, but commercial self-hosting needs Roboflow Enterprise and there is no thin-structure evidence for it.

### Gaps
- No VRAM measurements were found for these exact configurations at 512 px on 6 GB. The fit estimates are inferences.
- No head-to-head comparison on drone (<5 cm GSD) road markings was found. The closest is SkyScapes/Waterloo at 12–13 cm.
