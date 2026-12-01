# Running the experiments on the server (~60 GB VRAM)

## 0. Gates: closed 2026-11-30
- **Merge:** the pictogram review is merged into `data/vdz`, and
  `data/vdz_review/` is deleted.
- **Split:** kept as of 11-18 and **frozen**. See `docs/decisions.md`,
  2026-11-30.

## 1. Transfer: two zips (store mode, no compression)
| Zip | Contents | Size |
|---|---|---:|
| `AI_FINAL_current_work.zip` | the whole project **except** `.venv/` and `before_our_work/`. The `data/raw` images are included (source dataset backup) | ~28 GB |
| `AI_FINAL_previous_work.zip` | only `before_our_work/`: a backup of the previous author's work. Training never needs it | ~36 GB |

Each zip has a `.sha256` next to it. On the server:
```bash
sha256sum -c AI_FINAL_current_work.zip.sha256      # must print OK
7z x AI_FINAL_current_work.zip                     # creates AI_FINAL/ (or: unzip AI_FINAL_current_work.zip)
cd AI_FINAL
```
`.venv/` is never copied, because it's Windows-specific; §2 builds a new
one. Unpack the previous-work zip only if it's needed.

**On the server, after the environment (§2) is set up:**
```bash
find data/vdz -path '*/images/*' -type f | wc -l   # must be 1227
python src/test_metrics.py                         # must print 4x ok
python src/masks.py --workers 16                   # working copy -> data/masks; asserts every curated image is found
cd src && python train.py --config ../configs/unet_r34.yaml --smoke   # pipeline check, no checkpoint written
```
The mask values are 0 background, 1 road marking, 2 look-alike and 255
ignore (red surface in pictograms). 255 is excluded from the loss and the
metrics.

## 2. Environment
```bash
# Linux server; Python 3.12; pick the torch wheel matching the server's CUDA driver
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy opencv-python-headless "albumentations==2.0.8" segmentation-models-pytorch timm \
               transformers torchmetrics pillow pyyaml tqdm scikit-image
python src/test_metrics.py          # self-checks: must print 4x ok
```
`requirements.lock.txt` holds the exact versions from the Windows dev
laptop (torch 2.11.0+cu128, smp 0.6.0, timm 1.0.31, transformers 5.23.0,
albumentations 2.0.8). Match the versions; the platform wheels will differ.

**DINOv3 weights** come from the Hugging Face Hub through timm (e.g.
`timm/convnext_base.dinov3_lvd1689m`). If a download fails with 401/403,
accept the DINOv3 licence on the model page and run `hf auth login` (see
the smoke-test note in §5).

## 3. Commands
```bash
cd src
python train.py --config ../configs/unet_r34.yaml                     # one run -> runs/unet_r34/
python train.py --config ../configs/unet_r34.yaml --smoke             # 2-minute pipeline check
python evaluate.py ../runs/unet_r34 --split val --sweep               # pick the threshold on val
python evaluate.py ../runs/unet_r34 --split val --thr <best> --tta    # TTA ablation, still on val
python evaluate.py ../runs/<final> --split test --thr <best> --final  # TEST: once per final model, at the end
python preview_aug.py --n 32 --aug full                               # visual check of augmentation
```
Useful overrides: copy a config and change `train.seed`, `train.batch`,
`train.epochs`, `data.scale`, `data.k`, `data.aug` or `train.skel_weight`.
On the server, raise `train.workers` to the CPU count (decoding JPEGs is the
bottleneck) and `train.batch` until VRAM is used.

## 4. Experiment plan
All runs use the same split, recipe and selection rule (best val pooled
IoU; threshold chosen on val). **Test is scored only for the final 2–3
models.**

**Phase 1: architectures** (`data.aug: full`, 2 seeds each for the top
ones):
| Config | Role |
|---|---|
| `a0_prev_smallunet_scratch` | the previous author's approach on our clean split: **the bar to beat** |
| `unet_r34` | what pretraining alone adds |
| `unet_convnext_t_in22k` vs `unet_dinov3_convnext_t` | supervised vs DINOv3 weights, same architecture |
| `unet_dinov3_convnext_b`, `unet_dinov3_convnext_l`, `upernet_dinov3_convnext_b` | ranking #1 |
| `segformer_b2`, `segformer_b5` | #3 |
| `unetpp_effb5`, `linknet_r34` | #4, competition-proven |
| `dpt_dinov3_vit_b`, `dpt_dinov3_vit_l` | #5 |
| `unet_hrnet_w18`, `deeplabv3plus_r50` | #6, control |
| nnU-Net v2 (separate tool) | #2. Export with `python src/to_nnunet.py --out $nnUNet_raw` (~40 GB of PNGs, since nnU-Net can't read JPEG). The commands are in the script's docstring, which keeps our train/val split as fold 0. Score its predictions with the same metrics: `python evaluate.py ../runs/nnunet --split val --pred-dir <nnunet_val_pred>` |

**Phase 2: augmentation ablation on the best 1–2 models**, from the
augmentation report:
- `data.aug`: `paper` → `d4` → `affine` → `photo` → `full`, which are arms
  A0 to A4
- `train.plain_aug_last_frac: 0.1` (S4)
- `data.k: 3` (S5)
- test-time augmentation (T)

**Phase 3: recipe:**
- `train.skel_weight: 1.0` (Skeleton Recall)
- `data.scale: 0.5`, which gives more context. Markings are a median 28 px
  wide, so they stay at about 14 px.
- longer schedules

**Report, per run:** IoU / P / R / F1 / clDice per image, per place and
pooled, plus FP on hard negatives and on images without markings. Report
each **with and without** the label-issue images (`evaluate.py` does both).

## 5. Laptop smoke-test results (RTX 3060 6 GB, batch 2, 512 px, bf16), 2026-11-19
Each passing run did 2 tiny epochs and validated on 2 whole val images. The
IoU values are meaningless at this length; the runs only show that the
pipeline works.

| Config | Params | Peak VRAM (batch 2) | Status |
|---|---:|---:|---|
| `a0_prev_smallunet_scratch` | 7.8 M | 0.32 GB | ✅ |
| `unet_r34` | 24.4 M | 0.83 GB | ✅ |
| `unet_convnext_t_in22k` | 31.9 M | 1.45 GB | ✅ |
| `unet_dinov3_convnext_t` | 31.9 M | 1.45 GB | ✅ DINOv3 weights downloaded with no licence gate |
| `unet_dinov3_convnext_b` | 92.7 M | 3.09 GB | ✅ |
| `segformer_b2` | 24.7 M | 1.84 GB | ✅ |
| `linknet_r34` | 21.8 M | 0.75 GB | ✅ |
| `deeplabv3plus_r50` | 26.7 M | 1.17 GB | ✅ |
| `unetpp_effb5` | 31.9 M | 2.73 GB | ✅ |
| `unet_hrnet_w18` | 16.1 M | 1.16 GB | ✅ |
| `upernet_dinov3_convnext_b` | 97.7 M | 3.45 GB | ✅ |
| `dpt_dinov3_vit_b` | 120.9 M | 3.54 GB | ✅ |
| `segformer_b5` | 82.0 M | 4.43 GB | ✅ |
| `unet_dinov3_convnext_l` | 203.3 M | 5.61 GB | ✅ at the laptop's limit |
| `dpt_dinov3_vit_l` | 342.7 M | **8.54 GB** | ✅ epoch 1 trained and validated, then stopped. It doesn't fit 6 GB (it spills into system RAM, very slow), so it's **server only** |

**All 15 configs run end to end** (2026-11-19). Smoke runs no longer save
checkpoints.
