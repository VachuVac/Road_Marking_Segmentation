# Running the experiments on the server

**The server** (set up 2026-12-01): Windows, project at `F:\AI_FINAL`
(local disk), **4× RTX A5000 with 24 GB each**, CUDA driver 12.8.
- **GPU 0 drives the desktop.** Train on GPUs 1–3, one run per GPU, by
  setting `set CUDA_VISIBLE_DEVICES=<n>` in the prompt before each run.
- Every config fits on one card.
- Code syncs through the private GitHub repo `VachuVac/AI_FINAL`. Data,
  checkpoints and previous work are never in git (`.gitignore`).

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

**Done 2026-12-01:**
- Both zips verified (SHA-256 OK).
- The current-work zip was unpacked: 1227 images.
- The previous-work zip is kept as the backup.
- The repo was connected with `git init`, `git fetch`, `git reset
  origin/main` and `git checkout -- .`, which leaves the untracked data in
  place.

The mask values are 0 background, 1 road marking, 2 look-alike and 255
ignore (red surface in pictograms). 255 is excluded from the loss and the
metrics.

## 2. Environment: `setup_server.bat` (done 2026-12-01, all 7 steps pass)
Run `setup_server.bat` from a plain prompt, after `conda deactivate`. It
does this:
1. Installs `uv`.
2. Creates `.venv` on **uv's own Python 3.12**. Never build it on
   Anaconda's Python: its old MSVC runtime DLLs make torch fail with
   `WinError 1114` on `c10.dll`.
3. Installs `requirements.lock.txt`, the exact versions from the laptop
   (also Windows): torch 2.11.0+cu128, smp 0.6.0, timm 1.0.31,
   transformers 5.23.0, albumentations 2.0.8.
4. Checks the GPUs.
5. Runs `test_metrics.py`, which must print 4× ok.
6. Builds the masks with `masks.py`: 1227, with 548 987 406 marking px.
7. Runs a smoke training on GPU 1 (peak 0.83 GB).

The script is safe to rerun.

- **Using the environment:** in cmd, run `.venv\Scripts\activate`, or call
  `..\.venv\Scripts\python` directly from `src\`.
- **Hugging Face:** the server is logged in as the owner's account (`hf
  auth whoami`), which also covers gated models (DINOv3, SAM 3). If
  downloads fail with 401, even for public weights, the stored token has
  expired. Create a new **Read** token on huggingface.co (a Fine-grained
  one also needs read access to public gated repos), then run
  `F:\AI_FINAL\.venv\Scripts\hf.exe auth login --force` in a normal
  terminal. Answer **n** to "add as git credential". `.venv` is a uv venv,
  not a conda env, so no activation is needed with the full path.
  The token was last replaced on 2026-12-01 (Read token `AI_FINAL`).
- **The symlink warning** from `huggingface_hub` is harmless (Windows
  without Developer Mode).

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
bottleneck) and `train.batch` until VRAM is used. Running 3 runs at once
(GPUs 1–3) shares the CPUs, so divide the workers between them. Every
command here is shown with `python`, which assumes `.venv` is activated.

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
