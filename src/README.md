# src

Run with the project venv: `.venv\Scripts\python` (laptop and server both run Windows).
Training and evaluation scripts are run from inside `src/`.

| Script | What it does |
|---|---|
| `make_splits.py` | Place-based train/val/test split from EXIF GPS and date. GPS stays in memory only. Writes `data/splits/` |
| `audit_data.py` | Marking widths, sizes and counts per split. Writes `docs/data_audit.md` |
| `masks.py` | Rasterises the polygons into `data/masks/` (0 bg, 1 marking, 2 hard negative) and writes overlay checks |
| `scan_yellow_curb.py` | Finds `curb` polygons containing yellow paint, writing crops to `data/review/yellow_curb/` |
| `sam_pictograms.py` | SAM 3, prompted with each box, outlines the L2 `road_sign_pictogram` boxes (GPU, needs the gated `facebook/sam3` weights) |
| `refine_pictograms.py` | Drops duplicates of hand-drawn markings (IoU or coverage ≥ 0.7), keeps paint only, and turns red surface into ignore regions |
| `build_curated.py` | Builds the curated dataset `data/vdz/` (per split and visit, batch layout, one class) Never overwrites `data/vdz/` |
| `review_project.py` | `make`: one review project `data/vdz_review/` (all images with pictogram boxes). `merge`: puts its `road_marking` back into `data/vdz/` per image |
| `data.py` | Online training tiles, the augmentation pipeline (levels paper/d4/affine/photo/full), k crops per image. Train tiles are cropped from a decoded cache, `data/cache/decoded/` (memory-mapped .npy, rebuilt automatically). Opt-in copy-paste (`data.copy_paste` = probability per tile, default 0 = off): 1–3 marking / look-alike objects from train images (bank in `data/cache/objects/`) pasted onto grey, road-like pixels near the tile's own objects, before D4/Affine and the photometric chain |
| `models.py` | Model factory: smp + timm encoders (incl. DINOv3), plus the previous author's `SmallUNet`. Opt-in `model.drop_path` (default 0 = off): stochastic depth rate passed to timm as `drop_path_rate`, for `tu-` encoders only (ConvNeXt, DINOv3 ConvNeXt, DINOv3 ViT in DPT); other encoders raise an error |
| `metrics.py` | Losses (BCE+Dice, Skeleton Recall), sliding-window inference (+D4 TTA), metrics and summaries |
| `train.py` | Trains one config. Use `--smoke` for a 2-minute check. Writes `runs/<name>/`. Opt-in `train.wd_exclude_norm_bias` (default false): AdamW applies `train.wd` only to weight matrices/kernels, not to norm weights, biases, layer-scale gammas or ViT pos/cls/register tokens; encoder/decoder LR split unchanged |
| `evaluate.py` | Whole-image evaluation; threshold sweep on val only; test needs `--final`; `--pred-dir` for nnU-Net |
| `ensemble.py` | Evaluates the mean probability of several runs (same layout as `evaluate.py`; test needs `--final`) |
| `predict.py` | Runs a trained model on new, unlabelled images: full resolution, sliding window (model's eval tile/overlap), optional D4 TTA, val threshold. Writes `<stem>_mask.png` (original size, 255 = marking) and `<stem>_overlay.jpg`, without EXIF. `--list FILE --shard i/n --save-prob` for photo sets (probability maps in raw sensor orientation for Metashape) |
| `predict_ortho.py` | Runs a trained model on one large orthophoto block by block (8192 px blocks, 512 px margin, skips empty blocks). Writes prob/mask/overview PNG/JPG without georeferencing |
| `metashape_fuse_masks.py` | Runs inside Metashape Pro on a copy of one chunk: swaps every photo for its probability map and builds mosaic- and average-blended orthomosaics aligned with the reference ortho. Exports are GeoTIFF: convert, then delete them |
| `compare_ortho_routes.py` | Converts the fused exports to plain PNGs aligned with the ortho and draws overviews, agreement maps and full-resolution crops of the routes (direct vs fused) |
| `make_samples.py` | Visual examples (photo + prediction coloured correct/false/missed) on val, or `--split test --all` for an already scored model. Writes to git-ignored `outputs/` |
| `eval_prev_unet.py` | Scores the previous author's original `unet.pt` (4-class SmallUNet) on our split, as a reference only (it was probably trained on our test images) |
| `to_nnunet.py` | Exports to nnU-Net v2 raw format, keeping our split (server only, ~40 GB) |
| `preview_aug.py` | Renders augmented tiles with mask outlines for a visual check |
| `test_metrics.py` | Self-checks for the metrics and inference. Run after any change to `metrics.py` |

Server instructions and the experiment plan: [../docs/SERVER_SETUP.md](../docs/SERVER_SETUP.md).
