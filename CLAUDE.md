# AI_FINAL: road marking (VDZ) segmentation

**Goal:** train, and test once, the best binary road-marking segmentation
model for individual drone photos of accident sites.
- **The bar:** beat the previous author's approach retrained on our split
  (`configs/a0_prev_smallunet_scratch.yaml`). There is no numeric target.
- **Deliverable:** scripts and trained models, not a tool and not a paper.
- **Owner:** the human you work with decides labels, the split and anything
  destructive.

**Vocabulary:** `CONTEXT.md` defines the **source dataset**, the **curated
dataset**, the **working copy**, **place**, **visit**, **look-alike** and
**ignore**. Use these words in code, logs and docs.

## Gates: check these before any training
These are in `docs/SERVER_SETUP.md` §0.
- **Merge done:** `data/vdz/merge_log.csv` exists, and `data/vdz_review/`
  is gone.
- **Split frozen:** recorded in `docs/decisions.md` (2026-11-30).

If either is open, stop and ask the owner.

## Guardrails
- **Labels:** the curated dataset `data/vdz/` holds the owner's approved
  labels. They change only through the owner's annotation tool and
  `src/review_project.py merge`.
- **Read-only:** `data/raw/` and `before_our_work/`.
- **The split is frozen** (owner decision, 2026-11-30, in
  `docs/decisions.md`). Leave `src/make_splits.py` unused.
- **Test once.** Tune everything (epochs, threshold, TTA, recipe) on val.
  Score test only for the final 2–3 models, with `evaluate.py --final`,
  once each.
- **GPS privacy:** EXIF GPS and dates mark accident locations. They stay in
  memory and never reach a file, log or message.
- **Ask first** before deleting anything outside `runs/`.

## Work loop
The procedure is `docs/SERVER_SETUP.md`: setup in §1–2, commands in §3, the
experiment plan (phases 1–3) in §4.

After each run:
1. `runs/<name>/` holds its outputs.
2. Add a row to the results table in `docs/04_evaluation.md`.
3. Add `experiments/<name>/README.md`, based on `experiments/_TEMPLATE.md`.
4. Copy the checkpoints of final models to `models/<name>/`, with the config
   and the val summary.

Record a decision that involved a trade-off in `docs/decisions.md` (newest
first), and keep `docs/STATUS.md` current.

## Gotchas
- **The server runs Windows.** Use cmd or PowerShell syntax, not bash. The
  project is at `F:\AI_FINAL`.
- **GPUs:** the server has 4× A5000 with 24 GB each. GPU 0 drives the
  desktop, so train on GPUs 1–3 with `CUDA_VISIBLE_DEVICES`, one run per
  GPU.
- **Rebuilding `.venv`:** use `setup_server.bat`, never Anaconda's Python.
- **Git:** commit code, docs and run results (the `.gitignore` keeps out
  data, weights and images), and push them to the private repo. Never
  commit data or anything with GPS. No `Co-Authored-By` trailer or other
  AI attribution in commit messages (owner decision, 2026-12-04).
- **Image keys** are `<batch>/<file>` everywhere (splits, masks, CSVs). The
  batch is the source batch; images are looked up in `data/vdz` by file name
  (`data.image_path`).
- **Mask values:** 0 background, 1 road marking, 2 look-alike, 255 ignore
  (red surface inside pictograms). 255 is excluded from the loss and the
  metrics.
- **After any label change,** rerun `python src/masks.py`. The sampling
  cache rebuilds itself.
- **`--smoke`** writes no checkpoint. `train.workers` defaults to 8, so raise
  it to the CPU count.
- **DINOv3 weights:** a 401/403 on download means `hf auth login` with an
  account that has accepted the licence.
- **`dpt_dinov3_vit_l`** needs more than 8.5 GB of VRAM even at batch 2.
- **smp warning** "encoder_weights should be set to True" for `tu-`
  encoders is harmless: the weights come from the tag in the encoder name.

## Where to look
- **Running the experiments (orchestrator):** start with
  `docs/ORCHESTRATION.md`. It holds the owner's rules for the run, the
  queue, and what's done and not done.
- **Why things are the way they are:** `docs/decisions.md`
- **Current state and open items:** `docs/STATUS.md`
- **Data facts:** `docs/02_data.md` and `docs/data_audit.md`. The audit
  predates the pictogram outlines.
- **Model ranking and research:** `docs/03_models.md` and `docs/research/reports/`
- **Scripts:** `src/README.md`
- **Previous work:** `docs/00_previous_work_review.md` and
  `docs/previous_author/article_final.md`
