# Orchestrator brief: running the experiment plan

For the agent session that orchestrates the training. Read with
[../CLAUDE.md](../CLAUDE.md), [SERVER_SETUP.md](SERVER_SETUP.md) §3–4 and the
2026-12-01 entry in [decisions.md](decisions.md). Written 2026-12-01; no real
training run exists yet.

## Start here
1. Check `runs/` and the results table in `04_evaluation.md` to see what
   has already run, then continue the queue from there. Every run without
   `_smoke` in its name is real.
2. If `train.accum` isn't in `src/train.py` yet: start `a0` and `unet_r34`
   on GPUs 1 and 2 first, then do step 0 while they train.
3. Keep GPUs 1–3 busy. Never use GPU 0. Don't ask the owner about runtimes.
4. Update the progress log at the bottom of this file whenever a run
   starts or ends, so the next session can pick up.

## Ground rules (owner, 2026-12-01)
- **Run autonomously on val.** Don't ask about runtimes. The owner watches
  the server and stops you if something is wrong.
- **GPUs 1–3 only**, one run per GPU. GPU 0 stays free at all times.
- **Stop before test.** When phases 1–3 are done, show the owner the val
  leaderboard. The owner picks the 2–3 finals, and only then runs
  `evaluate.py --final`, once each.
- **Bar = soft goal.** We want the best model. Report the margin over `a0`
  (or how close we got).
- After each run: follow the CLAUDE.md work loop (results row, experiment
  README, commit and push).

## Facts found while planning
- The label issues in `docs/label_issues.md` were all fixed by the owner on
  11-19. `evaluate.py` still reports with and without those images.
- Defaults in `src/train.py`: 100 epochs × 4000 tiles (`data.tiles_per_epoch`),
  batch 16, 512 px tiles, val every 5 epochs on whole val images, bf16.
- The server has 64 CPUs. With 3 runs at once, give each run about 20
  `train.workers` (the config default is 8; JPEG decoding is the
  bottleneck).
- F: had 409 GB free, enough for the nnU-Net export (~40 GB).
- `train.py` writes `runs/<name>/` from the config's `name`. For seed 1,
  copy the config with `name: <name>_s1` and `train: {seed: 1}`.
- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` alongside `CUDA_VISIBLE_DEVICES`, so
  the GPU numbers match `nvidia-smi` and GPU 0 really stays free.

## Step 0: `train.accum` (needed before the large models)
Not implemented yet. In `src/train.py`:
- Add `"accum": 1` to the `train` defaults. `train.batch` stays the
  **effective** batch; each forward pass sees `batch // accum` tiles
  (`per_item = batch // accum // k`).
- Divide the loss by `accum`, and run `zero_grad` / `step` / `update` every
  `accum` micro-batches.
- The LR schedule counts optimizer steps: `steps_per_epoch = len(dl) // accum`.
  Drop the leftover micro-batches at the end of an epoch.
- Smoke-test with `accum: 2` (`--smoke` sets batch 2, so per item 1), and
  check that `accum: 1` behaves exactly as before. Commit.
- Apply it per config, once the peak VRAM at batch 16 is known (smoke
  numbers at batch 2: ViT-L 8.5 GB, ConvNeXt-L 5.6 GB → at batch 16 both
  likely exceed 24 GB; try `accum: 2`, or 4 for ViT-L).

`a0` and `unet_r34` don't need accum and can start before step 0 is done.

## Phase 1 queue (seed 0, cheap → expensive)
1. `a0_prev_smallunet_scratch` (bar)
2. `unet_r34`
3. `linknet_r34`
4. `unet_hrnet_w18`
5. `deeplabv3plus_r50`
6. `segformer_b2`
7. `unet_convnext_t_in22k`
8. `unet_dinov3_convnext_t`
9. `unetpp_effb5`
10. `segformer_b5`
11. `unet_dinov3_convnext_b`
12. `upernet_dinov3_convnext_b`
13. `dpt_dinov3_vit_b`
14. `unet_dinov3_convnext_l` (accum)
15. `dpt_dinov3_vit_l` (accum)

14–15 are **on hold** (owner, 12-02): they come back as one run only if the
tuned DINOv3 B model clearly gains over its phase-1 result. Seed 1 now
happens for the finals in the best-model phase (below), not for the
phase-1 top 3. a0 is done; it needs no second seed.

**nnU-Net v2 track:** a subagent installs it, exports with
`python src/to_nnunet.py --out <nnUNet_raw>` (commands in the script's
docstring, our train/val as fold 0), and trains 2D fold 0 when a GPU is
free. Score with `evaluate.py ../runs/nnunet --split val --pred-dir <val_pred>`.

## Best-model phase (replaces phases 2–3; owner Q&A 12-02, `docs/decisions.md`)
Goal: the best model, not the fairest comparison. Selection is unchanged
(val pooled IoU, thr chosen on val; test once for 2–3 finals).

**Short list** (confirmed by the results):
`unet_convnext_t_in22k`, `segformer_b2` (or `segformer_b5` if it beats
b2), `unetpp_effb5`, `upernet_dinov3_convnext_b` (the DINOv3 ConvNeXt
candidate: better than the U-Net head), `dpt_dinov3_vit_b` (if its
phase-1 result is reasonable). Everything else is dropped.

**Per model, in order** (each step keeps only the winner of the step
before):
1. **LR sweep** on a short schedule, grid from
   `docs/research/reports/Fine-tuning learning rates per encoder.md`.
2. **Crop and scale:** tile 512 vs 768–1024, scale 1.0 vs 0.5.
3. **Long run** with EMA weights, up to ~3× the phase-1 schedule.

**Then, on the best 1–2 tuned models:** copy-paste of look-alikes and
markings (new, to implement), `train.skel_weight: 1.0`, `data.k: 3`, TTA.
The paper→full augmentation ladder is dropped.

**Finals:** a second seed each; an ensemble of 2–3 models (+ TTA) as one
candidate next to the best single model. Gaps < 0.01 are ties. Tuned runs
go in a separate "best model" section of `docs/04_evaluation.md`; the
phase-1 table stays as is.

## Division of work
- **Orchestrator:** owns the GPU queue. Launches each run in the
  background, watches for it to finish, and starts the next run on that
  GPU.
- **Post-run subagent** (one per finished run):
  - `evaluate.py <run> --split val --sweep`
  - a row in `docs/04_evaluation.md`
  - `experiments/<name>/README.md` from `_TEMPLATE.md`
  - a finalist: copy to `models/<name>/` with its config and val summary
  - commit and push (code, docs, results only)
- **nnU-Net subagent:** the track above.
- **Subagents never** run test, edit labels or the split, or delete
  anything outside `runs/`.
- Keep [STATUS.md](STATUS.md) current, and log trade-offs in
  [decisions.md](decisions.md).

## Progress log
Newest last. One line per event: date, GPU, run, started/finished, val pooled IoU.
- 2026-12-01: brief written. Nothing launched; `train.accum` not implemented.
- 2026-12-01: configs get `train.workers: 20` (3 runs share 64 CPUs).
- 2026-12-01: GPU 1 `a0_prev_smallunet_scratch` started; GPU 2 `unet_r34` started; GPU 3 `linknet_r34` started. About 180 s/epoch, CPU-bound (GPU util ~0 %), so about 5 h per run.
- 2026-12-01: step 0 done: `train.accum` in `train.py`. Smoke with accum 2 gives 8 optimizer steps from 16 micro-batches, with the same LR schedule. Accum 1 matches the old code within run-to-run noise (old vs old differs more than old vs new).
- 2026-12-01: loader fix: decoded-image cache plus 1 OpenCV thread per worker (decisions.md 12-01), 391 → 42 ms per tile. The 3 runs were killed about 40 min in and restarted on the same GPUs.
- 2026-12-01: restarted runs: a0 about 20 s/epoch, unet_r34 and linknet_r34 66 s/epoch (was 180), GPU 53–99 %. Epoch 1 includes about 4 min of worker spawning. The nnU-Net subagent started (separate venv at F:\nnunet, export + preprocess only, no GPU).
- 2026-12-01: nnU-Net ready (subagent): venv, raw, preprocessed (82.7 GB) and results in F:\nnunet; commands in F:\nnunet\RUN.md. 2d plan: patch 1024×1536, batch 2. Fold 0 = our train/val (861/182). Val preds score with evaluate.py --pred-dir without conversion. Planned: nnUNetTrainer_250epochs, in the queue after unet_dinov3_convnext_t. 228 GB free on F:.
- 2026-12-01: GPU 1 a0_prev_smallunet_scratch finished: best val pooled IoU 0.5749 (thr 0.5, before the sweep). GPU 1 unet_hrnet_w18 started. Post-run subagent for a0 started. The results table now has thr, pooled IoU (with and without LI) and best-epoch columns.
- 2026-12-01: a0 post-run done (d0f59cb): val pooled IoU 0.5759 @ thr 0.60 (sweep flat 0.45–0.65), the bar. Note: val place 49 has no markings, so its IoU is 0 and it biases per-place means; rank by pooled IoU. a0's best epoch (65) looks like a spike: epoch 100 gave 0.55.
- 2026-12-01: GPU 3 linknet_r34 finished: best val pooled IoU 0.7490 @0.5. GPU 3 deeplabv3plus_r50 started.
- 2026-12-01: GPU 2 unet_r34 finished: best val pooled IoU 0.7555 @0.5. GPU 2 segformer_b2 started. One post-run subagent for both runs started.
- 2026-12-01: post-run unet_r34 + linknet_r34 done (a9c73d5): unet_r34 0.7566 @0.65 (+0.181), linknet_r34 0.7491 @0.45 (+0.173). Val curves wobble 0.02–0.05 between checks (linknet's best is a spike), so treat gaps under ~0.01 as ties until seed 1.
- 2026-12-02: GPU 3 deeplabv3plus_r50 finished: best val pooled IoU 0.7635 @0.5 (best so far). GPU 3 unet_convnext_t_in22k started. Post-run subagent for deeplab started.
- 2026-12-02: post-run deeplabv3plus_r50 done (0d2a734): 0.7675 @0.30 (+0.192), best so far; place 28 0.70 (vs 0.54 unet_r34). Caveat: IoU (img) skips empty images with no prediction (NaN), which favours precise models, so rank by pooled IoU only.
- 2026-12-02: GPU 2 segformer_b2 finished: best val pooled IoU 0.7828 @0.5 (best so far). GPU 2 unet_dinov3_convnext_t started (DINOv3 weights load OK).
- 2026-12-02: GPU 1 unet_hrnet_w18 finished: best val pooled IoU 0.7722 @0.5. GPU 1 nnU-Net 2d fold 0 (nnUNetTrainer_250epochs, --npz) started; log F:\nnunet\train_2d_f0_250.log. Post-run subagent for segformer_b2 + unet_hrnet_w18 started (evals on GPU 2).
- 2026-12-02: post-run segformer_b2 + unet_hrnet_w18 done (5d646bb): segformer_b2 0.7876 @0.25 (+0.212, best), unet_hrnet_w18 0.7740 @0.35. Ranking: segformer_b2 > hrnet > deeplab 0.7675 > unet_r34 0.7566 > linknet 0.7491 > a0 0.5759. Idea for phase 3: EMA or checkpoint averaging (segformer's best is a peak 0.022 above last).
- 2026-12-02: GPU 3 unet_convnext_t_in22k finished: best val pooled IoU 0.7857 @0.5. GPU 3 unetpp_effb5 started (accum 1; ~17 GB expected).
- 2026-12-02: GPU 2 unet_dinov3_convnext_t finished: best val pooled IoU 0.7296 @0.5, far below supervised convnext_t_in22k (0.7857), and behind from epoch 5. Checked: no bug (178/178 encoder tensors equal the timm DINOv3 weights; ImageNet mean/std as timm's pretrained_cfg). Queue kept as planned. GPU 2 segformer_b5 started. Post-run subagent for the ConvNeXt-T pair started.
- 2026-12-02: post-run ConvNeXt-T pair done (8dbff8d): unet_convnext_t_in22k 0.7883 @0.30 (level with segformer_b2 0.7876; stable plateau), unet_dinov3_convnext_t 0.7299 @0.45 (also fits train worse). The agent suggests an LR check for DINOv3 before ConvNeXt-B/L; not done (fixed phase 1 recipe, owner 12-01); to raise with the owner at the leaderboard review. segformer_b5 no epoch after ~1 h at 20.3 GB: suspected VRAM spill (WDDM) while a post-run eval shared GPU 2.
- 2026-12-02: segformer_b5 killed (no epoch after about 85 min, VRAM spill) and restarted with train.accum 2 (effective batch 16): peak 13.2 GB, training normally. Rule: run post-run evals only on a GPU whose training run uses about 14 GB or less (not GPU 3 while unetpp_effb5 holds 19.4 GB).
- 2026-12-02: GPU 1 nnU-Net 2d fold 0 (250 ep) finished; 182 val preds written. Post-run subagent started (runs/nnunet_2d_f0_250ep).
- 2026-12-02: VRAM probe on GPU 1 (bf16, 512 px, fwd+bwd+AdamW, peak GB at micro-batch 16/8): unet_dinov3_convnext_b 13.3/7.3, upernet_dinov3_convnext_b 15.6/8.4, dpt_dinov3_vit_b 13.4/7.5, unet_dinov3_convnext_l 19.8/11.3, dpt_dinov3_vit_l OOM/15.6. Set train.accum 2 for unet_dinov3_convnext_l and dpt_dinov3_vit_l; the B models stay at 1.
- 2026-12-02: GPU 1 unet_dinov3_convnext_b started.
- 2026-12-02: post-run nnU-Net done (289a0c7): val pooled IoU 0.5822 at argmax (+0.006 over a0; 0.15–0.21 below smp models). Recall 0.64 is the weak point (places 13, 28). Pipeline checked: matches nnU-Net's own per-case Dice. Still improving at epoch 250, but the gap is too big: no longer schedule (decision 12-02 condition not met). A threshold sweep from the npz is possible later.
- 2026-12-02: GPU 3 unetpp_effb5 finished (best in-train val 0.7780, peak 17.7 GB, ~130 s/epoch); post-run subagent started (eval on GPU 1). GPU 3 upernet_dinov3_convnext_b started (accum 1, probe 15.6 GB).
- 2026-12-02: post-run unetpp_effb5 done (fa63352): val pooled IoU 0.7811 @0.20 (flat 0.2–0.4; 3rd, tie with the top two within 0.01). Highest precision / lowest hard-neg FP so far; recall 0.83 is the weak point. Best epoch 100 and still creeping up: a candidate for the longer schedule in phase 3.
- 2026-12-02: GPU 1 unet_dinov3_convnext_b finished (in-train best 0.7238, below DINOv3 ConvNeXt-T 0.7299; peak 13.3 GB, ~103 s/epoch); post-run subagent started (eval on GPU 2). GPU 1 dpt_dinov3_vit_b started (accum 1, probe 13.4 GB).
- 2026-12-02: post-run unet_dinov3_convnext_b done (c2bb695): val pooled IoU 0.7239 @0.55 (flat 0.45–0.70); tie with DINOv3-T, 0.064 behind leaders. Most look-alike FP of phase 1 (0.0137), place 28 at 0.40. Train loss ends 0.16 vs 0.11 for supervised ConvNeXt-T: points at the recipe (encoder lr 3e-5), not capacity. Queue unchanged (fixed recipe); LR question goes to the owner.
- 2026-12-02: GPU 3 upernet_dinov3_convnext_b finished (in-train best 0.7521 at a single spike; last checks 0.72–0.74; peak 15.6 GB). Post-run subagent started (eval on GPU 3). Owner rejected the fixed recipe as a rule for the best model (12-02); new plan under discussion, so the L runs are on hold. GPU 3: DINOv3 LR check unet_dinov3_convnext_t_enclr1 (encoder_lr_mult 1.0) started.
- 2026-12-02: post-run upernet_dinov3_convnext_b done (c065876): val pooled IoU 0.7521 @0.50 from a single spike (epoch 45); settled level about 0.73 (last 4 checks). Best DINOv3 run so far; more precise than the U-Net head (look-alike FP 0.0058 vs 0.0137). Widest val wobble of phase 1 (0.61–0.74): argues for EMA/checkpoint averaging.
- 2026-12-02: best-model phase started (owner Q&A; decisions.md 12-02). LR research (docs/research/reports/Fine-tuning learning rates per encoder.md): DINOv3 wants a LOWER encoder LR (published fine-tunes of DINOv2-class ViTs use 3e-6–1e-5), not higher. enclr1 (encoder 3e-4) confirmed it: train loss rose to 0.71 by epoch 14, so it was stopped there. train.ema added (298bda9). LR-sweep configs in configs/lr_sweep/ (3 per short-list model, 30 epochs, EMA 0.999, val every 3; no per-run post-run agent, one summary per model). GPU 3 queue: DINOv3 ConvNeXt-T sweep (E 1e-5 / 3e-6 / frozen, head 1e-4), then SegFormer-B2 sweep. Copy-paste augmentation being implemented by a subagent.
- 2026-12-02: copy-paste augmentation in (292b610): data.copy_paste (off by default; bit-identical when off). Learned: never edit live src while runs start (Windows workers re-import data.py); code changes go through a worktree. For the owner: train mask batch_07/7FS4-5ZJ2.jpg is look-alike over the whole photo (probable annotation error).
- 2026-12-02: GPU 2 segformer_b5 finished: in-train best 0.7942 (new leader; plateau 0.79 over the last 4 checks). Post-run subagent started (eval on GPU 2). GPU 2 queue: ConvNeXt-T in22k sweep, then UNet++ EffB5 sweep. SegFormer LR is swept on B2 (3× cheaper) and carried over to B5.
- 2026-12-02: post-run segformer_b5 done (0a592a3): val pooled IoU 0.7950 @0.35 (flat 0.20–0.55); 1st, tie with ConvNeXt-T/B2 by the 0.01 rule, but the steadiest curve of phase 1 (settled ~0.79 vs B2 ~0.76). Lowest look-alike FP (0.0035); clDice below B2. B5 replaces B2 on the short list (LR still swept on B2).
- 2026-12-02: GPU 1 dpt_dinov3_vit_b finished: in-train best 0.8100 at epoch 100 (new leader, still rising; peak 13.4 GB, ~160 s/epoch). Post-run subagent started (eval on GPU 1). GPU 1 queue: DPT ViT-B LR sweep. Sweep so far: DINOv3 ConvNeXt-T with head 1e-4 / encoder 1e-5 peaks at 0.808 in 30 epochs (phase 1: 0.730), encoder 3e-6 0.787: the LR was the DINOv3 problem. Phase 1 is complete apart from the L runs on hold.
- 2026-12-02: post-run dpt_dinov3_vit_b done (24556c8): val pooled IoU 0.8100 @0.55 (flat 0.35–0.70): 1st, +0.015 over segformer_b5 (outside the tie band). Best P, R, F1, clDice and look-alike FP of phase 1; near the top at every place. Checks 75–100 all 0.802–0.810 and still rising: longer schedule + lower encoder LR are the obvious next steps. Note: IoU (place) skips place 49 as NaN when a model predicts nothing there; the row gives both numbers.
- 2026-12-03: LR sweep results (30 ep, EMA; best val in-train): DINOv3 ConvNeXt-T E1e-5 0.808 > E3e-6 0.787 > frozen 0.762 -> head 1e-4 / E 1e-5. DPT ViT-B E1e-5 0.807 ~ E3e-6 0.803 (steadier end), frozen running. SegFormer-B2 current (3e-4/3e-5) 0.778 > 6e-5 0.768 > 1.2e-4 0.705 -> keep. ConvNeXt-T in22k h1e-4/E5e-5 0.794 (peaks early, ends 0.76) > others 0.769 -> h1e-4/E5e-5. EffB5 current 0.772 > E1e-4 0.764, E3e-4 running. GPU 3: step 2 (crop/scale) for upernet_dinov3_convnext_b at the tuned DINOv3 LR: t512 (anchor), scale 0.5, tile 768 (accum 4), 30 ep each (configs/best/).
- 2026-12-03: DPT ViT-B sweep done: E3e-6 picked (last-4 mean ~0.800 vs 0.788 for E1e-5; peaks 0.803 / 0.807); frozen encoder 0.787, so DINOv3 features are strong as they come. GPU 1: DPT step 2 (scale 0.5, tile 768 with accum 4); anchor 512/1.0 is the E3e-6 sweep run.
- 2026-12-03: LR sweep complete. EffB5 E3e-4 0.753 -> keep current (3e-4/3e-5). ConvNeXt-T in22k h1e-4/E5e-5 kept (0.79 through mid-run; the late dip looks like val noise). GPU 2: step 2 for ConvNeXt-T in22k and EffB5 (scale 0.5, tile 768). SegFormer-B2 step 2 goes to whichever GPU frees first.
- 2026-12-03: step 2 UperNet DINOv3-B (tuned LR, 30 ep): t512 peak 0.811, scale 0.5 0.801, t768 0.822; all peak at epoch 6 and settle ~0.775–0.797. Pattern (also DINOv3-T sweep): val peaks just before train loss drops sharply (0.44->0.24, 0.49->0.19), then falls 0.02–0.03 = overfitting on 861 images. So the plan's 'long run up to 3x' is wrong for these models; regularisation comes first (drop path, wd 0.05 with norm/bias exclusion, copy-paste). Subagent adds drop path + wd exclusion (worktree). GPU 3: SegFormer-B2 step 2.
- 2026-12-03: DPT ViT-B step 2 done. t768 0.815 at epoch 30 and still rising (best at the last val), s05 0.800. Unlike UperNet-B, DPT does not overfit in 30 epochs, so its step 3 is a longer run at 768, not regularisation. Scale 0.5 hurts EffB5 (0.747 vs 0.772 at 512) and SegFormer-B2 (0.753 vs 0.778): 768 tiles are next for both. GPU 1 now runs `s3_upernet_dinov3_convnext_b_t768_reg`, then `_reg_cp`.
- 2026-12-03: SegFormer-B2 step 2: t768 peak 0.764 (epoch 6), s05 0.753; both below 512/1.0 (0.778). Same early-peak-then-overfit pattern. SegFormer stays at 512/1.0; B5 replaces B2 for the final run (with regularisation). GPU 3 now runs `s3_dpt_dinov3_vit_b_t768_e60`.
- 2026-12-03: step 2 complete. EffB5: t768 0.765, s05 0.747, so it stays at 512/1.0 (0.772). ConvNeXt-T in22k: t768 0.7996 beats 512 (0.794), so 768. Crop/scale picks: UperNet-B 768, DPT-B 768, ConvNeXt-T 768, EffB5 512, SegFormer 512. UperNet-B reg run (drop path 0.2, wd 0.05) at epoch 21: peak 0.816 at epoch 9, holds ~0.80 afterwards; the loss drop is delayed, not removed. Both L models come back because the tuned B models clearly gained: GPU 2 now runs `s3_dpt_dinov3_vit_l_t768` (DPT-B recipe, accum 8).
- 2026-12-03: UperNet-B regularisation: `reg` (drop path 0.2, wd 0.05) peak 0.816, ends 0.796; `reg_cp` (+ copy-paste 0.5) peak 0.823 at epoch 9 and holds 0.81–0.82 to the end (unregularised: falls to ~0.79). Copy-paste is the regulariser that works; it goes into every step 3 run. GPU 1 queue: UperNet-B reg_cp 12 epochs (cosine ends near the peak), SegFormer-B5 reg_cp (512), ConvNeXt-T 768 reg_cp.
- 2026-12-04: owner decision: no AI co-author trailer in commits. History rewritten (trailer removed from all 57 commits) and force-pushed; commit hashes cited in the docs updated to the new ones. Run outputs (configs, histories, val summaries, logs) are now committed with each progress update.
- 2026-12-04: step 3 results. DPT-B 768 60 ep: plateau 0.82 from epoch 36, peak 0.8228 (30 ep: 0.815). UperNet-B reg_cp 12 ep: 0.830 at the last epoch (30 ep: peak 0.823): a short cosine that ends near the peak beats stopping early. SegFormer-B5 reg_cp 30 ep: 0.789 (phase 1, 100 ep: 0.795), so SegFormer falls behind. DPT-L 768 (in progress): 0.838 at epoch 27, the best so far. GPU 3 now runs `s3_upernet_dinov3_convnext_l_t768_reg_cp_e12`.
- 2026-12-04: DPT-L 768 done: peak 0.8376 (epoch 27), last 0.8354. Leader. GPU 2 now runs `s3_dpt_dinov3_vit_l_t768_reg_cp` (copy-paste, drop path 0.2, wd 0.05).
- 2026-12-04: ConvNeXt-T 768 reg_cp: 0.806 (step 2: 0.800), small gain from copy-paste. UperNet ConvNeXt-L e12 at epoch 10: 0.829. GPU 1 queue: UperNet-B e12 + Skeleton Recall (skel_weight 1.0), then UperNet-B e12 seed 1 (seed noise sets the tie threshold).
- 2026-12-04: UperNet ConvNeXt-L e12: 0.829, no gain over B (0.830), so UperNet stays at B. GPU 3 queue: val evals (threshold sweep, plain and TTA) for the five leading runs (DPT-L, UperNet-B e12, UperNet-L e12, DPT-B e60, ConvNeXt-T reg_cp), then `s3_dpt_dinov3_vit_l_t768_seed1`.
- 2026-12-04: UperNet-B e12 + Skeleton Recall: 0.822 (vs 0.830): dropped. UperNet-B e12 seed 1: 0.831 (seed 0: 0.830), so seed noise is ~0.001–0.002 here. Val evals: DPT-L 0.8376 @0.5, sweep best 0.8389 @0.35, TTA 0.8396 @0.45; UperNet-B e12 0.8300, TTA 0.8331 @0.45. TTA adds ~0.002–0.003. DPT-L reg_cp lags (0.775 at epoch 12 vs 0.827 plain); checked again at epoch 18. New `src/ensemble.py` (mean of member probabilities, sweep, TTA, test only with --final). GPU 1: ensemble val evals (DPT-L + UperNet-B; + UperNet-B seed 1; + DPT-B e60).
- 2026-12-04: ensemble DPT-L + UperNet-B: 0.8429 (best thr 0.45), with TTA **0.8466** (thr 0.40): the leader. Single-model evals (best thr, plain / TTA): DPT-L 0.8389 / 0.8396; UperNet-B e12 0.8302 / 0.8331; UperNet-L e12 0.8297 / 0.8338; DPT-B e60 0.8228 / 0.8190 (TTA hurts here); ConvNeXt-T reg_cp 0.8067 / 0.8123. DPT-L reg_cp at epoch 27: 0.813, below plain DPT-L (0.838): copy-paste + drop path hurt DPT-L, so DPT-L stays on its plain recipe. Owner reviewed visual samples (`src/make_samples.py`, outputs/ git-ignored); tree-covered markings (val place with batch_12/7933d59d) are a known limit, labels stay as they are (effect on pooled IoU 0.0008).
- 2026-12-04: DPT-L reg_cp done: peak 0.813, last 0.799 (plain 0.838): rejected. GPU 2 now runs `s3_dpt_dinov3_vit_l_t768_e45` (plain recipe, 45 epochs, EMA 0.9995).
- 2026-12-04: 3-member ensembles score lower than DPT-L + UperNet-B (TTA, best thr): + UperNet-B seed 1 0.8433, + DPT-B e60 0.8442, vs 0.8466. The 2-member ensemble stays the leader. (Per-place mean swings 0.65–0.76 between ensembles because of the marking-free val place 49: IoU 0 with any false pixel, NaN without.) GPU 1: UperNet-B e12 at 1024 px.
- 2026-12-04: UperNet-B e12 at 1024 px: 0.823 (768: 0.830), so 768 stays. DPT-L seed 1 at epoch 21: 0.836 (seed 0 at 21: 0.827), on track. GPU 1: UperNet-B e12 with repeated augmentation k=4 (planned k=3; 4 keeps the effective batch at 16).
- 2026-12-04: UperNet-B e12 k=4: 0.829 (k=1: 0.830, seed 1: 0.831): no gain, k stays 1. The tuning list is now done (LR, crop/scale, length, regularisation, copy-paste, Skeleton Recall, k, TTA, L encoders). DPT-L seed 1 at epoch 27: 0.842 (seed 0 peak 0.838). GPU 1: val eval of UperNet-B seed 1; next, the seed-1 ensemble and a balanced 4-member ensemble once DPT-L seed 1 finishes.
- 2026-12-04: DPT-L seed 1 done: 0.8431 (seed 0: 0.8376), the best single model. UperNet-B seed 1 val eval: 0.8313, TTA 0.8344 (seed 0: 0.8302 / 0.8331). GPU 3: UperNet-B e12 seed 2.
- 2026-12-05: UperNet-B e12 seed 2: 0.8215 (seeds 0/1: 0.8300/0.8313). Correction: seed noise is up to ~0.01 for UperNet-B, not ~0.002 as said after two seeds; DPT-L seeds differ by 0.0055 (0.8376 / 0.8431). So gaps under ~0.01 between single runs are ties, as the owner's Q6 rule assumes; finalist claims rest on seed means. DPT-L seed 1 val eval: 0.8431, best thr 0.40 0.8439. GPU 3 kept free for evals.
- 2026-12-05: DPT-L 45 ep (EMA 0.9995): 0.8361, no gain over 30 ep (seeds 0.8376 / 0.8431): DPT-L stays at 30 ep. Seed-1 ensemble DPT-L s1 + UperNet-B s1, TTA: **0.8495** (thr 0.40); seed-0 pair 0.8466; mean of the two seeds 0.848. DPT-L alone with TTA: s0 0.8396, s1 0.8458 (mean 0.843). The ensemble beats DPT-L alone on both seeds (+0.007, +0.004). Balanced 4-member ensemble (both seeds of both) running on GPU 1. GPUs 2 and 3 free; tuning complete.
- 2026-12-05: balanced 4-member ensemble (DPT-L s0+s1 + UperNet-B s0+s1, TTA): 0.8493 (thr 0.40), level with the best pair (0.8495), above the pair seed mean (0.8481). Best-model phase documented (04_evaluation section, 47 experiment READMEs, STATUS). **Stopped before test: val leaderboard goes to the owner for the finalist choice.**
- 2026-12-06: owner delegated the finalist choice; finalists = 4-member ensemble (thr 0.40), DPT-L s1 (0.40), UperNet-B s1 (0.45), all TTA. **Test scored once each:** DPT-L s1 0.8841, ensemble 0.8703, UperNet-B s1 0.8446 (val 0.8458 / 0.8493 / 0.8344). The val order of the top two (a tie) flipped: UperNet members add false positives on test. Recommended: DPT-L s1. No tuning after test. Phase done.
- 2026-12-07: owner request: previous author's original `unet.pt` (found in a deleted app folder in the recycle bin, copied to runs/prev_author_unet_orig/) scored on test once as a reference (probably trained on our test images): val 0.6639 (thr 0.75), **test 0.6034** vs our DPT-L 0.8841. New `src/predict.py` for unlabelled images; DPT-L s1 run on the 29 OPJAK orthophotos (Inputs/OPJAK_aurel) -> outputs/opjak_aurel_dpt_vit_l_seed1/ (git-ignored).
- 2026-12-07: owner request: proper orthophoto test (site "Kandia", 35,766x17,107 px at 10 mm/px, Metashape project with 519 aligned photos; Inputs/ read-only and git-ignored). DPT-L s1, thr 0.40, D4 TTA, two routes: **direct** on the ortho (`src/predict_ortho.py`, 1,093 s inference on one GPU) vs **photos fused** (`src/predict.py --list --save-prob` on the 519 source photos, 18,353 GPU-s = 35.8 s/photo, then `src/metashape_fuse_masks.py` builds orthomosaics of the probability maps in a project copy: mosaic 492 s, average 423 s). Agreement IoU with direct: mosaic 0.889, average 0.883; mosaic contains 91% of the direct marking pixels, and 97% of its own pixels are also in direct. Visuals in outputs/kandia_ortho_vs_photos/ (git-ignored), numbers in runs/ortho_kandia/compare_routes.json. No ground truth yet: owner reviews subjectively, may annotate areas later.
