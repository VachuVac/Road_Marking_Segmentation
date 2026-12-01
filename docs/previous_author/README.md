# Previous author's documentation

These are Markdown copies of the previous author's texts, all in Czech. The
text is unchanged; only headings were added. The originals are still in
`before_our_work/`. Our own review is [../00_previous_work_review.md](../00_previous_work_review.md).

> **Read [article_final.md](article_final.md) first.** It documents the final
> submitted paper (`8_FINAL.docx`). The two `article_*` Czech files are earlier
> drafts.

| File | What it is |
|---|---|
| [8_FINAL.docx](8_FINAL.docx) | **Final submitted paper** (English): "Comparison of Procedural and AI-Based Methods for Road Marking Detection in Orthophoto Images" |
| [article_final.md](article_final.md) | Our write-up of the paper: methods, protocol, results, and where it disagrees with the code |
| [figures/](figures/) | The paper's figures 1–7, as PNG |
| [article_current.md](article_current.md) | Conference article draft, latest version. Covers SAM 3, U-Net and clustering, and how to read the metrics |
| [article_v1_AI_V2.md](article_v1_AI_V2.md) | Earlier draft. Adds a SegEarth-OV3 section, where the clustering is implemented (`OPJAK_VZ3_APP`: `ColorCategoryStore.py`, `RoadDetector.py`, `vdz_skeleton.py`, `rm_shape_fitting.py`) and **references** |
| [test1-3_summary.md](test1-3_summary.md) | Results of test1–3. These measure agreement with the clustering output, not with ground truth |
| [test2_ground_truth_eval.md](test2_ground_truth_eval.md) | test2 compared with the manual reference (`OK1.dxf` hatches). The only real ground-truth evaluation |

The other docs in `before_our_work/old/AI_V2/` are `README.md`,
`FOCUSED_TRAINING.md`, `TRAINING_DATA_INVENTORY.md` and
`UNET_VDZ_BINARY_512_DATASET.md`. They are short how-to notes for running
things. Their content is summarised in the review.
