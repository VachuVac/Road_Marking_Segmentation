# Suspected label issues: for the owner / annotators to check

## ☑ Owner's checklist: done 2026-11-19
All items were re-checked by the owner and are now correct. Yellow curb paint
was re-annotated as `road_marking` (batches 04, 23). Re-annotated batches: 04, 09,
10, 16, 23, 24, 25, 30.

**Policy answer:** pictograms are labelled separately (L2 `road_sign_pictogram`,
rotated boxes). They count as road marking; outlines come from SAM 3 (see
`docs/decisions.md`, 2026-11-19).

The owner will check these personally. Tick each one when done and note the
outcome (re-annotated / correct as is).

- [x] train `batch_24/a094ef76-EFB9-FYDP.jpg`: dashed lines and arrows
- [x] train `batch_30/GU43-MQ89.jpg`: zebra crossing and edge lines
- [x] train `batch_09/6a7ee116-8F5Y-BYSM.jpg`: zebra, dashed line, yellow bumps
- [x] **val** `batch_10/8f62cb54-9GTY-EHXS.jpg`: dashed centre line
- [x] **val** `batch_24/5d0940e2-ELKL-73JJ.jpg`: dashed centre line
- [x] **test** `batch_30/GVJS-4WKS.jpg`: solid white line (night)
- [x] **Yellow curb paint:** look at it and decide whether it is VDZ:
  - [x] train `batch_04/b577b1f6-4J3B-MCNP.jpg`
  - [x] train `batch_23/c4565e57-DXNU-87EV.jpg`
- [x] Unsure, optional: train `batch_08/7YW2-JBR9.jpg`, `batch_12/c98da06d-34ST-Z4TL.jpg`, `batch_25/d5971ce4-ERDV-2RUZ.jpg`; val (place 28) `batch_09/f423d85b-8NV4-8LY6.jpg`, `batch_15/17b1f567-3834-YQKX.jpg`, `batch_16/431c553c-A5ZU-ZGBH.jpg`, `batch_16/5a394eab-ABEB-TC9P.jpg`, `batch_24/9323eaba-EG9E-EZ84.jpg`

- [x] **Policy question:** cycle-lane **symbols** (bicycle, chevrons) seem
      unannotated where the cycle-lane dashes are annotated. Seen in an
      augmentation preview, 11-19. Should painted symbols and arrows always
      be `road_marking`?

**After re-annotating:**
1. Replace the changed `level3.json` files in `data/raw/`.
2. Rerun `python src/make_splits.py`. The `has_marking` flags change, so the
   balance may shift slightly.
3. Rerun `python src/audit_data.py`.
4. Rerun `src/masks.py`.

Details below.

Found on 2026-11-18 by looking at thumbnails of all **211 images with no
`road_marking` annotation**. The contact sheets were generated temporarily,
and the indices below refer to that order. The **visible markings look
unannotated** in these images. Only the no-marking images were checked;
images that do have annotations may also have missing markings, and those
were not reviewed.

## Clearly visible, unannotated markings
| Split | Image | Place | What is visible |
|---|---|---:|---|
| train | `batch_24/a094ef76-EFB9-FYDP.jpg` | 14 | dashed lane lines and arrows at a junction |
| train | `batch_30/GU43-MQ89.jpg` | 30 | zebra crossing, white edge lines (plus a red-painted crossing area) |
| train | `batch_09/6a7ee116-8F5Y-BYSM.jpg` | 10 | zebra crossing, dashed line, yellow speed-bump markings |
| **val** | `batch_10/8f62cb54-9GTY-EHXS.jpg` | 40 | dashed centre line |
| **val** | `batch_24/5d0940e2-ELKL-73JJ.jpg` | 40 | dashed centre line |
| **test** | `batch_30/GVJS-4WKS.jpg` | 26 | solid white line across the road (night) |

## Unsure (thin edge lines, or yellow curb paint, that may or may not count as VDZ)
| Split | Image | Place | Note |
|---|---|---:|---|
| train | `batch_08/7YW2-JBR9.jpg`, `batch_12/c98da06d-34ST-Z4TL.jpg` | 78 | thin white line segments in a yard |
| train | `batch_04/b577b1f6-4J3B-MCNP.jpg`, `batch_23/c4565e57-DXNU-87EV.jpg` | 10 | **yellow line painted on the curb**. Is curb paint VDZ under our definition? |
| train | `batch_25/d5971ce4-ERDV-2RUZ.jpg` | 22 | possible white edge line |
| val | `batch_09/f423d85b-8NV4-8LY6.jpg`, `batch_15/17b1f567-3834-YQKX.jpg`, `batch_16/431c553c-A5ZU-ZGBH.jpg`, `batch_16/5a394eab-ABEB-TC9P.jpg`, `batch_24/9323eaba-EG9E-EZ84.jpg` | 28 | highway with possible edge lines at the image border |

## Confirmed correct (no VDZ)
Green or orange **police spray lines** on a test track (spray_mark is
correctly not VDZ), night scenes in fields, railway tracks, roofs, unmarked
rural roads, and a skid pad with tyre marks.

## Effect and recommendation
- **Val and test:** a missing label turns a correct prediction into a "false
  positive", which **lowers the measured precision and IoU**. That affects 3
  certain images (2 val, 1 test), plus up to 5 more val images (place 28).
  **Fix these before any final evaluation.**
- **Train:** a missing label teaches the model to ignore real markings. It's
  minor at 3–9 images out of 861, but worth fixing.
- **Decision for the owner:** does yellow curb paint count as road marking
  (VDZ)?
- Until this is fixed, the evaluation code can **report results with and
  without these images** (`--exclude-list docs/label_issues.md`).

## Yellow curb paint scan (2026-11-19)
`src/scan_yellow_curb.py` checked every L3 `curb` polygon for yellow pixels:
2 887 curbs in 674 images; 261 candidates (≥ 10 % yellow) in 146 images;
crops in `data/review/yellow_curb/`. All 106 candidates with ≥ 25 % yellow
were looked at. Almost all are false hits: sodium street light at night, dry
grass, red-brown paving, or yellow lines in the road (already
`road_marking`). **Yellow curb paint is rare.**

- [ ] Possible painted curb (dashed, at night, the same spot photographed
      twice): `batch_18/c0407750-B554-BRCP.jpg` (curb ann 544) and
      `batch_05/c2b73c00-5PTC-E368.jpg` (curb ann 1283). The owner should
      look at these during the pictogram check.
