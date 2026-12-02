# Context: road-marking segmentation (VDZ)

Glossary only. Decisions and their reasons are in `docs/decisions.md`.

## Language

**Road marking (VDZ)**:
Paint applied to the road surface for traffic purposes. Includes lines, arrows, zebra crossings, painted **pictograms** and yellow paint on curbs. Faded markings count as long as they are visible. Only the paint counts, never the bare asphalt or a coloured surface around it. This is what the model segments.
_Avoid_: "line" (too narrow), "road sign" (signs are vertical)

**Pictogram**:
A painted symbol on the road (e.g. bicycle, wheelchair, BUS area with its lines and text). A kind of **road marking**. The source labels mark it with a rotated box that also takes in its delimiting lines and area, so the box is larger than the paint.

**Look-alike** (hard negative):
Something on the road that resembles a **road marking** but is not one: forensic spray marks, evidence markers, unpainted curbs.
_Avoid_: "false class"

**Place**:
All photos taken within 300 m of each other, on any date. The unit of the train/val/test split.

**Visit** (scene):
Photos of one **place** taken within 3 days: one accident documentation. A place can have several visits.

**Source dataset**:
The owner's original batches with all annotation levels. Never edited.
_Avoid_: "raw" when the curated dataset is meant

**Curated dataset**:
A copy containing only **road marking** (pictograms included), one folder per **visit**, grouped by split, in the batch layout the owner's annotation tool opens. Corrected and approved by the owner. The source of truth for road-marking labels.

**Working copy**:
Whatever is derived from the **curated dataset** for training, validation and testing (masks, tiles, warps). Created only after the owner approves the curated dataset, and can be regenerated from it at any time.

**Test split**:
Photos from places never seen in training or validation. Scored once per final model.

**Recipe**:
Everything about how a model is trained apart from its architecture: training length, learning rates, crop size and scale, augmentation, loss. Phase 1 used one shared recipe; the best-model phase tunes it per model.

**Finalist**:
One of the 2–3 models (a single model or an ensemble) chosen by the owner from the val leaderboard, the only ones scored on the **test split**.

## Relationships

- A **place** has one or more **visits**; all of them sit in the same split.
- A **pictogram** is a **road marking**; a **look-alike** never is.

## Flagged ambiguities

- "VDZ" vs the annotation class `road_marking`: resolved 2026-11-19. VDZ is the target and also covers pictograms (labelled separately) and yellow curb paint.
