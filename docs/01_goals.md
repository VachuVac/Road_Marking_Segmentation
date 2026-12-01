# Goals

## Problem
Produce a **binary pixel mask of horizontal road markings** (VDZ: lines,
dashed lines, arrows, zebra crossings, hatching) for each **drone photo** of
a traffic-accident site. The mask is the input to later geometry work
(skeletonisation and vectorisation into CAD/GIS). That later work is out of
scope here.

## Scope
- **In:**
  - segmenting road markings in the **individual drone images** in
    `data/raw/`, the photos orthophotos are assembled from
  - train, validation and test all come from these images
- **Out:**
  - orthophotos, including the previous paper's test2 roundabout, so our
    numbers are **not directly comparable** to the paper's IoU 0.661 /
    0.465 / 0.292
  - vectorisation
  - multi-class marking types
  - commercial use

## Success criteria (draft, to confirm with the owner)
- **Primary:** IoU on the **test split** (scored once), averaged over images
  and over places, compared with these baselines:
  - the previous author's scratch U-Net retrained on our split
  - a U-Net with a pretrained ResNet34 encoder
- **Secondary:**
  - line continuity (clDice / skeleton recall)
  - false positives on hard negatives (police spray paint, evidence markers)
  - runtime per image on the server
- **There is no numeric target** (owner, 2026-11-19). **The goal is to
  improve on the previous work**: beat the previous author's approach (a
  scratch U-Net, retrained on our clean split) and document why. The paper's
  figures can't be used as a target, because they come from a different
  domain.

## Constraints
- Academic research. Licences are not a selection criterion, but citations
  and attributions are required.
- Developed on the laptop (RTX 3060, 6 GB). Training happens on the
  Windows server (4× RTX A5000, 24 GB each), one run per GPU.
- Accident locations are sensitive. EXIF GPS is never written out.

## Open questions
- Is a numeric target IoU wanted, for a publication?
- Should the clustering method (OPJAK_VZ3_APP, not in this repo) be rerun on
  our test split as a comparison?
- Is per-marking-type reporting needed? It would require sub-class labels,
  which don't exist yet.
