# Request: OPJAK_VZ3_APP clustering code

**Status: for later.** The owner will ask Pavel Vrtal in person. Raise it
again if the code hasn't arrived.

## Why
- The clustering method scored best in the previous article (IoU 0.661 on
  the test2 orthophoto). We want it as a baseline on our test split.
- Its source is not in `before_our_work/` and not on the laptop; a search
  on 2026-12-01 found nothing.
- `before_our_work/photo_outputs/test*/…_info.txt` show it ran from
  `OP_JAK_MATLAB` on Pavel Vrtal's machine on 2026-08-28, for the test1–3
  orthophotos only. Those notes don't record the settings.
- Without the code there are no clustering results for our drone photos.

## The message (ready to send)

> **Subject:** OPJAK_VZ3_APP clustering code: comparison on the drone photos
>
> Hi,
>
> We're continuing the road-marking (VDZ) segmentation work and training
> new models on the individual drone photos. In the earlier article, the
> clustering method from OPJAK_VZ3_APP scored best (IoU 0.661 on the test
> orthophoto). We'd like to include it as a baseline and run it on our new
> held-out test set, so that all methods are compared on the same images
> against hand-checked labels. We mean the version you ran on 28 Aug 2026
> from `OP_JAK_MATLAB` for the test1–3 orthophotos.
>
> Could you send us the following?
>
> 1. **The code:** the OPJAK_VZ3_APP source, at least:
>    - `ColorCategoryStore.py`
>    - `RoadDetector.py`
>    - the "RM mask" scenario in `dictionaries/scenarios.json`
>    - whatever these depend on
>
>    If part of the pipeline is in `OP_JAK_MATLAB`, please send that too.
> 2. **The exact settings behind the article's result:**
>    - the colour samples and tolerances for the VDZ_bile and VDZ_zlute
>      categories (the saved category store or config file is ideal)
>    - the morphology steps and their parameters: hole filling, minimum
>      object size, erosion/dilation
>    - the DBSCAN parameters
> 3. **Were the settings fixed or adjusted per image?** If they were tuned
>    per image or per scene, please tell us how. We plan to use one fixed
>    setting for all test images, chosen on our validation set.
> 4. **How to run it on a folder of images without the GUI,** if that's
>    possible. We need **a binary mask per image** (a PNG at the original
>    size, where 1 = road marking), taken before skeletonisation, FIT2 or
>    DXF export. If the app is GUI-only, a short how-to is enough and we'll
>    script around it.
> 5. **The environment:** the Python version, the packages (a
>    `requirements.txt` if you have one), and the OS.
>
> We'll use it only for this academic comparison. We won't redistribute
> the code, and we'll cite the method as you prefer.
>
> Thanks!

**Items 2 and 3 matter most:**
- Without the original settings, our rerun isn't a fair reproduction of
  the 0.661 result.
- Without item 4, every test image has to be processed by hand in the GUI.

## When it arrives
1. Put the code outside `src/`, for example in `external/opjak/`, and
   don't commit it to git.
2. Write a mask per image for val and test, named like
   `to_nnunet.case_id`.
3. Score the masks with `evaluate.py --pred-dir`.
4. Choose the settings on val, and score test once with `--final`.
