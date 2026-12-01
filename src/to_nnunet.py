"""Export our data to nnU-Net v2 raw format (2D natural images), keeping OUR split.

nnU-Net reads PNG, not JPEG, so images are re-encoded: about 40 GB for 1227 images. Run this on the server.
  python src/to_nnunet.py --out $nnUNet_raw --id 501
Then:
  nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
  cp splits_final.json $nnUNet_preprocessed/Dataset501_VDZ/      # written by this script: fold 0 = our train/val
  nnUNetv2_train 501 2d 0
  nnUNetv2_predict -i $nnUNet_raw/Dataset501_VDZ/imagesTs -o pred_test -d 501 -c 2d -f 0   # test: once, at the end
Labels: 0 background, 1 road_marking, 2 ignore (nnU-Net ignore label; our 255). Look-alikes are background.
"""
import argparse, json, sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import IGNORE, image_path, load_mask, read_split  # noqa: E402


def case_id(key):
    b, f = key.split("/")
    return f"{b}__{Path(f).stem}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="nnUNet_raw directory")
    ap.add_argument("--id", type=int, default=501)
    a = ap.parse_args()
    root = Path(a.out) / f"Dataset{a.id:03d}_VDZ"
    for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    splits = {s: read_split(s) for s in ("train", "val", "test")}
    for s, keys in splits.items():
        img_dir, lab_dir = ("imagesTs", "labelsTs") if s == "test" else ("imagesTr", "labelsTr")
        for i, key in enumerate(keys):
            cid = case_id(key)
            img = cv2.imread(str(image_path(key)), cv2.IMREAD_COLOR)
            cv2.imwrite(str(root / img_dir / f"{cid}_0000.png"), img)            # RGB in one file (NaturalImage2DIO)
            m = load_mask(key); lab = (m == 1).astype("uint8"); lab[m == IGNORE] = 2
            cv2.imwrite(str(root / lab_dir / f"{cid}.png"), lab)
            if i % 50 == 0:
                print(s, i, len(keys), flush=True)
    json.dump({"channel_names": {"0": "R", "1": "G", "2": "B"}, "labels": {"background": 0, "road_marking": 1, "ignore": 2},
               "numTraining": len(splits["train"]) + len(splits["val"]), "file_ending": ".png",
               "overwrite_image_reader_writer": "NaturalImage2DIO"}, open(root / "dataset.json", "w"), indent=2)
    json.dump([{"train": [case_id(k) for k in splits["train"]], "val": [case_id(k) for k in splits["val"]]}],
              open(root / "splits_final.json", "w"), indent=2)
    print("done", root)


if __name__ == "__main__":
    main()
