"""Render augmented training tiles with the mask outline, to check visually that markings survive augmentation.

  .venv/Scripts/python src/preview_aug.py --n 32 --aug full     -> runs/_preview/aug_full.jpg
"""
import argparse

import cv2
import numpy as np

from data import MEAN, STD, ROOT, TrainTiles, read_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--aug", default="full")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    ds = TrainTiles(read_split("train"), tile=a.tile, scale=a.scale, aug=a.aug, tiles_per_epoch=a.n, p_fg=0.8, seed=1)
    cells = []
    for i in range(a.n):
        it = ds[i]
        img = ((it["image"][0].numpy().transpose(1, 2, 0) * STD + MEAN) * 255).clip(0, 255).astype(np.uint8)
        m = it["mask"][0, 0].numpy().astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0), 2)
        cells.append(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))
    cols = 8
    rows = [np.hstack(cells[r:r + cols] + [np.zeros_like(cells[0])] * (cols - len(cells[r:r + cols]))) for r in range(0, len(cells), cols)]
    out = ROOT / "runs" / "_preview"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"aug_{a.aug}_s{a.scale}.jpg"), np.vstack(rows))
    print(out / f"aug_{a.aug}_s{a.scale}.jpg")


if __name__ == "__main__":
    main()
