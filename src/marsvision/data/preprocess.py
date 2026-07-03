"""Preprocess raw datasets into the canonical YOLO layout under data/processed/.

Target layout (what configs/data.yaml expects):

    data/processed/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt    # YOLO: class cx cy w h (all normalised 0..1)

Two common starting points are handled:

A. Already-YOLO (e.g. Roboflow export): just copy/symlink into place.
B. CSV catalogues (e.g. Robbins, or x,y,radius CSVs): convert to YOLO txt.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from ..config import ROOT

PROCESSED = ROOT / "data" / "processed"


# ----------------------------------------------------------------------------
# A. Reorganise an already-YOLO dataset (Roboflow/Kaggle YOLO export)
# ----------------------------------------------------------------------------
def ingest_yolo_export(src: Path) -> None:
    """Copy a Roboflow-style YOLO export (train/valid/test) into data/processed/."""
    src = Path(src)
    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}

    for src_split, dst_split in split_map.items():
        img_src = src / src_split / "images"
        lbl_src = src / src_split / "labels"
        if not img_src.exists():
            continue
        img_dst = PROCESSED / "images" / dst_split
        lbl_dst = PROCESSED / "labels" / dst_split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        for f in tqdm(list(img_src.iterdir()), desc=f"images/{dst_split}"):
            shutil.copy2(f, img_dst / f.name)
        if lbl_src.exists():
            for f in lbl_src.iterdir():
                shutil.copy2(f, lbl_dst / f.name)
    print(f"[preprocess] YOLO export ingested into {PROCESSED}")


# ----------------------------------------------------------------------------
# B. Convert a CSV catalogue of craters -> YOLO labels
# ----------------------------------------------------------------------------
def bbox_from_circle(cx: float, cy: float, r: float, W: int, H: int) -> tuple[float, float, float, float]:
    """Convert a crater circle (centre + radius, pixels) to a normalised YOLO box."""
    w = h = 2 * r
    # YOLO wants centre coords and size, all divided by image dimensions.
    return cx / W, cy / H, w / W, h / H


def csv_to_yolo(
    images_dir: Path,
    annotations_csv: Path,
    split: str = "train",
    cols=("image", "x", "y", "radius"),
) -> None:
    """Convert a per-crater CSV (image, x, y, radius in pixels) into YOLO label files.

    One output .txt per image; lines look like:  0 cx cy w h
    """
    images_dir = Path(images_dir)
    df = pd.read_csv(annotations_csv)
    img_col, x_col, y_col, r_col = cols

    img_dst = PROCESSED / "images" / split
    lbl_dst = PROCESSED / "labels" / split
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    for image_name, group in tqdm(df.groupby(img_col), desc=f"csv->yolo/{split}"):
        img_path = images_dir / str(image_name)
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        lines = []
        for _, row in group.iterrows():
            cx, cy, w, h = bbox_from_circle(row[x_col], row[y_col], row[r_col], W, H)
            # Skip degenerate / out-of-bounds boxes.
            if 0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1:
                lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        shutil.copy2(img_path, img_dst / img_path.name)
        (lbl_dst / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"[preprocess] CSV converted -> {lbl_dst}")
