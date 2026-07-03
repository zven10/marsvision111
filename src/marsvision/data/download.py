"""Dataset download helpers.

Two supported sources (pick whichever you have credentials for):

1. Roboflow Universe — already in YOLO format (recommended, easiest).
   Get a free key at https://roboflow.com, then:
       set ROBOFLOW_API_KEY=xxxx          (Windows PowerShell: $env:ROBOFLOW_API_KEY="xxxx")
   Find a Mars crater project, copy its workspace/project/version, and run download_roboflow().

2. Kaggle — needs ~/.kaggle/kaggle.json (Account -> Create API Token).
   Example dataset slugs you can try:
       "sajidnitb/martianlunar-crater-detection-dataset"
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ..config import ROOT, _load_dotenv

RAW_DIR = ROOT / "data" / "raw"


def download_roboflow(workspace: str, project: str, version: int, fmt: str = "yolov11") -> Path:
    """Download a Roboflow dataset version into data/raw/ in YOLO format."""
    from roboflow import Roboflow

    _load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("Set ROBOFLOW_API_KEY in your environment first.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download(fmt, location=str(RAW_DIR / project))
    print(f"[download] Roboflow dataset saved to: {dataset.location}")
    return Path(dataset.location)


def download_kaggle(dataset_slug: str) -> Path:
    """Download & unzip a Kaggle dataset into data/raw/<dataset>."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / dataset_slug.split("/")[-1]
    # Uses the Kaggle CLI (installed via requirements). Requires kaggle.json credentials.
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(target), "--unzip"],
        check=True,
    )
    print(f"[download] Kaggle dataset saved to: {target}")
    return target


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download a Mars crater dataset.")
    sub = ap.add_subparsers(dest="source", required=True)

    rf = sub.add_parser("roboflow")
    rf.add_argument("--workspace", required=True)
    rf.add_argument("--project", required=True)
    rf.add_argument("--version", type=int, required=True)
    rf.add_argument("--fmt", default="yolov11")

    kg = sub.add_parser("kaggle")
    kg.add_argument("--slug", required=True)

    args = ap.parse_args()
    if args.source == "roboflow":
        download_roboflow(args.workspace, args.project, args.version, args.fmt)
    else:
        download_kaggle(args.slug)
