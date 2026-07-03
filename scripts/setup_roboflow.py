"""One-shot Roboflow setup: download a Mars crater dataset and make it train-ready.

Usage
-----
    # 1. Get a free key at https://app.roboflow.com/settings/api
    # 2. Put it in your environment (or in a .env file — see .env.example):
    #       $env:ROBOFLOW_API_KEY = "rf_xxx"        (PowerShell)
    # 3. Run (defaults to the lincoln-zhou/mars-lunar-crater dataset):
    #       python scripts/setup_roboflow.py
    #    ...or pick another project:
    #       python scripts/setup_roboflow.py --workspace WS --project PROJ --version N

This downloads into data/raw/, then rewrites the export's data.yaml to use
ABSOLUTE paths so `yolo`/our train.py can find the splits from any working dir.
It prints the exact training command to run next.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marsvision.config import ROOT  # noqa: E402
from marsvision.data.download import download_roboflow  # noqa: E402


def _fix_yaml_paths(export_dir: Path) -> Path:
    """Rewrite the exported data.yaml so train/val/test point to absolute paths."""
    data_yaml = export_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"No data.yaml found in {export_dir}")

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    # Roboflow uses keys train/val/test pointing at .../images dirs (relative).
    for split in ("train", "val", "test"):
        if split in cfg and cfg[split]:
            rel = str(cfg[split]).replace("../", "").lstrip("./")
            abs_path = (export_dir / rel).resolve()
            if abs_path.exists():
                cfg[split] = str(abs_path)
    cfg["path"] = str(export_dir.resolve())

    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[setup] Patched {data_yaml}")
    print(f"[setup] Classes: {cfg.get('names')}  (nc={cfg.get('nc')})")
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & prepare a Roboflow Mars crater dataset")
    # Default = a verified single-class 'craters' dataset with a working export.
    # (lincoln-zhou/mars-lunar-crater ships a broken export with no images.)
    ap.add_argument("--workspace", default="sameeha-afrulbasha")
    ap.add_argument("--project", default="mars-craters-gmd0q")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--fmt", default="yolov11", help="yolov11 / yolov8")
    args = ap.parse_args()

    export = download_roboflow(args.workspace, args.project, args.version, args.fmt)
    data_yaml = _fix_yaml_paths(Path(export))

    print("\n✅ Dataset ready. Next:")
    print(f'   python scripts/train.py --data "{data_yaml}" --epochs 100 --batch 16')


if __name__ == "__main__":
    main()
