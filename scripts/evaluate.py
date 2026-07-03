"""Evaluate a trained detector: precision, recall, mAP@0.5, mAP@0.5:0.95.

Usage
-----
    python scripts/evaluate.py                       # evaluates models/best.pt on val split
    python scripts/evaluate.py --weights runs/detect/train/weights/best.pt --split test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marsvision.config import load_config, resolve_device  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Evaluate MarsVision crater detector")
    ap.add_argument("--weights", default=cfg.paths.weights)
    ap.add_argument("--data", default=cfg.paths.data_yaml)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--device", default=cfg.detection.device)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        device=resolve_device(args.device),
        verbose=True,
    )

    # box.* holds the standard COCO-style detection metrics.
    b = metrics.box
    print("\n================ Evaluation ================")
    print(f"Precision (P):      {b.mp:.4f}")
    print(f"Recall (R):         {b.mr:.4f}")
    print(f"mAP@0.5:            {b.map50:.4f}")
    print(f"mAP@0.5:0.95:       {b.map:.4f}")
    print("============================================")


if __name__ == "__main__":
    main()
