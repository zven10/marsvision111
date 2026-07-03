"""Train the YOLO crater detector.

Usage
-----
    python scripts/train.py                         # uses configs/config.yaml
    python scripts/train.py --epochs 50 --batch 8   # override on the fly

Outputs land in runs/detect/train*/ ; the best checkpoint is copied to models/best.pt.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Make the src/ package importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marsvision.config import load_config, resolve_device  # noqa: E402


def main() -> None:
    cfg = load_config()
    t = cfg.train

    ap = argparse.ArgumentParser(description="Train MarsVision crater detector")
    ap.add_argument("--model", default=cfg.detection.model, help="seed weights (yolo11n.pt ...)")
    ap.add_argument("--data", default=cfg.paths.data_yaml)
    ap.add_argument("--epochs", type=int, default=t.epochs)
    ap.add_argument("--batch", type=int, default=t.batch)
    ap.add_argument("--imgsz", type=int, default=t.imgsz)
    ap.add_argument("--patience", type=int, default=t.patience)
    ap.add_argument("--device", default=cfg.detection.device)
    args = ap.parse_args()

    from ultralytics import YOLO

    device = resolve_device(args.device)
    print(f"[train] device={device}  model={args.model}  data={args.data}")

    model = YOLO(args.model)  # start from pretrained COCO weights (transfer learning)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        optimizer=t.optimizer,
        lr0=t.lr0,
        device=device,
        seed=cfg.project.seed,
        project="runs/detect",
        name="train",
        # Mars-friendly augmentation: craters are rotation/flip invariant.
        degrees=180, flipud=0.5, fliplr=0.5, mosaic=1.0,
    )

    # Copy the best checkpoint somewhere stable for the app to load.
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        dest = Path("models") / "best.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dest)
        print(f"[train] Best weights copied to {dest}")


if __name__ == "__main__":
    main()
