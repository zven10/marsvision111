"""Run the full analysis pipeline on a single image from the command line.

Usage
-----
    python scripts/predict.py path/to/mars.jpg
    python scripts/predict.py mars.jpg --mpp 6.0 --out result.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marsvision.config import load_config                       # noqa: E402
from marsvision.detection.detector import CraterDetector        # noqa: E402
from marsvision.analysis.statistics import compute_statistics   # noqa: E402
from marsvision.analysis.terrain import classify_terrain        # noqa: E402
from marsvision.analysis.summary import generate_summary        # noqa: E402
from marsvision.utils.viz import draw_detections                # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Detect craters in a Mars image")
    ap.add_argument("image", help="path to a Mars satellite image")
    ap.add_argument("--mpp", type=float, default=cfg.scale.meters_per_pixel,
                    help="metres per pixel (ground sample distance)")
    ap.add_argument("--out", default="prediction.jpg")
    args = ap.parse_args()

    # Load image as RGB (OpenCV reads BGR by default).
    img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)

    detector = CraterDetector.from_config(cfg)
    detections = detector.detect(img)

    stats = compute_statistics(detections, img.shape, args.mpp)
    terrain, _ = classify_terrain(img, stats.total_craters)
    summary = generate_summary(stats, terrain,
                               use_llm=cfg.summary.use_llm, model=cfg.summary.model)

    print(f"\nCraters detected: {stats.total_craters}")
    print(f"Avg diameter:     {stats.avg_diameter_m:.1f} m")
    print(f"Largest:          {stats.max_diameter_m:.1f} m")
    print(f"Density:          {stats.crater_density_per_km2:.2f} /km^2")
    print(f"Terrain:          {terrain}")
    print(f"\nSummary:\n{summary}")

    annotated = draw_detections(img, detections, meters_per_pixel=args.mpp)
    cv2.imwrite(args.out, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    print(f"\nAnnotated image saved -> {args.out}")


if __name__ == "__main__":
    main()
