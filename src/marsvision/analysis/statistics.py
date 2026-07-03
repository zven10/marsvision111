"""Turn a list of detections into scientific statistics.

Everything here is pure (no I/O), so it's trivial to unit-test.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from ..detection.detector import Detection


@dataclass
class CraterStats:
    total_craters: int
    avg_diameter_m: float
    median_diameter_m: float
    min_diameter_m: float
    max_diameter_m: float
    largest_crater_xy: tuple[float, float]      # pixel center of the biggest crater
    crater_density_per_km2: float               # craters per square kilometre
    mean_confidence: float
    diameters_m: list[float]                    # raw list for histograms

    def to_dict(self) -> dict:
        return asdict(self)


def compute_statistics(
    detections: list[Detection],
    image_shape: tuple[int, int],
    meters_per_pixel: float,
) -> CraterStats:
    """Aggregate per-crater measurements into image-level statistics.

    Parameters
    ----------
    detections : list of Detection
    image_shape : (height, width) in pixels
    meters_per_pixel : ground-sample-distance used to convert px -> metres
    """
    h, w = image_shape[:2]

    if not detections:
        # Return an all-zero record so callers don't have to special-case "no craters".
        return CraterStats(
            total_craters=0, avg_diameter_m=0.0, median_diameter_m=0.0,
            min_diameter_m=0.0, max_diameter_m=0.0, largest_crater_xy=(0.0, 0.0),
            crater_density_per_km2=0.0, mean_confidence=0.0, diameters_m=[],
        )

    # Per-crater diameters in metres.
    diameters_m = np.array([d.diameter_px * meters_per_pixel for d in detections])
    confidences = np.array([d.confidence for d in detections])

    # Index of the physically largest crater (for "largest crater" callout / map marker).
    largest_idx = int(np.argmax(diameters_m))

    # Image area in square kilometres -> density.
    area_km2 = (h * meters_per_pixel) * (w * meters_per_pixel) / 1_000_000.0
    density = len(detections) / area_km2 if area_km2 > 0 else 0.0

    return CraterStats(
        total_craters=len(detections),
        avg_diameter_m=float(diameters_m.mean()),
        median_diameter_m=float(np.median(diameters_m)),
        min_diameter_m=float(diameters_m.min()),
        max_diameter_m=float(diameters_m.max()),
        largest_crater_xy=detections[largest_idx].center,
        crater_density_per_km2=float(density),
        mean_confidence=float(confidences.mean()),
        diameters_m=diameters_m.round(2).tolist(),
    )
