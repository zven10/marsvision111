"""Lightweight terrain classifier (rocky / dusty / canyon / cratered).

This is a *heuristic baseline* using classic CV texture features — no training
data required, so it works on day one. It's deliberately swappable: the public
function returns (label, scores) and could later be backed by a CNN.

Features used:
  * brightness        -> dusty regions are bright & smooth
  * texture (Laplacian variance) -> rocky terrain is high-frequency
  * edge density (Canny)         -> canyons have strong linear edges
  * crater_ratio                 -> many craters => 'cratered'
"""
from __future__ import annotations

import cv2
import numpy as np


def _features(gray: np.ndarray) -> dict[str, float]:
    brightness = float(gray.mean()) / 255.0
    texture = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges > 0).mean())
    return {"brightness": brightness, "texture": texture, "edge_density": edge_density}


def classify_terrain(image: np.ndarray, crater_count: int = 0) -> tuple[str, dict[str, float]]:
    """Return the most likely terrain label and a dict of per-class scores (0..1)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    f = _features(gray)

    # Normalise texture into roughly 0..1 (Laplacian var is unbounded; 1000 ~ very rough).
    rough = min(f["texture"] / 1000.0, 1.0)

    # Hand-tuned scoring rules — each in 0..1, higher = more like that terrain.
    scores = {
        "dusty": f["brightness"] * (1 - rough),               # bright & smooth
        "rocky": rough * (1 - f["edge_density"]),             # rough but not linear
        "canyon": f["edge_density"] * 2.0,                    # strong linear edges
        "cratered": min(crater_count / 15.0, 1.0),           # many craters dominate
    }
    # Clip and pick the winner.
    scores = {k: float(np.clip(v, 0.0, 1.0)) for k, v in scores.items()}
    label = max(scores, key=scores.get)
    return label, scores
