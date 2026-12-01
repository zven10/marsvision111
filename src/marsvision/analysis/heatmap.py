"""Crater-density heatmap generation.

Theory: we place each crater's centre on a blank canvas, then convolve with a
Gaussian kernel. The result is a continuous density field — bright where craters
cluster, dark where the terrain is smooth. This is a 2-D Kernel Density Estimate.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from ..detection.detector import Detection


def density_heatmap(
    detections: list[Detection],
    image_shape: tuple[int, int],
    sigma: float = 25.0,
) -> np.ndarray:
    """Return a normalised (0..1) float32 density map of crater centres.

    Parameters
    ----------
    sigma : Gaussian spread in pixels. Larger = smoother / more regional.
    """
    h, w = image_shape[:2]
    field = np.zeros((h, w), dtype=np.float32)

    for det in detections:
        cx, cy = det.center
        # Every crater counts once: this map answers "where do craters
        # cluster?", so one large crater must not drown out a dense field
        # of small ones (area weighting did exactly that).
        xi, yi = int(round(cx)), int(round(cy))
        if 0 <= yi < h and 0 <= xi < w:
            field[yi, xi] += 1.0

    if field.max() == 0:
        return field  # nothing detected -> flat map

    field = gaussian_filter(field, sigma=sigma)
    field /= field.max()  # normalise to 0..1
    return field


def colorize_heatmap(
    density: np.ndarray,
    base_image: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a colourised density map on the original image (returns RGB uint8)."""
    heat = (density * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, colormap)          # BGR
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

    base = base_image
    if base.ndim == 2:                                       # grayscale -> RGB
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    if base.shape[:2] != density.shape[:2]:
        base = cv2.resize(base, (density.shape[1], density.shape[0]))

    return cv2.addWeighted(base, 1 - alpha, heat_color, alpha, 0)
