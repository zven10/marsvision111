"""Drawing helpers — render detections onto images for display/export."""
from __future__ import annotations

import cv2
import numpy as np

from ..detection.detector import Detection


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    meters_per_pixel: float | None = None,
    box_color: tuple[int, int, int] = (0, 255, 100),
    show_diameter: bool = True,
) -> np.ndarray:
    """Return a copy of ``image`` (RGB uint8) with bounding boxes + labels drawn.

    If ``meters_per_pixel`` is given, labels show the estimated diameter in metres.
    """
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)

    # Scale line thickness/font with image size so it looks right at any resolution.
    h, w = canvas.shape[:2]
    thickness = max(1, round((h + w) / 1000))
    font_scale = max(0.4, (h + w) / 3000)

    # On dense scenes (hundreds of small craters) text labels would bury the
    # image, so only the boxes are drawn; labels stay for sparse scenes.
    show_labels = len(detections) <= 40
    if not show_labels:
        thickness = max(1, round((h + w) / 2000))

    for det in detections:
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(canvas, p1, p2, box_color, thickness)
        if not show_labels:
            continue

        if show_diameter and meters_per_pixel is not None:
            label = f"{det.diameter_px * meters_per_pixel:.0f}m  {det.confidence:.2f}"
        else:
            label = f"crater {det.confidence:.2f}"

        # Filled label background for legibility over busy terrain.
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(canvas, (p1[0], p1[1] - th - 6), (p1[0] + tw, p1[1]), box_color, -1)
        cv2.putText(
            canvas, label, (p1[0], p1[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10, 10, 10), thickness, cv2.LINE_AA,
        )

    return canvas
