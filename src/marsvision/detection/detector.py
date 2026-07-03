"""Crater detector — a thin, well-typed wrapper around Ultralytics YOLO.

Why wrap it?  So the rest of the app (Streamlit, scripts, tests) depends on a
small stable interface (``CraterDetector.detect(image) -> list[Detection]``)
instead of Ultralytics' fast-moving internals.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import resolve_device


@dataclass
class Detection:
    """One detected crater in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "crater"

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def diameter_px(self) -> float:
        """Estimate crater diameter as the mean of box width & height (craters ~circular)."""
        return (self.width + self.height) / 2.0


class CraterDetector:
    """Loads a YOLO model and runs inference, returning plain :class:`Detection` objects."""

    def __init__(
        self,
        weights: str | Path = "yolo11n.pt",
        conf: float = 0.25,
        iou: float = 0.50,
        imgsz: int = 640,
        device: str = "auto",
    ) -> None:
        # Imported lazily so importing this module is cheap and torch-optional for tests.
        from ultralytics import YOLO

        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = resolve_device(device)

        weights = Path(weights)
        # Fall back to the pretrained seed model if a trained checkpoint isn't present yet,
        # so the app/demo never crashes on a fresh clone.
        if not weights.exists() and weights.name not in {
            "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt", "yolov8s.pt",
        }:
            print(f"[CraterDetector] {weights} not found -> using pretrained 'yolo11n.pt'.")
            weights = Path("yolo11n.pt")

        self.model = YOLO(str(weights))

    def detect(self, image: np.ndarray | str | Path) -> list[Detection]:
        """Run detection on a single image (numpy BGR/RGB array or a path)."""
        results = self.model.predict(
            source=image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        # predict() returns a list (one Results per image); we passed exactly one image.
        result = results[0]
        names = result.names  # {class_id: name}
        if result.boxes is None:
            return detections

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            detections.append(
                Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    confidence=float(box.conf[0]),
                    class_id=cls_id,
                    class_name=names.get(cls_id, "crater"),
                )
            )
        return detections

    @classmethod
    def from_config(cls, cfg) -> "CraterDetector":
        """Build a detector straight from a loaded Config object."""
        d = cfg.detection
        weights = cfg.paths.weights
        return cls(
            weights=weights,
            conf=d.conf_threshold,
            iou=d.iou_threshold,
            imgsz=d.imgsz,
            device=d.device,
        )
