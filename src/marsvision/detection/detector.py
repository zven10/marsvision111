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
        """Run detection on a single image (numpy RGB array or a path).

        Large orbital scenes (e.g. a 2000x2000 CTX tile) are split into
        overlapping ``imgsz`` windows so small craters keep their native
        resolution instead of being shrunk away; overlapping boxes are then
        merged with a global NMS.
        """
        if isinstance(image, (str, Path)):
            import cv2
            bgr = cv2.imread(str(image))
            if bgr is None:
                raise FileNotFoundError(image)
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        h, w = image.shape[:2]
        if max(h, w) <= int(self.imgsz * 1.25):
            return self._predict(image, 0, 0)

        tile, overlap = self.imgsz, self.imgsz // 5
        step = tile - overlap
        xs = list(range(0, max(1, w - tile) + 1, step))
        ys = list(range(0, max(1, h - tile) + 1, step))
        if xs[-1] + tile < w:
            xs.append(w - tile)
        if ys[-1] + tile < h:
            ys.append(h - tile)

        dets: list[Detection] = []
        for y0 in ys:
            for x0 in xs:
                crop = image[y0:y0 + tile, x0:x0 + tile]
                dets.extend(self._predict(crop, x0, y0))
        return self._merge(dets)

    def _predict(self, image: np.ndarray, ox: int, oy: int) -> list[Detection]:
        # Ultralytics expects BGR arrays; our app works in RGB.
        bgr = np.ascontiguousarray(image[..., ::-1]) if image.ndim == 3 else image
        result = self.model.predict(
            source=bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        out: list[Detection] = []
        if result.boxes is None:
            return out
        names = result.names
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            out.append(Detection(
                x1=x1 + ox, y1=y1 + oy, x2=x2 + ox, y2=y2 + oy,
                confidence=float(box.conf[0]), class_id=cls_id,
                class_name=names.get(cls_id, "crater"),
            ))
        return out

    def _merge(self, dets: list[Detection]) -> list[Detection]:
        """Greedy NMS across tiles (keeps the most confident of overlapping boxes)."""
        if not dets:
            return dets
        b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=float)
        order = np.argsort([-d.confidence for d in dets])
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        keep: list[int] = []
        while order.size:
            i = order[0]
            keep.append(int(i))
            rest = order[1:]
            xx1 = np.maximum(b[i, 0], b[rest, 0]); yy1 = np.maximum(b[i, 1], b[rest, 1])
            xx2 = np.minimum(b[i, 2], b[rest, 2]); yy2 = np.minimum(b[i, 3], b[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            iou = inter / (area[i] + area[rest] - inter + 1e-9)
            # Also drop boxes mostly contained in the kept one (cut at a tile edge).
            contain = inter / (np.minimum(area[i], area[rest]) + 1e-9)
            order = rest[(iou < self.iou) & (contain < 0.8)]
        return [dets[i] for i in keep]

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
