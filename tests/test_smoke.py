"""Smoke tests — pure logic, no model download or GPU needed.

Run:  pytest -q
"""
from __future__ import annotations

import numpy as np

from marsvision.detection.detector import Detection
from marsvision.analysis.statistics import compute_statistics
from marsvision.analysis.heatmap import density_heatmap
from marsvision.analysis.terrain import classify_terrain
from marsvision.analysis.summary import template_summary


def _fake_detections() -> list[Detection]:
    return [
        Detection(10, 10, 30, 30, 0.9),   # 20px box
        Detection(50, 50, 110, 110, 0.8), # 60px box (largest)
    ]


def test_detection_geometry():
    d = Detection(0, 0, 40, 20, 0.5)
    assert d.width == 40 and d.height == 20
    assert d.center == (20, 10)
    assert d.diameter_px == 30  # mean of 40 and 20


def test_statistics_basic():
    stats = compute_statistics(_fake_detections(), (200, 200), meters_per_pixel=10.0)
    assert stats.total_craters == 2
    assert stats.max_diameter_m == 600.0          # 60px * 10 m
    assert stats.min_diameter_m == 200.0          # 20px * 10 m
    assert stats.avg_diameter_m == 400.0
    assert stats.crater_density_per_km2 > 0


def test_statistics_empty():
    stats = compute_statistics([], (100, 100), 10.0)
    assert stats.total_craters == 0
    assert stats.avg_diameter_m == 0.0


def test_heatmap_shape_and_range():
    hm = density_heatmap(_fake_detections(), (200, 200), sigma=10)
    assert hm.shape == (200, 200)
    assert 0.0 <= hm.max() <= 1.0


def test_terrain_returns_label():
    img = (np.random.rand(128, 128, 3) * 255).astype(np.uint8)
    label, scores = classify_terrain(img, crater_count=20)
    assert label in {"dusty", "rocky", "canyon", "cratered"}
    assert abs(sum(1 for v in scores.values() if 0 <= v <= 1)) == len(scores)


def test_summary_nonempty():
    stats = compute_statistics(_fake_detections(), (200, 200), 10.0)
    text = template_summary(stats, "cratered")
    assert "crater" in text.lower() and len(text) > 50
