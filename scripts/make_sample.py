"""Generate a synthetic Mars-like image so you can test the whole pipeline
*before* downloading any real dataset.

It paints a reddish noisy surface and stamps shaded "craters" onto it.
Run:  python scripts/make_sample.py
Output: data/samples/synthetic_mars.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marsvision.config import ROOT  # noqa: E402

rng = np.random.default_rng(42)


def make_mars(h: int = 720, w: int = 1080, n_craters: int = 40) -> np.ndarray:
    # Base: reddish-brown gradient + noise to mimic regolith texture.
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[..., 0] = 60   # B
    base[..., 1] = 80   # G
    base[..., 2] = 150  # R (BGR) -> rusty
    noise = rng.normal(0, 18, (h, w, 3))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)

    # Stamp craters: dark rim shadow on one side, bright on the other (3D illusion).
    for _ in range(n_craters):
        r = int(rng.integers(8, 60))
        cx = int(rng.integers(r, w - r))
        cy = int(rng.integers(r, h - r))
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), r, (40, 50, 90), -1)          # dark bowl
        cv2.circle(overlay, (cx, cy), r, (180, 200, 255), 2)        # bright rim
        cv2.ellipse(overlay, (cx, cy), (r, r), 0, 200, 340, (20, 25, 50), -1)  # shadow
        img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)

    return img


def main() -> None:
    out_dir = ROOT / "data" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "synthetic_mars.jpg"
    cv2.imwrite(str(out), make_mars())
    print(f"Synthetic Mars image written -> {out}")


if __name__ == "__main__":
    main()
