"""Configuration loader for MarsVision-AI.

Reads ``configs/config.yaml`` once and exposes it as a typed, dot-accessible
object so the rest of the codebase never hard-codes paths or hyper-parameters.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Repo root = two levels up from this file (src/marsvision/config.py -> repo/)
ROOT = Path(__file__).resolve().parents[2]


def _resolve(p: str | os.PathLike) -> Path:
    """Turn a config path (possibly relative to repo root) into an absolute Path."""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


class Config(dict):
    """A dict that also supports attribute access (cfg.detection.conf_threshold)."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        # Recursively wrap nested dicts so dotted access works at every level.
        return Config(value) if isinstance(value, dict) else value


def _load_dotenv() -> None:
    """Minimal .env loader (no extra dependency): KEY=VALUE lines into os.environ."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        # Don't clobber a variable already set in the real environment.
        if key and value and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load the YAML config into a :class:`Config` and seed RNGs for reproducibility."""
    _load_dotenv()
    cfg_path = _resolve(path or "configs/config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = Config(raw)
    _seed_everything(cfg.get("project", {}).get("seed", 42))
    return cfg


def _seed_everything(seed: int) -> None:
    """Make numpy / torch / python RNGs deterministic where cheaply possible."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(device: str = "auto") -> str:
    """Map the config 'device' string to an actual torch device string."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
