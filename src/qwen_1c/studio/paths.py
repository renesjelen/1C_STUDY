"""Корни и пути студии."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs" / "train_qlora.yaml"
STUDIO_DIR = ROOT / "data" / "studio"
JOBS_DIR = STUDIO_DIR / "jobs"
STATE_PATH = STUDIO_DIR / "state.json"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 1788


def ensure_dirs() -> None:
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
