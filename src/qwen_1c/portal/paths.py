from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PORTAL_DIR = ROOT / "data" / "portal"
EVENTS_PATH = PORTAL_DIR / "events.jsonl"
STATE_PATH = PORTAL_DIR / "state.json"
LIVE_PATH = PORTAL_DIR / "live.json"
LOGS_DIR = PORTAL_DIR / "logs"
RUNS_DIR = PORTAL_DIR / "runs"
# Hot-served for UI without portal restart (StaticFiles reads from disk)
STATIC_LIVE_PATH = Path(__file__).resolve().parent / "static" / "live.json"


def ensure_dirs() -> None:
    PORTAL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
