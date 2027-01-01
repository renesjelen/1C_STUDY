"""Persistent event log + in-process SSE fan-out."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

from qwen_1c.portal.paths import EVENTS_PATH, STATE_PATH, ensure_dirs

_lock = threading.Lock()
_subscribers: list[Callable[[dict[str, Any]], None]] = []
_recent: deque[dict[str, Any]] = deque(maxlen=500)


def subscribe(cb: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
    with _lock:
        _subscribers.append(cb)

    def _unsub() -> None:
        with _lock:
            if cb in _subscribers:
                _subscribers.remove(cb)

    return _unsub


def emit(
    stage: str,
    message: str,
    *,
    level: str = "info",
    detail: dict[str, Any] | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Append event to disk and notify live subscribers. Safe if nobody listens."""
    ensure_dirs()
    event = {
        "id": uuid.uuid4().hex[:12],
        "ts": time.time(),
        "stage": stage,
        "level": level,
        "message": message,
        "detail": detail or {},
        "status": status,
    }
    line = json.dumps(event, ensure_ascii=False)
    with _lock:
        with EVENTS_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        _recent.append(event)
        if status:
            _patch_state_unlocked(stage, status, message)
        subs = list(_subscribers)
    for cb in subs:
        try:
            cb(event)
        except Exception:
            pass
    return event


def _patch_state_unlocked(stage: str, status: str, message: str) -> None:
    state = _read_state_unlocked()
    stages = state.setdefault("stages", {})
    stages[stage] = {
        "status": status,
        "message": message,
        "updated_at": time.time(),
    }
    if status == "running":
        state["current_stage"] = stage
    state["updated_at"] = time.time()
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_state_unlocked() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"current_stage": None, "stages": {}, "run_id": None}


def read_state() -> dict[str, Any]:
    ensure_dirs()
    with _lock:
        return _read_state_unlocked()


def set_run(run_id: str | None) -> None:
    ensure_dirs()
    with _lock:
        state = _read_state_unlocked()
        state["run_id"] = run_id
        state["updated_at"] = time.time()
        STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def set_current(stage: str | None, status: str = "running", message: str = "") -> None:
    ensure_dirs()
    with _lock:
        state = _read_state_unlocked()
        state["current_stage"] = stage
        if stage:
            state.setdefault("stages", {})[stage] = {
                "status": status,
                "message": message,
                "updated_at": time.time(),
            }
        state["updated_at"] = time.time()
        STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def update_live(patch: dict[str, Any]) -> dict[str, Any]:
    """Merge into state['live'] and mirror to live.json (best-effort)."""
    ensure_dirs()
    with _lock:
        state = _read_state_unlocked()
        live = dict(state.get("live") or {})
        live.update(patch)
        live["updated_at"] = time.time()
        state["live"] = live
        state["updated_at"] = time.time()
        STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        from qwen_1c.portal.live import build_snapshot, write_snapshot

        # Full snapshot (GPU+log), then re-apply patch so fine progress wins over coarse parse
        snap = build_snapshot()
        for k, v in patch.items():
            if v is not None:
                snap[k] = v
        snap["updated_at"] = time.time()
        write_snapshot(snap)
        return snap
    except Exception:
        from qwen_1c.portal.paths import LIVE_PATH

        LIVE_PATH.write_text(json.dumps(live, ensure_ascii=False, indent=2), encoding="utf-8")
    return live


def recent_events(limit: int = 200) -> list[dict[str, Any]]:
    ensure_dirs()
    with _lock:
        if _recent:
            return list(_recent)[-limit:]
    if not EVENTS_PATH.exists():
        return []
    lines = EVENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def tee_log_path(run_id: str) -> Path:
    ensure_dirs()
    from qwen_1c.portal.paths import LOGS_DIR

    return LOGS_DIR / f"{run_id}.log"


class TeeWriter:
    """Write to original stream + portal log file + emit log lines as events."""

    def __init__(self, original, log_path: Path, stage: str = "full_qlora"):
        self._original = original
        self._log_path = log_path
        self._stage = stage
        self._buf = ""
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._original.write(s)
        with self._log_path.open("a", encoding="utf-8", errors="replace") as f:
            f.write(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if line:
                emit(self._stage, line[:2000], level="log")
        return len(s)

    def flush(self) -> None:
        self._original.flush()
