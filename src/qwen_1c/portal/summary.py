"""Stage finish summary for portal log / SSE — every stage → next-stage gate."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from qwen_1c.portal.paths import LOGS_DIR, PORTAL_DIR, ensure_dirs
from qwen_1c.portal.stages import STAGES, start_gate


def _title(stage_id: str) -> str:
    for s in STAGES:
        if s["id"] == stage_id:
            return str(s.get("title") or stage_id)
    return stage_id


def next_stage_id(stage: str) -> str | None:
    ids = [s["id"] for s in STAGES]
    if stage not in ids:
        return None
    i = ids.index(stage)
    if i + 1 >= len(ids):
        return None
    return ids[i + 1]


def next_stage_verdict(
    finished_stage: str,
    *,
    finished_status: str,
    state: dict[str, Any] | None,
    active: dict[str, Any] | None,
) -> dict[str, Any]:
    """Can/cannot start the NEXT pipeline stage + WHY (gates)."""
    nxt = next_stage_id(finished_stage)
    alive = bool(active and active.get("alive"))
    # Reflect just-finished status into a copy so gates see smoke/verify=ok|error
    st = copy.deepcopy(state or {})
    st.setdefault("stages", {})[finished_stage] = {
        **(st.get("stages") or {}).get(finished_stage, {}),
        "status": finished_status,
        "updated_at": time.time(),
    }

    if nxt is None:
        line = "следующей стадии нет — конец пайплайна"
        return {
            "next_id": None,
            "can_next": False,
            "line": line,
            "alive": alive,
            "gate_reason": "",
            "danger_confirm": False,
        }

    gate = start_gate(nxt, state=st, active=active if alive else None)
    meta = next(s for s in STAGES if s["id"] == nxt)
    title = _title(nxt)
    can = bool(gate.get("can_start"))
    danger = bool(meta.get("danger"))
    confirm_note = "; в UI будет confirm" if danger else ""

    # Extra WHY lines for common gates
    why_bits: list[str] = []
    why_bits.append(f"alive={'да (' + str(active.get('stage')) + ')' if alive else 'нет'}")
    fin_st = ((st.get("stages") or {}).get(finished_stage) or {}).get("status")
    why_bits.append(f"{finished_stage}.status={fin_st}")
    if gate.get("reason"):
        why_bits.append(str(gate["reason"]))
    if danger:
        why_bits.append("confirm=нужен при клике")

    if can:
        line = f"можно жать «{title}» ({nxt}) — гейты ok{confirm_note}"
    else:
        line = f"нельзя жать «{title}» ({nxt}) — {gate.get('reason') or '; '.join(why_bits)}"

    return {
        "next_id": nxt,
        "next_title": title,
        "can_next": can,
        "line": line,
        "alive": alive,
        "gate_reason": gate.get("reason") or "",
        "danger_confirm": danger,
        "why": why_bits,
    }


def full_qlora_verdict(state: dict[str, Any] | None, active: dict[str, Any] | None) -> dict[str, Any]:
    """Compat: verdict as if smoke just finished with its current status."""
    smoke_st = ((state or {}).get("stages") or {}).get("smoke") or {}
    status = str(smoke_st.get("status") or "idle")
    v = next_stage_verdict("smoke", finished_status=status, state=state, active=active)
    return {
        "can_full": v.get("can_next") and v.get("next_id") == "full_qlora",
        "line": v.get("line"),
        "reasons": v.get("why") or [],
        "smoke_status": status,
        "alive": v.get("alive"),
        "gate_reason": v.get("gate_reason") or "",
    }


def build_finish_summary(
    stage: str,
    *,
    returncode: int | None,
    status: str,
    step: Any = None,
    max_steps: Any = None,
    loss: Any = None,
    state: dict[str, Any] | None = None,
    active: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> str:
    ok = status == "ok" or (returncode == 0 and status not in ("stopped", "error"))
    if status == "stopped":
        verdict = "СТОП"
    elif ok:
        verdict = "УСПЕХ"
    else:
        verdict = "ПРОВАЛ"

    parts = [
        f"[итог] стадия={stage} ({_title(stage)})",
        f"результат={verdict}",
        f"exit={returncode if returncode is not None else '?'}",
        f"status={status}",
    ]
    if step is not None or max_steps is not None:
        parts.append(f"steps={step}/{max_steps}")
    if loss is not None:
        parts.append(f"loss={loss}")
    if run_id:
        parts.append(f"run={run_id}")

    lines = [" | ".join(parts)]
    v = next_stage_verdict(stage, finished_status=status, state=state, active=active)
    lines.append(f"[итог] {v['line']}")
    why = v.get("why") or []
    if why:
        lines.append(f"[итог] гейты: {'; '.join(why)}")
    return "\n".join(lines) + "\n"


def append_finish_summary(
    stage: str,
    *,
    returncode: int | None,
    status: str,
    log_path: str | Path | None = None,
    run_id: str | None = None,
    step: Any = None,
    max_steps: Any = None,
    loss: Any = None,
    state: dict[str, Any] | None = None,
    active: dict[str, Any] | None = None,
    once_key: str | None = None,
) -> bool:
    """Write summary to stage log (once per key). Returns True if written."""
    ensure_dirs()
    key = once_key or f"{run_id or 'norun'}:{stage}:{status}:{returncode}"
    stamp = PORTAL_DIR / ".summary_done.json"
    done: dict[str, Any] = {}
    if stamp.exists():
        try:
            done = json.loads(stamp.read_text(encoding="utf-8"))
        except Exception:
            done = {}
    if done.get(key):
        return False

    path: Path | None = Path(log_path) if log_path else None
    if path is None and run_id:
        cand = LOGS_DIR / f"{run_id}.log"
        if cand.is_file():
            path = cand

    text = build_finish_summary(
        stage,
        returncode=returncode,
        status=status,
        step=step,
        max_steps=max_steps,
        loss=loss,
        state=state,
        active=active,
        run_id=run_id,
    )
    level = "info" if status == "ok" else ("warn" if status == "stopped" else "error")

    if path is not None and path.is_file():
        try:
            with path.open("a", encoding="utf-8") as f:
                f.write("\n" + text)
        except OSError:
            return False

    try:
        from qwen_1c.portal import bus

        for line in text.strip().splitlines():
            msg = line[len("[итог] ") :] if line.startswith("[итог] ") else line
            bus.emit(
                stage,
                msg,
                level=level,
                detail={"summary": True, "returncode": returncode, "next_gate": True},
            )
    except Exception:
        pass

    done[key] = time.time()
    try:
        stamp.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return True


def maybe_emit_finish_from_tick(
    *,
    prev: dict[str, Any] | None,
    snap: dict[str, Any],
    state: dict[str, Any],
    active: dict[str, Any] | None,
) -> dict[str, Any]:
    """Detect stage process end without portal restart (current smoke)."""
    cur_alive = bool(active and active.get("alive"))
    cur_stage = (active or {}).get("stage") or state.get("current_stage")
    cur_run = (active or {}).get("run_id") or state.get("run_id") or snap.get("run_id")
    st_map = state.get("stages") or {}
    cur_status = (st_map.get(cur_stage) or {}).get("status") if cur_stage else None

    marker = {
        "alive": cur_alive,
        "stage": cur_stage,
        "run_id": cur_run,
        "status": cur_status,
        "returncode": (active or {}).get("returncode"),
    }

    if prev is None:
        return marker

    was_alive = bool(prev.get("alive"))
    finished = was_alive and not cur_alive
    status_terminal = cur_status in ("ok", "error", "stopped")
    status_changed = prev.get("status") == "running" and status_terminal

    if not (finished or status_changed):
        return marker

    stage = cur_stage or prev.get("stage") or "unknown"
    if finished and prev.get("stage"):
        stage = prev["stage"]
    st = (st_map.get(stage) or {}).get("status") or (
        "ok" if (active or {}).get("returncode") == 0 else "error"
    )
    code = (active or {}).get("returncode")
    if code is None and st == "ok":
        code = 0
    elif code is None and st == "error":
        code = -1

    append_finish_summary(
        stage,
        returncode=code,
        status=st,
        log_path=snap.get("log_path"),
        run_id=cur_run or prev.get("run_id"),
        step=snap.get("step"),
        max_steps=snap.get("max_steps"),
        loss=snap.get("loss"),
        state=state,
        active=active if cur_alive else None,
        once_key=f"{cur_run or prev.get('run_id')}:{stage}:tick",
    )
    return marker
