"""Pipeline stage catalog + start gates for the train portal."""

from __future__ import annotations

from typing import Any
from qwen_1c.safety import gpu_enabled

# Ordered stages for UI
STAGES: list[dict[str, Any]] = [
    {
        "id": "weights_ready",
        "title": "Веса BF16",
        "desc": "Swift-1.5 в models/… — проверка шардов",
        "runnable": True,
        "stub": False,
        "requires_any": [],
    },
    {
        "id": "verify",
        "title": "Проверка весов",
        "desc": "verify_base_model.py — READY / NOT READY",
        "runnable": True,
        "stub": False,
        "requires_any": [],
    },
    {
        "id": "smoke",
        "title": "Smoke QLoRA",
        "desc": "50 steps — OOM/loss smoke (не полный train)",
        "danger": True,
        "runnable": True,
        "stub": False,
        # weights_ready или verify уже ok
        "requires_any": [["weights_ready", "verify"]],
    },
    {
        "id": "full_qlora",
        "title": "Полный QLoRA",
        "desc": "max_steps=150 peft — только по явной команде",
        "runnable": True,
        "stub": False,
        "danger": True,
        "requires_any": [["smoke"]],
    },
    {
        "id": "eval_probes",
        "title": "Eval probes",
        "desc": "peft generate: JSON / id / think-leak / math canary",
        "danger": True,
        "runnable": True,
        "stub": False,
        "requires_any": [["smoke", "full_qlora"]],
    },
    {
        "id": "merge",
        "title": "Merge адаптера",
        "desc": "peft LoRA → BF16 HF (GPU+CPU, ~52 ГБ на диск)",
        "runnable": True,
        "stub": False,
        "danger": True,
        "requires_any": [["full_qlora"]],
    },
    {
        "id": "gguf_quant",
        "title": "GGUF quant",
        "desc": "merged → text HF → BF16 → Q4_K_M (UD-Q4_K_XL via llama.cpp)",
        "runnable": True,
        "stub": False,
        "danger": True,
        "requires_any": [["merge"]],
    },
]


def stage_ids() -> list[str]:
    return [s["id"] for s in STAGES]


def catalog() -> list[dict[str, Any]]:
    return [dict(s) for s in STAGES]


def _status_map(state: dict[str, Any] | None) -> dict[str, str]:
    stages = (state or {}).get("stages") or {}
    return {sid: str((stages.get(sid) or {}).get("status") or "idle") for sid in stage_ids()}


def _group_ok(group: list[str], statuses: dict[str, str]) -> bool:
    return any(statuses.get(x) == "ok" for x in group)


def start_gate(
    stage_id: str,
    state: dict[str, Any] | None = None,
    active: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Whether Start is allowed: no concurrent run + prereq statuses."""
    if stage_id not in stage_ids():
        return {"can_start": False, "reason": f"неизвестная стадия: {stage_id}"}

    meta = next(s for s in STAGES if s["id"] == stage_id)
    if stage_id not in {"weights_ready", "verify"} and not gpu_enabled():
        return {"can_start": False, "reason": "GPU execution disabled; enable explicitly after preflight"}
    if not meta.get("runnable", True):
        return {"can_start": False, "reason": "стадия не запускается"}

    if active and active.get("alive"):
        cur = active.get("stage") or "?"
        return {
            "can_start": False,
            "reason": f"идёт «{cur}» — дождитесь окончания или Стоп",
            "blocked_by": cur,
        }

    statuses = _status_map(state)
    # Own stage already running (stale state without active pid)
    if statuses.get(stage_id) == "running":
        return {"can_start": False, "reason": "эта стадия уже running"}

    for group in meta.get("requires_any") or []:
        if not group:
            continue
        if not _group_ok(group, statuses):
            need = " или ".join(group)
            return {
                "can_start": False,
                "reason": f"нужен ok: {need}",
                "missing": list(group),
            }

    return {"can_start": True, "reason": ""}


def enrich_catalog(
    state: dict[str, Any] | None = None,
    active: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Catalog + persisted status + can_start flags for UI."""
    state = state or {}
    out: list[dict[str, Any]] = []
    for s in catalog():
        st = (state.get("stages") or {}).get(s["id"], {})
        row = {**s, **st}
        gate = start_gate(s["id"], state=state, active=active)
        row["can_start"] = bool(gate.get("can_start"))
        row["start_blocked_reason"] = gate.get("reason") or ""
        out.append(row)
    return out
