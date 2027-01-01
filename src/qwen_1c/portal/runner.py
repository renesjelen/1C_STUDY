"""Background stage runners (subprocess) with portal events + log tee."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from qwen_1c.safety import gpu_enabled
from typing import Any

from qwen_1c.portal import bus
from qwen_1c.portal.paths import ROOT, RUNS_DIR, ensure_dirs
from qwen_1c.portal.stages import stage_ids, start_gate

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_run_meta: dict[str, Any] = {}


def _python() -> str:
    return sys.executable


def active() -> dict[str, Any] | None:
    with _lock:
        if _proc is None:
            return None if not _run_meta else dict(_run_meta)
        code = _proc.poll()
        meta = dict(_run_meta)
        meta["pid"] = _proc.pid
        if code is not None:
            meta["returncode"] = code
            meta["alive"] = False
        else:
            meta["alive"] = True
        return meta


def stop() -> dict[str, Any]:
    global _proc
    with _lock:
        if _proc is None:
            return {"ok": False, "error": "нет активного процесса"}
        _proc.terminate()
        try:
            _proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            _proc.kill()
        stage = _run_meta.get("stage", "unknown")
        bus.emit(stage, "Процесс остановлен", level="warn", status="stopped")
        _proc = None
        _run_meta["alive"] = False
        return {"ok": True}


def _command_for(stage: str, payload: dict[str, Any]) -> list[str]:
    py = _python()
    if stage not in {"weights_ready", "verify"} and (not gpu_enabled() or payload.get("confirm") is not True):
        raise RuntimeError("Enable GPU and explicitly confirm the heavy stage")
    if stage == "weights_ready":
        # lightweight dir check via verify script (same as verify)
        return [py, str(ROOT / "pipeline" / "verify_base_model.py")]
    if stage == "verify":
        return [py, str(ROOT / "pipeline" / "verify_base_model.py")]
    if stage == "smoke":
        return [
            py,
            str(ROOT / "scripts" / "train.py"),
            "--config",
            str(ROOT / "configs" / "train_qlora.yaml"),
            "--backend",
            "peft",
            "--smoke",
        ]
    if stage == "full_qlora":
        if not payload.get("confirm"):
            raise RuntimeError("full_qlora требует confirm=true")
        return [
            py,
            str(ROOT / "scripts" / "train.py"),
            "--config",
            str(ROOT / "configs" / "train_qlora.yaml"),
            "--backend",
            "peft",
        ]
    if stage == "eval_probes":
        # Real peft generate+score; adapter auto-resolved from train output / export.
        cmd = [py, str(ROOT / "pipeline" / "run_eval_probes.py")]
        if payload.get("adapter"):
            cmd.extend(["--adapter", str(payload["adapter"])])
        if payload.get("allow_base"):
            cmd.append("--allow-base")
            if not payload.get("adapter"):
                cmd.extend(["--adapter", "none"])
        return cmd
    if stage == "merge":
        # peft BF16 merge (no Unsloth / no 4-bit). Heavy RAM — danger stage.
        cmd = [py, str(ROOT / "pipeline" / "run_merge.py")]
        if payload.get("adapter"):
            cmd.extend(["--adapter", str(payload["adapter"])])
        if payload.get("out"):
            cmd.extend(["--out", str(payload["out"])])
        if payload.get("gpu_memory_gib") is not None:
            cmd.extend(["--gpu-memory-gib", str(payload["gpu_memory_gib"])])
        if payload.get("cpu_memory_gib") is not None:
            cmd.extend(["--cpu-memory-gib", str(payload["cpu_memory_gib"])])
        return cmd
    if stage == "gguf_quant":
        if not payload.get("confirm"):
            raise RuntimeError("gguf_quant требует confirm=true (долгий convert+quant)")
        cmd = [py, str(ROOT / "pipeline" / "run_gguf.py")]
        if payload.get("quant"):
            cmd.extend(["--quant", str(payload["quant"])])
        if payload.get("skip_text_export"):
            cmd.append("--skip-text-export")
        if payload.get("skip_convert"):
            cmd.append("--skip-convert")
        return cmd
    raise RuntimeError(f"неизвестная стадия: {stage}")


def start(stage: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    global _proc, _run_meta
    payload = payload or {}
    if stage not in stage_ids():
        raise RuntimeError(f"стадия не из каталога: {stage}")

    # Gate outside lock (active() also takes _lock)
    act_preview = active()
    gate = start_gate(stage, state=bus.read_state(), active=act_preview)
    if not gate.get("can_start"):
        raise RuntimeError(gate.get("reason") or "старт запрещён гейтом")

    with _lock:
        if _proc is not None and _proc.poll() is None:
            raise RuntimeError("уже выполняется другая стадия")

        ensure_dirs()
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        cmd = _command_for(stage, payload)
        log_path = bus.tee_log_path(run_id)
        meta_path = RUNS_DIR / f"{run_id}.json"

        bus.set_run(run_id)
        bus.set_current(stage, "running", f"старт: {' '.join(cmd[:4])}…")
        bus.emit(stage, f"Старт стадии «{stage}»", status="running", detail={"cmd": cmd, "run_id": run_id})
        try:
            bus.update_live(
                {
                    "stage": stage,
                    "run_id": run_id,
                    "phase": "старт",
                    "phase_detail": stage,
                    "progress_pct": 0.0,
                    "step": None,
                    "max_steps": None,
                    "loss": None,
                    "last_error": None,
                    "stage_status": "running",
                }
            )
        except Exception:
            pass

        import os

        env = os.environ.copy()
        env["HF_HOME"] = str(ROOT / ".hf_cache")
        env["QWEN1C_TRAIN_PORTAL"] = "1"
        env["TRAIN_PORTAL_STAGE"] = stage
        env["TRAIN_PORTAL_RUN_ID"] = run_id
        # Avoid UnicodeEncodeError on Windows cp1251 consoles (portal callback arrows etc.)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUTF8", "1")

        log_f = log_path.open("a", encoding="utf-8")
        _proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
        )
        _run_meta = {
            "run_id": run_id,
            "stage": stage,
            "cmd": cmd,
            "log_path": str(log_path),
            "started_at": time.time(),
            "alive": True,
            "pid": _proc.pid,
        }
        meta_path.write_text(json.dumps(_run_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        def _pump() -> None:
            global _proc
            assert _proc is not None and _proc.stdout is not None
            last_emit = 0.0
            last_phase_key = ""
            try:
                from qwen_1c.portal.live import parse_log_lines

                for line in _proc.stdout:
                    log_f.write(line)
                    log_f.flush()
                    text = line.rstrip()
                    if not text:
                        continue
                    # Throttle tqdm spam: keep file complete, emit only highlights
                    is_progress = (
                        "%" in text
                        and ("|" in text or "it/s" in text or "Loading weights" in text)
                    ) or text.startswith("\r")
                    milestone = (
                        text.startswith("GGUF ")
                        or text.startswith("MERGE ")
                        or text.startswith("TEXT_HF")
                        or text.startswith("PROBE ")
                        or text.startswith("[probe]")
                        or text.startswith("[итог]")
                        or text.startswith("[progress]")
                        or text.startswith("READY")
                        or "n_tensors" in text
                        or "Model successfully" in text
                    )
                    interesting = (
                        milestone
                        or not is_progress
                        or "Loading weights" in text
                        or "Traceback" in text
                        or "Error" in text
                        or "SMOKE" in text
                        or "loss" in text.lower()
                        or "Trainer" in text
                        or "trainable" in text.lower()
                    )
                    now = time.time()
                    # Live update every meaningful parse (incl. GGUF progress=) even if journal throttled
                    parsed = parse_log_lines([text])
                    key = f"{parsed.get('phase')}|{parsed.get('step')}|{parsed.get('progress_pct')}|{parsed.get('phase_detail')}"
                    if key != last_phase_key and parsed.get("phase") not in (None, "ожидание"):
                        last_phase_key = key
                        bus.update_live({k: v for k, v in parsed.items() if v is not None})
                        if parsed.get("phase") and parsed["phase"] != "ожидание":
                            bus.set_current(
                                stage,
                                "running",
                                f"{parsed['phase']}"
                                + (
                                    f" · {parsed['phase_detail']}"
                                    if parsed.get("phase_detail")
                                    else ""
                                ),
                            )
                    # Journal: milestones always (throttled for fine progress), else interesting
                    is_fine = "GGUF progress=" in text or (
                        is_progress and not milestone
                    )
                    if interesting and (
                        (not is_fine and (not is_progress or now - last_emit > 2.0))
                        or (is_fine and now - last_emit > 3.0)
                        or (milestone and "progress=" not in text and now - last_emit > 0.5)
                    ):
                        level = (
                            "error"
                            if ("Traceback" in text or "CUDA out of memory" in text)
                            else ("info" if milestone else "log")
                        )
                        if "loss" in text.lower() or text.startswith("step="):
                            level = "train"
                        bus.emit(stage, text[:2000], level=level)
                        last_emit = now
                code = _proc.wait()
            except Exception as exc:  # noqa: BLE001
                bus.emit(stage, f"ошибка pump: {exc}", level="error", status="error")
                code = -1
            finally:
                log_f.close()
            from qwen_1c.portal.stages import STAGES

            meta = next((s for s in STAGES if s["id"] == stage), {}) or {}
            # Stub/prep stages must not become «готово» (ok) — quant/export still pending.
            if code == 0 and meta.get("stub"):
                status = "prep"
                phase_done = "подготовка"
                progress_done = None
            elif code == 0:
                status = "ok"
                phase_done = "готово"
                progress_done = 100.0
            else:
                status = "error"
                phase_done = "ошибка"
                progress_done = None
            bus.emit(
                stage,
                f"Стадия «{stage}» завершена (code={code})",
                level="info" if code == 0 else "error",
                status=status,
                detail={"returncode": code, "stub": bool(meta.get("stub"))},
            )
            try:
                bus.update_live(
                    {
                        "phase": phase_done,
                        "phase_detail": f"code={code}",
                        "progress_pct": progress_done,
                        "stage_status": status,
                        "stage": stage,
                        "last_error": None if code == 0 else f"exit {code}",
                    }
                )
            except Exception:
                pass
            with _lock:
                _run_meta["alive"] = False
                _run_meta["returncode"] = code
                _run_meta["finished_at"] = time.time()
                meta_path.write_text(
                    json.dumps(_run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                _proc = None
            # Clear summary for log panel (exit / steps / loss / full QLoRA gate)
            try:
                from qwen_1c.portal.summary import append_finish_summary

                live = (bus.read_state() or {}).get("live") or {}
                append_finish_summary(
                    stage,
                    returncode=code,
                    status=status,
                    log_path=_run_meta.get("log_path"),
                    run_id=_run_meta.get("run_id"),
                    step=live.get("step"),
                    max_steps=live.get("max_steps"),
                    loss=live.get("loss"),
                    state=bus.read_state(),
                    active=None,
                    once_key=f"{_run_meta.get('run_id')}:{stage}:runner",
                )
            except Exception:
                pass

        threading.Thread(target=_pump, daemon=True).start()
        return dict(_run_meta)
