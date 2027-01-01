"""Фоновые задания: prepare / train / export / map."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from qwen_1c.safety import gpu_enabled, require_job_id, workspace_path
from typing import Any, Literal

from qwen_1c.studio.paths import JOBS_DIR, ROOT, ensure_dirs

JobKind = Literal["prepare", "train", "export", "map"]

_active: dict[str, subprocess.Popen] = {}


@dataclass
class JobRecord:
    id: str
    kind: JobKind
    status: str  # queued|running|ok|error|stopped
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    command: list[str] = field(default_factory=list)
    log_path: str = ""
    pid: int | None = None
    returncode: int | None = None
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def path(self) -> Path:
        return JOBS_DIR / f"{self.id}.json"


def _python() -> str:
    return sys.executable


def _save(job: JobRecord) -> None:
    ensure_dirs()
    job.path().write_text(json.dumps(asdict(job), ensure_ascii=False, indent=2), encoding="utf-8")


def _load(job_id: str) -> JobRecord | None:
    try: require_job_id(job_id)
    except ValueError: return None
    path = JOBS_DIR / f"{job_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return JobRecord(**data)


def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
    ensure_dirs()
    files = sorted(JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict[str, Any]] = []
    for path in files[:limit]:
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return out


def get_job(job_id: str) -> dict[str, Any] | None:
    job = _load(job_id)
    if not job:
        return None
    # обновить статус живого процесса
    proc = _active.get(job_id)
    if proc is not None and job.status == "running":
        code = proc.poll()
        if code is not None:
            job.status = "ok" if code == 0 else "error"
            job.returncode = code
            job.finished_at = time.time()
            job.pid = proc.pid
            _active.pop(job_id, None)
            _save(job)
    return asdict(job)


def read_log(job_id: str, *, tail: int = 200) -> str:
    job = _load(job_id)
    if not job or not job.log_path:
        return ""
    path = JOBS_DIR / f"{job_id}.log"
    if not path.is_file() or path.is_symlink() or path.resolve().parent != JOBS_DIR.resolve(): return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 256 * 1024))
        lines = f.read(256 * 1024).decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail:])


def _command_for(kind: JobKind, meta: dict[str, Any]) -> list[str]:
    py = _python()
    env_pythonpath = str(ROOT / "src")
    # Передаём через cmd-обёртку не нужно — Popen env
    if kind == "prepare":
        return [py, str(ROOT / "scripts" / "prepare_data.py")]
    if kind == "train":
        cfg = meta.get("config") or "configs/train_qlora.yaml"
        return [py, str(ROOT / "scripts" / "train.py"), "--config", cfg]
    if kind == "export":
        mode = meta.get("mode") or "lora"
        cfg = meta.get("config") or "configs/train_qlora.yaml"
        return [py, str(ROOT / "scripts" / "export_model.py"), "--config", cfg, "--mode", mode]
    if kind == "map":
        raise RuntimeError("MAP_PR_AI is optional: install and run it explicitly; no automatic execution in the preview.")
    raise ValueError(f"unknown kind: {kind}")


def start_job(kind: JobKind, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_dirs()
    meta = meta or {}
    if kind in {"train", "export"} and (not gpu_enabled() or meta.get("confirm") is not True):
        raise RuntimeError("Enable GPU and explicitly confirm the heavy job")
    if meta.get("config") and Path(meta["config"]).resolve() != (ROOT / "configs/train_qlora.yaml").resolve():
        raise RuntimeError("Only the project configuration can be used by the UI")
    # один активный heavy-job за раз
    for jid, proc in list(_active.items()):
        if proc.poll() is None:
            raise RuntimeError(f"Уже выполняется задание {jid}")
        _active.pop(jid, None)

    job_id = uuid.uuid4().hex[:12]
    log_path = JOBS_DIR / f"{job_id}.log"
    cmd = _command_for(kind, meta)
    job = JobRecord(
        id=job_id,
        kind=kind,
        status="running",
        created_at=time.time(),
        started_at=time.time(),
        command=cmd,
        log_path=str(log_path),
        meta=meta,
    )

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    log_f = log_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
    except OSError as exc:
        log_f.close()
        job.status = "error"
        job.error = str(exc)
        job.finished_at = time.time()
        _save(job)
        raise

    job.pid = proc.pid
    _active[job_id] = proc
    _save(job)

    # неблокирующе закрывать файл нельзя — процесс пишет в него; держим ссылку на handle через proc
    proc._studio_log = log_f  # type: ignore[attr-defined]
    return asdict(job)


def stop_job(job_id: str) -> dict[str, Any]:
    job = _load(job_id)
    if not job:
        raise FileNotFoundError(job_id)
    proc = _active.get(job_id)
    if proc is None or proc.poll() is not None:
        job.status = "stopped" if job.status == "running" else job.status
        job.finished_at = time.time()
        _save(job)
        return asdict(job)
    if os.name == "nt":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    job.status = "stopped"
    job.returncode = proc.returncode
    job.finished_at = time.time()
    _active.pop(job_id, None)
    handle = getattr(proc, "_studio_log", None)
    if handle:
        try:
            handle.close()
        except OSError:
            pass
    _save(job)
    return asdict(job)
