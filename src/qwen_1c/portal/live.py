"""Live training snapshot: train status + host/GPU system stats."""

from __future__ import annotations

import json
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from qwen_1c.safety import gpu_enabled, require_job_id
from typing import Any

from qwen_1c.portal.paths import LIVE_PATH, LOGS_DIR, ROOT, STATE_PATH, STATIC_LIVE_PATH, ensure_dirs

_cpu_prime_done = False
_rate_prev: dict[str, Any] | None = None


def _fmt_rate_mbs(n: float | None) -> float | None:
    if n is None:
        return None
    return round(max(0.0, float(n)), 2)


def _compute_rates() -> dict[str, Any]:
    """Disk R/W MB/s (D: + system) and RAM swap activity proxy via counters deltas."""
    global _rate_prev
    import psutil

    now = time.time()
    dio_all = psutil.disk_io_counters(perdisk=False)
    dio_per = psutil.disk_io_counters(perdisk=True) or {}
    d_key = _disk_d_physical_key(dio_per)
    d_read = d_write = None
    if d_key and d_key in dio_per:
        d_read = dio_per[d_key].read_bytes
        d_write = dio_per[d_key].write_bytes

    swap = psutil.swap_memory()
    cur = {
        "t": now,
        "sys_r": getattr(dio_all, "read_bytes", 0) or 0,
        "sys_w": getattr(dio_all, "write_bytes", 0) or 0,
        "d_r": d_read,
        "d_w": d_write,
        "swap_in": getattr(swap, "sin", 0) or 0,
        "swap_out": getattr(swap, "sout", 0) or 0,
    }
    rates: dict[str, Any] = {
        "disk_sys_read_mbs": None,
        "disk_sys_write_mbs": None,
        "disk_d_read_mbs": None,
        "disk_d_write_mbs": None,
        "ram_swap_in_mbs": None,
        "ram_swap_out_mbs": None,
        "disk_d_device": d_key,
    }
    prev = _rate_prev
    _rate_prev = cur
    if not prev or not prev.get("t") or now <= prev["t"]:
        return rates
    dt = now - prev["t"]
    if dt < 0.2:
        return rates

    def mb_s(cur_b: int | None, prev_b: int | None) -> float | None:
        if cur_b is None or prev_b is None:
            return None
        return _fmt_rate_mbs((cur_b - prev_b) / dt / (1024 * 1024))

    rates["disk_sys_read_mbs"] = mb_s(cur["sys_r"], prev["sys_r"])
    rates["disk_sys_write_mbs"] = mb_s(cur["sys_w"], prev["sys_w"])
    rates["disk_d_read_mbs"] = mb_s(cur["d_r"], prev["d_r"])
    rates["disk_d_write_mbs"] = mb_s(cur["d_w"], prev["d_w"])
    # sin/sout are cumulative bytes on Linux; on Windows often 0 — still expose
    rates["ram_swap_in_mbs"] = mb_s(cur["swap_in"], prev["swap_in"])
    rates["ram_swap_out_mbs"] = mb_s(cur["swap_out"], prev["swap_out"])
    return rates


@lru_cache(maxsize=1)
def _disk_d_physical_key_cached(keys_tuple: tuple[str, ...]) -> str | None:
    keys = set(keys_tuple)
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$p=Get-Partition -DriveLetter D -ErrorAction SilentlyContinue | Select-Object -First 1;"
                "if($p){'PhysicalDrive'+$p.DiskNumber}",
            ],
            text=True,
            timeout=8,
            cwd=str(ROOT),
        ).strip()
        if out in keys:
            return out
    except Exception:
        pass
    # fallback: first PhysicalDrive*
    for k in keys_tuple:
        if k.startswith("PhysicalDrive"):
            return k
    return keys_tuple[0] if keys_tuple else None


def _disk_d_physical_key(dio_per: dict[str, Any]) -> str | None:
    if not dio_per:
        return None
    return _disk_d_physical_key_cached(tuple(sorted(dio_per.keys())))

_RE_LOAD = re.compile(r"Loading weights:\s+(\d+)%", re.I)
_RE_TOKEN = re.compile(r"Tokenizing\s+(\w+)\s+dataset:\s+(\d+)%", re.I)
_RE_TRUNC = re.compile(r"Truncating\s+(\w+)\s+dataset:\s+(\d+)%", re.I)
_RE_TRAIN_BAR = re.compile(r"^\s*(\d+)%\|")
_RE_STEPS_BAR = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")
_RE_LOSS_JSON = re.compile(
    r"['\"]loss['\"]\s*:\s*([0-9.eE+-]+).*?['\"](?:epoch|learning_rate)['\"]|"
    r"step=(\d+).*?loss=([0-9.eE+-]+)|"
    r"\{\s*'loss':\s*([0-9.eE+-]+)",
    re.I,
)
_RE_STEP_LOSS = re.compile(r"step=(\d+)\s*\|\s*loss=([0-9.eE+-]+)", re.I)
_RE_SMOKE = re.compile(r"SMOKE mode:\s*max_steps=(\d+)", re.I)
_RE_LOADING = re.compile(r"Loading \(peft|Loading \(peft/bnb", re.I)
_RE_TRAIN_BEGIN = re.compile(r"Trainer:\s*train begin|^\s*0%\|\s*\|\s*0/", re.I)
_RE_TRAIN_END = re.compile(r"Trainer:\s*train end|train_runtime", re.I)
_RE_TRACE = re.compile(r"Traceback \(most recent call last\)|CUDA out of memory|Error", re.I)


@lru_cache(maxsize=1)
def _cpu_name() -> str:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name).Trim()",
            ],
            text=True,
            timeout=8,
            cwd=str(ROOT),
        ).strip()
        if out:
            return out
    except Exception:
        pass
    try:
        import platform

        return platform.processor() or "CPU"
    except Exception:
        return "CPU"


def _cpu_temp_c() -> float | None:
    """Best-effort on Windows; often unavailable without HW monitor."""
    try:
        import psutil

        temps = psutil.sensors_temperatures(fahrenheit=False) or {}
        for _name, entries in temps.items():
            for e in entries:
                if e.current is not None:
                    return float(e.current)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$z=Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction SilentlyContinue | Select-Object -First 1; if($z){[math]::Round(($z.CurrentTemperature/10.0)-273.15,1)}",
            ],
            text=True,
            timeout=8,
            cwd=str(ROOT),
        ).strip()
        if out:
            val = float(out.replace(",", "."))
            # ACPI thermal zone is often a board sensor; accept plausible range
            if 0 < val < 120:
                return val
    except Exception:
        pass
    return None


def system_stats() -> dict[str, Any]:
    global _cpu_prime_done
    try:
        import psutil

        if not _cpu_prime_done:
            psutil.cpu_percent(interval=None)
            _cpu_prime_done = True
            time.sleep(0.15)
        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(str(ROOT.anchor or ROOT))
        rates = _compute_rates()
        return {
            "ok": True,
            "cpu": {
                "name": _cpu_name(),
                "usage_pct": round(cpu_pct, 1),
                "cores_logical": psutil.cpu_count(logical=True),
                "cores_physical": psutil.cpu_count(logical=False),
                "temp_c": _cpu_temp_c(),
            },
            "ram": {
                "used_gb": round(vm.used / (1024**3), 2),
                "total_gb": round(vm.total / (1024**3), 2),
                "pct": round(vm.percent, 1),
                # proxy: swap page activity (часто 0 на Windows без давления памяти)
                "swap_in_mbs": rates.get("ram_swap_in_mbs"),
                "swap_out_mbs": rates.get("ram_swap_out_mbs"),
            },
            "disk_d": {
                "free_gb": round(disk.free / (1024**3), 1),
                "total_gb": round(disk.total / (1024**3), 1),
                "used_pct": round(disk.percent, 1),
                "read_mbs": rates.get("disk_d_read_mbs"),
                "write_mbs": rates.get("disk_d_write_mbs"),
                "device": rates.get("disk_d_device"),
            },
            "disk_sys": {
                "read_mbs": rates.get("disk_sys_read_mbs"),
                "write_mbs": rates.get("disk_sys_write_mbs"),
            },
            "rates": rates,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def nvidia_smi() -> dict[str, Any]:
    if not gpu_enabled(): return {"ok": False, "error": "CPU preview mode"}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,"
                "temperature.gpu,power.draw,pcie.link.gen.gpucurrent,pcie.link.width.current,"
                "clocks.current.memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            cwd=str(ROOT),
        ).strip()
        # name, used, total, util.gpu, util.mem, temp, power, pcie.gen, pcie.width, mem.clock
        parts = [p.strip() for p in out.split(",")]

        def fnum(i: int) -> float | None:
            if i >= len(parts):
                return None
            try:
                return float(parts[i])
            except ValueError:
                return None

        name = parts[0] if parts else "GPU"
        used = fnum(1) or 0.0
        total = fnum(2) or 24576.0
        util = fnum(3)
        mem_util = fnum(4)
        temp = fnum(5)
        power = fnum(6)
        pcie_gen = fnum(7)
        pcie_width = fnum(8)
        mem_clock = fnum(9)
        return {
            "ok": True,
            "name": name,
            "mem_used_mb": used,
            "mem_total_mb": total,
            "mem_pct": round(100.0 * used / total, 1) if total else 0.0,
            "util_pct": util,
            "mem_util_pct": mem_util,
            "temp_c": temp,
            "power_w": power,
            "pcie_gen": int(pcie_gen) if pcie_gen is not None else None,
            "pcie_width": int(pcie_width) if pcie_width is not None else None,
            "mem_clock_mhz": int(mem_clock) if mem_clock is not None else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def _tail_lines(path: Path, max_bytes: int = 120_000) -> list[str]:
    if not path.is_file():
        return []
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    text = data.decode("utf-8", errors="replace")
    return text.splitlines()


def parse_log_lines(lines: list[str]) -> dict[str, Any]:
    phase = "ожидание"
    phase_detail = ""
    progress_pct: float | None = None
    max_steps: int | None = None
    step: int | None = None
    loss: float | None = None
    lr: float | None = None
    last_error: str | None = None
    load_pct: float | None = None

    for line in lines:
        m = _RE_SMOKE.search(line)
        if m:
            max_steps = int(m.group(1))
            phase = "старт smoke"
            phase_detail = f"max_steps={max_steps}"

        if line.startswith("MERGE phase="):
            # e.g. MERGE phase=load_base … / MERGE phase=shard 3/18 …
            rest = line[len("MERGE phase=") :].strip()
            name = rest.split()[0] if rest else "merge"
            phase = f"merge:{name}"
            phase_detail = rest[:160]
            sm = re.search(r"\bshard\s+(\d+)\s*/\s*(\d+)", rest, re.I)
            if sm:
                cur_s, max_s = int(sm.group(1)), int(sm.group(2))
                if max_s > 0:
                    progress_pct = 100.0 * cur_s / max_s
        if line.startswith("MERGE OK"):
            phase = "merge:готово"
            phase_detail = line.strip()[:160]
            progress_pct = 100.0

        if line.startswith("GGUF phase="):
            rest = line[len("GGUF phase=") :].strip()
            name = rest.split()[0] if rest else "gguf"
            phase = f"gguf:{name}"
            phase_detail = rest[:160]
            # coarse progress across pipeline phases
            order = {"text_hf": 12, "convert": 35, "quantize": 80, "mmproj": 96}
            for key, pct in order.items():
                if name.startswith(key):
                    progress_pct = float(pct)
                    break
        # Fine-grained: GGUF progress=42.5 phase=convert size_gb=21.2/54.6
        gpm = re.search(r"GGUF progress=([\d.]+)", line)
        if gpm:
            local = float(gpm.group(1))
            phm = re.search(r"phase=(\S+)", line)
            sub = (phm.group(1) if phm else "").lower()
            if sub.startswith("text"):
                progress_pct = 2.0 + 0.18 * local
                phase = "gguf:text_hf"
            elif sub.startswith("convert"):
                progress_pct = 20.0 + 0.55 * local
                phase = "gguf:convert"
            elif sub.startswith("quant"):
                progress_pct = 75.0 + 0.20 * local
                phase = "gguf:quantize"
            else:
                progress_pct = local
                phase = f"gguf:{sub or 'progress'}"
            phase_detail = line.strip()[:180]
        if line.startswith("GGUF note:") or line.startswith("GGUF warn:"):
            phase_detail = line.strip()[:180]
            if phase.startswith("ожидание"):
                phase = "gguf"
        if line.startswith("GGUF OK"):
            phase = "gguf:готово"
            phase_detail = line.strip()[:160]
            progress_pct = 100.0
        if line.startswith("TEXT_HF shard"):
            sm = re.search(r"shard\s+(\d+)\s*/\s*(\d+)", line)
            if sm:
                progress_pct = 5.0 + 20.0 * int(sm.group(1)) / max(1, int(sm.group(2)))
                phase = "gguf:text_hf"
                phase_detail = line.strip()[:160]
        # llama-quantize bare: [ 120/ 866] …
        qm = re.search(r"\[\s*(\d+)\s*/\s*(\d+)\]", line)
        if qm and ("converting to" in line.lower() or "blk." in line or "output." in line):
            cur_q, max_q = int(qm.group(1)), max(1, int(qm.group(2)))
            progress_pct = 75.0 + 20.0 * cur_q / max_q
            phase = "gguf:quantize"
            phase_detail = f"tensor {cur_q}/{max_q}"
            step = cur_q
            max_steps = max_q

        # Eval probes: PROBE progress=2/5 id=…
        pm = re.search(r"PROBE progress=(\d+)\s*/\s*(\d+)", line)
        if pm:
            cur_p, max_p = int(pm.group(1)), int(pm.group(2))
            phase = "eval probes"
            phase_detail = f"{cur_p}/{max_p}"
            if max_p > 0:
                progress_pct = 100.0 * cur_p / max_p
        if line.startswith("[probe]") and (" PASS" in line or " FAIL" in line):
            phase = "eval probes"
            phase_detail = line.strip()[:160]

        if _RE_LOADING.search(line):
            phase = "загрузка модели"
            phase_detail = "Qwen3_5ForCausalLM 4bit"

        m = _RE_LOAD.search(line)
        if m:
            load_pct = float(m.group(1))
            progress_pct = load_pct
            phase = "загрузка весов"
            phase_detail = f"{load_pct:.0f}%"

        m = _RE_TOKEN.search(line)
        if m:
            progress_pct = float(m.group(2))
            phase = f"токенизация {m.group(1)}"
            phase_detail = f"{progress_pct:.0f}%"

        m = _RE_TRUNC.search(line)
        if m:
            progress_pct = float(m.group(2))
            phase = f"truncation {m.group(1)}"
            phase_detail = f"{progress_pct:.0f}%"

        if "trainable params" in line.lower() or "Trainable params" in line:
            phase = "LoRA готов"
            phase_detail = line.strip()[:160]

        if _RE_TRAIN_BEGIN.search(line):
            phase = "обучение"
            phase_detail = "train begin"

        m = _RE_STEP_LOSS.search(line)
        if m:
            step = int(m.group(1))
            try:
                loss = float(m.group(2))
            except ValueError:
                pass
            phase = "обучение"
            if max_steps:
                progress_pct = 100.0 * step / max_steps
            phase_detail = f"step {step}" + (f"/{max_steps}" if max_steps else "")

        # HF Trainer dict-style logs in stdout
        if "'loss'" in line or '"loss"' in line:
            lm = re.search(r"['\"]loss['\"]\s*:\s*([0-9.eE+-]+)", line)
            sm = re.search(r"['\"]epoch['\"]\s*:\s*([0-9.eE+-]+)", line)
            lrm = re.search(r"['\"]learning_rate['\"]\s*:\s*([0-9.eE+-]+)", line)
            if lm:
                try:
                    loss = float(lm.group(1))
                except ValueError:
                    pass
                phase = "обучение"
            if lrm:
                try:
                    lr = float(lrm.group(1))
                except ValueError:
                    pass

        m = _RE_TRAIN_BAR.search(line)
        if m and phase in ("обучение", "train begin", "старт smoke", "загрузка модели", "LoRA готов"):
            progress_pct = float(m.group(1))
            phase = "обучение"

        m = _RE_STEPS_BAR.search(line)
        if m:
            step = int(m.group(1))
            max_steps = int(m.group(2))
            phase = "обучение"
            progress_pct = 100.0 * step / max_steps if max_steps else progress_pct
            phase_detail = f"step {step}/{max_steps}"

        if _RE_TRAIN_END.search(line):
            phase = "завершение"
            phase_detail = line.strip()[:160]

        if "Traceback" in line or "CUDA out of memory" in line:
            last_error = line.strip()[:300]
            phase = "ошибка"
            phase_detail = last_error

    return {
        "phase": phase,
        "phase_detail": phase_detail,
        "progress_pct": progress_pct,
        "load_pct": load_pct,
        "max_steps": max_steps,
        "step": step,
        "loss": loss,
        "lr": lr,
        "last_error": last_error,
    }


def build_snapshot(run_id: str | None = None, stage: str | None = None) -> dict[str, Any]:
    ensure_dirs()
    state: dict[str, Any] = {}
    if STATE_PATH.exists():
        try:
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    run_id = run_id or state.get("run_id")
    stage = stage or state.get("current_stage")
    if run_id:
        try: require_job_id(str(run_id), portal=True)
        except ValueError: run_id=None
    log_path = LOGS_DIR / f"{run_id}.log" if run_id else None
    if log_path and (log_path.is_symlink() or log_path.resolve().parent != LOGS_DIR.resolve()): log_path=None
    lines = _tail_lines(log_path) if log_path else []
    parsed = parse_log_lines(lines)
    gpu = nvidia_smi()
    host = system_stats() if gpu_enabled() else {"ok": False, "error": "CPU preview mode"}

    log_mtime = None
    log_silence_sec = None
    if log_path and log_path.is_file():
        log_mtime = log_path.stat().st_mtime
        log_silence_sec = round(time.time() - log_mtime, 1)

    gpu_busy = bool(gpu.get("ok") and (gpu.get("util_pct") or 0) >= 30)
    silent = log_silence_sec is not None and log_silence_sec >= 30
    stage_for_hb = stage or state.get("current_stage") or ""
    is_train_stage = stage_for_hb in ("smoke", "full_qlora")
    heartbeat_note = None
    if is_train_stage and silent and gpu_busy and (
        parsed.get("step") in (None, 0) or parsed.get("loss") is None
    ):
        heartbeat_note = (
            f"GPU занят ({gpu.get('util_pct')}%), лог молчит {int(log_silence_sec)}с — "
            "вероятнее всего идёт 1-й optimizer step (медленные fallback-ядра "
            "causal_conv1d / flash-linear-attention). Это не зависание портала."
        )
        if not parsed.get("phase_detail") or parsed.get("phase") == "обучение":
            parsed["phase_detail"] = (
                f"step {parsed.get('step') or 0}/{parsed.get('max_steps') or '?'} · "
                f"ждём stdout · silence {int(log_silence_sec)}s"
            )
    elif is_train_stage and silent and not gpu_busy:
        heartbeat_note = (
            f"Лог молчит {int(log_silence_sec)}с и GPU почти простаивает — проверьте процесс."
        )

    stage_id = stage or ""
    is_train = stage_id in ("smoke", "full_qlora")
    stage_msg = (state.get("stages") or {}).get(stage_id, {}).get("message")
    live_prev = state.get("live") or {}

    # Keep fresher runner patches when log has only coarse phase (e.g. convert without % yet)
    if live_prev.get("stage") == stage_id or not stage_id:
        if parsed.get("phase") in (None, "ожидание") and live_prev.get("phase"):
            parsed["phase"] = live_prev["phase"]
            if live_prev.get("phase_detail"):
                parsed["phase_detail"] = live_prev["phase_detail"]
        prev_pct = live_prev.get("progress_pct")
        cur_pct = parsed.get("progress_pct")
        if prev_pct is not None and (cur_pct is None or float(prev_pct) > float(cur_pct)):
            # Don't go backwards if runner already pushed fine progress
            if live_prev.get("phase") == parsed.get("phase") or cur_pct is None:
                parsed["progress_pct"] = prev_pct
                if live_prev.get("phase_detail") and (
                    not parsed.get("phase_detail")
                    or "progress=" in str(live_prev.get("phase_detail"))
                ):
                    parsed["phase_detail"] = live_prev["phase_detail"]

    snap = {
        "ts": time.time(),
        "run_id": run_id,
        "stage": stage,
        "stage_status": (state.get("stages") or {}).get(stage or "", {}).get("status"),
        "stage_message": stage_msg,
        "gpu": gpu,
        "host": host,
        "log_path": str(log_path) if log_path else None,
        "log_mtime": log_mtime,
        "log_silence_sec": log_silence_sec,
        "heartbeat_ts": time.time(),
        "heartbeat_note": heartbeat_note,
        "ui_note": (
            "Метрики/журнал = stdout стадии + GPU/host. Train: [progress]/heartbeat; "
            "GGUF/merge: GGUF progress= / MERGE phase=."
        ),
        "accum": parsed.get("accum") or live_prev.get("accum") or 16,
        **parsed,
    }
    # Prefer callback live patches when present (train)
    for k in ("train_phase", "microbatch", "accum", "loss", "lr", "last_logs", "eta_sec", "step_dt_sec"):
        if live_prev.get(k) is not None and snap.get(k) is None:
            snap[k] = live_prev[k]

    # IMPORTANT: train heartbeat must NOT overwrite GGUF/merge/eval phase_detail
    if is_train:
        guess = _progress_guess(snap)
        snap["train_phase"] = snap.get("train_phase") or guess.get("train_phase")
        snap["on_step_sec"] = guess.get("on_step_sec")
        if guess.get("eta_sec") is not None:
            snap["eta_sec"] = guess["eta_sec"]
        if guess.get("progress_line"):
            snap["phase_detail"] = guess["progress_line"]
            snap["progress_line"] = guess["progress_line"]
        if heartbeat_note is None and snap.get("train_phase"):
            snap["heartbeat_note"] = (
                f"{snap.get('train_phase')} · step {snap.get('step')}/{snap.get('max_steps')} · "
                f"on_step {snap.get('on_step_sec')}s · GPU {gpu.get('util_pct')}%"
            )
    else:
        # Export / probes / verify: surface stage message as focus
        focus = snap.get("phase_detail") or stage_msg or snap.get("phase") or ""
        snap["focus"] = str(focus)[:220]
        snap["progress_line"] = (
            f"{snap.get('phase') or stage_id}: {snap.get('phase_detail') or ''}".strip()
        )
        if heartbeat_note is None and silent:
            rates = (host.get("rates") or {}) if isinstance(host, dict) else {}
            cpu = (host.get("cpu") or {}) if isinstance(host, dict) else {}
            snap["heartbeat_note"] = (
                f"{snap.get('phase') or stage_id}: лог молчит {int(log_silence_sec or 0)}с · "
                f"D:↑ {rates.get('disk_d_write_mbs') or '—'} MB/s · "
                f"CPU {cpu.get('usage_pct') if isinstance(cpu, dict) else '—'}% · "
                f"это нормально при записи BF16/quant без tqdm-newline"
            )
        elif heartbeat_note is None and snap.get("phase") not in (None, "ожидание", "готово"):
            snap["heartbeat_note"] = snap.get("progress_line")
    return snap


def _progress_guess(snap: dict[str, Any]) -> dict[str, Any]:
    """Infer train_phase / ETA while stdout is silent (current run without new callbacks)."""
    gpu = snap.get("gpu") or {}
    util = float(gpu.get("util_pct") or 0)
    step = snap.get("step")
    max_s = snap.get("max_steps")
    loss = snap.get("loss")
    silence = snap.get("log_silence_sec")
    # Track step dwell time in sidecar next to live.json
    dwell_path = LIVE_PATH.with_suffix(".step_dwell.json")
    now = time.time()
    dwell = {"step": step, "since": now}
    if dwell_path.exists():
        try:
            prev = json.loads(dwell_path.read_text(encoding="utf-8"))
            if prev.get("step") == step:
                dwell = prev
            else:
                dwell_path.write_text(json.dumps({"step": step, "since": now}), encoding="utf-8")
        except Exception:
            pass
    else:
        try:
            dwell_path.write_text(json.dumps(dwell), encoding="utf-8")
        except Exception:
            pass
    on_step_sec = round(now - float(dwell.get("since") or now), 1)

    train_phase = snap.get("train_phase")
    if not train_phase:
        if util >= 50 and loss is None:
            train_phase = "forward_backward?"
        elif util >= 50 and loss is not None:
            train_phase = "training"
        elif util < 15 and silence and silence > 60:
            train_phase = "idle_or_stuck?"
        else:
            train_phase = snap.get("phase") or "unknown"

    eta_sec = None
    # Rough ETA: if we have finished steps with known dwell, extrapolate (weak for step 0→1)
    if isinstance(step, int) and isinstance(max_s, int) and max_s > step and step >= 1 and on_step_sec > 30:
        # assume current step duration ≈ on_step_sec so far is lower bound; use it as crude avg
        eta_sec = round(on_step_sec * (max_s - step), 1)

    accum = snap.get("accum") or 16
    micro = snap.get("microbatch")
    detail = (
        f"phase={train_phase} step={step}/{max_s} "
        f"micro={micro if micro is not None else '?'}/{accum} "
        f"on_step={on_step_sec}s loss={loss} "
        f"gpu={util}% temp={gpu.get('temp_c')}C vram={gpu.get('mem_used_mb')}/{gpu.get('mem_total_mb')} "
        f"power={gpu.get('power_w')}W"
    )
    if eta_sec is not None:
        detail += f" ETA~{eta_sec/60:.1f}min(crude)"
    return {
        "train_phase": train_phase,
        "on_step_sec": on_step_sec,
        "eta_sec": eta_sec,
        "progress_line": detail,
    }


def append_heartbeat_to_log(snap: dict[str, Any], *, min_interval_sec: float = 15.0) -> bool:
    """Append progress/heartbeat lines so UI moves while GPU computes (current run safe)."""
    log_path = snap.get("log_path")
    if not log_path:
        return False
    path = Path(log_path)
    if not path.is_file():
        return False
    stamp = path.with_suffix(path.suffix + ".hb")
    now = time.time()
    if stamp.exists():
        try:
            if now - stamp.stat().st_mtime < min_interval_sec:
                return False
        except OSError:
            pass
    host = snap.get("host") or {}
    stage_id = snap.get("stage") or ""
    is_train = stage_id in ("smoke", "full_qlora")
    if is_train:
        guess = _progress_guess(snap)
        snap["train_phase"] = guess.get("train_phase")
        snap["on_step_sec"] = guess.get("on_step_sec")
        if guess.get("eta_sec") is not None:
            snap["eta_sec"] = guess["eta_sec"]
        if guess.get("progress_line"):
            snap["phase_detail"] = guess["progress_line"]
        detail = guess.get("progress_line")
    else:
        rates = host.get("rates") or {}
        detail = (
            f"phase={snap.get('phase')} {snap.get('phase_detail') or ''} "
            f"pct={snap.get('progress_pct')} "
            f"D↑={rates.get('disk_d_write_mbs')}MB/s "
            f"cpu={((host.get('cpu') or {}).get('usage_pct'))}%"
        ).strip()
        snap["progress_line"] = detail
    last = snap.get("last_logs") or {}
    last_bits = ""
    if last:
        last_bits = " last_logs=" + ",".join(f"{k}={v}" for k, v in list(last.items())[:4])
    line = (
        f"[progress] {time.strftime('%H:%M:%S')} {detail}"
        f" cpu={((host.get('cpu') or {}).get('usage_pct'))}%"
        f"{last_bits}\n"
    )
    # Keep legacy tag too for older UI filters
    hb = (
        f"[heartbeat] {time.strftime('%H:%M:%S')} {detail} "
        f"silence={snap.get('log_silence_sec')}s\n"
    )
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.write(hb)
        stamp.write_text(str(now), encoding="utf-8")
        return True
    except OSError:
        return False


def write_snapshot(snap: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_dirs()
    snap = snap or build_snapshot()
    text = json.dumps(snap, ensure_ascii=False, indent=2)
    LIVE_PATH.write_text(text, encoding="utf-8")
    try:
        STATIC_LIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATIC_LIVE_PATH.write_text(text, encoding="utf-8")
    except OSError:
        pass
    return snap
