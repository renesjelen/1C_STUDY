"""HuggingFace TrainerCallback → portal events (newline stdout + bus)."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import sys
import time
from typing import Any


def _gpu_brief() -> dict[str, Any]:
    try:
        from qwen_1c.portal.live import nvidia_smi

        g = nvidia_smi()
        if not g.get("ok"):
            return {}
        return {
            "gpu_util": g.get("util_pct"),
            "gpu_temp": g.get("temp_c"),
            "vram": f"{g.get('mem_used_mb')}/{g.get('mem_total_mb')}",
            "power_w": g.get("power_w"),
        }
    except Exception:
        return {}


def _line(msg: str) -> None:
    """Force a real newline so portal runner tee / UI sees progress (not tqdm \\r)."""
    # Windows consoles often use cp1251; avoid UnicodeEncodeError on arrows etc.
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = msg.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, flush=True)
    sys.stdout.flush()


def make_portal_callback(stage: str = "full_qlora"):
    try:
        from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
    except Exception:
        return None

    from qwen_1c.portal import bus

    class PortalCallback(TrainerCallback):
        def __init__(self):
            self._train_t0 = time.time()
            self._step_t0 = time.time()
            self._sub_i = 0
            self._last_logs: dict[str, Any] = {}
            self._step_secs: list[float] = []

        def _emit(self, message: str, *, level: str = "train", detail: dict | None = None, status: str | None = None):
            _line(f"[train] {message}")
            bus.emit(stage, message, level=level, detail=detail or {}, status=status)

        def _live(self, patch: dict[str, Any]) -> None:
            patch = dict(patch)
            patch.update({k: v for k, v in _gpu_brief().items() if v is not None})
            if self._last_logs:
                patch["last_logs"] = dict(self._last_logs)
            bus.update_live(patch)

        def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            self._train_t0 = time.time()
            accum = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
            self._emit(
                f"train begin max_steps={args.max_steps} accum={accum} "
                f"(microbatch 1..{accum} -> 1 optimizer step)",
                status="running",
                detail={"max_steps": args.max_steps, "accum": accum},
            )
            self._live(
                {
                    "phase": "обучение",
                    "train_phase": "begin",
                    "phase_detail": f"max_steps={args.max_steps} accum={accum}",
                    "max_steps": args.max_steps,
                    "accum": accum,
                    "microbatch": 0,
                    "step": 0,
                }
            )

        def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            self._step_t0 = time.time()
            self._sub_i = 0
            nxt = int(state.global_step) + 1
            accum = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
            self._emit(
                f"step {nxt}/{args.max_steps} begin | phase=forward/backward | microbatch 0/{accum}",
                detail={"step": nxt, "train_phase": "forward_backward"},
            )
            self._live(
                {
                    "phase": "обучение",
                    "train_phase": "forward_backward",
                    "phase_detail": f"step {nxt}/{args.max_steps} · micro 0/{accum}",
                    "step": state.global_step,
                    "next_step": nxt,
                    "max_steps": args.max_steps,
                    "accum": accum,
                    "microbatch": 0,
                }
            )

        def on_substep_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            self._sub_i += 1
            accum = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
            nxt = int(state.global_step) + 1
            # Every microbatch — visible progress (newline)
            self._emit(
                f"step {nxt}/{args.max_steps} | phase=forward/backward | microbatch {self._sub_i}/{accum}",
                detail={"step": nxt, "microbatch": self._sub_i, "accum": accum},
            )
            self._live(
                {
                    "train_phase": "forward_backward",
                    "phase_detail": f"step {nxt}/{args.max_steps} · micro {self._sub_i}/{accum}",
                    "microbatch": self._sub_i,
                    "accum": accum,
                    "next_step": nxt,
                    "max_steps": args.max_steps,
                }
            )

        def on_pre_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            nxt = int(state.global_step) + 1
            self._emit(
                f"step {nxt}/{args.max_steps} | phase=optimizer",
                detail={"train_phase": "optimizer"},
            )
            self._live(
                {
                    "train_phase": "optimizer",
                    "phase_detail": f"step {nxt}/{args.max_steps} · optimizer",
                    "next_step": nxt,
                }
            )

        def on_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            # global_step usually already advanced here
            step = int(state.global_step)
            self._emit(
                f"step {step}/{args.max_steps} | phase=optimizer done",
                detail={"train_phase": "optimizer_done", "step": step},
            )

        def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            dt = time.time() - self._step_t0
            self._step_secs.append(dt)
            if len(self._step_secs) > 20:
                self._step_secs = self._step_secs[-20:]
            step = int(state.global_step)
            max_s = int(args.max_steps or 0) or None
            avg = sum(self._step_secs) / len(self._step_secs)
            eta = None
            if max_s and step < max_s:
                eta = avg * (max_s - step)
            parts = [f"step {step}/{max_s or '?'} end", f"dt={dt:.1f}s", f"avg={avg:.1f}s/step"]
            if eta is not None:
                parts.append(f"ETA≈{eta / 60:.1f}min")
            if self._last_logs.get("loss") is not None:
                parts.append(f"loss={self._last_logs['loss']}")
            msg = " | ".join(parts)
            self._emit(msg, detail={"step_dt": dt, "eta_sec": eta, "logs": self._last_logs})
            patch: dict[str, Any] = {
                "phase": "обучение",
                "train_phase": "step_end",
                "phase_detail": msg,
                "step": step,
                "max_steps": max_s,
                "step_dt_sec": round(dt, 2),
                "step_avg_sec": round(avg, 2),
                "eta_sec": round(eta, 1) if eta is not None else None,
                "microbatch": self._sub_i,
            }
            if self._last_logs.get("loss") is not None:
                try:
                    patch["loss"] = float(self._last_logs["loss"])
                except (TypeError, ValueError):
                    pass
            if max_s:
                patch["progress_pct"] = round(100.0 * step / max_s, 1)
            self._live(patch)

        def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
            logs = logs or {}
            self._last_logs = {k: v for k, v in logs.items() if v is not None}
            loss = logs.get("loss")
            lr = logs.get("learning_rate")
            step = state.global_step
            parts = [f"step={step}"]
            if loss is not None:
                parts.append(f"loss={loss:.4f}" if isinstance(loss, float) else f"loss={loss}")
            if lr is not None:
                parts.append(f"lr={lr:.2e}" if isinstance(lr, float) else f"lr={lr}")
            g = _gpu_brief()
            if g.get("gpu_util") is not None:
                parts.append(f"gpu={g['gpu_util']}%")
            if g.get("gpu_temp") is not None:
                parts.append(f"temp={g['gpu_temp']}C")
            msg = " | ".join(parts)
            self._emit(msg, detail=dict(self._last_logs) | g)
            patch: dict[str, Any] = {
                "phase": "обучение",
                "train_phase": "log",
                "phase_detail": msg,
                "step": step,
                "max_steps": args.max_steps,
                "last_logs": dict(self._last_logs),
            }
            if loss is not None:
                try:
                    patch["loss"] = float(loss)
                except (TypeError, ValueError):
                    pass
            if lr is not None:
                try:
                    patch["lr"] = float(lr)
                except (TypeError, ValueError):
                    pass
            if args.max_steps:
                patch["progress_pct"] = round(100.0 * step / args.max_steps, 1)
            self._live(patch)

        def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
            elapsed = time.time() - self._train_t0
            self._emit(
                f"train end steps={state.global_step} elapsed={elapsed / 60:.1f}min",
                detail={"elapsed_sec": elapsed},
            )
            self._live(
                {
                    "phase": "завершение",
                    "train_phase": "end",
                    "phase_detail": f"steps={state.global_step}",
                    "step": state.global_step,
                }
            )

    return PortalCallback()
