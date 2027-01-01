"""Convert merged HF → GGUF and quantize (llama.cpp)."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from qwen_1c.safety import require_gpu, workspace_path, simple_filename, fresh_dir
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[3]

# User-facing target → llama-quantize type (UD-Q4_K_XL is Unsloth Dynamic, not in llama.cpp)
QUANT_MAP = {
    "UD-Q4_K_XL": "Q4_K_M",
    "UD-Q4_K_S": "Q4_K_S",
    "Q4_K_XL": "Q4_K_M",
    "q4_k_xl": "Q4_K_M",
    "Q4_K_M": "Q4_K_M",
    "q4_k_m": "Q4_K_M",
    "Q4_K_S": "Q4_K_S",
    "q4_k_s": "Q4_K_S",
    "Q5_K_M": "Q5_K_M",
    "Q8_0": "Q8_0",
}


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else (ROOT / p)


def _find_quantize() -> Path:
    cands = [
        ROOT / "tools" / "llama-bin" / "llama-quantize.exe",
        ROOT / "tools" / "llama.cpp" / "build" / "bin" / "Release" / "llama-quantize.exe",
        ROOT / "tools" / "llama.cpp" / "build" / "bin" / "llama-quantize.exe",
    ]
    for c in cands:
        if c.is_file():
            return c
    which = shutil.which("llama-quantize") or shutil.which("llama-quantize.exe")
    if which:
        return Path(which)
    raise SystemExit("llama-quantize not found (expected tools/llama-bin/llama-quantize.exe)")


def _find_convert() -> Path:
    c = ROOT / "tools" / "llama.cpp" / "convert_hf_to_gguf.py"
    if c.is_file():
        return c
    raise SystemExit("convert_hf_to_gguf.py not found under tools/llama.cpp")


def resolve_llama_quant(requested: str) -> tuple[str, str]:
    """Return (llama_type, note)."""
    key = requested.strip()
    mapped = QUANT_MAP.get(key) or QUANT_MAP.get(key.upper()) or QUANT_MAP.get(key.lower())
    if mapped:
        note = ""
        if key.upper().startswith("UD-") or "XL" in key.upper():
            note = (
                f"Requested {key} (Unsloth Dynamic / XL) — llama.cpp has no such type; "
                f"using {mapped}. True UD needs Unsloth Dynamic export."
            )
        return mapped, note
    # pass-through unknown (llama-quantize will validate)
    return key, ""


def _checked_tree(path: Path) -> None:
    """Reject links/reparse points before traversing a model tree."""
    path = workspace_path(path, "adapters", "outputs")
    if not path.is_dir():
        raise ValueError("Expected local model directory")
    todo = [path]
    while todo:
        current = todo.pop()
        for child in current.iterdir():
            checked = workspace_path(child, "adapters", "outputs")
            if checked.is_dir():
                todo.append(checked)
            elif not checked.is_file():
                raise ValueError("Unexpected non-file model entry")


def validate_text_hf_config(text_dir: Path) -> dict[str, Any]:
    """Reuse only an already-flat conversion config; never modify reused input."""
    _checked_tree(text_dir)
    cfg_path = workspace_path(text_dir / "config.json", "adapters")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if (not isinstance(cfg, dict) or "text_config" in cfg or "vision_config" in cfg
            or cfg.get("architectures") != ["Qwen3_5ForCausalLM"]
            or cfg.get("model_type") != "qwen3_5_causallm_flat"
            or any(not isinstance(cfg.get(k), int) or cfg[k] <= 0
                   for k in ("num_hidden_layers", "hidden_size", "linear_num_value_heads"))):
        raise ValueError("Text HF config incompatible; regenerate into a new directory (existing input unchanged)")
    return cfg


def _new_output(path: Path) -> Path:
    path = workspace_path(path, "adapters")
    if path.exists():
        raise RuntimeError("GGUF output exists; choose a fresh directory/file")
    return path


def _approved_bf16(value: str | None) -> Path:
    if not value:
        raise ValueError("--skip-convert requires explicit export.bf16_input under adapters")
    path = workspace_path(value, "adapters")
    if path.suffix.lower() != ".gguf" or not path.is_file() or path.stat().st_size < 40 * 1024**3:
        raise ValueError("Explicit BF16 input must be an existing full-size local GGUF")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Explicit BF16 input is not a GGUF file")
    return path


def _run_logged(
    cmd: list[str],
    *,
    cwd: str | Path,
    phase: str,
    outfile: Path | None = None,
    expected_gb: float | None = None,
) -> int:
    """Run subprocess; emit newline progress for portal tee (tqdm uses \\r only)."""
    stop = threading.Event()
    last_pct_print = [-1.0]

    def _watch_file() -> None:
        if outfile is None or not expected_gb or expected_gb <= 0:
            return
        while not stop.wait(2.0):
            try:
                if not outfile.is_file():
                    continue
                gb = outfile.stat().st_size / 1024**3
                pct = min(99.0, 100.0 * gb / expected_gb)
                if abs(pct - last_pct_print[0]) < 0.5 and pct < 99:
                    continue
                last_pct_print[0] = pct
                print(
                    f"GGUF progress={pct:.1f} phase={phase} "
                    f"size_gb={gb:.2f}/{expected_gb:.1f}",
                    flush=True,
                )
            except OSError:
                pass

    watcher = threading.Thread(target=_watch_file, daemon=True)
    watcher.start()
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=0,
            env=env,
        )
        assert proc.stdout is not None
        buf = ""
        while True:
            chunk = proc.stdout.read(256)
            if not chunk:
                break
            buf += chunk.replace("\r", "\n")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                text = line.strip()
                if not text:
                    continue
                wm = re.search(r"Writing:\s+(\d+)%", text)
                qm = re.search(r"\[\s*(\d+)\s*/\s*(\d+)\]", text)
                if wm:
                    pct = float(wm.group(1))
                    print(
                        f"GGUF progress={pct:.1f} phase={phase} detail={text[:140]}",
                        flush=True,
                    )
                elif qm and phase == "quantize":
                    cur, total = int(qm.group(1)), max(1, int(qm.group(2)))
                    pct = 100.0 * cur / total
                    if abs(pct - last_pct_print[0]) >= 1.0 or cur == total:
                        last_pct_print[0] = pct
                        print(
                            f"GGUF progress={pct:.1f} phase={phase} "
                            f"tensor={cur}/{total}",
                            flush=True,
                        )
                elif text.startswith("INFO:") or text.startswith("WARNING:"):
                    # Keep milestones; skip ultra-noisy tensor-by-tensor dump
                    if any(
                        k in text
                        for k in (
                            "Loading model",
                            "Model architecture",
                            "n_tensors",
                            "total_size",
                            "Exporting model",
                            "Model successfully",
                            "Failed",
                            "Error",
                            "gguf: embedding",
                        )
                    ):
                        print(text[:500], flush=True)
                else:
                    print(text[:500], flush=True)
        if buf.strip():
            print(buf.strip()[:500], flush=True)
        return int(proc.wait())
    finally:
        stop.set()


def run_gguf_pipeline(
    *,
    config_path: str | Path,
    overwrite: bool = False,
    skip_text_export: bool = False,
    skip_convert: bool = False,
    quant_override: str | None = None,
) -> dict[str, Any]:
    require_gpu()
    if overwrite:
        raise ValueError("Overwrite is not supported")
    cfg = load_config(config_path)
    export = cfg.get("export") or {}
    merged = workspace_path(export.get("merged_dir") or "adapters/swift15_qwen38_1c_merged_16bit", "adapters", "outputs")
    gguf_dir = _abs(Path(export.get("gguf_dir") or "adapters/swift15_qwen38_1c_gguf"))
    text_dir = _abs(Path(export.get("text_hf_dir") or "adapters/swift15_qwen38_1c_merged_text"))
    requested = quant_override or str(export.get("gguf_quant") or "UD-Q4_K_XL")
    llama_q, qnote = resolve_llama_quant(requested)
    # Prefer explicit fallback when Dynamic/XL was requested
    fallback = str(export.get("gguf_quant_fallback") or "Q4_K_M")
    if qnote and not quant_override:
        llama_q = QUANT_MAP.get(fallback, fallback)

    out_name = str(
        export.get("gguf_filename")
        or f"Swift-1.5-Qwen3.8-27B-1C-{llama_q}.gguf"
    )
    # If we mapped away from UD, fix filename to not claim UD falsely
    if requested.upper().startswith("UD-") and not llama_q.upper().startswith("UD"):
        out_name = out_name.replace("UD-Q4_K_XL", llama_q).replace("UD-Q4_K_S", llama_q)
        if "UD-" in out_name:
            out_name = f"Swift-1.5-Qwen3.8-27B-1C-{llama_q}.gguf"

    runtime_key = str(
        export.get("runtime_key_after")
        or f"swift-1.5-qwen3.8-27b-1c-{llama_q.lower().replace('_', '-')}"
    )

    gguf_dir = _new_output(gguf_dir)
    text_dir = workspace_path(text_dir, "adapters")
    if any(a == b or a.is_relative_to(b) or b.is_relative_to(a) for a,b in ((gguf_dir,text_dir),(gguf_dir,merged),(text_dir,merged))):
        raise ValueError("GGUF output paths overlap model input or each other")
    out_name = simple_filename(out_name)
    bf16_name = "Swift-1.5-Qwen3.8-27B-1C-BF16.gguf"
    if not out_name.lower().endswith(".gguf") or out_name.casefold() in {bf16_name.casefold(), "mmproj-bf16.gguf"}:
        raise ValueError("Choose a distinct quantized GGUF filename")
    quant_path = _new_output(gguf_dir / out_name)
    meta_path = _new_output(gguf_dir / "gguf_meta.json")
    if skip_convert:
        bf16_path = _approved_bf16(export.get("bf16_input"))
        if bf16_path.is_relative_to(gguf_dir):
            raise ValueError("BF16 input must be outside fresh GGUF output")
    else:
        bf16_path = _new_output(gguf_dir / bf16_name)
    if skip_text_export:
        validate_text_hf_config(text_dir)
    else:
        _new_output(text_dir)
        _checked_tree(merged)
    convert_py = None if skip_convert else _find_convert()
    quant_bin = _find_quantize()
    py = Path(sys.executable)

    t0 = time.time()
    steps: list[str] = []
    gguf_dir.mkdir(parents=True, exist_ok=False)
    # 1) text HF
    if skip_text_export:
        print("GGUF phase=text_hf reuse verified existing input", flush=True)
        steps.append("text_hf:skipped")
    else:
        from qwen_1c.export.text_hf import export_text_hf
        print(f"GGUF phase=text_hf -> {text_dir}", flush=True)
        export_text_hf(merged_dir=merged, out_dir=text_dir, overwrite=False)
        validate_text_hf_config(text_dir)
        steps.append("text_hf:ok")

    # 2) convert BF16
    if skip_convert:
        print(f"GGUF phase=convert skip existing {bf16_path}")
        steps.append("convert:skipped")
    else:
        _new_output(bf16_path)
        print(f"GGUF phase=convert bf16 → {bf16_path}")
        # Do NOT pass --mtp: in llama.cpp that means MTP-only draft export
        # (drops all regular layers). Default convert keeps full text + MTP nextn.
        cmd = [
            str(py),
            str(convert_py),
            str(text_dir),
            "--outfile",
            str(bf16_path),
            "--outtype",
            "bf16",
            "--verbose",
        ]
        print("GGUF cmd", " ".join(cmd), flush=True)
        code = _run_logged(
            cmd,
            cwd=ROOT,
            phase="convert",
            outfile=bf16_path,
            expected_gb=54.6,
        )
        if code != 0:
            raise SystemExit(f"convert_hf_to_gguf failed code={code}")
        if not workspace_path(bf16_path, "adapters").is_file():
            raise SystemExit(f"BF16 GGUF missing after convert: {bf16_path}")
        bf16_gb = bf16_path.stat().st_size / 1024**3
        # Full Swift-1.5 text BF16 is ~50GB+; MTP-only draft is ~6GB (bug guard).
        if bf16_gb < 40.0:
            raise SystemExit(
                f"BF16 GGUF too small ({bf16_gb:.2f} GB) — likely incomplete convert "
                f"(e.g. --mtp draft-only). Expected >= 40 GB for full text model."
            )
        steps.append("convert:ok")
        print(f"GGUF phase=convert done size_gb={bf16_gb:.2f}", flush=True)
        print("GGUF progress=100.0 phase=convert", flush=True)

    # 3) quantize
    _new_output(quant_path)
    print(f"GGUF phase=quantize {llama_q} → {quant_path}", flush=True)
    if qnote:
        print(f"GGUF note: {qnote}", flush=True)
    qcmd = [str(quant_bin), str(bf16_path), str(quant_path), llama_q]
    print("GGUF cmd", " ".join(qcmd), flush=True)
    code = _run_logged(
        qcmd,
        cwd=quant_bin.parent,
        phase="quantize",
        outfile=quant_path,
        expected_gb=16.0,
    )
    if code != 0:
        raise SystemExit(f"llama-quantize failed code={code}")
    if not workspace_path(quant_path, "adapters").is_file():
        raise SystemExit(f"Quant GGUF missing: {quant_path}")
    steps.append(f"quantize:{llama_q}")
    print("GGUF progress=100.0 phase=quantize", flush=True)

    # Text-only preview: no projector discovery, copying, or vision claims.
    steps.append("mmproj:not_included")

    meta = {
        "requested_quant": requested,
        "llama_quant": llama_q,
        "quant_note": qnote,
        "merged_dir": str(merged),
        "text_hf_dir": str(text_dir),
        "bf16_gguf": str(bf16_path),
        "quant_gguf": str(quant_path),
        "quant_gb": round(quant_path.stat().st_size / 1024**3, 2),
        "bf16_gb": round(bf16_path.stat().st_size / 1024**3, 2),
        "mmproj": None,
        "runtime_key_after": runtime_key,
        "steps": steps,
        "elapsed_sec": round(time.time() - t0, 1),
        "lms_import_hint": f'lms import "{quant_path}"',
    }
    _new_output(meta_path)
    with meta_path.open("x", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(
        f"GGUF OK quant={llama_q} file={quant_path.name} "
        f"size_gb={meta['quant_gb']} elapsed_sec={meta['elapsed_sec']}"
    )
    return meta
