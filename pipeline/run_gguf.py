"""GGUF stage: text HF → BF16 GGUF → quant (portal gguf_quant)."""

from __future__ import annotations

import argparse
import json
import sys
import os
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen_1c.console import safe_print as print
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from qwen_1c.safety import workspace_path

from qwen_1c.export.gguf_convert import run_gguf_pipeline  # noqa: E402
from qwen_1c.portal import bus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert merged model to quantized GGUF")
    parser.add_argument("--config", default=str(ROOT / "configs" / "train_qlora.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-text-export", action="store_true")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--quant", default=None, help="Override quant type (e.g. Q4_K_M)")
    parser.add_argument(
        "--report",
        default=None,
        help="JSON report path (default unique pipeline/out/gguf_report-<id>.json)",
    )
    args = parser.parse_args()
    if getattr(args, "overwrite", False): parser.error("The preview preserves existing outputs; --overwrite is disabled")
    report_path = workspace_path(args.report or (ROOT / "pipeline" / "out" / f"gguf_report-{uuid.uuid4().hex[:12]}.json"), "pipeline/out")
    if report_path.exists(): parser.error("Report already exists; choose a new path")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    bus.emit(
        "gguf_quant",
        "Старт GGUF: text HF → BF16 → quant",
        status="running",
        detail={"config": args.config, "quant": args.quant},
    )

    try:
        meta = run_gguf_pipeline(
            config_path=args.config,
            overwrite=bool(args.overwrite),
            skip_text_export=bool(args.skip_text_export),
            skip_convert=bool(args.skip_convert),
            quant_override=args.quant,
        )
    except Exception as exc:
        bus.emit("gguf_quant", f"Ошибка GGUF: {exc}", level="error", status="error")
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    with workspace_path(report_path, "pipeline/out").open("x", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    summary = (
        f"GGUF {meta['llama_quant']} → {meta['quant_gguf']} "
        f"({meta['quant_gb']} GB, {meta['elapsed_sec']}s)"
    )
    print(summary)
    if meta.get("quant_note"):
        print("NOTE:", meta["quant_note"])
    print("Import:", meta.get("lms_import_hint"))
    bus.emit(
        "gguf_quant",
        summary,
        status="ok",
        detail=meta,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
