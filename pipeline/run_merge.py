"""Merge LoRA → BF16 HF folder (portal stage merge)."""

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

from qwen_1c.export.merge_lora import merge_adapter_to_bf16  # noqa: E402
from qwen_1c.portal import bus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge peft LoRA into BF16 base")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "train_qlora.yaml"),
    )
    parser.add_argument("--adapter", default=None, help="Peft adapter dir")
    parser.add_argument("--out", default=None, help="Merged HF output dir")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--engine",
        choices=["shards", "peft"],
        default="shards",
        help="shards=low-RAM safetensors patch (default); peft=full merge_and_unload",
    )
    parser.add_argument("--gpu-memory-gib", type=float, default=22.0)
    parser.add_argument("--cpu-memory-gib", type=float, default=48.0)
    parser.add_argument(
        "--report",
        default=None,
        help="Write JSON report (default unique pipeline/out/merge_report-<id>.json)",
    )
    args = parser.parse_args()
    if getattr(args, "overwrite", False): parser.error("The preview preserves existing outputs; --overwrite is disabled")

    report_path = workspace_path(args.report or (ROOT / "pipeline" / "out" / f"merge_report-{uuid.uuid4().hex[:12]}.json"), "pipeline/out")
    if report_path.exists(): parser.error("Report already exists; choose a fresh path")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    bus.emit(
        "merge",
        "Старт merge LoRA→BF16 (peft, без 4-bit)",
        status="running",
        detail={
            "config": args.config,
            "adapter": args.adapter,
            "out": args.out,
        },
    )

    try:
        meta = merge_adapter_to_bf16(
            config_path=args.config,
            adapter_dir=args.adapter,
            merged_dir=args.out,
            gpu_memory_gib=args.gpu_memory_gib,
            cpu_memory_gib=args.cpu_memory_gib,
            overwrite=bool(args.overwrite),
            engine=args.engine,
        )
    except Exception as exc:
        bus.emit(
            "merge",
            f"Ошибка merge: {exc}",
            level="error",
            status="error",
        )
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    with workspace_path(report_path, "pipeline/out").open("x", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    summary = (
        f"merged → {meta['merged_dir']} "
        f"({meta.get('size_gb')} GB, {meta.get('elapsed_sec')}s); "
        f"report={report_path}"
    )
    print(summary)
    bus.emit(
        "merge",
        summary,
        status="ok",
        detail=meta,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
