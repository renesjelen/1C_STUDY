"""GGUF stage prep: preflight for UD-Q4_K_XL (no quant yet)."""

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

from qwen_1c.export.gguf_preflight import run_preflight  # noqa: E402
from qwen_1c.portal import bus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight GGUF UD-Q4_K_XL stage")
    parser.add_argument("--config", default=str(ROOT / "configs" / "train_qlora.yaml"))
    parser.add_argument(
        "--out",
        default=None,
        help="Report JSON (default unique pipeline/out/gguf_preflight_report-<id>.json)",
    )
    args = parser.parse_args()
    if getattr(args, "overwrite", False): parser.error("The preview preserves existing outputs; --overwrite is disabled")
    out_path = workspace_path(args.out or (ROOT / "pipeline" / "out" / f"gguf_preflight_report-{uuid.uuid4().hex[:12]}.json"), "pipeline/out")
    if out_path.exists(): parser.error("Report already exists; choose a fresh path")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bus.emit(
        "gguf_quant",
        "Preflight GGUF → UD-Q4_K_XL (без quant)",
        status="running",
        detail={"config": args.config},
    )

    try:
        report = run_preflight(config_path=args.config)
    except Exception as exc:
        bus.emit("gguf_quant", f"Preflight error: {exc}", level="error", status="error")
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    with workspace_path(out_path, "pipeline/out").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"GGUF preflight {report['prep_status']} target={report['target_quant']}")
    print(f"  merged={report['merged_dir']}")
    print(f"  out_dir={report['gguf_dir']}")
    print(f"  filename={report['gguf_filename']}")
    print(f"  runtime_key={report['runtime_key_after']}")
    print(f"  report={out_path}")
    for c in report["checks"]:
        flag = "OK  " if c["ok"] else "NEED"
        print(f"  [{flag}] {c['name']}: {c['detail']}")
    if report["blockers"]:
        print("BLOCKERS:")
        for b in report["blockers"]:
            print(f"  - {b}")
    if report["warnings"]:
        print("WARNINGS:")
        for w in report["warnings"]:
            print(f"  - {w}")
    print("NEXT:")
    for s in report["next_steps"]:
        print(f"  {s}")

    # Never status=ok here — quant not done. UI maps ok→«готово».
    summary = (
        f"GGUF prep {report['prep_status']}: target {report['target_quant']}; "
        f"blockers={len(report['blockers'])}; report={out_path}"
    )
    bus.emit(
        "gguf_quant",
        summary,
        status="prep",
        detail={
            "stub": True,
            "preflight": True,
            "prep_status": report["prep_status"],
            "ready_to_quant": report["ready_to_quant"],
            "report": str(out_path),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
