"""Eval probes: peft generate + score (portal stage eval_probes)."""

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

from qwen_1c.eval.probes import run_probes  # noqa: E402
from qwen_1c.portal import bus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run eval probes against LoRA/base")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "train_qlora.yaml"),
    )
    parser.add_argument("--probes", default=None, help="JSONL probes path")
    parser.add_argument(
        "--adapter",
        default=None,
        help="Peft adapter dir, or 'none' with --allow-base",
    )
    parser.add_argument(
        "--allow-base",
        action="store_true",
        help="Allow running without adapter (base-only / anti-forgetting)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--out",
        default=None,
        help="Write full JSON report (default unique pipeline/out/eval_probes_report-<id>.json)",
    )
    args = parser.parse_args()
    if getattr(args, "overwrite", False): parser.error("The preview preserves existing outputs; --overwrite is disabled")

    out_path = workspace_path(args.out or (ROOT / "pipeline" / "out" / f"eval_probes_report-{uuid.uuid4().hex[:12]}.json"), "pipeline/out")
    if out_path.exists(): parser.error("Report already exists; choose a fresh path")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bus.emit(
        "eval_probes",
        "Старт generate+score probes (peft)",
        status="running",
        detail={"config": args.config, "adapter": args.adapter},
    )

    try:
        report = run_probes(
            config_path=args.config,
            probes_path=args.probes,
            adapter_dir=args.adapter,
            allow_base=args.allow_base,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
    except Exception as exc:
        bus.emit(
            "eval_probes",
            f"Ошибка probes: {exc}",
            level="error",
            status="error",
        )
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    with workspace_path(out_path, "pipeline/out").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    summary = (
        f"probes {report['n_ok']}/{report['n']} ok; "
        f"adapter={report.get('adapter')}; report={out_path}"
    )
    print(summary)
    for row in report["results"]:
        flag = "PASS" if row["ok"] else "FAIL"
        preview = (row.get("completion") or "").replace("\n", " ")[:120]
        print(f"  {flag} {row['id']} ({row.get('kind')}): {preview}")

    if report["all_ok"]:
        bus.emit(
            "eval_probes",
            summary,
            status="ok",
            detail={"n_ok": report["n_ok"], "n": report["n"], "report": str(out_path)},
        )
        return 0

    failed = [r["id"] for r in report["results"] if not r["ok"]]
    bus.emit(
        "eval_probes",
        f"FAIL {summary}; failed={failed}",
        level="error",
        status="error",
        detail={"failed": failed, "report": str(out_path)},
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
