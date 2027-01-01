"""Сборка train/eval JSONL из сырых диалогов."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import argparse
import json
import random
from pathlib import Path
from typing import Any
from qwen_1c.safety import workspace_path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect_raw_conversations(raw_dir: Path) -> list[dict[str, Any]]:
    """Collect only the explicitly selected input (never hidden samples)."""
    files = [raw_dir] if raw_dir.is_file() else sorted(raw_dir.glob("**/*.jsonl"))

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    seen_conversations: set[str] = set()
    seen_ids: set[str] = set()
    for file in files:
        file = workspace_path(file, "data/raw", "examples")
        key = str(file.resolve())
        if key in seen:
            continue
        seen.add(key)
        for item in _read_jsonl(file):
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip() or item["id"] in seen_ids:
                raise ValueError("JSONL rows require unique non-empty string IDs")
            seen_ids.add(item["id"])
            messages = item.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and m.get("role") in {"system", "user", "assistant"} and isinstance(m.get("content"), str) and m["content"].strip() for m in messages) or not {"user", "assistant"} <= {m["role"] for m in messages}:
                raise ValueError("Every JSONL row must contain non-empty user and assistant messages")
            canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if canonical in seen_conversations:
                raise ValueError("Duplicate conversation; remove duplicates before split")
            seen_conversations.add(canonical)
            rows.append(item)
    return rows


def build_processed_splits(
    *,
    raw_dir: str | Path = "data/raw",
    out_dir: str | Path = "data/processed",
    eval_ratio: float = 0.1,
    seed: int = 3407,
) -> tuple[Path, Path]:
    """Делит диалоги на train/eval (ещё без chat-template — он на этапе train)."""
    raw_dir = workspace_path(raw_dir, "data/raw", "examples", allow_root=True)
    out_dir = workspace_path(out_dir, "data/processed", allow_root=True)
    if not 0 <= eval_ratio < 1:
        raise ValueError("eval_ratio must be in [0,1)")
    if any((out_dir / n).exists() for n in ("train_messages.jsonl", "eval_messages.jsonl")):
        raise RuntimeError("Existing splits preserved; choose a fresh --out-dir under data/processed")
    rows = collect_raw_conversations(raw_dir)
    if not rows:
        raise SystemExit("No rows: provide the explicitly selected JSONL in data/raw or examples.")

    rng = random.Random(seed)
    rng.shuffle(rows)
    if eval_ratio > 0 and len(rows) < 2: raise ValueError("Need at least two unique rows for nonempty train/eval")
    n_eval = min(len(rows)-1, max(1, int(len(rows) * eval_ratio))) if eval_ratio > 0 else 0
    eval_rows = rows[:n_eval]
    train_rows = rows[n_eval:] if n_eval else rows

    train_path = out_dir / "train_messages.jsonl"
    eval_path = out_dir / "eval_messages.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(eval_path, eval_rows)
    print(f"train: {len(train_rows)} → {train_path}")
    print(f"eval:  {len(eval_rows)} → {eval_path}")
    return train_path, eval_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка датасета 1С → JSONL")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    build_processed_splits(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
