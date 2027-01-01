"""Check local BF16 tree is complete before training (Swift-1.5 or legacy)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Prefer Swift-1.5 canon; fall back to alternate locations / legacy
sys.path.insert(0,str(ROOT / "src"))
from qwen_1c.console import safe_print as print
from qwen_1c.safety import workspace_path, simple_filename
CANDIDATES = [ROOT / "models" / "base-model"]
REQUIRED_META = [
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def check_dir(model_dir: Path) -> tuple[bool, list[str]]:
    lines: list[str] = []
    if not model_dir.is_dir():
        return False, [f"MISSING dir: {model_dir}"]

    ok = True
    for name in REQUIRED_META:
        p = workspace_path(model_dir / simple_filename(name), "models")
        if not p.is_file() or p.stat().st_size == 0:
            lines.append(f"MISSING {name}")
            ok = False
        else:
            lines.append(f"OK {name} ({p.stat().st_size} B)")

    index_path = model_dir / "model.safetensors.index.json"
    shard_names: list[str] = []
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx.get("weight_map", {}).values()))

    if not shard_names:
        # fallback pattern
        shard_names = sorted(p.name for p in model_dir.glob("model-*-of-*.safetensors"))

    total = 0
    for name in shard_names:
        p = workspace_path(model_dir / simple_filename(name), "models")
        if not p.is_file():
            lines.append(f"MISSING {name}")
            ok = False
            continue
        sz = p.stat().st_size
        total += sz
        if sz < 1_000_000_000:
            lines.append(f"TOO_SMALL {name} ({sz/1e9:.2f} GB)")
            ok = False
        else:
            lines.append(f"OK {name} ({sz/1e9:.2f} GB)")

    incompletes = list(model_dir.rglob("*.incomplete"))
    if incompletes:
        lines.append(f"WARN incomplete leftovers: {len(incompletes)}")
    lines.append(f"shards={len(shard_names)} total~{total/1e9:.1f} GB")
    return ok and bool(shard_names), lines


def main() -> int:
    preferred = CANDIDATES[0]
    print(f"Expected (config): {preferred}")
    chosen = None
    for d in CANDIDATES:
        ok, lines = check_dir(d)
        print(f"\n--- {d} ---")
        for L in lines[:8]:
            print(L)
        if len(lines) > 8:
            print(f"... ({len(lines)} lines)")
        if ok:
            chosen = d
            print("READY", d)
            break
        print("NOT READY")

    if chosen is None:
        print("\nNOT READY — place the authorized local model in:")
        print(f"  {preferred}")
        return 2
    if chosen != preferred:
        print(f"\nWARN: ready at {chosen}, but train_qlora.yaml points to {preferred}")
        print("Update model.name or move/rename folder.")
        return 1
    print("\nREADY for train (path matches config)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
