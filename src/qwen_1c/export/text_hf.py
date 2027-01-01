"""Export text+MTP HF folder from merged Qwen3.5 ConditionalGeneration."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import json
import shutil
from pathlib import Path
from qwen_1c.safety import fresh_dir, require_gpu, workspace_path, simple_filename
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[3]


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else (ROOT / p)


def export_text_hf(
    *,
    merged_dir: str | Path,
    out_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Remap model.language_model.* → model.* (+ lm_head, mtp.*), drop vision.
    Write Qwen3_5ForCausalLM-style config for llama.cpp convert.
    """
    require_gpu()
    src = workspace_path(merged_dir, "adapters", "outputs")
    out = fresh_dir(out_dir, "adapters")
    if out == src.resolve() or out.is_relative_to(src.resolve()) or src.resolve().is_relative_to(out):
        raise ValueError("Text export output overlaps source")
    if not (src / "model.safetensors.index.json").is_file():
        raise SystemExit(f"Not a sharded HF model: {src}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Text export output exists; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index.get("weight_map") or {})

    def map_key(k: str) -> str | None:
        if k.startswith("model.visual."):
            return None
        if k.startswith("model.language_model."):
            return "model." + k[len("model.language_model.") :]
        if k.startswith("lm_head.") or k.startswith("mtp."):
            return k
        # unexpected — keep if not vision
        if "visual" in k:
            return None
        return k

    # Build new weight_map + which source shards to touch
    new_map: dict[str, str] = {}
    shard_keys: dict[str, list[tuple[str, str]]] = {}  # shard -> [(old,new)]
    for old, shard in weight_map.items():
        simple_filename(shard)
        new = map_key(old)
        if new is None:
            continue
        new_map[new] = shard  # keep same shard filenames for simplicity
        shard_keys.setdefault(shard, []).append((old, new))

    print(
        f"TEXT_HF keep={len(new_map)} drop_visual≈{len(weight_map)-len(new_map)} "
        f"shards={len(shard_keys)}",
        flush=True,
    )

    for i, shard in enumerate(sorted(shard_keys.keys()), start=1):
        pairs = shard_keys[shard]
        print(
            f"TEXT_HF shard {i}/{len(shard_keys)} {shard} tensors={len(pairs)}",
            flush=True,
        )
        tensors: dict[str, Any] = {}
        with safe_open(str(workspace_path(src / shard, "adapters", "outputs")), framework="pt", device="cpu") as f:
            for old, new in pairs:
                tensors[new] = f.get_tensor(old).contiguous()
        save_file(tensors, str(out / shard))
        del tensors

    new_index = {
        "metadata": index.get("metadata") or {},
        "weight_map": new_map,
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(new_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    text = dict(cfg.get("text_config") or {})
    # Flatten for CausalLM loaders / convert_hf_to_gguf
    text["architectures"] = ["Qwen3_5ForCausalLM"]
    text["tie_word_embeddings"] = bool(
        cfg.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
    )
    # Drop nested VL leftovers — convert merges text_config over root and would
    # pick transformers AutoConfig defaults (wrong layer/head counts).
    text.pop("text_config", None)
    text.pop("vision_config", None)
    # Unknown model_type → convert falls back to raw config.json (no AutoConfig
    # injection of a default nested text_config with 9B-sized hparams).
    text["model_type"] = "qwen3_5_causallm_flat"
    (out / "config.json").write_text(json.dumps(text, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "special_tokens_map.json",
    ):
        p = src / name
        if p.is_file():
            shutil.copy2(p, out / name)

    meta = {
        "source": str(src.resolve()),
        "out": str(out.resolve()),
        "tensors": len(new_map),
        "shards": len(shard_keys),
        "architectures": text["architectures"],
    }
    (out / "text_hf_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"TEXT_HF OK out={out} tensors={len(new_map)}")
    return meta
