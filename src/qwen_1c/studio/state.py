"""Снимок состояния проекта для панели."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from qwen_1c.safety import gpu_enabled, workspace_path
from typing import Any

import yaml

from qwen_1c.studio.paths import CONFIG_PATH, ROOT, STATE_PATH, ensure_dirs


def validate_config(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict): raise ValueError("Expected YAML mapping")
    from qwen_1c.data.format_chat import resolve_system_prompt
    resolve_system_prompt(data)
    paths={"model":{"name":"models","tokenizer_source":"models","expected_local_dir":"models"},"train":{"output_dir":"outputs"},"smoke":{"output_dir":"outputs"},"export":{"adapter_dir":"adapters","merged_dir":"adapters","gguf_dir":"adapters","text_hf_dir":"adapters","bf16_input":"adapters"},"data":{"messages_train":"data/processed","messages_eval":"data/processed","train_file":"data/processed","eval_file":"data/processed"}}
    for section, keys in paths.items():
        obj=data.get(section) or {}
        if not isinstance(obj,dict): raise ValueError("Expected config section mapping")
        for k,parent in keys.items():
            value=obj.get(k)
            if value: workspace_path(value,parent)
    from qwen_1c.eval.probes import approved_probe_path
    for section in ("data", "eval_policy"):
        obj=data.get(section) or {}
        if not isinstance(obj,dict): raise ValueError("Expected config section mapping")
        value=obj.get("probes_file")
        if value:
            if Path(value).is_absolute(): raise ValueError("Use a relative local probe path")
            approved_probe_path(value)
    return data

def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    return validate_config(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {})


def save_config(data: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    validate_config(data)
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
    CONFIG_PATH.write_text(text, encoding="utf-8", newline="\n")


def load_config_raw() -> str:
    if not CONFIG_PATH.exists():
        return ""
    return CONFIG_PATH.read_text(encoding="utf-8")


def save_config_raw(text: str) -> dict[str, Any]:
    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError("YAML должен быть объектом (mapping) на верхнем уровне")
    validate_config(parsed)
    CONFIG_PATH.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8", newline="\n")
    return parsed


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    n = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _list_jsonl(folder: Path) -> list[dict[str, Any]]:
    if not folder.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for p in sorted(folder.rglob("*.jsonl")):
        rows.append(
            {
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "lines": _count_jsonl(p),
            }
        )
    return rows


def _dir_info(rel: str) -> dict[str, Any]:
    path = ROOT / rel
    exists = path.exists()
    size = 0
    files = 0
    if path.is_dir():
        for p in path.rglob("*"):
            if p.is_file() and p.name != ".gitkeep":
                files += 1
                size += p.stat().st_size
    elif path.is_file():
        files = 1
        size = path.stat().st_size
    return {"path": rel, "exists": exists, "files": files, "bytes": size}


def gpu_info() -> dict[str, Any]:
    if not gpu_enabled(): return {"available": False, "reason": "CPU preview mode"}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return {"available": False}
    if not out:
        return {"available": False}
    name, total, used, util, temp = [x.strip() for x in out.split(",")[:5]]
    return {
        "available": True,
        "name": name,
        "memory_total_mb": int(float(total)),
        "memory_used_mb": int(float(used)),
        "utilization": int(float(util)),
        "temperature_c": int(float(temp)),
    }


def overview() -> dict[str, Any]:
    ensure_dirs()
    cfg = load_config()
    model = cfg.get("model") or {}
    train = cfg.get("train") or {}
    export = cfg.get("export") or {}
    data = cfg.get("data") or {}

    raw_files = _list_jsonl(ROOT / "data" / "raw") + _list_jsonl(ROOT / "data" / "samples")
    # samples уже могут дублироваться при collect — для UI показываем раздельно
    raw_only = _list_jsonl(ROOT / "data" / "raw")
    samples = _list_jsonl(ROOT / "data" / "samples")
    processed = _list_jsonl(ROOT / "data" / "processed")

    train_msg = ROOT / "data" / "processed" / "train_messages.jsonl"
    eval_msg = ROOT / "data" / "processed" / "eval_messages.jsonl"
    train_file = ROOT / str(data.get("train_file") or "data/processed/train.jsonl")

    return {
        "root": str(ROOT),
        "config_path": str(CONFIG_PATH.relative_to(ROOT)).replace("\\", "/"),
        "model": {
            "name": model.get("name"),
            "runtime_key": model.get("runtime_key"),
            "max_seq_length": model.get("max_seq_length"),
            "load_in_4bit": model.get("load_in_4bit"),
            "local_model": bool(model.get("name")),
        },
        "gpu": gpu_info(),
        "dataset": {
            "raw": raw_only,
            "samples": samples,
            "processed": processed,
            "raw_lines": sum(x["lines"] for x in raw_only),
            "sample_lines": sum(x["lines"] for x in samples),
            "train_messages": _count_jsonl(train_msg),
            "eval_messages": _count_jsonl(eval_msg),
            "train_rendered": _count_jsonl(train_file),
        },
        "artifacts": {
            "output": _dir_info(str(train.get("output_dir") or "outputs")),
            "adapter": _dir_info(str(export.get("adapter_dir") or "adapters")),
            "merged": _dir_info(str(export.get("merged_dir") or "adapters")),
            "gguf": _dir_info(str(export.get("gguf_dir") or "adapters")),
        },
        "docs": {
            "base_model": (ROOT / "docs" / "BASE-MODEL.md").exists(),
            "dataset": (ROOT / "docs" / "DATASET.md").exists(),
            "project_map": (ROOT / "docs" / "PROJECT-MAP.md").exists(),
            "map_html": (ROOT / ".projectmap" / "out" / "map.html").exists(),
        },
        "train_defaults": {
            "max_steps": train.get("max_steps"),
            "learning_rate": train.get("learning_rate"),
            "per_device_train_batch_size": train.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": train.get("gradient_accumulation_steps"),
        },
        "persisted": _read_persisted(),
    }


def _read_persisted() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_persisted(patch: dict[str, Any]) -> dict[str, Any]:
    ensure_dirs()
    cur = _read_persisted()
    cur.update(patch)
    STATE_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    return cur
