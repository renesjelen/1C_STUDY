"""Merge peft LoRA into BF16 base without loading the full 27B into RAM.

Primary path: shard-wise safetensors patch of `model.language_model.*`
(matches Swift-1.5 on-disk ConditionalGeneration layout). Optional
`--engine peft` keeps the classic PeftModel.merge_and_unload path for
machines with enough RAM/VRAM.
"""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import gc
import json
import shutil
import time
from pathlib import Path
from qwen_1c.safety import require_gpu, local_model, fresh_dir, workspace_path, simple_filename
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]

# peft key: base_model.model.model.layers… → disk: model.language_model.layers…
_ADAPTER_PREFIX = "base_model.model."
_DISK_LAYER_PREFIX = "model.language_model."


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else (ROOT / p)


def _disk_free_gb(path: Path) -> float:
    path = path if path.exists() else path.parent
    return shutil.disk_usage(str(path)).free / (1024**3)


def _ram_gb() -> tuple[float, float]:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return (
            stat.ullTotalPhys / (1024**3),
            stat.ullAvailPhys / (1024**3),
        )
    except Exception:
        return (0.0, 0.0)


def resolve_adapter_dir(
    cfg: dict[str, Any],
    *,
    explicit: str | Path | None = None,
) -> Path:
    from qwen_1c.eval.probes import resolve_adapter_dir as _resolve

    found = _resolve(cfg, explicit=explicit, allow_none=False)
    assert found is not None
    return found


def resolve_merged_dir(cfg: dict[str, Any], *, explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return _abs(Path(explicit))
    raw = (cfg.get("export") or {}).get("merged_dir") or "adapters/swift15_qwen38_1c_merged_16bit"
    return _abs(Path(raw))


def _adapter_to_disk_weight_key(adapter_key: str) -> str | None:
    """Map peft lora_* key → on-disk base weight key (or None if not a lora weight)."""
    if not adapter_key.startswith(_ADAPTER_PREFIX):
        return None
    rest = adapter_key[len(_ADAPTER_PREFIX) :]
    if rest.endswith(".lora_A.weight"):
        stem = rest[: -len(".lora_A.weight")]
    elif rest.endswith(".lora_B.weight"):
        stem = rest[: -len(".lora_B.weight")]
    else:
        return None
    # peft module path is model.layers.N… ; disk uses language_model
    if stem.startswith("model.layers."):
        return _DISK_LAYER_PREFIX + "layers." + stem[len("model.layers.") :] + ".weight"
    if stem.startswith("model."):
        return _DISK_LAYER_PREFIX + stem[len("model.") :] + ".weight"
    return None


def _load_lora_pairs(adapter_path: Path, *, alpha: float, r: float) -> dict[str, dict[str, Any]]:
    """disk_weight_key → {A, B, scale}."""
    import torch
    from safetensors import safe_open

    scale = float(alpha) / float(r) if r else 1.0
    raw: dict[str, dict[str, Any]] = {}
    with safe_open(str(adapter_path / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for key in f.keys():
            disk_key = _adapter_to_disk_weight_key(key)
            if disk_key is None:
                continue
            bucket = raw.setdefault(disk_key, {})
            if key.endswith(".lora_A.weight"):
                bucket["A"] = f.get_tensor(key)
            elif key.endswith(".lora_B.weight"):
                bucket["B"] = f.get_tensor(key)
    out: dict[str, dict[str, Any]] = {}
    missing = []
    for disk_key, pair in raw.items():
        if "A" not in pair or "B" not in pair:
            missing.append(disk_key)
            continue
        out[disk_key] = {
            "A": pair["A"],
            "B": pair["B"],
            "scale": scale,
        }
    if missing:
        raise SystemExit(f"Incomplete LoRA pairs ({len(missing)}): e.g. {missing[:3]}")
    print(f"MERGE lora_modules={len(out)} scale={scale} (alpha={alpha}/r={r})")
    return out


def _merge_weight(weight, A, B, scale):
    import torch

    # W' = W + scale * (B @ A); match W dtype/device
    delta = (B.to(dtype=torch.float32) @ A.to(dtype=torch.float32)) * float(scale)
    return (weight.to(dtype=torch.float32) + delta).to(dtype=weight.dtype)


def _copy_tree_meta(base: Path, out: Path) -> None:
    """Copy non-weight files (config, tokenizer, chat template, …)."""
    skip_names = {
        "model.safetensors.index.json",
    }
    skip_prefixes = ("model-",)  # weight shards
    for src in base.iterdir():
        name = src.name
        if name in skip_names:
            continue
        if name.endswith(".safetensors") and name.startswith("model-"):
            continue
        if name.startswith(skip_prefixes) and name.endswith(".safetensors"):
            continue
        dst = out / name
        if src.is_dir():
            if dst.exists():
                raise RuntimeError("Existing merge output preserved")
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def merge_adapter_shards(
    *,
    base_path: Path,
    adapter: Path,
    out: Path,
) -> dict[str, Any]:
    """Patch language_model weights shard-by-shard; keep Swift on-disk layout."""
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open

    adapter_cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(adapter_cfg.get("lora_alpha") or 16)
    r = float(adapter_cfg.get("r") or 16)
    pairs = _load_lora_pairs(adapter, alpha=alpha, r=r)

    index_path = base_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit(f"Missing weight index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index.get("weight_map") or {})
    if not weight_map:
        raise SystemExit("Empty weight_map in base index")

    # Which shards need a LoRA touch?
    touch_keys = set(pairs.keys()) & set(weight_map.keys())
    missing_on_disk = sorted(set(pairs.keys()) - set(weight_map.keys()))
    if missing_on_disk:
        raise SystemExit(
            f"{len(missing_on_disk)} LoRA targets not in base index, e.g. {missing_on_disk[:5]}"
        )
    shards_needed = sorted({weight_map[k] for k in touch_keys})
    all_shards = sorted(set(weight_map.values()))
    print(
        f"MERGE phase=shards total={len(all_shards)} "
        f"to_patch={len(shards_needed)} tensors_patched={len(touch_keys)}"
    )

    _copy_tree_meta(base_path, out)

    patched = 0
    t_shards = time.time()
    for i, shard_name in enumerate(all_shards, start=1):
        src_shard = workspace_path(base_path / simple_filename(shard_name), "models")
        dst_shard = workspace_path(out / shard_name, "adapters", "outputs")
        if not src_shard.is_file():
            raise SystemExit(f"Missing shard: {src_shard}")

        if shard_name not in shards_needed:
            print(f"MERGE phase=shard {i}/{len(all_shards)} copy {shard_name}")
            shutil.copy2(src_shard, dst_shard)
            continue

        print(f"MERGE phase=shard {i}/{len(all_shards)} patch {shard_name}")
        tensors: dict[str, Any] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                w = f.get_tensor(key)
                if key in pairs:
                    p = pairs[key]
                    w = _merge_weight(w, p["A"], p["B"], p["scale"])
                    patched += 1
                tensors[key] = w.contiguous()
        save_file(tensors, str(dst_shard))
        del tensors
        gc.collect()

    # index unchanged (same shard file names / keys)
    shutil.copy2(index_path, out / "model.safetensors.index.json")

    # Prefer adapter tokenizer / chat template when present
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        src = adapter / name
        if src.is_file():
            shutil.copy2(src, out / name)

    return {
        "engine": "shards",
        "tensors_patched": patched,
        "shards_patched": len(shards_needed),
        "shards_total": len(all_shards),
        "lora_alpha": alpha,
        "lora_r": r,
        "shard_elapsed_sec": round(time.time() - t_shards, 1),
    }


def merge_adapter_peft(
    *,
    base_path: Path,
    adapter: Path,
    out: Path,
    max_shard_size: str,
    gpu_memory_gib: float,
    cpu_memory_gib: float,
) -> dict[str, Any]:
    """Classic PeftModel.merge_and_unload (needs ~BF16 RAM+VRAM headroom)."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    try:
        from transformers import Qwen3_5ForCausalLM as CausalLM
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Need transformers>=5.2 for Qwen3_5ForCausalLM") from exc

    import tempfile
    scratch = workspace_path("adapters/_merge_offload", "adapters")
    scratch.mkdir(parents=True, exist_ok=True)
    offload_dir = Path(tempfile.mkdtemp(prefix="run-", dir=scratch))

    if torch.cuda.is_available():
        max_memory: dict[int | str, str] = {
            0: f"{gpu_memory_gib:.0f}GiB",
            "cpu": f"{cpu_memory_gib:.0f}GiB",
        }
        device_map: str | dict = "auto"
    else:
        max_memory = {"cpu": f"{cpu_memory_gib:.0f}GiB"}
        device_map = "cpu"

    print(
        f"MERGE phase=load_base device_map={device_map} "
        f"max_memory={max_memory} offload={offload_dir}"
    )
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = CausalLM.from_pretrained(
        str(base_path),
        dtype=torch.bfloat16,
        device_map=device_map,
        max_memory=max_memory,
        offload_folder=str(offload_dir),
        offload_state_dict=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=False, local_files_only=True,
    )
    print(f"MERGE phase=load_adapter path={adapter}")
    model = PeftModel.from_pretrained(model, str(adapter), offload_folder=str(offload_dir), local_files_only=True)
    print("MERGE phase=merge_and_unload")
    model = model.merge_and_unload()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"MERGE phase=save out={out} max_shard_size={max_shard_size}")
    model.save_pretrained(str(out), max_shard_size=max_shard_size, safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        src = adapter / name
        if src.is_file():
            shutil.copy2(src, out / name)

    print("Merge scratch retained for explicit manual cleanup:", offload_dir)
    return {"engine": "peft"}


def merge_adapter_to_bf16(
    *,
    config_path: str | Path,
    adapter_dir: str | Path | None = None,
    merged_dir: str | Path | None = None,
    max_shard_size: str = "5GB",
    gpu_memory_gib: float = 22.0,
    cpu_memory_gib: float = 48.0,
    min_free_disk_gb: float = 60.0,
    overwrite: bool = False,
    engine: str = "shards",
) -> dict[str, Any]:
    """
    Merge LoRA into BF16 weights.

    engine=shards (default): low-RAM safetensors patch, keeps Swift folder layout.
    engine=peft: full PeftModel.merge_and_unload (heavy RAM).
    """
    require_gpu()
    cfg = load_config(config_path)
    model_cfg = cfg.get("model") or {}
    base = model_cfg.get("name") or model_cfg.get("expected_local_dir")
    if not base:
        raise SystemExit("configs: model.name missing")
    base_path = Path(local_model(base))
    if not base_path.is_dir():
        raise SystemExit(f"Base model dir missing: {base_path}")

    adapter = workspace_path(resolve_adapter_dir(cfg, explicit=adapter_dir), "adapters", "outputs")
    out = fresh_dir(resolve_merged_dir(cfg, explicit=merged_dir), "adapters")
    if out == adapter.resolve() or out.is_relative_to(adapter.resolve()) or adapter.resolve().is_relative_to(out):
        raise ValueError("Merge output overlaps the input adapter")
    out.parent.mkdir(parents=True, exist_ok=True)

    free_gb = _disk_free_gb(out)
    total_ram, avail_ram = _ram_gb()
    print(
        f"MERGE plan engine={engine} base={base_path} adapter={adapter} out={out} "
        f"disk_free_gb={free_gb:.1f} ram_total_gb={total_ram:.1f} "
        f"ram_avail_gb={avail_ram:.1f}"
    )
    if free_gb < min_free_disk_gb:
        raise SystemExit(
            f"Need ≥{min_free_disk_gb:.0f} GB free for merged BF16 (~52 GB), "
            f"have {free_gb:.1f} GB at {out.parent}"
        )
    if out.exists() and any(out.iterdir()):
        raise RuntimeError("Merge output exists; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if engine == "peft":
        extra = merge_adapter_peft(
            base_path=base_path,
            adapter=adapter,
            out=out,
            max_shard_size=max_shard_size,
            gpu_memory_gib=gpu_memory_gib,
            cpu_memory_gib=cpu_memory_gib,
        )
    elif engine == "shards":
        extra = merge_adapter_shards(base_path=base_path, adapter=adapter, out=out)
    else:
        raise SystemExit(f"Unknown merge engine: {engine}")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    meta = {
        "base": str(base_path.resolve()),
        "adapter": str(adapter.resolve()),
        "merged_dir": str(out.resolve()),
        "dtype": "bfloat16",
        "elapsed_sec": round(time.time() - t0, 1),
        "disk_free_gb_before": round(free_gb, 1),
        "ram_avail_gb_before": round(avail_ram, 1),
        "size_gb": round(total / (1024**3), 2),
        **extra,
    }
    (out / "merge_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"MERGE OK out={out} size_gb={meta['size_gb']} "
        f"elapsed_sec={meta['elapsed_sec']} engine={meta.get('engine')}"
    )
    return meta
