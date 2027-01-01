"""Экспорт LoRA / merged / GGUF после обучения."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def export(
    *,
    config_path: str,
    mode: str,
    overwrite: bool = False,
) -> None:
    if overwrite: raise RuntimeError("The preview preserves existing outputs; --overwrite disabled")
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    adapter_dir = cfg["export"]["adapter_dir"]
    merged_dir = cfg["export"]["merged_dir"]
    gguf_dir = cfg["export"]["gguf_dir"]
    gguf_quant = cfg["export"].get("gguf_quant", "q4_k_m")

    if mode in {"lora", "all"}:
        p = Path(adapter_dir)
        if not p.is_absolute():
            p = ROOT / p
        if not (p / "adapter_config.json").is_file():
            raise SystemExit(
                f"LoRA adapter missing at {p}. Train peft first "
                "(portal full_qlora / scripts/train.py --backend peft)."
            )
        print(f"LoRA already at {p} (peft adapter; no Unsloth re-export)")

    if mode in {"merged", "all"}:
        from qwen_1c.export.merge_lora import merge_adapter_to_bf16

        meta = merge_adapter_to_bf16(
            config_path=config_path,
            overwrite=overwrite,
        )
        print(f"Merged 16-bit → {meta['merged_dir']} ({meta.get('size_gb')} GB)")

    if mode in {"gguf", "all"}:
        raise SystemExit(
            f"GGUF export not implemented yet (target: {gguf_dir}, quant={gguf_quant}). "
            "Run pipeline/run_gguf_preflight.py first; see docs/GGUF-QUANT.md."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт дообученной модели")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument(
        "--mode",
        choices=["lora", "merged", "gguf", "all"],
        default="lora",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing merged_dir",
    )
    args = parser.parse_args()
    export(config_path=args.config, mode=args.mode, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
