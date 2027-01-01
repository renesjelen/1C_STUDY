"""SFT QLoRA: peft+bnb, thinking OFF, assistant-only loss, packing=False."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import argparse
import json
import uuid
import os
import statistics
from pathlib import Path
from qwen_1c.safety import require_gpu, local_model, fresh_dir, workspace_path
from typing import Any

import yaml
from qwen_1c.data.format_chat import DEFAULT_SYSTEM_PROMPT, resolve_system_prompt


def _portal_emit(stage: str, message: str, **kwargs: Any) -> None:
    """Best-effort portal event — never breaks training."""
    try:
        from qwen_1c.portal import bus

        bus.emit(stage, message, **kwargs)
    except Exception:
        pass


def _portal_stage() -> str:
    return os.environ.get("TRAIN_PORTAL_STAGE") or (
        "smoke" if os.environ.get("TRAIN_SMOKE") else "full_qlora"
    )


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_messages_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_prompt_completion_dataset(
    messages_path: Path,
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
):
    from datasets import Dataset

    from qwen_1c.data.format_chat import conversation_to_prompt_completion

    raw = _read_messages_jsonl(messages_path)
    if not raw:
        raise SystemExit(f"Empty file: {messages_path}")
    records = []
    skipped = 0
    for item in raw:
        try:
            records.append(
                conversation_to_prompt_completion(
                    item, tokenizer, enable_thinking=enable_thinking, system_prompt=system_prompt
                )
            )
        except ValueError:
            skipped += 1
    if not records:
        raise SystemExit(f"No usable rows in {messages_path}")
    print(f"Prompt/completion rows: {len(records)} (skipped={skipped})")
    return Dataset.from_list(records)


def _length_stats(dataset, tokenizer: Any, max_seq: int) -> dict[str, Any]:
    lengths: list[int] = []
    for row in dataset:
        text = row["prompt"] + row["completion"]
        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        lengths.append(n)
    lengths.sort()
    p95 = lengths[max(0, int(0.95 * len(lengths)) - 1)]
    over = sum(1 for x in lengths if x > max_seq)
    stats = {
        "n": len(lengths),
        "min": min(lengths),
        "p50": int(statistics.median(lengths)),
        "mean": int(statistics.mean(lengths)),
        "p95": p95,
        "max": max(lengths),
        "over_max_seq": over,
        "over_pct": round(100.0 * over / max(1, len(lengths)), 2),
        "max_seq": max_seq,
    }
    print(
        f"Token lengths: min={stats['min']} p50={stats['p50']} mean={stats['mean']} "
        f"p95={stats['p95']} max={stats['max']} over_{max_seq}={over} ({stats['over_pct']}%)"
    )
    if p95 > max_seq:
        print(
            f"WARN: p95={p95} > max_seq={max_seq} — truncation; "
            "prefer smoke@1024 then full@2048; raise seq only after VRAM smoke."
        )
    return stats


def _load_peft_stack(model_cfg: dict[str, Any], lora_cfg: dict[str, Any]):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit(f"CUDA required, got torch={torch.__version__}")

    model_name = model_cfg["name"]
    print(f"Loading (peft/bnb text CausalLM): {model_name}")

    bnb = None
    if model_cfg.get("load_in_4bit", True):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Swift-1.5 / Qwen3.5 hub checkpoint is multimodal (ConditionalGeneration + vision).
    # Text SFT must use Qwen3_5ForCausalLM so the vision tower stays out of VRAM.
    # Requires transformers>=5.2 (model_type qwen3_5).
    try:
        from transformers import Qwen3_5ForCausalLM as _CausalLM
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Need transformers>=5.2 for Qwen3_5ForCausalLM (got older transformers)."
        ) from exc

    model = _CausalLM.from_pretrained(
        model_name,
        quantization_config=bnb,
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False, local_files_only=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if lora_cfg.get("use_gradient_checkpointing", True):
        model.gradient_checkpointing_enable()

    # Hybrid Qwen3.5: full-attn q/k/v/o + MLP + GatedDeltaNet in_proj_*/out_proj.
    # "all-linear" covers both families; explicit list kept as fallback in yaml comments.
    target = lora_cfg.get("target_modules", "all-linear")
    peft_cfg = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 16)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=target,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def _load_unsloth_stack(model_cfg: dict[str, Any], lora_cfg: dict[str, Any]):
    raise SystemExit(
        "Unsloth backend disabled on this Windows stack. Use --backend peft."
    )


def run_training(
    config_path: str | Path,
    backend: str = "peft",
    *,
    smoke: bool = False,
    length_stats_only: bool = False,
) -> None:
    cfg = load_config(config_path)
    system_prompt = resolve_system_prompt(cfg)
    model_cfg = dict(cfg["model"])
    model_cfg["name"] = local_model(model_cfg["name"])
    if model_cfg.get("tokenizer_source"):
        model_cfg["tokenizer_source"] = local_model(model_cfg["tokenizer_source"])
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = dict(cfg["train"])
    export_cfg = cfg.get("export", {})

    stage = _portal_stage()
    if smoke:
        os.environ["TRAIN_SMOKE"] = "1"
        stage = "smoke"
        smoke_cfg = cfg.get("smoke") or {}
        train_cfg["max_steps"] = int(smoke_cfg.get("max_steps", 50))
        train_cfg["num_train_epochs"] = None
        train_cfg["save_steps"] = int(smoke_cfg.get("save_steps", 50))
        train_cfg["output_dir"] = smoke_cfg.get(
            "output_dir", "outputs/swift15_smoke"
        )
        if smoke_cfg.get("max_seq_length") is not None:
            model_cfg["max_seq_length"] = int(smoke_cfg["max_seq_length"])
        print(
            f"SMOKE mode: max_steps={train_cfg['max_steps']} "
            f"max_seq={model_cfg['max_seq_length']}"
        )

    # Portal hooks: file+SSE events (runner tees stdout separately — no double TeeWriter)
    _portal_emit(
        stage,
        f"SFT start backend=peft smoke={smoke} max_seq={model_cfg.get('max_seq_length')}",
        status="running",
        detail={"config": str(config_path)},
    )

    messages_train = workspace_path(data_cfg.get("messages_train", "data/processed/train_messages.jsonl"), "data/processed")
    if not messages_train.exists():
        raise SystemExit(f"No data: {messages_train}")

    enable_thinking = bool(data_cfg.get("enable_thinking", False))
    packing = bool(data_cfg.get("packing", False))
    if packing:
        print("WARN: packing=True — not recommended until FA2 + mask verified")

    # Tokenizer for length-only can come from tokenizer_source or model path
    tok_src = model_cfg.get("tokenizer_source") or model_cfg["name"]
    if length_stats_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False, local_files_only=True)
        ds = _build_prompt_completion_dataset(
            messages_train, tokenizer, enable_thinking=enable_thinking, system_prompt=system_prompt
        )
        stats = _length_stats(ds, tokenizer, int(model_cfg["max_seq_length"]))
        out = workspace_path(f"pipeline/out/token_length_stats-{uuid.uuid4().hex[:12]}.json", "pipeline/out")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as f:
            json.dump(stats,f,ensure_ascii=False,indent=2)
        print("Wrote", out)
        return

    require_gpu()
    if backend == "unsloth":
        raise RuntimeError("Use the supported PEFT backend; Unsloth setup is experimental on Windows")
    train_cfg["output_dir"] = str(fresh_dir(train_cfg["output_dir"], "outputs"))
    if not smoke:
        export_cfg["adapter_dir"] = str(fresh_dir(export_cfg.get("adapter_dir", "adapters/swift15_qwen38_1c_lora"), "adapters"))
    train_cfg["report_to"] = "none"
    from trl import SFTConfig, SFTTrainer
    model, tokenizer = _load_peft_stack(model_cfg, lora_cfg)

    train_dataset = _build_prompt_completion_dataset(
        messages_train, tokenizer, enable_thinking=enable_thinking, system_prompt=system_prompt
    )
    stats = _length_stats(
        train_dataset, tokenizer, int(model_cfg["max_seq_length"])
    )
    out = workspace_path(f"pipeline/out/token_length_stats-{uuid.uuid4().hex[:12]}.json", "pipeline/out")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(stats,f,ensure_ascii=False,indent=2)

    # optional eval messages as prompt/completion for loss (not generation probes)
    eval_dataset = None
    messages_eval = workspace_path(data_cfg.get("messages_eval") or "data/processed/eval_messages.jsonl", "data/processed")
    if messages_eval.is_file():
        eval_dataset = _build_prompt_completion_dataset(
            messages_eval, tokenizer, enable_thinking=enable_thinking, system_prompt=system_prompt
        )

    max_len = int(model_cfg["max_seq_length"])
    sft_kwargs: dict[str, Any] = {
        "output_dir": train_cfg["output_dir"],
        "per_device_train_batch_size": train_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": train_cfg["gradient_accumulation_steps"],
        "warmup_steps": train_cfg["warmup_steps"],
        "learning_rate": float(train_cfg["learning_rate"]),
        "lr_scheduler_type": train_cfg.get("lr_scheduler_type", "cosine"),
        "logging_steps": train_cfg["logging_steps"],
        "optim": train_cfg.get("optim", "adamw_8bit"),
        "seed": train_cfg.get("seed", 3407),
        "dataset_num_proc": train_cfg.get("dataset_num_proc", 1),
        "report_to": train_cfg.get("report_to", "none"),
        "bf16": bool(train_cfg.get("bf16", True)),
        "packing": packing,
        "completion_only_loss": bool(data_cfg.get("completion_only_loss", True)),
        "max_length": max_len,
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
    }
    if train_cfg.get("max_steps"):
        sft_kwargs["max_steps"] = int(train_cfg["max_steps"])
    elif train_cfg.get("num_train_epochs"):
        sft_kwargs["num_train_epochs"] = float(train_cfg["num_train_epochs"])
    else:
        sft_kwargs["max_steps"] = 100

    if train_cfg.get("save_steps"):
        sft_kwargs["save_steps"] = int(train_cfg["save_steps"])
    if train_cfg.get("eval_steps") and eval_dataset is not None:
        sft_kwargs["eval_strategy"] = "steps"
        sft_kwargs["eval_steps"] = int(train_cfg["eval_steps"])
        sft_kwargs["per_device_eval_batch_size"] = 1

    print(
        "SFT: completion_only_loss=",
        sft_kwargs["completion_only_loss"],
        "packing=",
        packing,
        "enable_thinking=",
        enable_thinking,
        "lr_scheduler=",
        sft_kwargs["lr_scheduler_type"],
        "max_length=",
        max_len,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "args": SFTConfig(**sft_kwargs),
    }
    if eval_dataset is not None and sft_kwargs.get("eval_strategy"):
        trainer_kwargs["eval_dataset"] = eval_dataset

    cb = None
    try:
        from qwen_1c.portal.callback import make_portal_callback

        cb = make_portal_callback(stage)
    except Exception:
        cb = None
    if cb is not None:
        trainer_kwargs["callbacks"] = [cb]

    try:
        trainer = SFTTrainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer_kwargs.pop("callbacks", None)
        if cb is not None:
            trainer_kwargs["callbacks"] = [cb]
        try:
            trainer = SFTTrainer(tokenizer=tokenizer, **trainer_kwargs)
        except TypeError:
            trainer_kwargs.pop("callbacks", None)
            trainer = SFTTrainer(tokenizer=tokenizer, **trainer_kwargs)

    try:
        trainer.train()
    except Exception as exc:
        _portal_emit(stage, f"SFT error: {exc}", level="error", status="error")
        raise

    adapter_dir = Path(
        export_cfg.get("adapter_dir", "adapters/swift15_qwen38_1c_lora")
    )
    if smoke:
        adapter_dir = Path(train_cfg["output_dir"]) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"LoRA adapter saved -> {adapter_dir}")
    print(
        "Next: run probes from data/probes/ (JSON / id / think-leak / math canary) "
        "before full night run."
    )
    _portal_emit(
        stage,
        f"SFT done → adapter {adapter_dir}",
        status="ok",
        detail={"adapter": str(adapter_dir)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT QLoRA Swift-1.5 / Qwen3.8")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--backend", choices=("peft", "unsloth"), default="peft")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="50-step (or smoke.max_steps) VRAM/loss smoke; do not use as final train",
    )
    parser.add_argument(
        "--length-stats-only",
        action="store_true",
        help="Tokenize train_messages and write p95 stats; no GPU train",
    )
    args = parser.parse_args()
    run_training(
        args.config,
        backend=args.backend,
        smoke=args.smoke,
        length_stats_only=args.length_stats_only,
    )


if __name__ == "__main__":
    main()
