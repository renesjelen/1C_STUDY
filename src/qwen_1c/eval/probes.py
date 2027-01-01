"""Generate + score eval probes for Swift/Qwen peft adapters."""

from __future__ import annotations
from qwen_1c.console import safe_print as print

import json
import re
from pathlib import Path
from qwen_1c.safety import require_gpu, local_model, workspace_path
from typing import Any

import yaml
from qwen_1c.data.format_chat import DEFAULT_SYSTEM_PROMPT, resolve_system_prompt

ROOT = Path(__file__).resolve().parents[3]

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def approved_probe_path(path: str | Path) -> Path:
    path = workspace_path(path, "data/probes", "examples")
    if path.suffix.lower() != ".jsonl": raise ValueError("Probe input must be an approved local JSONL")
    return path

def load_probes(path: str | Path) -> list[dict[str, Any]]:
    path = approved_probe_path(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "id" not in obj or "messages" not in obj:
                raise ValueError(f"{path}:{line_no}: need id + messages")
            rows.append(obj)
    return rows


def _looks_like_adapter(path: Path) -> bool:
    return path.is_dir() and (path / "adapter_config.json").is_file()


def resolve_adapter_dir(
    cfg: dict[str, Any],
    *,
    explicit: str | Path | None = None,
    allow_none: bool = False,
) -> Path | None:
    """Pick LoRA dir: CLI → export.adapter_dir → train output / latest checkpoint → smoke."""
    if explicit is not None:
        text = str(explicit).strip()
        if text.lower() in {"", "none", "base", "-"}:
            if allow_none:
                return None
            raise SystemExit("adapter=none but --allow-base not set")
        p = Path(text)
        if not _looks_like_adapter(p):
            raise SystemExit(f"Не адаптер peft (нет adapter_config.json): {p}")
        return p.resolve()

    export_dir = Path((cfg.get("export") or {}).get("adapter_dir") or "")
    if export_dir and _looks_like_adapter(export_dir):
        return export_dir.resolve()

    train_out = Path((cfg.get("train") or {}).get("output_dir") or "outputs/swift15_qwen38_1c")
    if not train_out.is_absolute():
        train_out = ROOT / train_out
    if _looks_like_adapter(train_out):
        return train_out.resolve()

    checkpoints = sorted(
        train_out.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    for cand in reversed(checkpoints):
        if _looks_like_adapter(cand):
            return cand.resolve()

    # Trainer sometimes saves a nested adapter/ folder
    nested = train_out / "adapter"
    if _looks_like_adapter(nested):
        return nested.resolve()

    smoke = Path((cfg.get("smoke") or {}).get("output_dir") or "outputs/swift15_smoke")
    if not smoke.is_absolute():
        smoke = ROOT / smoke
    for cand in (smoke, smoke / "adapter"):
        if _looks_like_adapter(cand):
            return cand.resolve()

    if allow_none:
        return None
    raise SystemExit(
        f"Адаптер не найден. Ожидали peft в {train_out} (checkpoint-*) "
        f"или {export_dir or 'export.adapter_dir'} / smoke."
    )


def _extract_json_obj(text: str) -> Any | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def score_probe(probe: dict[str, Any], completion: str) -> dict[str, Any]:
    """Check probe['expect'] against model completion. Pure (no GPU)."""
    expect = probe.get("expect") or {}
    text = completion or ""
    text_l = text.lower()
    checks: list[dict[str, Any]] = []
    ok = True

    if expect.get("json_parse"):
        obj = _extract_json_obj(text)
        passed = obj is not None
        checks.append({"name": "json_parse", "ok": passed})
        ok = ok and passed
        if passed and expect.get("required_keys"):
            keys = list(expect["required_keys"])
            missing = [k for k in keys if not isinstance(obj, dict) or k not in obj]
            passed_k = not missing
            checks.append(
                {"name": "required_keys", "ok": passed_k, "missing": missing}
            )
            ok = ok and passed_k

    forbid = list(expect.get("forbid_substr") or [])
    if forbid:
        hits = [s for s in forbid if s.lower() in text_l]
        passed = not hits
        checks.append({"name": "forbid_substr", "ok": passed, "hits": hits})
        ok = ok and passed

    must_any = list(expect.get("must_contain_any") or [])
    if must_any:
        hit = next((s for s in must_any if s.lower() in text_l), None)
        passed = hit is not None
        checks.append(
            {"name": "must_contain_any", "ok": passed, "matched": hit}
        )
        ok = ok and passed

    min_chars = expect.get("min_chars")
    if min_chars is not None:
        n = len(text.strip())
        passed = n >= int(min_chars)
        checks.append(
            {"name": "min_chars", "ok": passed, "got": n, "need": int(min_chars)}
        )
        ok = ok and passed

    return {
        "id": probe.get("id"),
        "kind": probe.get("kind"),
        "ok": ok,
        "checks": checks,
        "completion": text,
    }


def load_infer_stack(
    model_cfg: dict[str, Any],
    adapter_dir: Path | None,
):
    """Qwen3_5ForCausalLM 4-bit + optional PeftModel (inference)."""
    require_gpu()
    model_name = local_model(model_cfg["name"])
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit(f"CUDA required, got torch={torch.__version__}")

    try:
        from transformers import Qwen3_5ForCausalLM as _CausalLM
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Need transformers>=5.2 for Qwen3_5ForCausalLM") from exc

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

    model = _CausalLM.from_pretrained(
        model_name,
        quantization_config=bnb,
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False, local_files_only=True,
    )
    model.config.use_cache = True

    if adapter_dir is not None:
        from peft import PeftModel

        print(f"Loading adapter: {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(workspace_path(adapter_dir, "adapters", "outputs")), local_files_only=True)
    else:
        print("Loading base model only (no adapter)")

    model.eval()
    return model, tokenizer


def generate_completion(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> str:
    from qwen_1c.data.format_chat import messages_to_text

    prompt = messages_to_text(
        messages,
        tokenizer,
        add_generation_prompt=True,
        ensure_system_prompt=True,
        system_prompt=system_prompt,
        enable_thinking=False,
        strip_think_blocks=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs["do_sample"] = False

    import torch

    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run_probes(
    *,
    config_path: str | Path,
    probes_path: str | Path | None = None,
    adapter_dir: str | Path | None = None,
    allow_base: bool = False,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    dry_run_completions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Run all probes. If dry_run_completions is set (id -> text), skip GPU.
    Returns report dict with results + summary.
    """
    cfg = load_config(config_path)
    system_prompt = resolve_system_prompt(cfg)
    eval_pol = cfg.get("eval_policy") or {}
    probes_file = Path(
        probes_path
        or eval_pol.get("probes_file")
        or (cfg.get("data") or {}).get("probes_file")
        or "data/probes/eval_probes.jsonl"
    )
    probes_file = approved_probe_path(probes_file)

    probes = load_probes(probes_file)
    adapter = resolve_adapter_dir(
        cfg, explicit=adapter_dir, allow_none=allow_base or dry_run_completions is not None
    )

    model = tokenizer = None
    if dry_run_completions is None:
        model, tokenizer = load_infer_stack(cfg["model"], adapter)

    results: list[dict[str, Any]] = []
    n_probes = len(probes)
    for i, probe in enumerate(probes, start=1):
        pid = str(probe["id"])
        print(f"PROBE progress={i}/{n_probes} id={pid}")
        if dry_run_completions is not None:
            completion = dry_run_completions.get(pid, "")
        else:
            assert model is not None and tokenizer is not None
            print(f"[probe] {pid} ({probe.get('kind')}) …")
            completion = generate_completion(
                model,
                tokenizer,
                probe["messages"],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
            )
        row = score_probe(probe, completion)
        results.append(row)
        flag = "PASS" if row["ok"] else "FAIL"
        print(f"[probe] {pid} {flag}")

    n_ok = sum(1 for r in results if r["ok"])
    report = {
        "probes_file": str(probes_file),
        "adapter": str(adapter) if adapter else None,
        "n": len(results),
        "n_ok": n_ok,
        "n_fail": len(results) - n_ok,
        "all_ok": n_ok == len(results) and len(results) > 0,
        "results": results,
    }
    return report
