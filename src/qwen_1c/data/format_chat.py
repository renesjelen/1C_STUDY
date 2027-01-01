"""Форматирование диалогов в chat-template Qwen (thinking OFF для SFT)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# Legacy domain prompt, available only when explicitly selected.
SYSTEM_PROMPT_1C = (
    "Ты — эксперт по платформе 1С:Предприятие. "
    "Помогаешь с языком BSL, языком запросов, метаданными, "
    "конфигурированием и отладкой. Отвечай точно, с рабочими примерами кода, "
    "если задача про код. Если не уверен — явно скажи об этом."
)

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)


def strip_think(text: str) -> str:
    """Убирает блоки <think>…</think> (и незакрытый хвост) из labels/контента."""
    if not text:
        return ""
    out = _THINK_RE.sub("", text)
    out = _THINK_OPEN_RE.sub("", out)
    return out.strip()


def strip_think_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role") or "")
        if role == "system":
            cleaned.append(dict(m))  # Keep explicit instructions verbatim.
            continue
        content = strip_think(str(m.get("content") or ""))
        cleaned.append({"role": role, "content": content})
    return cleaned


def load_conversations(path: str | Path) -> list[dict[str, Any]]:
    """Читает JSONL: каждая строка — объект с ключом messages."""
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: невалидный JSON") from exc
            if "messages" not in obj:
                raise ValueError(f"{path}:{line_no}: нет поля messages")
            rows.append(obj)
    return rows


def validate_system_prompt(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("prompt.system must be a non-empty string or null (disable injection)")
    return value


def resolve_system_prompt(config: dict[str, Any]) -> str | None:
    """One configuration contract shared by SFT, evaluation, chat and UI."""
    if not isinstance(config, dict):
        raise ValueError("Expected configuration mapping")
    section = config.get("prompt", {})
    if not isinstance(section, dict) or set(section) - {"system"}:
        raise ValueError("prompt must be a mapping with optional system field")
    return validate_system_prompt(section.get("system", DEFAULT_SYSTEM_PROMPT))


def ensure_system(messages: list[dict[str, str]], system: str | None = DEFAULT_SYSTEM_PROMPT) -> list[dict[str, str]]:
    """Preserve every explicit system message; add only the selected fallback."""
    system = validate_system_prompt(system)
    if system is None or any(m.get("role") == "system" for m in messages):
        return list(messages)
    return [{"role": "system", "content": system}, *messages]


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    # Qwen3 / Swift: явный enable_thinking=False (soft /no_think недостаточно)
    try:
        return tokenizer.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def messages_to_text(
    messages: list[dict[str, str]],
    tokenizer: Any,
    *,
    add_generation_prompt: bool = False,
    ensure_system_prompt: bool = True,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
    enable_thinking: bool = False,
    strip_think_blocks: bool = True,
) -> str:
    """Рендерит диалог через tokenizer.apply_chat_template (thinking OFF по умолчанию)."""
    msgs = strip_think_messages(messages) if strip_think_blocks else list(messages)
    msgs = ensure_system(msgs, system_prompt) if ensure_system_prompt else msgs
    return _apply_chat_template(
        tokenizer,
        msgs,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


def conversation_to_prompt_completion(
    item: dict[str, Any],
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """
    prompt = system+user… (+ generation prompt), completion = assistant без <think>.
    Формат для TRL SFTTrainer + completion_only_loss=True.
    """
    raw = item.get("messages") or []
    msgs = ensure_system(strip_think_messages(raw), system_prompt)

    if not msgs or msgs[-1].get("role") != "assistant":
        raise ValueError(f"id={item.get('id')}: last message must be assistant")

    prompt_msgs = msgs[:-1]
    completion = msgs[-1]["content"]
    if not completion.strip():
        raise ValueError(f"id={item.get('id')}: empty assistant after strip_think")

    prompt = _apply_chat_template(
        tokenizer,
        prompt_msgs,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    out: dict[str, Any] = {"prompt": prompt, "completion": completion}
    for key in ("id", "domain", "type", "subtype", "tags", "source"):
        if key in item:
            out[key] = item[key]
    return out


def conversation_to_record(
    item: dict[str, Any],
    tokenizer: Any,
    *,
    text_field: str = "text",
    enable_thinking: bool = False,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """LM-запись (полный text). Для SFT предпочтительнее conversation_to_prompt_completion."""
    messages = item["messages"]
    text = messages_to_text(
        messages,
        tokenizer,
        enable_thinking=enable_thinking,
        strip_think_blocks=True,
        system_prompt=system_prompt,
    )
    out: dict[str, Any] = {text_field: text}
    for key in ("id", "tags", "source", "reasoning", "domain", "type", "subtype"):
        if key in item:
            out[key] = item[key]
    return out
