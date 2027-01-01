# Data / Датасет
Use UTF-8 JSON Lines, one chat per line, each with a unique id and non-empty role/content:
```json
{"id":"synthetic-01","messages":[{"role":"system","content":"Answer arithmetic questions briefly."},{"role":"user","content":"2 + 3?"},{"role":"assistant","content":"5"}]}
```
Only explicitly selected input is read from `data/raw` or `examples`; use a new directory under `data/processed`. Exact duplicate message rows are rejected by the preview; a deterministic seeded split separates train/eval. This is not semantic deduplication. Never assume a random split prevents near-duplicate leakage. Review dataset provenance and holdouts manually. Evaluation probes are separate from training and should not be used to tune against the test. The synthetic examples include no real records.

**Русский:** формат JSONL, кодировка UTF-8, уникальные id и сообщения с role/content. Не складывайте документы с персональными или корпоративными данными в публичный репозиторий. Используйте отдельные, не существующие выходные каталоги. Разбиение защищает от точного дублирования, но не от смысловых повторов.
## System prompt configuration / Настройка системного промпта

The JSONL data format is domain-independent. Configure a fallback instruction for dialogs that do not already contain a system message in `configs/train_qlora.yaml`:

```yaml
prompt:
  system: You are a helpful assistant.
```

The same `prompt.system` value is used by SFT training, token-length statistics, held-out SFT loss, model-backed probes, and interactive chat. Use the same `--config` on the training, evaluation and chat command lines. Studio's Model panel has an editable System prompt (fallback) field and an explicit disable checkbox; Raw YAML also supports this setting.

- Missing `prompt` or `prompt.system`: the neutral default above.
- Nonempty string: your custom instruction, including multi-line text.
- `null`: do not inject any system message in the project's formatter. The chosen tokenizer/model may have its own template defaults.
- Explicit system messages in a conversation or probe: kept in their original order with their content unchanged, and take priority over the configured fallback. No extra system instruction is added. Ensure the role arrangement is accepted by the selected model's chat template.
- Invalid types, empty strings or unknown prompt keys: validation error, not a silent fallback.

Historical 1C adapter users who want the previous fallback/chat instruction must now explicitly select the old text:

```yaml
prompt:
  system: >-
    Ты — эксперт по платформе 1С:Предприятие. Помогаешь с языком BSL, языком запросов, метаданными, конфигурированием и отладкой. Отвечай точно, с рабочими примерами кода, если задача про код. Если не уверен — явно скажи об этом.
```

This reproduces the previous domain instruction, not the historical dataset/weights or training quality. For a different domain, change the text and use independent domain-relevant data, holdout and probes; re-evaluate previous adapters under consistent prompts. Qwen3.5 model-family compatibility must still be checked separately. Canned CPU probe scoring does not exercise a model or prompt effectiveness.

**Русский:** формат JSONL не привязан к предметной области. В `configs/train_qlora.yaml` укажите `prompt.system`: строку для своей инструкции, `null` для отключения добавляемой инструментом инструкции. Пропущенное поле означает нейтральное `You are a helpful assistant.`. Одна настройка действует во время форматирования SFT, расчёта длины, проверки loss на holdout, реальных модельных проб и CLI-чата. Используйте одинаковый `--config` для обучения, оценки и чата; в Studio настройка находится в Model → System prompt, также доступен Raw YAML.

Явные system-сообщения датасета и проб имеют приоритет. Их содержание и порядок сохраняются, дополнительный промпт не вставляется. Пустая строка, неверный тип или неизвестный ключ — ошибка конфигурации, а не неявный переход к 1С. При `null` tokenizer/model может добавлять свои template defaults; инструмент не добавляет system-сообщение. Для старого 1С-адаптера выберите исторический текст из примера выше. Для новой задачи подберите собственную инструкцию, независимую выборку и пробы. Это не расширяет перечень проверенных архитектур моделей и не доказывает прирост качества.
