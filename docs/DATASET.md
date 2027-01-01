# Data / Датасет
Use UTF-8 JSON Lines, one chat per line, each with a unique id and non-empty role/content:
```json
{"id":"synthetic-01","messages":[{"role":"system","content":"Answer arithmetic questions briefly."},{"role":"user","content":"2 + 3?"},{"role":"assistant","content":"5"}]}
```
Only explicitly selected input is read from `data/raw` or `examples`; use a new directory under `data/processed`. Exact duplicate message rows are rejected by the preview; a deterministic seeded split separates train/eval. This is not semantic deduplication. Never assume a random split prevents near-duplicate leakage. Review dataset provenance and holdouts manually. Evaluation probes are separate from training and should not be used to tune against the test. The synthetic examples include no real records.

**Русский:** формат JSONL, кодировка UTF-8, уникальные id и сообщения с role/content. Не складывайте документы с персональными или корпоративными данными в публичный репозиторий. Используйте отдельные, не существующие выходные каталоги. Разбиение защищает от точного дублирования, но не от смысловых повторов.
## Using another subject area / Другая предметная область

The JSONL data format is domain-independent. Provide an explicit first system message for each conversation so training does not insert the built-in 1C fallback from [format_chat.py](../src/qwen_1c/data/format_chat.py). Use your own domain holdout and probes. The interactive [chat CLI](../src/qwen_1c/infer/chat.py) currently starts with the 1C system prompt; adapt it before treating its results as another-domain evaluation. Model-family compatibility must be checked separately.

Формат JSONL не привязан к предметной области. Для каждого диалога явно укажите первое system-сообщение, иначе код подготовки к обучению может добавить встроенный промпт 1С. Используйте независимую выборку и проверки для своей тематики. CLI-чата пока начинается с промпта 1С; для оценки другой области его нужно адаптировать. Совместимость с другим семейством моделей проверяется отдельно.
