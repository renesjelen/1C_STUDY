# Data / Датасет
Use UTF-8 JSON Lines, one chat per line, each with a unique id and non-empty role/content:
```json
{"id":"synthetic-01","messages":[{"role":"user","content":"2 + 3?"},{"role":"assistant","content":"5"}]}
```
Only explicitly selected input is read from `data/raw` or `examples`; use a new directory under `data/processed`. Exact duplicate message rows are rejected by the preview; a deterministic seeded split separates train/eval. This is not semantic deduplication. Never assume a random split prevents near-duplicate leakage. Review dataset provenance and holdouts manually. Evaluation probes are separate from training and should not be used to tune against the test. The synthetic examples include no real records.

**Русский:** формат JSONL, кодировка UTF-8, уникальные id и сообщения с role/content. Не складывайте документы с персональными или корпоративными данными в публичный репозиторий. Используйте отдельные, не существующие выходные каталоги. Разбиение защищает от точного дублирования, но не от смысловых повторов.