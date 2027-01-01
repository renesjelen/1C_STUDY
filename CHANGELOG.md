# Release history / История версий

## 0.2.0 — Research Preview

- Shared configurable `prompt.system` for SFT (train/eval and token-length statistics), model-backed probes, interactive chat and Studio.
- Neutral default; custom nonempty text or explicit `null` to disable the project's fallback. Explicit system messages retain priority and content. Legacy 1C text remains an opt-in example.
- This changes the default behavior compared with the historical v0.1.0. Use the same explicit configuration when evaluating older adapters. Model family and training mechanics are unchanged.
- CPU-only regression and local UI checks; no new model training, GPU inference, wheel compilation or clean native GPU requalification for this change.

## 0.1.0 — historical source-only Research Preview

The original tag documents the Windows-first 27B/RTX 3090 experiment and CPU-tested source preview. Subsequent documentation and native-tooling guidance are retained on main; the historical tag and artifacts are not rewritten.

**Русский:** 0.2.0 вводит единую настройку системного промпта с нейтральным значением по умолчанию. Это изменение поведения: старый промпт 1С выбирается явно. Все явные system-сообщения сохраняются. Новое GPU-обучение не проводилось. Исходный тег 0.1.0 остаётся историческим.
