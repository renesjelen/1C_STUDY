# Architecture / Архитектура
- `src/qwen_1c/data`: explicit inputs, validation, deterministic splits, configurable shared system prompt and chat formatting.
- `train`: QLoRA configuration, local model and PEFT checkpoints.
- `eval`: probe scorer and model-based evaluation (opt-in).
- `export`: merge and text/GGUF conversion; external native tools supplied by operator.
- `studio` and `portal`: two loopback FastAPI interfaces, independently launched; logs/state local only.
- `scripts` and `pipeline`: checkout-based entry points.
- `safety.py`: workspace checks, explicit compute gate, fresh output and run IDs.

Data and model directory paths are relative to the checkout; generated data, logs and outputs are not source files. MAP_PR_AI project maps can be generated separately, never required for normal operation. No private map is included.

Русский: Studio предназначена для подготовки и параметров, Train Portal — для последовательности стадий и наблюдения за долгим процессом. Отдельный оператор управляет GPU, проверяет входы/выходы и останавливает задачи.
## Source-only static map / Статическая карта исходников

The public implementation was indexed separately with [MAP_PR_AI](https://github.com/renesjelen/MAP_PR_AI), without model inference or private datasets. The frozen implementation snapshot contained **83 files, 447 graph nodes and 888 graph relations** (276 symbol nodes, 65 UI nodes, 20 route nodes). All 27 detected documentation-to-file references resolved in this snapshot. This is a static graph and not proof of runtime behavior; the [CPU validation](VALIDATION.md) is separate. Generated local graph files are not included; recompute from your own checkout if needed.

Русский: анализ выполнен на очищенных 83 файлах, не на первоначальном каталоге с данными, весами и сторонними инструментами. Карта содержит 447 узлов и 888 связей. Отчёт проверок начала работы — отдельно.

![Схема локальной среды](assets/training-pipeline.ru.svg)
