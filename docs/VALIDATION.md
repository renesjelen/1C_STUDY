# Validation / Проверки

## Source-only Research Preview

The frozen implementation snapshot was independently reviewed and exercised on Windows x64 with Python 3.10.9. The review verified the exact source file inventory, not the original private training workspace.

| Check | Result |
| --- | --- |
| Frozen implementation inventory | 83/83 SHA-256 matches; 326,372 bytes |
| Fresh CPU environment / pip check | Pass |
| Editable install / resource access | Pass (checkout-based execution; standalone wheel not supported) |
| CPU test suite | 14 passed; two deprecation warnings |
| Python AST syntax check | 47 files |
| Synthetic demo | 9 train / 3 eval, no overlap; two canned scorer checks passed |
| Actual Studio Prepare action | 11 train / 1 eval, using separate synthetic input |
| Both local UI launchers | HTTP 200; Train Portal SSE snapshot observed |
| GGUF preflight with missing model/native tools | Expected BLOCKED; exit 0 means the report was written, not readiness |
| GGUF safety checks | Mocked CPU tests for approval, paths and fresh outputs |
| New GPU training and actual GGUF conversion | NOT RUN on this preview |

The final independent review reproduced the CPU suite and demo in a separate clean checkout. The UI launchers/real Prepare were exercised in the immediately preceding repair snapshot; subsequent changes were confined to preflight and tests. The public GitHub CI is intended to rerun CPU checks; a green remote job must not be claimed before it actually runs.

This is not a security certification or general model compatibility test. The original, separate historical RTX 3090 experiment is described in the README. Its data, weights, raw results and private workspace are **not** distributed here.

## Русский

Проверка публичной исходниковой версии выполнена на Windows x64 и Python 3.10.9. В отдельной чистой копии пройдены 14 из 14 CPU-тестов, проверка 47 Python-файлов, установка лёгкого окружения и синтетический сценарий 9/3 без пересечений. Обе локальные панели открывались, реальное задание Prepare обработало синтетический исходник (11/1), наблюдался SSE Train Portal. Проверки полного обучения с GPU и реальной конвертации GGUF в этой редакции не повторялись. Preflight без моделей и инструментов корректно сообщает BLOCKED; один код выхода не определяет готовность.


## Post-publication console compatibility

Initial Windows CI: Python 3.12 pytest passed, but the CPU demo failed when the CP1252 console could not encode an arrow; Python 3.10 was cancelled by fail-fast. A console-only fallback now escapes unsupported glyphs without changing UTF-8 data files. Local Windows Python 3.10.9 testing: 16 pytest tests passed, including real CLI runs under strict CP1252 and CP1251 with non-ASCII paths and exact dataset-content comparisons. Both standalone CPU demos also passed. Updated remote CI is pending independent verification. The frozen implementation figures above remain historical.

## 0.2.0 Research Preview: configurable system prompt (local validation)

Local Windows CPU tests exercise default/custom/legacy/null prompts, explicit message precedence, SFT formatting, mocked model formatting and probe dispatch, CLI chat with mocked model execution, and Studio config roundtrip. Full GPU training and real model inference were not run for this change. Synthetic scorer checks still test only canned outputs. Historical snapshot figures above remain unchanged.

Version metadata and both local API versions are synchronized to 0.2.0. The v0.1.0 tag and independent frozen source snapshot remain historical. New remote CI and publication are not asserted by these local checks.
