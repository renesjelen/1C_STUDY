# 1C_STUDY — Local LLM Fine-Tuning Studio for Windows

[Русский README](README.ru.md) · [Windows setup](docs/WINDOWS.md) · [Dataset format](docs/DATASET.md) · [Architecture](docs/PROJECT-MAP.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Validation](docs/VALIDATION.md)

A local, Windows-first workspace for preparing chat datasets, running QLoRA supervised fine-tuning, checking model responses, merging adapters and exporting GGUF. The reference experiment used a 27B Swift-Qwen model on one RTX 3090. The source preview does **not** contain a trained model, credentials, private training data or compiled third-party binaries. Model compatibility is not universal.

## Start without a GPU
From a checkout, in PowerShell:
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe scripts/cpu_demo.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/studio.py
```
Open http://127.0.0.1:1788. In a second terminal run `.\.venv\Scripts\python.exe scripts/train_portal.py` with the same venv; open http://127.0.0.1:1790. Both are local only. The synthetic demo creates a new run directory and validates a 9/3 dataset split and two canned probe results. It does **not** call a model or test its intelligence. GPU actions are disabled unless explicitly enabled.

| Interface | Purpose |
| --- | --- |
| Studio (1788) | Dataset, editable configuration, jobs and logs |
| Train Portal (1790) | Staged workflow, checkpoints, logs, live progress |
| CLI | Scriptable preparation, training, scoring, merge and conversion |

To exercise the real Studio Prepare action with synthetic data (once, in a fresh checkout):
```powershell
New-Item -ItemType Directory -Force data/raw
Copy-Item examples/chat.synthetic.jsonl data/raw/chat.synthetic.jsonl
```
Click **Prepare**; inspect the job log and reload the dataset view. It creates the default `data/processed` files; for additional runs use the CLI with a new output directory: `python scripts/prepare_data.py --raw-dir examples/chat.synthetic.jsonl --out-dir data/processed/next-demo`.

## Historical GPU run, not this source-only preview

| Stage | Observed result |
| --- | --- |
| QLoRA smoke | 50 steps, ~9.4 h |
| Full QLoRA | 150 steps, ~42.9 h |
| Domain probes | 5/5 limited probes; not generalized quality |
| Merge | 51.78 GiB BF16, 179.9 s |
| GGUF quantization | 15.66 GiB, Q4_K_M (not UD), 527 s |

See the [troubleshooting history](docs/TROUBLESHOOTING.md) for failed attempts and limitations. The current open source-only preview was CPU-tested, not rerun for 43 hours.

## Pipeline

```mermaid
flowchart LR
 A[Local JSONL] --> B[Validate and split]
 B --> C[QLoRA SFT]
 C --> D[LoRA adapter]
 D --> E[Probe evaluation]
 D --> F[Merge into HF model]
 F --> G[GGUF conversion / quantization]
 H[Studio and Train Portal] --> B
 H --> C
 H --> E
 H --> F
 H --> G
```
GPU work is opt-in. Read the [Windows setup](docs/WINDOWS.md) and [model notes](docs/BASE-MODEL.md) first; expect large local storage and hours of training. No model downloads are performed by the provided launchers. The historical 50-step smoke and 150-step run are evidence of an executed workflow, not a controlled quality improvement study. No clean GPU retraining or universal platform compatibility is claimed for this preview.

## Source and licenses

Run from the checkout (or editable install); standalone wheel execution is not supported. [MIT](LICENSE) applies to original project code, not models or external tools. See [Third-party notices](THIRD_PARTY.md), [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md).