# 1C_STUDY — Local LLM Fine-Tuning on Windows: QLoRA on your own PC

[Русский README](README.ru.md) · [Windows setup](docs/WINDOWS.md) · [Native GPU build](docs/WINDOWS-NATIVE-GPU.md) · [Dataset format](docs/DATASET.md) · [Architecture](docs/PROJECT-MAP.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Validation](docs/VALIDATION.md)

A local, Windows-first workspace for fine-tuning an LLM on your own PC and compatible NVIDIA GPU. It provides tools for preparing chat datasets, running QLoRA supervised fine-tuning, checking model responses, merging adapters and exporting GGUF. The reference experiment used a 27B Swift-Qwen model on one RTX 3090. The source preview does **not** contain a trained model, credentials, private training data or compiled third-party binaries. Model compatibility is not universal.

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

## Windows GPU reference: save the setup cost

This is the observed configuration of the historical 27B/RTX 3090 run. It is **not** a newly qualified clean installation. The public CPU path above is the first step; use a separate GPU virtual environment and check every version before training.

| Component | Historical / required reference |
| --- | --- |
| Python | Windows x64 3.12.10 |
| GPU | RTX 3090, 24 GiB, compute capability 8.6 |
| NVIDIA driver | 617.42 observed; not an instruction to replace a working driver |
| CUDA Toolkit | 12.4, nvcc 12.4.99; compiler/libraries only |
| VS C++ compiler | VS2022-compatible MSVC 19.3x (toolset 14.3x; choose installed compatible version) |
| PyTorch | 2.6.0+cu124; torchvision 0.21.0+cu124; torchaudio 2.6.0+cu124 |
| Triton | triton-windows 3.2.0.post21 |
| FLA | flash-linear-attention 0.6.0, fla-core 0.6.0 |
| Finetuning | Transformers 5.21.0, PEFT 0.21.2, TRL 0.18.1 |
| Native causal-conv1d | Historical local build, exact commit and wheel hash **unknown** |

[Historical UI stack snapshot (113 items)](docs/gpu-stack-observed.json) · [Full sanitized package freeze (108 lines)](requirements-lock-train.txt) · [CUDA/native setup and troubleshooting](docs/WINDOWS-NATIVE-GPU.md).

### Three traps to avoid

1. The wrong checkpoint or unsupported `qwen3_5` model type prevents loading; inspect the local HF config and architecture before training.
2. Install CUDA PyTorch first, then use constraints. A later unconstrained wheel can replace CUDA torch with CPU torch or an incompatible Triton/FLA stack. The observed Triton 3.2 warning did not justify upgrading beyond torch 2.6 compatibility.
3. Installed causal-conv1d metadata does not prove native execution. A silent fallback made an early smoke impractically slow. Select CUDA 12.4 **Toolkit only**, retain a compatible driver, and use the explicitly reviewed source revision. Verify actual kernels before starting long training.

### Native build route

Use manual NVIDIA Custom installation of compiler, runtime/libraries and headers; do not install a new display driver or NVIDIA App through these scripts. Choose VS2022 C++ tools with a compatible 19.3x compiler. The complete [native reproduction guide](docs/WINDOWS-NATIVE-GPU.md) explains how to locate vcvars64, obtain a reviewed exact local source commit, and inspect the resulting wheel.

```powershell
py -3.12 -m venv .venv-gpu
$gpu = '.\.venv-gpu\Scripts\python.exe'
& $gpu -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $gpu -m pip install -r requirements-cpu.txt
& $gpu -m pip install -r requirements-train.txt -r requirements-gpu-reference.txt -r requirements-gpu-build.txt -c constraints-torch.txt
& $gpu -m pip check
& $gpu scripts/native_gpu_diagnostics.py --require-build-pins
powershell -NoProfile -File scripts/windows_native_gpu.ps1
```

With a reviewed local clone and full commit hash, compatible toolkit and VS path selected as described in the guide, explicitly build a wheel (no installation):
```powershell
powershell -NoProfile -File scripts/windows_native_gpu.ps1 -Mode BuildWheel -ApproveSourceBuild -CudaRoot $cuda -VcVars64 $vc -CausalCommit $commit
```
The wheel's SHA-256 is printed; inspect it and install separately only if approved. If no other GPU workload is active, the optional tiny kernel check is explicitly gated:
```powershell
$env:QWEN1C_ENABLE_GPU='1'
& $gpu scripts/native_gpu_diagnostics.py --run-kernel --confirm-gpu
Remove-Item Env:QWEN1C_ENABLE_GPU
```
The new helper has been tested on CPU only for metadata and negative paths; compilation, installation and the kernel smoke have not been performed in this preview. A kernel smoke is not a training quality benchmark. Read all steps in the [guide](docs/WINDOWS-NATIVE-GPU.md), especially the unresolved historical causal-conv1d revision and the FLA model-specific check.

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

## FAQ: fine-tuning a local LLM on your own Windows PC

### Can I fine-tune an LLM on my own NVIDIA GPU?
Yes, QLoRA is the reference method here. The historical 27B run used a single RTX 3090 with 24 GiB VRAM. It does not establish that all NVIDIA GPUs or model sizes are supported. Review memory, driver, native dependencies, model license and storage before training.

### How do I install CUDA for QLoRA on Windows without replacing my driver?
Use the NVIDIA CUDA Toolkit 12.4 Custom installation with compiler, runtime/libraries and headers only, if your installed driver is compatible. Configure VS2022 MSVC 19.3x and the pinned CUDA PyTorch build separately. Follow the [native GPU dependency guide](docs/WINDOWS-NATIVE-GPU.md).

### Can I try local fine-tuning without a GPU?
You can run the CPU synthetic dataset preparation, scorer fixtures and both interfaces without loading a model. This does not train a model; actual QLoRA, native CUDA kernels and export need their compatible compute environment. Start with the [CPU quickstart](#start-without-a-gpu).

### Can I fine-tune a 27B model on 24 GB of VRAM?
A historical 27B QLoRA experiment ran 50 smoke and 150 full steps on RTX 3090. The viability depends on the exact model architecture, sequence length, offloading and native kernels; this is not a guarantee of fit or quality for another model. See [Windows troubleshooting](docs/TROUBLESHOOTING.md) and [validation](docs/VALIDATION.md).

## Source and licenses

Run from the checkout (or editable install); standalone wheel execution is not supported. [MIT](LICENSE) applies to original project code, not models or external tools. See [Third-party notices](THIRD_PARTY.md), [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md).