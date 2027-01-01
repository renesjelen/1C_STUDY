# Windows setup / Установка Windows

## CPU first / Сначала CPU
Windows x64, Python 3.10+ for the CPU paths. Use a fresh checkout, preferably on NTFS; paths containing spaces are supported by the Python launchers. Create a fresh venv from the repository root, not in the original training environment.
```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-cpu.txt
& $py -m pip check
& $py scripts/cpu_demo.py
& $py -m pytest -q
& $py scripts/studio.py --port 1788
```
Second terminal: `& $py scripts/train_portal.py --port 1790` (set $py again). Ports are configurable; both scripts reject non-loopback hosts. No auth is implemented: do not expose them through a public proxy. The UI text is mainly Russian. CPU workflows need no model or NVIDIA driver; installing dependencies requires their package source, but the demo itself is offline.

## GPU reference only / Исторический GPU стек

For the complete native dependency reproduction route, including the reviewed causal-conv1d pin, build and optional kernel diagnostic, see [Windows native GPU stack](WINDOWS-NATIVE-GPU.md). Полная инструкция по нативной сборке и её ограничениям — по этой ссылке.
The historical successful run used Windows x64, Python 3.12.10, RTX 3090 24 GB, PyTorch 2.6.0+cu124, CUDA toolkit 12.4, and model-specific optimized extensions. Exact historical package snapshot: [requirements-lock-train.txt](../requirements-lock-train.txt); it is evidence, **not** a portable lock file. Create a **separate** Python 3.12 venv. Keep the CPU environment intact.
```powershell
py -3.12 -m venv .venv-gpu
$gpu = ".\.venv-gpu\Scripts\python.exe"
& $gpu -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $gpu -m pip install -r requirements-cpu.txt
& $gpu -m pip install -r requirements-train.txt -r requirements-gpu-reference.txt -c constraints-torch.txt
& $gpu -m pip check
```
The observed reference package pins included Transformers 5.21.0, tokenizers 0.23.3, Datasets 3.6.0, TRL 0.18.1, PEFT 0.21.2, Accelerate 1.15.0, bitsandbytes 0.50.2, triton-windows 3.2.0.post21 and FLA 0.6.0. Compare with the exact historical freeze before installing compatible build artifacts. Do not blindly install latest packages or copy old local wheel paths. The causal-conv1d native extension requires a compatible Windows compiler/toolkit and wheel/build; no ready-made Windows binary is included. See [Troubleshooting](TROUBLESHOOTING.md). Verify NVIDIA driver and CUDA toolchain separately from the PyTorch runtime.
  
Before enabling compute: place your authorized HF-format model files inside `models/base-model`, review the license, check disk, GPU memory, architecture and dependencies. Prepare only approved dataset files. Inspect config paths and hyperparameters. Run the preflight scripts before the training action and stop on missing kernels or unexpectedly slow throughput. 
```powershell
$env:QWEN1C_ENABLE_GPU = "1"
& $gpu pipeline/verify_base_model.py
& $gpu pipeline/run_gguf_preflight.py
& $gpu scripts/studio.py
```
The portal and CLI use local files and do not fetch models. GPU actions are intentionally opt-in and UI jobs require confirmation. Clear the variable after work: `Remove-Item Env:QWEN1C_ENABLE_GPU`. The current preview has not independently repeated this GPU installation/workload.

**По-русски:** сначала создайте обычное окружение, выполните CPU-демку и убедитесь, что оба интерфейса открываются. Для GPU создайте отдельное окружение Python 3.12, установите CUDA-сборку PyTorch первой, затем зависимости с ограничениями. Сверьте версии с историческим снимком; наличие CUDA в системе не означает, что FLA и causal-conv1d используют ускоренные ядра. Не включайте GPU до проверки модели, места на диске и параметров. Не запускайте веб-интерфейсы на внешнем IP.

## Conversion safety / Безопасность конвертации
The preview exports **text-only GGUF**; no multimodal projector is discovered, copied or redistributed. Vision/projector setup is a separate operator-verified installation, subject to model licenses. Choose a new `export.gguf_dir` for every conversion. `--skip-text-export` reuses a local, already compatible flat text HF tree without modifying it; incompatible configs fail and must be regenerated to a new directory. `--skip-convert` requires the explicitly selected full-size `export.bf16_input` under `adapters`; it is read-only and the quantized output goes to a new directory. The file-size/header guard is not a full GGUF or model-identity validation. Separate JSON reports have unique defaults and explicit existing paths fail. Config and live-state files are intentionally mutable operational state; preserve them independently.

### Пошагово на Windows
1. Установите Python 3.10 x64 для лёгкой демки и откройте PowerShell из каталога исходников.
2. Создайте `.venv`, установите `requirements-cpu.txt`, затем запустите `pip check`, `scripts/cpu_demo.py`, `pytest`. Точные команды приведены в первом блоке выше.
3. Откройте Studio на 1788 и вторым терминалом Train Portal на 1790, используя Python из `.venv`. Они локальны; не публикуйте порты.
4. Для тяжёлых этапов создайте отдельную `.venv-gpu` на Python 3.12. Сначала установите CUDA PyTorch, затем CPU/UI и исторические GPU pins с constraints, как во втором блоке. Не считайте версии подтверждёнными до успешной проверки нативных ядер.
5. Поместите разрешённые веса HF в `models/base-model`, подготовьте отдельный датасет, проверьте контрольные примеры, свободное место и preflight. Требуется явное разрешение GPU и подтверждение тяжёлой стадии. При неожиданном медленном fallback остановите smoke.
6. В открытом выпуске экспорт **только текстовый**: mmproj не ищется и не копируется. Для повторного запуска выбирайте новые выходные каталоги. `--skip-text-export` принимает только совместимый плоский конфиг без изменений; `--skip-convert` требует явно указанного `export.bf16_input` под adapters, исходник сохраняется. Проверка заголовка и размера GGUF не доказывает соответствие модели. Отчёт по умолчанию имеет уникальный путь.
7. Снимите `QWEN1C_ENABLE_GPU` после запуска и сохраните собственные результаты отдельно. Обучение и преобразование новой сборки пока не повторялись.

