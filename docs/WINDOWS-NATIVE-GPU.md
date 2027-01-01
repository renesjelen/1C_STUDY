# Windows native GPU stack / Нативная GPU-среда Windows

## Scope and evidence / Что подтверждено

The original 27B/RTX 3090 workflow eventually ran 50 + 150 training steps. Its observed stack: Windows 11 AMD64, Python 3.12.10, RTX 3090 24 GiB (compute capability 8.6), CUDA Toolkit 12.4.99, torch 2.6.0+cu124, triton-windows 3.2.0.post21, FLA/fla-core 0.6.0, PEFT 0.21.2. See [structured UI stack](gpu-stack-observed.json) and [full sanitized package freeze](../requirements-lock-train.txt). The historical UI field said 108 freeze entries; the actual array contained 109. The exported freeze retains 108, dropping exactly one installation from a private local causal-conv1d checkout. The exact upstream commit, patch, wheel hash and native ABI receipt were not preserved. Therefore **there is no claim of byte-for-byte reconstruction**.

The original attempts included a failed silent toolkit installation (nonzero exit, nvcc missing), manual CUDA Toolkit-only setup, a failed causal-conv1d pinned package build, and a later VS2022/local upstream checkout procedure using CUDA 12.4, sm86, forced source build and four build jobs. The old checkout script followed a moving branch and recorded no commit. The failed 15-step log explicitly showed causal-conv1d fallback and MSVC-generated cp312-win_amd64 launcher artifacts. Successful later run logs did not contain that explicit fallback line, but its absence is not direct execution proof. They retained a warning that Triton 3.2 was below FLA’s recommended 3.3; the chosen 3.2 pin matches torch 2.6 compatibility, not a guarantee of optimal FLA performance. The successful 50/150-step run is historical evidence for that environment, not evidence that the new build script or a chosen upstream revision reproduces it.

The new scripts are implementation guidance: **default diagnostics are metadata-only**, wheel build requires explicit approval and an exact operator-reviewed source commit, and the optional GPU test requires two opt-ins. The current public source has not run GPU training or native compilation. No wheel, model, toolchain installer, private path or data is distributed.

## 1. Prepare the separate environment

- Use an ASCII NTFS checkout path (spaces permitted), Python 3.12.10 x64, and a new GPU virtual environment. Keep the CPU environment unchanged.
- Windows CUDA Toolkit 12.4 archive: [NVIDIA setup instructions](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-installation-guide-microsoft-windows/index.html). Use GUI **Custom**; choose compiler (nvcc), runtime/libraries and headers. Do not select display-driver/NVIDIA App components when retaining an already compatible driver. Check the download publisher/signature before manual installation. No installer is shipped or invoked.
- Install VS 2022 Build Tools C++ workload and a CUDA-12.4-compatible **MSVC 19.3x (toolset 14.3x)** such as 14.39. Do not assume the newest VS2022 compiler is compatible. Find the install using the Visual Studio Installer or [vswhere](https://github.com/microsoft/vswhere):

```powershell
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vc = Join-Path ($vs | Select-Object -First 1) 'VC\Auxiliary\Build\vcvars64.bat'
```
  If multiple candidates occur, intentionally choose the correct install/toolset; the build wrapper verifies its compiler banner.
- Pin CUDA torch first, then stack and tools from the public manifests. Do not automatically uninstall or upgrade existing global packages.


```powershell
py -3.12 -m venv .venv-gpu
$gpu = '.\.venv-gpu\Scripts\python.exe'
& $gpu -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $gpu -m pip install -r requirements-cpu.txt
& $gpu -m pip install -r requirements-train.txt -r requirements-gpu-reference.txt -r requirements-gpu-build.txt -c constraints-torch.txt
& $gpu -m pip check
& $gpu scripts/native_gpu_diagnostics.py --require-build-pins
```

The exact historical Python patch version is required for build mode. The diagnostics checks installed metadata only; it cannot establish ABI compatibility or kernel availability.

## 2. Explicitly approve a causal-conv1d revision

Review the [upstream repository](https://github.com/Dao-AILab/causal-conv1d), code (including setup.py), license and Windows MSVC compatibility issues, e.g. [issue #57](https://github.com/Dao-AILab/causal-conv1d/issues/57). No exact historical commit can be recommended. Two upstream landmarks worth reviewing are the [MSVC support merge PR #93, commit fcf86720f137846a1d8ab7298cb946a6aa2c15b3](https://github.com/Dao-AILab/causal-conv1d/commit/fcf86720f137846a1d8ab7298cb946a6aa2c15b3), merged 9 March 2026 ([discussion](https://github.com/Dao-AILab/causal-conv1d/pull/93)), and [release v1.7.0](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.7.0) ([commit cd81f0413cad2fc1e6f17e785ac39f59aae690cd](https://github.com/Dao-AILab/causal-conv1d/commit/cd81f0413cad2fc1e6f17e785ac39f59aae690cd)). These are verified upstream landmarks, not historical pins or tested compatibility claims. Choose a full 40-hex commit from a reviewed upstream source. Do not substitute current main. Obtain that object with your explicit network/checkout decision, in a fresh local checkout. For example (replace the angle-bracket placeholder, never execute it literally):


```powershell
$commit = '<reviewed full 40-hex commit>'
if ($commit -notmatch '^[0-9a-fA-F]{40}$') { throw 'Review a real commit first' }
if (Test-Path .native-build/causal-conv1d) { throw "Choose a fresh source directory; nothing is overwritten." }
New-Item -ItemType Directory -Force .native-build | Out-Null
git init .native-build/causal-conv1d
git -C .native-build/causal-conv1d remote add origin https://github.com/Dao-AILab/causal-conv1d.git
git -C .native-build/causal-conv1d fetch --depth=1 origin $commit
git -C .native-build/causal-conv1d checkout --detach $commit
git -C .native-build/causal-conv1d submodule update --init --recursive
git -C .native-build/causal-conv1d rev-parse HEAD
git -C .native-build/causal-conv1d status --porcelain --ignore-submodules=none --ignored=matching
```

These explicit Git commands can access the network; review source and pinned submodules before executing their build logic. If the requested commit cannot be fetched, stop; no moving-branch fallback. The build helper itself does not fetch or checkout. Use an isolated environment/network policy if strict offline execution of third-party setup code is required (pip's no-index alone is not a network sandbox).

## 3. Diagnostics, build a wheel (without installing)


```powershell
$cuda = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA\v12.4'
& "$cuda\bin\nvcc.exe" --version
powershell -NoProfile -File scripts/windows_native_gpu.ps1 -CudaRoot $cuda -VcVars64 $vc
powershell -NoProfile -File scripts/windows_native_gpu.ps1 -Mode BuildWheel -ApproveSourceBuild -CudaRoot $cuda -VcVars64 $vc -VcToolsVersion 14.39 -CausalCommit $commit
```

The helper refuses missing pins, missing source, wrong commit, dirty source/submodules, wrong upstream, reparse-point build paths and incompatible nvcc/compiler version; no existing artifacts are removed. A new numbered wheelhouse is created once prerequisites pass. Child-local settings: CUDA_HOME and CUDA_PATH to the chosen toolkit, PATH prepended with toolkit bin, TORCH_CUDA_ARCH_LIST=8.6, DISTUTILS_USE_SDK=1, CAUSAL_CONV1D_FORCE_BUILD=TRUE, MAX_JOBS=4. It runs pip wheel with --no-deps --no-build-isolation --no-index --no-cache-dir, not pip install. The operator owns review of any third-party build execution and may stop it. A failed build retains files.

## 4. Inspect the new wheel and test only by explicit action


```powershell
$wheel = '<exact new wheel path reported by the build>'
Get-FileHash -LiteralPath $wheel -Algorithm SHA256
& $gpu -m zipfile -l $wheel
```

Verify package name, platform and Python tags, expected contents (causal_conv1d CUDA .pyd), source commit and SHA. A local wheel is not a portable redistributable artifact or proof of historical equivalence. After review, explicitly install it into the GPU venv using:


```powershell
& $gpu -m pip install --no-index --no-deps $wheel
& $gpu -m pip check
& $gpu scripts/native_gpu_diagnostics.py --require-build-pins
```

When no other GPU workload is active, the operator may explicitly run a small Triton elementwise kernel and compare the native causal-conv1d forward output and backward signal/weight gradients with grouped torch convolution:


```powershell
$env:QWEN1C_ENABLE_GPU='1'
& $gpu scripts/native_gpu_diagnostics.py --run-kernel --confirm-gpu
Remove-Item Env:QWEN1C_ENABLE_GPU
```

No model or training is involved. Verify the FLA path separately in the actual model-specific smoke because a metadata match does not prove FLA's optimized kernels run. Stop if fallback, incorrect result, CUDA mismatch or other error. The optional kernels and native wheel build were **not** run on this preview's validation machine.

## Русская инструкция

1. Для Windows x64 установите отдельно Python 3.12.10, CUDA Toolkit 12.4 и VS2022 C++ Build Tools с совместимым MSVC 19.3x (пример toolset 14.39). В установщике NVIDIA выберите Toolkit-only (компилятор, библиотеки, заголовки), без драйвера/NVIDIA App. Автоматический исторический установщик завершился ошибкой, поэтому перед установкой проверяйте подпись файла и используйте ручной Custom.
2. Создайте новый .venv-gpu; точные команды выше: сначала CUDA torch 2.6.0+cu124, затем CPU/UI, reference pins и build tooling с constraints. Не обновляйте систему или старое окружение. Проверьте pip check и metadata diagnostics.
3. Ошибка исторического воспроизведения принципиальна: точный causal-conv1d commit не записан. Выберите и проверьте реальный upstream commit, не main; ориентиры PR #93 и v1.7.0 приведены выше и не являются доказанными историческими pins. Явно получите этот Git-объект в пустой .native-build/causal-conv1d, переключитесь на него, проверьте submodules и чистоту. Пример команд выше. Если commit не доступен, остановитесь.
4. Найдите VS2022 через Installer/vswhere, проверьте nvcc 12.4. Запуск windows_native_gpu.ps1 без параметра Mode BuildWheel лишь читает наличие файлов/metadata. Для сборки передайте -ApproveSourceBuild, путь vcvars64.bat, подтвержденный commit и toolset. Скрипт проверяет pin, compiler/toolkit, чистый путь и создаёт новый wheelhouse; **ничего не устанавливает** и не удаляет.
5. Проверьте SHA-256, содержимое wheel и его Python/Windows ABI. Установка — отдельная команда pip install --no-index --no-deps после проверки. Реальная проверка Triton/causal-conv1d (forward и backward) требует явно установленного QWEN1C_ENABLE_GPU=1 и --confirm-gpu. Не запускайте её одновременно с обучением.
6. Исторический UI подтверждает версии среды и 108 сохранённых строк freeze; поле UI заявляло 108, массив фактически содержит 109. Одна строка ссылалась на локальную causal-conv1d сборку, её путь исключён. Точный commit/исходный diff/хеш wheel не восстановлены. Прежние 50/150 шагов не доказывают, что новая сборка будет идентичной. Отдельно проверяйте FLA в коротком model smoke. На этапе подготовки публикации GPU, компиляция и установка не выполнялись.

References: [CUDA 12.4 compatibility](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-installation-guide-microsoft-windows/index.html), [triton-windows releases](https://github.com/woct0rdho/triton-windows/releases), [causal-conv1d upstream](https://github.com/Dao-AILab/causal-conv1d), [FLA](https://github.com/fla-org/flash-linear-attention).
