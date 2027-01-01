# 1C_STUDY — локальное дообучение LLM на Windows: QLoRA на своей видеокарте и ПК

[English](README.md) · [Установка Windows](docs/WINDOWS.md) · [Нативная сборка GPU](docs/WINDOWS-NATIVE-GPU.md) · [Формат данных](docs/DATASET.md) · [Архитектура](docs/PROJECT-MAP.md) · [Типичные ошибки](docs/TROUBLESHOOTING.md) · [Проверки](docs/VALIDATION.md)

Локальное рабочее окружение для дообучения языковой модели на своём ПК и совместимой видеокарте NVIDIA. Инструменты служат для подготовки чат-датасета, QLoRA-дообучения, предметной проверки ответов, слияния LoRA-адаптера с базовой моделью и конвертации в GGUF. Исторический эксперимент выполнен на 27B Swift-Qwen и одной RTX 3090. В предварительную открытую версию не включены реальные данные, веса, токенизаторы, секреты и сторонние бинарные файлы. Поддержка произвольных моделей не гарантируется.

## Первый запуск без GPU
В PowerShell из каталога проекта:
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe scripts/cpu_demo.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/studio.py
```
Откройте http://127.0.0.1:1788. Во втором терминале запустите `.\.venv\Scripts\python.exe scripts/train_portal.py` и откройте http://127.0.0.1:1790. Демонстрация создаёт новый каталог результатов, проверяет непересекающееся разбиение 9/3 и две заранее подготовленные проверки. Модель не загружается и не вычисляется.

| Интерфейс | Для чего |
| --- | --- |
| Studio, 1788 | Датасет, параметры, задания, журналы |
| Train Portal, 1790 | Этапы, контрольные точки, прогресс и журналы |
| CLI | Подготовка, обучение, проверка, merge, GGUF |

### Проверка кнопки Prepare в Studio
В новом checkout скопируйте только синтетический fixture:
```powershell
New-Item -ItemType Directory -Force data/raw
Copy-Item examples/chat.synthetic.jsonl data/raw/chat.synthetic.jsonl
```
Нажмите **Prepare**, откройте журнал задания и обновите данные интерфейса. Будут созданы стандартные файлы `data/processed`. Для следующих запусков указывайте новый выход через CLI: `python scripts/prepare_data.py --raw-dir examples/chat.synthetic.jsonl --out-dir data/processed/next-demo`.

## Референсная GPU-среда Windows: как не терять время на зависимости

Это фактически наблюдавшаяся конфигурация исторического прогона 27B/RTX 3090, а не заново проверенный чистый GPU-install. Начните с CPU-демонстрации, создайте отдельное GPU-окружение и сверяйте каждую версию.

| Компонент | Историческая конфигурация / референс |
| --- | --- |
| Python | Windows x64 3.12.10 |
| GPU | RTX 3090, 24 GiB, compute capability 8.6 |
| Драйвер NVIDIA | наблюдался 617.42; не требуется заменять работающий драйвер |
| CUDA Toolkit | 12.4, nvcc 12.4.99; только компилятор и библиотеки |
| MSVC | VS2022, совместимый компилятор 19.3x (toolset 14.3x) |
| PyTorch | 2.6.0+cu124; torchvision 0.21.0+cu124; torchaudio 2.6.0+cu124 |
| Triton | triton-windows 3.2.0.post21 |
| FLA | flash-linear-attention 0.6.0, fla-core 0.6.0 |
| Дообучение | Transformers 5.21.0, PEFT 0.21.2, TRL 0.18.1 |
| causal-conv1d | историческая локальная сборка; точный commit и SHA wheel **неизвестны** |

[Структурированный снимок UI: 113 элементов](docs/gpu-stack-observed.json) · [Полный обезличенный freeze: 108 строк](requirements-lock-train.txt) · [Подробная инструкция по нативной сборке](docs/WINDOWS-NATIVE-GPU.md).

### Три главные ловушки

1. Неверный checkpoint или неподдерживаемый тип `qwen3_5` мешает запуску модели. Сверьте HF-конфиг и архитектуру до обучения.
2. Сначала установите CUDA PyTorch, затем остальные компоненты с constraints. Пакеты без ограничений могут заменить torch на CPU-версию или несовместимый Triton/FLA. Предупреждение Triton 3.2 не означает, что бездумное обновление на 3.3 совместимо с torch 2.6.
3. Наличие causal-conv1d в списке пакетов не доказывает использование CUDA-ядра. У раннего smoke срабатывал медленный fallback. Нужен CUDA Toolkit-only 12.4, совместимый MSVC и проверенный commit исходников; после сборки проверяйте реальные ядра.

### Маршрут установки, диагностики и сборки

Зайдите в ручной Custom NVIDIA installer: выберите компилятор, библиотеки, заголовки. Драйвер и NVIDIA App не входят в наш скрипт. Установите C++ Build Tools VS2022 с 19.3x MSVC. [Полная инструкция](docs/WINDOWS-NATIVE-GPU.md) объясняет поиск vcvars64, выбор версии и проверку исходников.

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

Если пользователь явно выбрал точный commit локального checkout upstream, совместимый Toolkit и vcvars64, как описано в инструкции, можно собрать wheel без установки:
```powershell
powershell -NoProfile -File scripts/windows_native_gpu.ps1 -Mode BuildWheel -ApproveSourceBuild -CudaRoot $cuda -VcVars64 $vc -CausalCommit $commit
```
Скрипт покажет SHA-256 нового wheel. Установка только отдельно после проверки содержимого. При отсутствии других GPU-задач доступна небольшая явная проверка CUDA-ядер:
```powershell
$env:QWEN1C_ENABLE_GPU='1'
& $gpu scripts/native_gpu_diagnostics.py --run-kernel --confirm-gpu
Remove-Item Env:QWEN1C_ENABLE_GPU
```
В этой публичной редакции подтверждены CPU-диагностика и отказы на неверных параметрах. Компиляция, установка и GPU kernel smoke не запускались. Не выдаём неизвестную историческую ревизию causal-conv1d за восстановленную. FLA проверяется отдельно на коротком модельном smoke.

## Исторический прогон GPU (не новая открытая сборка)

| Этап | Полученный результат |
| --- | --- |
| Пробное QLoRA | 50 шагов, около 9,4 ч |
| Основное QLoRA | 150 шагов, около 42,9 ч |
| Предметные проверки | 5/5 узких проверок; не доказательство общего качества |
| Merge | BF16, 51,78 GiB за 179,9 с |
| GGUF | Q4_K_M (не UD), 15,66 GiB за 527 с |

Подробности и неудачные попытки: [история ошибок](docs/TROUBLESHOOTING.md). Открытая редакция проверена на CPU; 43-часовой GPU-эксперимент не повторялся.

## Что брать в работу

```mermaid
flowchart LR
 A[Локальный JSONL] --> B[Проверка и разбиение]
 B --> C[QLoRA SFT]
 C --> D[LoRA-адаптер]
 D --> E[Проверка ответов]
 D --> F[Слияние с HF]
 F --> G[Текстовый GGUF]
 H[Studio и Train Portal] --> B
 H --> C
 H --> E
 H --> F
 H --> G
```
![Схема среды дообучения](docs/assets/training-pipeline.ru.svg)

Подготовка данных → QLoRA → LoRA-адаптер → проверки → слияние → GGUF. Все тяжёлые стадии выключены по умолчанию. Сначала пройдите безопасную демку, изучите [инструкции Windows](docs/WINDOWS.md), [условия модели](docs/BASE-MODEL.md) и [типичные ошибки](docs/TROUBLESHOOTING.md). Обучение потребует десятки гигабайт свободного места и много часов.

Исторические прогоны 50 и 150 шагов подтверждают работоспособность конкретного пайплайна, но не улучшение качества модели относительно исходной. Чистая установка GPU-среды для этой открытой редакции не подтверждена.

## Частые вопросы: как дообучить LLM на своём ПК

### Можно ли дообучать языковую модель на своей видеокарте NVIDIA?
Да, здесь референсный метод — QLoRA. Исторический прогон 27B выполнен на одной RTX 3090 с 24 GiB VRAM. Это не гарантия совместимости с любой видеокартой или моделью. До запуска проверьте VRAM, драйвер, нативные зависимости, место на диске и лицензию модели.

### Как поставить CUDA для QLoRA на Windows и не переустанавливать драйвер?
При подходящем драйвере используйте Custom-установку CUDA Toolkit 12.4: компилятор, библиотеки и заголовки, без компонентов драйвера. Отдельно установите совместимый MSVC 19.3x и CUDA-сборку PyTorch. Подробный порядок: [инструкция по нативным GPU-зависимостям](docs/WINDOWS-NATIVE-GPU.md).

### Можно ли начать без видеокарты?
Подготовка синтетического датасета, проверка заранее заданных результатов и обе локальные UI доступны на CPU без загрузки модели. Это не обучение. QLoRA, реальные CUDA-ядра и преобразование требуют совместимого окружения. Начните с [первого запуска без GPU](#первый-запуск-без-gpu).

### Можно ли дообучить 27B-модель с 24 ГБ видеопамяти?
На RTX 3090 исторический QLoRA-прогон выполнил 50 пробных и 150 основных шагов. Возможность повторения зависит от архитектуры, длины последовательности, offload и нативных ядер. Не обещаем, что любая 27B-модель вместится или улучшится. См. [типичные ошибки Windows](docs/TROUBLESHOOTING.md) и [доказательства проверок](docs/VALIDATION.md).

Запуск поддерживается из исходного checkout (или editable-установки); автономный wheel не заявлен. [MIT](LICENSE) только для собственного кода; [сторонние компоненты](THIRD_PARTY.md) и модели распространяются на собственных условиях.