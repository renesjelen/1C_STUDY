"""Точка входа: подготовка датасета (удобно запускать из PyCharm)."""

from __future__ import annotations

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from qwen_1c.data.prepare_dataset import main  # noqa: E402

if __name__ == "__main__":
    main()
