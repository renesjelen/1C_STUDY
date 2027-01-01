"""Real CLI runs on legacy Windows code pages, without altering dataset bytes."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import pytest

from qwen_1c.console import safe_print
from qwen_1c.safety import ROOT


@pytest.mark.parametrize("encoding", ["cp1252", "cp1251"])
def test_console_fallback_and_cpu_entrypoint(encoding):
    buf = io.BytesIO()
    stream = io.TextIOWrapper(buf, encoding=encoding, errors="strict", write_through=True)
    safe_print("path", "Юникод → 📁", sep=":", file=stream)
    value = buf.getvalue().decode(encoding)
    assert value.startswith("path:") and value.endswith("\n")
    assert "\\U0001f4c1" in value

    out = Path("data/processed") / ("encoding-Юникод-📁-" + uuid.uuid4().hex)
    env = dict(os.environ, PYTHONIOENCODING=encoding + ":strict", PYTHONUTF8="0")
    env.pop("QWEN1C_ENABLE_GPU", None)
    completed = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/cpu_demo.py"), "--out", str(out)],
        cwd=ROOT, env=env, capture_output=True, timeout=30
    )
    assert completed.returncode == 0, completed.stderr.decode(encoding, errors="replace")
    result = json.loads(completed.stdout.decode(encoding).splitlines()[-1])
    assert result["train"] == 9 and result["eval"] == 3 and result["non_overlap"]
    assert result["probe_scoring"] == "2/2" and not result["gpu_executed"]
    assert json.loads((ROOT / out / "demo-summary.json").read_text("utf-8")) == result
    expected = {json.loads(line)["id"]: json.loads(line) for line in (ROOT / "examples/chat.synthetic.jsonl").read_text("utf-8").splitlines()}
    actual = {}
    for filename in ("train_messages.jsonl", "eval_messages.jsonl"):
        for line in (ROOT / out / filename).read_text("utf-8").splitlines():
            row = json.loads(line)
            assert row["id"] not in actual
            actual[row["id"]] = row
    assert actual == expected
