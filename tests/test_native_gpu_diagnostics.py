from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "scripts/native_gpu_diagnostics.py"


def run(*args, env=None):
    return subprocess.run([sys.executable, "-I", "-B", str(DIAG), *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)


def test_native_metadata_default_and_kernel_gate():
    env = dict(os.environ)
    env.pop("QWEN1C_ENABLE_GPU", None)
    result = run(env=env)
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["mode"] == "metadata_only"
    assert data["gpu_executed"] is False
    assert data["historical_causal_commit"] is None
    assert data["package_checks"]["torch"]["expected"] == "2.6.0+cu124"
    for args in [("--run-kernel",), ("--run-kernel", "--confirm-gpu")]:
        result = run(*args, env=env)
        assert result.returncode == 2 and "requires" in result.stderr
    # In CPU CI reference GPU pins are absent. Do not execute a kernel.
    result = run("--require-build-pins", env=env)
    report = json.loads(result.stdout)
    exact = report["python"] == report["python_reference"] and report["venv"] and all(v["match"] for v in report["package_checks"].values())
    assert result.returncode == (0 if exact else 2)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell entry point")
def test_windows_native_default_and_failclosed(tmp_path):
    ps = shutil.which("powershell.exe") or shutil.which("pwsh")
    if not ps:
        pytest.skip("PowerShell unavailable")
    script = ROOT / "scripts/windows_native_gpu.ps1"
    def call(*args):
        return subprocess.run([ps, "-NoProfile", "-File", str(script), *args], cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    before = set((ROOT / ".native-build").glob("*"))
    result = call("-Python", str(tmp_path / "nonexistent.exe"), "-CudaRoot", str(tmp_path / "missing toolkit"))
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["mode"] == "DIAGNOSTICS_ONLY" and data["readiness"] == "NOT_VERIFIED"
    assert not data["python_present"] and not data["nvcc_present"]
    for args, message in [
        (("-Mode", "BuildWheel"), "ApproveSourceBuild"),
        (("-Mode", "BuildWheel", "-ApproveSourceBuild", "-CausalCommit", "main"), "40-hex"),
        (("-Mode", "BuildWheel", "-ApproveSourceBuild", "-CausalCommit", "a" * 40), "vcvars64"),
        (("-Mode", "BuildWheel", "-ApproveSourceBuild", "-CausalCommit", "a" * 40, "-VcVars64", str(tmp_path / "fake.bat"), "-Python", str(tmp_path / "fake.exe")), "Required workspace location"),
    ]:
        result = call(*args)
        assert result.returncode != 0 and message in (result.stdout + result.stderr), result
    assert set((ROOT / ".native-build").glob("*")) == before


def test_historical_stack_is_sanitized_and_complete():
    data = json.loads((ROOT / "docs/gpu-stack-observed.json").read_text("utf-8"))
    lock = [line for line in (ROOT / "requirements-lock-train.txt").read_text("utf-8").splitlines() if line.strip() and not line.startswith("#")]
    assert data["freeze_count_field"] == data["public_freeze_entries"] == len(lock) == 108
    assert data["freeze_actual_entries"] == 109
    assert len(data["items"]) == 113
    assert all(set(item) == {"name", "version", "group", "dist"} for item in data["items"])
    assert "file:///" not in json.dumps(data)
