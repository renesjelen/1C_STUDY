"""Metadata-only GPU stack diagnostics; optional explicit small CUDA kernel smoke."""
from __future__ import annotations
import argparse
import importlib.metadata as md
import json
import os
import sys

PINS = {
    "torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124", "torchaudio": "2.6.0+cu124",
    "triton-windows": "3.2.0.post21", "flash-linear-attention": "0.6.0", "fla-core": "0.6.0",
    "transformers": "5.21.0", "tokenizers": "0.23.3", "datasets": "3.6.0", "trl": "0.18.1",
    "peft": "0.21.2", "accelerate": "1.15.0", "bitsandbytes": "0.50.2",
    "ninja": "1.13.2", "packaging": "26.3", "setuptools": "78.1.0", "wheel": "0.48.0",
}

def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

def metadata_report():
    versions = {name: installed(name) for name in PINS}
    return {
        "mode": "metadata_only", "python": sys.version.split()[0],
        "python_reference": "3.12.10", "venv": sys.prefix != sys.base_prefix,
        "package_checks": {name: {"expected": expected, "observed": versions[name], "match": versions[name] == expected} for name, expected in PINS.items()},
        "causal_conv1d_observed_version": installed("causal-conv1d"),
        "historical_causal_commit": None, "gpu_executed": False,
    }

def ready_for_build(report):
    return report["python"] == report["python_reference"] and report["venv"] and all(item["match"] for item in report["package_checks"].values())

def kernel_smoke():
    import torch
    import triton
    import triton.language as tl
    from causal_conv1d import causal_conv1d_fn
    import causal_conv1d_cuda
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 6):
        raise SystemExit("Expected explicitly selected compute capability 8.6 GPU.")
    @triton.jit
    def add_kernel(x, y, out, N: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(out + idx, tl.load(x + idx, idx < N, 0) + tl.load(y + idx, idx < N, 0), idx < N)
    n = 1024
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.ones_like(x)
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 128),)](x, y, out, n, 128)
    torch.cuda.synchronize()
    triton_ok = bool(torch.equal(out, x + y))
    signal = torch.arange(64, device="cuda", dtype=torch.float32).reshape(1, 4, 16).contiguous().requires_grad_()
    weight = torch.ones((4, 3), device="cuda", dtype=torch.float32, requires_grad=True)
    ref_signal = signal.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    native = causal_conv1d_fn(signal, weight, activation=None)
    reference = torch.nn.functional.conv1d(ref_signal, ref_weight[:, None, :], groups=4, padding=2)[..., :16]
    native.sum().backward()
    reference.sum().backward()
    torch.cuda.synchronize()
    causal_ok = bool(torch.allclose(native, reference))
    backward_ok = bool(torch.allclose(signal.grad, ref_signal.grad) and torch.allclose(weight.grad, ref_weight.grad))
    print(json.dumps({"mode": "explicit_cuda_kernel_smoke", "triton_ok": triton_ok, "causal_conv1d_ok": causal_ok, "causal_conv1d_backward_ok": backward_ok, "gpu_executed": True, "training_run": False}))
    return 0 if triton_ok and causal_ok and backward_ok else 1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-build-pins", action="store_true")
    parser.add_argument("--run-kernel", action="store_true")
    parser.add_argument("--confirm-gpu", action="store_true")
    args = parser.parse_args()
    if args.run_kernel and (not args.confirm_gpu or os.environ.get("QWEN1C_ENABLE_GPU") != "1"):
        parser.error("Kernel test requires --confirm-gpu and QWEN1C_ENABLE_GPU=1.")
    report = metadata_report()
    print(json.dumps(report, indent=2))
    if args.require_build_pins or args.run_kernel:
        if not ready_for_build(report):
            print("Reference pins not satisfied.", file=sys.stderr)
            return 2
    return kernel_smoke() if args.run_kernel else 0
if __name__ == "__main__":
    raise SystemExit(main())
