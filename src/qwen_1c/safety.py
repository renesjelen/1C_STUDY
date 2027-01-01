"""Local preview guards: no implicit GPU, download, or destructive overwrite."""
from pathlib import Path
import os
import re
import stat
ROOT = Path(__file__).resolve().parents[2]

def gpu_enabled() -> bool:
    return os.environ.get("QWEN1C_ENABLE_GPU") == "1"

def require_gpu() -> None:
    if not gpu_enabled():
        raise RuntimeError("Heavy execution disabled. Set QWEN1C_ENABLE_GPU=1 only after checking local model, GPU, and free space.")

def workspace_path(value, *parents: str, allow_root: bool = False) -> Path:
    raw = Path(value)
    if str(value).startswith(("\\\\", "//")) or ".." in raw.parts:
        raise ValueError("UNC or traversal paths are rejected")
    lexical = raw if raw.is_absolute() else ROOT / raw
    if not lexical.is_relative_to(ROOT): raise ValueError("Outside project workspace")
    cursor = ROOT
    for part in lexical.relative_to(ROOT).parts:
        if ":" in part or part.endswith((".", " ")) or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part):
            raise ValueError("Unsafe Windows filename")
        cursor = cursor / part
        if cursor.is_symlink() or (cursor.exists() and getattr(cursor.lstat(), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise ValueError("Links or reparse points are rejected")
    p = lexical.resolve()
    for name in parents:
        base = (ROOT / name).resolve()
        if base.is_relative_to(ROOT) and p.is_relative_to(base) and (allow_root or p != base):
            return p
    raise ValueError(f"Path must be inside designated project directories: {', '.join(parents)}")

def local_model(value) -> str:
    p = workspace_path(value, "models")
    if not p.is_dir() or not (p / "config.json").is_file():
        raise RuntimeError("Authorized local model directory missing (models/<name>/config.json); no automatic downloads")
    return str(p)

def fresh_dir(value, *parents: str) -> Path:
    p = workspace_path(value, *parents)
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        raise RuntimeError("Output exists. Choose a new empty directory; preview never deletes previous output.")
    return p

def simple_filename(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,180}", value) or value.endswith((".", " ")):
        raise ValueError("Invalid output filename")
    return value

def require_job_id(value: str, *, portal: bool = False) -> str:
    pattern = r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}" if portal else r"[0-9a-f]{12}"
    if not re.fullmatch(pattern, value):
        raise ValueError("Invalid job ID")
    return value
