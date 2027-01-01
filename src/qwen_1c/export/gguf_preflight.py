"""Read-only preflight for text-only GGUF; no model discovery or GPU."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
from typing import Any
import yaml
from qwen_1c.safety import workspace_path, simple_filename
from qwen_1c.export.gguf_convert import _checked_tree, _find_convert, _find_quantize, resolve_llama_quant

ROOT = Path(__file__).resolve().parents[3]

def run_preflight(*, config_path: str | Path) -> dict[str, Any]:
    cfg=yaml.safe_load(Path(config_path).read_text("utf-8"))
    export=cfg.get("export") or {}
    merged=workspace_path(export.get("merged_dir") or "adapters/merged","adapters","outputs")
    gguf_dir=workspace_path(export.get("gguf_dir") or "adapters/gguf","adapters")
    text_dir=workspace_path(export.get("text_hf_dir") or "adapters/text","adapters")
    filename=simple_filename(str(export.get("gguf_filename") or "model-q4-k-m.gguf"))
    quant=str(export.get("gguf_quant") or "Q4_K_M")
    fallback,note=resolve_llama_quant(quant)
    checks=[];blockers=[];warnings=[]
    def add(ok,name,detail):
        checks.append({"ok":bool(ok),"name":name,"detail":detail})
        if not ok:blockers.append(f"{name}: {detail}")
    try:
        _checked_tree(merged)
        config=workspace_path(merged/"config.json","adapters","outputs")
        index=workspace_path(merged/"model.safetensors.index.json","adapters","outputs")
        ok=config.is_file() and index.is_file()
        add(ok,"merged_dir","Local merged HF metadata present" if ok else "Missing config or index")
    except (ValueError,OSError) as exc: add(False,"merged_dir",str(exc))
    overlaps=any(a==b or a.is_relative_to(b) or b.is_relative_to(a) for a,b in ((gguf_dir,merged),(text_dir,merged),(text_dir,gguf_dir)))
    add(not overlaps and not gguf_dir.exists() and not text_dir.exists(),"fresh_output","Choose separate new GGUF and text directories")
    free=shutil.disk_usage(ROOT).free/1024**3
    add(free>=120,"disk_free",f"{free:.1f} GiB free; allow at least 120 GiB for text, BF16, quant and scratch")
    try:
        converter=_find_convert();quantizer=_find_quantize()
        add(True,"llama_cpp_tools",f"Local converter: {converter.name}; quantizer: {quantizer.name}")
    except SystemExit as exc:add(False,"llama_cpp_tools",str(exc))
    if note:warnings.append(note)
    warnings.append("Text-only export. No mmproj discovery or copying; vision setup is out of scope.")
    ready=not blockers
    return {"stage":"gguf_quant","mode":"preflight","prep_status":"READY" if ready else "BLOCKED","target_quant":quant,"fallback_quant":fallback,"gguf_filename":filename,"runtime_key_after":str(export.get("runtime_key_after") or "local-study"),"merged_dir":str(merged),"gguf_dir":str(gguf_dir),"ready_to_quant":ready,"blockers":blockers,"warnings":warnings,"checks":checks,"next_steps":["Install/verify the local llama.cpp tools and approved HF model.","Choose fresh output directories. Enable GPU only after reviewing the configuration.","Convert text-only HF to BF16 and quantize with the resolved llama.cpp type."],"reference_ggufs":[],"note":"Read-only preflight; does not execute external tools, scan user profiles or create model outputs."}
