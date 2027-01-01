"""Local PEFT chat; CPU demo does not import this model stack."""
from qwen_1c.console import safe_print as print
import argparse
from pathlib import Path
from qwen_1c.data.format_chat import ensure_system, resolve_system_prompt
from qwen_1c.eval.probes import generate_completion, load_infer_stack, load_config
from qwen_1c.safety import ROOT, local_model, require_gpu, workspace_path

def main():
    p=argparse.ArgumentParser(description="Local PEFT chat (GPU, authorized local model)")
    p.add_argument("--config", default="configs/train_qlora.yaml")
    p.add_argument("--model")
    p.add_argument("--adapter")
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=512)
    args=p.parse_args(); cfg=load_config(args.config); system_prompt=resolve_system_prompt(cfg); require_gpu(); model_cfg=dict(cfg["model"])
    if args.model: model_cfg["name"]=args.model
    model_cfg["name"]=local_model(model_cfg["name"])
    adapter=None if args.no_adapter else Path(args.adapter or cfg["export"]["adapter_dir"])
    if adapter is not None:
        adapter=workspace_path(adapter, "adapters", "outputs")
        if not (adapter/"adapter_config.json").is_file(): raise SystemExit("Adapter missing; supply --adapter or --no-adapter for base comparison")
    model, tokenizer=load_infer_stack(model_cfg,adapter)
    messages=ensure_system([],system_prompt)
    while True:
        try: q=input("You> ").strip()
        except (EOFError,KeyboardInterrupt): break
        if not q or q in {"/exit","quit"}: break
        messages.append({"role":"user","content":q}); text=generate_completion(model,tokenizer,messages,max_new_tokens=args.max_new_tokens,temperature=0.0,system_prompt=system_prompt); print(text); messages.append({"role":"assistant","content":text})

if __name__ == "__main__": main()
