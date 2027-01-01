"""Synthetic-only CPU demo. No GPU, models, tokenizer or network."""
import argparse,json,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from qwen_1c.console import safe_print as print
from qwen_1c.data.prepare_dataset import build_processed_splits
from qwen_1c.eval.probes import run_probes
from qwen_1c.safety import workspace_path

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default=None);a=p.parse_args()
    directory=workspace_path(a.out or f"data/processed/demo-{uuid.uuid4().hex[:8]}","data/processed")
    if directory.exists(): raise SystemExit("Use a new demo directory")
    train,valid=build_processed_splits(raw_dir=ROOT/"examples/chat.synthetic.jsonl",out_dir=directory,eval_ratio=.25,seed=3407)
    ids=lambda x:{json.loads(l)["id"] for l in x.read_text('utf-8').splitlines()}
    assert len(ids(train))==9 and len(ids(valid))==3 and not ids(train)&ids(valid)
    completions=json.loads((ROOT/"examples/completions.synthetic.json").read_text('utf-8'))
    report=run_probes(config_path=ROOT/"configs/train_qlora.yaml",probes_path=ROOT/"examples/probes.synthetic.jsonl",adapter_dir="none",allow_base=True,dry_run_completions=completions)
    assert report["all_ok"] and report["n_ok"]==2
    result={"mode":"SYNTHETIC_CPU_CHECK","train":9,"eval":3,"non_overlap":True,"probe_scoring":f"{report['n_ok']}/{report['n']}","model_executed":False,"gpu_executed":False,"quality_claim":False}
    (directory/"demo-summary.json").write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result));return 0
if __name__ == "__main__": raise SystemExit(main())
