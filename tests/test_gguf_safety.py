from pathlib import Path
import json
import uuid
import pytest
import yaml
from qwen_1c.safety import ROOT
from qwen_1c.export import gguf_convert as gg
from qwen_1c.eval.probes import run_probes
from qwen_1c.studio.state import validate_config

def tree():
    return ROOT/"adapters"/("test-"+uuid.uuid4().hex)
def config(merged, text, out, **kw):
    d=ROOT/"configs"/("test-"+uuid.uuid4().hex+".yaml")
    d.write_text(yaml.safe_dump({"export":{"merged_dir":str(merged),"text_hf_dir":str(text),"gguf_dir":str(out),"gguf_filename":"quant.gguf",**kw}}),"utf-8")
    return d

def flat(text, **replace):
    text.mkdir(parents=True)
    data={"architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5_causallm_flat","num_hidden_layers":1,"hidden_size":2,"linear_num_value_heads":1,**replace}
    p=text/"config.json";p.write_text(json.dumps(data),"utf-8");return p

@pytest.fixture(autouse=True)
def no_heavy(monkeypatch):
    monkeypatch.setenv("QWEN1C_ENABLE_GPU","1")
    def forbidden(*args,**kwargs): pytest.fail("No actual conversion or tool discovery allowed in CPU test")
    monkeypatch.setattr(gg,"_find_convert",forbidden)
    monkeypatch.setattr(gg,"_find_quantize",forbidden)
    monkeypatch.setattr(gg,"_run_logged",forbidden)

def test_existing_output_and_id_collision():
    merged,text,out=tree(),tree(),tree()
    out.mkdir(parents=True);keep=out/"gguf_meta.json";keep.write_text("KEEP")
    c=config(merged,text,out)
    with pytest.raises(RuntimeError,match="exists"):
        gg.run_gguf_pipeline(config_path=c)
    assert keep.read_text()=="KEEP"
    c=config(merged,text,tree(),gguf_filename="Swift-1.5-Qwen3.8-27B-1C-BF16.gguf")
    with pytest.raises(ValueError,match="distinct"):
        gg.run_gguf_pipeline(config_path=c)
    with pytest.raises(ValueError,match="Overwrite"):
        gg.run_gguf_pipeline(config_path=c,overwrite=True)

def test_skip_text_incompatible_is_readonly():
    merged,text,out=tree(),tree(),tree()
    p=flat(text,text_config={});before=p.read_bytes()
    c=config(merged,text,out)
    with pytest.raises(ValueError,match="incompatible"):
        gg.run_gguf_pipeline(config_path=c,skip_text_export=True)
    assert before==p.read_bytes() and not out.exists()
    with pytest.raises(ValueError,match="explicit"):
        gg.run_gguf_pipeline(config_path=c,skip_convert=True)

def test_skip_compatible_mocked_reuse_never_reads_userprofile(monkeypatch):
    merged,text,out=tree(),tree(),tree();p=flat(text);before=p.read_bytes()
    approved=tree();approved.mkdir(parents=True);bf16=approved/"explicit.gguf";bf16.write_bytes(b"GGUF fixture")
    unrelated=ROOT/"adapters"/("unrelated-"+uuid.uuid4().hex)
    external=unrelated/".lmstudio"/"models";external.mkdir(parents=True)
    mm=external/"mmproj-BF16.gguf";mm.write_bytes(b"not authorized")
    monkeypatch.setenv("USERPROFILE",str(unrelated))
    monkeypatch.setattr(gg,"_approved_bf16",lambda value: bf16)
    monkeypatch.setattr(gg,"_find_quantize",lambda: Path("synthetic_quantizer"))
    def mock_run(cmd,**kwargs):
        assert kwargs["phase"]=="quantize"
        assert Path(cmd[1])==bf16
        kwargs["outfile"].write_bytes(b"GGUF synthetic")
        return 0
    monkeypatch.setattr(gg,"_run_logged",mock_run)
    c=config(merged,text,out,bf16_input=str(bf16))
    result=gg.run_gguf_pipeline(config_path=c,skip_text_export=True,skip_convert=True)
    assert p.read_bytes()==before
    assert bf16.read_bytes()==b"GGUF fixture"
    assert result["mmproj"] is None and not (out/"mmproj-BF16.gguf").exists()
    assert mm.read_bytes()==b"not authorized"
    assert sorted(x.name for x in out.iterdir())==["gguf_meta.json","quant.gguf"]
    before_meta=(out/"gguf_meta.json").read_bytes()
    with pytest.raises(RuntimeError): gg.run_gguf_pipeline(config_path=c,skip_text_export=True,skip_convert=True)
    assert (out/"gguf_meta.json").read_bytes()==before_meta

def test_probe_workspace_boundary():
    for value in ("../outside.jsonl",r"\\server\share\external.jsonl","configs/train_qlora.yaml"):
        for sec in ("data","eval_policy"):
            with pytest.raises(ValueError): validate_config({sec:{"probes_file":value}})
        with pytest.raises(ValueError):
            run_probes(config_path=ROOT/"configs/train_qlora.yaml",probes_path=value,adapter_dir="none",allow_base=True,dry_run_completions={})
    assert validate_config({"data":{"probes_file":"examples/probes.synthetic.jsonl"}})

def test_preflight_readonly_and_profile_not_scanned(monkeypatch):
    from qwen_1c.export import gguf_preflight as prep
    merged,text,out=tree(),tree(),tree()
    merged.mkdir(parents=True)
    (merged/"config.json").write_text("{}")
    (merged/"model.safetensors.index.json").write_text("{}")
    c=config(merged,text,out)
    monkeypatch.setattr(prep,"_find_convert",lambda:Path("convert.py"))
    monkeypatch.setattr(prep,"_find_quantize",lambda:Path("quantize.exe"))
    monkeypatch.setattr(Path,"rglob",lambda *a,**k: pytest.fail("No glob discovery needed in preflight"))
    report=prep.run_preflight(config_path=c)
    assert report["reference_ggufs"]==[]
    assert any("Text-only" in x for x in report["warnings"])
    assert not text.exists() and not out.exists()
    assert (merged/"config.json").read_text()=="{}"

def test_bf16_reuse_requires_workspace_and_full_file():
    with pytest.raises(ValueError): gg._approved_bf16("../outside.gguf")
    folder=tree();folder.mkdir(parents=True);file=folder/"fake.gguf";file.write_bytes(b"GGUF fixture")
    with pytest.raises(ValueError,match="full-size"): gg._approved_bf16(str(file))
