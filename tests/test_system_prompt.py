from __future__ import annotations

import copy
import contextlib
import json
import runpy
import sys
import types
from pathlib import Path
import uuid

import pytest
import yaml
from fastapi.testclient import TestClient

from qwen_1c.data.format_chat import (
    DEFAULT_SYSTEM_PROMPT, SYSTEM_PROMPT_1C, resolve_system_prompt,
    ensure_system, messages_to_text, conversation_to_prompt_completion,
    conversation_to_record,
)
from qwen_1c.safety import ROOT


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        self.messages = copy.deepcopy(messages)
        return json.dumps(messages, ensure_ascii=False)

    def __call__(self, prompt, **kwargs):
        class FakeTokens:
            shape = (1, 1)
            def to(self, device): return self
        return {"input_ids": FakeTokens()}

    def decode(self, tokens, **kwargs): return "mock answer"


def test_config_resolution_and_errors():
    assert resolve_system_prompt({}) == DEFAULT_SYSTEM_PROMPT
    assert resolve_system_prompt({"prompt": {}}) == DEFAULT_SYSTEM_PROMPT
    assert resolve_system_prompt({"prompt": {"system": SYSTEM_PROMPT_1C}}) == SYSTEM_PROMPT_1C
    assert resolve_system_prompt({"prompt": {"system": None}}) is None
    for inval in ({"prompt": None}, {"prompt": "bad"}, {"prompt": {"system": ""}},
                  {"prompt": {"system": "  "}}, {"prompt": {"system": 123}},
                  {"prompt": {"system_prompt": "typo"}}):
        with pytest.raises(ValueError): resolve_system_prompt(inval)


@pytest.mark.parametrize("configured", [DEFAULT_SYSTEM_PROMPT, "Specific domain instruction", SYSTEM_PROMPT_1C, None])
def test_training_formats_and_explicit_precedence(configured):
    tok = FakeTokenizer()
    explicit = {"role": "system", "content": "  Verbatim <think>system text</think>\n"}
    item = {"id": "test", "messages": [{"role":"user","content":"Question"}, {"role":"assistant","content":"<think>discard</think> Answer"}]}
    original = copy.deepcopy(item)
    row = conversation_to_prompt_completion(item, tok, system_prompt=configured)
    assert row["completion"] == "Answer"
    expected = ([{"role":"system","content":configured}] if configured is not None else []) + item["messages"][:1]
    assert json.loads(row["prompt"]) == expected
    assert json.loads(conversation_to_record(item,tok,system_prompt=configured)["text"])[:-1] == expected
    assert item == original
    for position in (0, 1):
        explicit_item = copy.deepcopy(item)
        explicit_item["messages"].insert(position, explicit)
        record=conversation_to_prompt_completion(explicit_item,tok,system_prompt=configured)
        assert json.loads(record["prompt"]) == explicit_item["messages"][:-1]
        assert [m for m in tok.messages if m["role"]=="system"] == [explicit]
        assert json.loads(messages_to_text(explicit_item["messages"][:-1],tok,system_prompt=configured)) == explicit_item["messages"][:-1]
    assert ensure_system(item["messages"], configured) == expected + item["messages"][1:]


def test_actual_sft_builder_threads_prompt(monkeypatch, tmp_path):
    from qwen_1c.train.sft_train import _build_prompt_completion_dataset
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=types.SimpleNamespace(from_list=lambda rows: rows)))
    p=tmp_path/"messages.jsonl"
    p.write_text(json.dumps({"id":"x","messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]})+"\n",encoding="utf-8")
    rows=_build_prompt_completion_dataset(p, FakeTokenizer(), system_prompt="Domain X")
    assert json.loads(rows[0]["prompt"])[0] == {"role":"system","content":"Domain X"}


@pytest.mark.parametrize("configured", [DEFAULT_SYSTEM_PROMPT, "Domain X", None])
def test_actual_inference_formatter_and_probe_dispatch(monkeypatch, tmp_path, configured):
    from qwen_1c.eval import probes
    tok=FakeTokenizer()
    class FakeModel:
        device = "mock"
        def generate(self, **kw): return [[0, 1]]
    model=FakeModel()
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(inference_mode=contextlib.nullcontext))
    expected=([{"role":"system","content":configured}] if configured is not None else [])+[{"role":"user","content":"Q"}]
    assert probes.generate_completion(model, tok, [{"role":"user","content":"Q"}], system_prompt=configured)=="mock answer"
    assert tok.messages == expected
    file=ROOT/"data/probes"/("test-prompt-"+uuid.uuid4().hex+".jsonl")
    file.parent.mkdir(parents=True,exist_ok=True)
    explicit={"role":"system","content":"  Explicit <think>unchanged</think>\n"}
    rows=[{"id":"a","messages":[{"role":"user","content":"Q"}],"expect":{}},
          {"id":"b","messages":[explicit,{"role":"user","content":"Q"}],"expect":{}}]
    file.write_text("\n".join(json.dumps(row) for row in rows),encoding="utf-8")
    config=tmp_path/"cfg.yaml";config.write_text(yaml.safe_dump({"prompt":{"system":configured},"model":{}}),encoding="utf-8")
    monkeypatch.setattr(probes,"load_infer_stack",lambda *a:(model,tok))
    originals=[]
    orig=probes.generate_completion
    def capture(*args,**kwargs):
        result=orig(*args,**kwargs)
        originals.append(copy.deepcopy(tok.messages))
        return result
    monkeypatch.setattr(probes,"generate_completion",capture)
    result=probes.run_probes(config_path=config,probes_path=file,adapter_dir="none",allow_base=True)
    assert result["n"]==2
    assert originals==[expected,[explicit,{"role":"user","content":"Q"}]]


@pytest.mark.parametrize("configured", [DEFAULT_SYSTEM_PROMPT, SYSTEM_PROMPT_1C, None])
def test_chat_entrypoint_respects_config(monkeypatch,tmp_path,configured):
    from qwen_1c.infer import chat
    config=tmp_path/"chat.yaml"
    config.write_text(yaml.safe_dump({"prompt":{"system":configured},"model":{"name":"fake"}}),encoding="utf-8")
    monkeypatch.setattr(chat,"require_gpu",lambda:None)
    monkeypatch.setattr(chat,"local_model",lambda x:x)
    monkeypatch.setattr(chat,"load_infer_stack",lambda *a:(object(),FakeTokenizer()))
    questions=iter(["question","/exit"])
    monkeypatch.setattr("builtins.input",lambda _:next(questions))
    seen=[]
    def mock_gen(model,tok,messages,**kwargs):
        text=messages_to_text(messages,tok,system_prompt=kwargs["system_prompt"])
        seen.append(json.loads(text))
        return "mock"
    monkeypatch.setattr(chat,"generate_completion",mock_gen)
    monkeypatch.setattr(sys,"argv",["chat.py","--config",str(config),"--no-adapter"])
    runpy.run_path(str(ROOT/"scripts/chat.py"),run_name="__main__")
    expected=([{"role":"system","content":configured}] if configured is not None else [])+[{"role":"user","content":"question"}]
    assert seen==[expected]


def test_studio_config_api_roundtrip(monkeypatch,tmp_path):
    from qwen_1c.studio import state
    from qwen_1c.studio.app import app
    copied=tmp_path/"cfg.yaml"
    copied.write_bytes((ROOT/"configs/train_qlora.yaml").read_bytes())
    monkeypatch.setattr(state,"CONFIG_PATH",copied)
    with TestClient(app,base_url="http://127.0.0.1:1788") as client:
        initial=client.get("/api/config").json()
        assert initial["system_prompt"]==DEFAULT_SYSTEM_PROMPT
        cfg=initial["data"]
        literal="  Custom <img src=x onerror=alert(1)>\n"
        cfg["prompt"]={"system":literal}
        assert client.put("/api/config",json={"data":cfg}).status_code==200
        assert client.get("/api/config").json()["system_prompt"]==literal
        cfg["prompt"]={"system":None}
        assert client.put("/api/config",json={"raw":yaml.safe_dump(cfg)}).status_code==200
        assert client.get("/api/config").json()["system_prompt"] is None
        before=copied.read_bytes()
        cfg["prompt"]={"system":""}
        assert client.put("/api/config",json={"data":cfg}).status_code==400
        assert copied.read_bytes()==before

def test_sft_length_stats_entry_threads_prompt(monkeypatch, tmp_path):
    from qwen_1c.train import sft_train as sft
    p=ROOT/"data/processed"/("prompt-length-"+uuid.uuid4().hex+".jsonl")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps({"id":"x","messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]})+"\n",encoding="utf-8")
    config=tmp_path/"stats.yaml"
    config.write_text(yaml.safe_dump({"prompt":{"system":"Stats prompt"}, "model":{"name":"fake","max_seq_length":64}, "lora":{}, "train":{}, "data":{"messages_train":str(p)}}),encoding="utf-8")
    tok=FakeTokenizer()
    monkeypatch.setattr(sft,"local_model",lambda x:x)
    monkeypatch.setattr(sft,"_portal_emit",lambda *a,**k:None)
    monkeypatch.setattr(sft,"require_gpu",lambda:pytest.fail("No GPU for this mocked path"))
    monkeypatch.setitem(sys.modules,"datasets",types.SimpleNamespace(Dataset=types.SimpleNamespace(from_list=lambda rows:rows)))
    monkeypatch.setitem(sys.modules,"transformers",types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k:tok)))
    checked=[]
    def mock_stats(rows, tokenizer, max_seq):
        checked.append(json.loads(rows[0]["prompt"])[0])
        return {"n":1}
    monkeypatch.setattr(sft,"_length_stats",mock_stats)
    sft.run_training(config,length_stats_only=True)
    assert checked==[{"role":"system","content":"Stats prompt"}]


def test_documented_legacy_prompt_is_exact():
    doc=(ROOT/"docs/DATASET.md").read_text("utf-8")
    block=doc.split("Historical 1C adapter users",1)[1].split("```yaml",1)[1].split("```",1)[0]
    assert resolve_system_prompt(yaml.safe_load(block))==SYSTEM_PROMPT_1C

def test_research_preview_version_consistency():
    import re
    from qwen_1c import __version__
    from qwen_1c.studio.app import app as studio
    from qwen_1c.portal.app import app as portal
    assert __version__ == "0.2.0"
    project=(ROOT/"pyproject.toml").read_text("utf-8")
    assert re.search(r'^version = "0\.2\.0"$',project,re.M)
    assert yaml.safe_load((ROOT/"CITATION.cff").read_text("utf-8"))["version"] == __version__
    for app,port in ((studio,1788),(portal,1790)):
        with TestClient(app,base_url=f"http://127.0.0.1:{port}") as client:
            response=client.get("/openapi.json")
            assert response.status_code==200
            assert response.json()["info"]["version"]==__version__
