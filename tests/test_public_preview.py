import json
import sys
import uuid
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from qwen_1c.safety import ROOT, workspace_path, fresh_dir, require_job_id, require_gpu
from qwen_1c.data.prepare_dataset import build_processed_splits

@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.delenv("QWEN1C_ENABLE_GPU", raising=False)

def unique(base):
    return ROOT / base / ("test-" + uuid.uuid4().hex)

def test_demo_split_reproducible():
    raw=ROOT/"examples/chat.synthetic.jsonl"
    a=build_processed_splits(raw_dir=raw, out_dir=unique("data/processed"), eval_ratio=.25)
    b=build_processed_splits(raw_dir=raw, out_dir=unique("data/processed"), eval_ratio=.25)
    assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]
    ids=lambda p:{json.loads(x)["id"] for x in p.read_text("utf-8").splitlines()}
    assert len(ids(a[0]))==9 and len(ids(a[1]))==3 and not ids(a[0])&ids(a[1])
    with pytest.raises(RuntimeError): build_processed_splits(raw_dir=raw,out_dir=a[0].parent)
    with pytest.raises(ValueError): build_processed_splits(raw_dir=raw,out_dir=raw.parent)
    for ratio in (-1, 1, float("nan")):
        with pytest.raises(ValueError): build_processed_splits(raw_dir=raw,out_dir=unique("data/processed"),eval_ratio=ratio)

def test_duplicates_and_small_holdout():
    d=unique("data/raw");d.mkdir(parents=True)
    raw=d/"in.jsonl"
    examples=[json.loads(l) for l in (ROOT/"examples/chat.synthetic.jsonl").read_text("utf-8").splitlines()]
    write=lambda rows: raw.write_text("\n".join(json.dumps(x) for x in rows),encoding="utf-8")
    write([examples[0],{**examples[0],"id":"new"}])
    with pytest.raises(ValueError,match="Duplicate"): build_processed_splits(raw_dir=raw,out_dir=unique("data/processed"))
    write([examples[0],{**examples[1],"id":examples[0]["id"]}])
    with pytest.raises(ValueError,match="unique"): build_processed_splits(raw_dir=raw,out_dir=unique("data/processed"))
    write(examples[:2]); a,b=build_processed_splits(raw_dir=raw,out_dir=unique("data/processed"))
    assert len(a.read_text("utf-8").splitlines())==len(b.read_text("utf-8").splitlines())==1

def test_path_and_compute_guards():
    for value in ("../outside", r"\\server\share\out", ROOT.parent/"out", "models/base-model"):
        with pytest.raises(ValueError): workspace_path(value,"outputs")
    out=unique("outputs");out.mkdir(parents=True);(out/"keep").write_text("keep")
    with pytest.raises(RuntimeError): fresh_dir(out, "outputs")
    assert (out/"keep").read_text()=="keep"
    with pytest.raises(RuntimeError): require_gpu()
    for name in ("../../../private","BAD","20261231-000000-gg0000"):
        with pytest.raises(ValueError): require_job_id(name)

def test_loopback_and_heavy_routes():
    from qwen_1c.studio.app import app as studio
    from qwen_1c.portal.app import app as portal
    with TestClient(studio,base_url="http://127.0.0.1:1788") as s:
        assert s.get("/").status_code==200
        assert s.get("/api/config").status_code==200
        assert s.get("/api/overview").status_code==200
        assert s.get("/",headers={"host":"attacker.example"}).status_code==400
        assert s.post("/api/jobs/prepare",headers={"origin":"http://attacker.example"}).status_code==403
        assert s.post("/api/jobs/train",json={"confirm":True}).status_code==409
        assert s.get("/api/jobs/invalid/log").status_code==404
        assert s.get("/api/jobs/invalid/log?tail=501").status_code==422
    with TestClient(portal,base_url="http://127.0.0.1:1790") as p:
        assert p.get("/").status_code==200
        assert p.get("/api/health").json()=={"ok":True,"local_only":True}
        assert len(p.get("/api/pipeline").json()["stages"])==7
        assert p.get("/",headers={"host":"example.com"}).status_code==400
        assert p.post("/api/stages/verify/start",headers={"origin":"http://127.0.0.1:1788"}).status_code==403
        assert p.post("/api/stages/full_qlora/start",json={"confirm":True}).status_code==409
        assert p.get("/api/logs/invalid").status_code==404
        assert p.get("/api/logs/invalid?tail=0").status_code==422
        assert p.get("/api/events?limit=501").status_code==422
    assert "torch" not in sys.modules
