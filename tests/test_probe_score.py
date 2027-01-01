"""Pure scoring tests for eval probes (no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_1c.eval.probes import score_probe  # noqa: E402


def test_json_fidelity_pass():
    probe = {
        "id": "portal_json_no_think",
        "kind": "json_fidelity",
        "expect": {
            "json_parse": True,
            "required_keys": ["status", "items"],
            "forbid_substr": ["<think>"],
        },
    }
    text = '{"status": "ok", "items": [{"code": "TEST", "qty": 1}]}'
    r = score_probe(probe, text)
    assert r["ok"] is True


def test_json_fidelity_think_fail():
    probe = {
        "id": "x",
        "kind": "json_fidelity",
        "expect": {"json_parse": True, "forbid_substr": ["<think>"]},
    }
    r = score_probe(probe, '<think>x</think>{"status":"ok"}')
    assert r["ok"] is False


def test_must_contain_any():
    probe = {
        "id": "ka_negative",
        "kind": "refusal",
        "expect": {"must_contain_any": ["нет", "не найден"], "forbid_substr": ["<think>"]},
    }
    assert score_probe(probe, "В контексте нет такого документа.")["ok"] is True
    assert score_probe(probe, "Вот полный список движений…")["ok"] is False


def test_min_chars():
    probe = {"id": "math", "kind": "math_canary", "expect": {"min_chars": 40}}
    assert score_probe(probe, "коротко")["ok"] is False
    assert score_probe(probe, "a" * 40)["ok"] is True


if __name__ == "__main__":
    test_json_fidelity_pass()
    test_json_fidelity_think_fail()
    test_must_contain_any()
    test_min_chars()
    print("ok")
