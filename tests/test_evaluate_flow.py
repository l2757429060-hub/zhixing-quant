"""qwen_tuning/evaluate.py 单测（二）：evaluate() 的依赖守卫、CUDA 守卫与统计编排。

全部离线：假 torch / transformers / peft（见 tests/_eval_fakes.py）。
只验证 evaluate() 自己的逻辑——计数、失败样本、系统提示词替换、kb_qa 预算、内容评分接线。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests._eval_fakes import FakeTokenizer, patch_runtime, wire_tasks
from qwen_tuning import evaluate as ev


@pytest.fixture
def val_file(tmp_path):
    def _make(rows):
        p = tmp_path / "val.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                     encoding="utf-8")
        return p
    return _make


def test_evaluate_without_deps_exits(monkeypatch):
    for name in ("torch", "transformers", "peft"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(SystemExit) as ei:
        ev.evaluate(Path("val.jsonl"))
    assert "缺少评估依赖" in str(ei.value)


def test_evaluate_requires_cuda(monkeypatch, tmp_path):
    patch_runtime(monkeypatch, cuda=False)
    with pytest.raises(SystemExit) as ei:
        ev.evaluate(tmp_path / "val.jsonl")
    assert "CUDA" in str(ei.value)


def test_evaluate_end_to_end_counts(monkeypatch, val_file):
    wire_tasks(monkeypatch)
    tok = FakeTokenizer(texts=['{"ok": true, "name": "f"}', '{"ok": false}'])
    _, model = patch_runtime(monkeypatch, tokenizer=tok)
    rows = [
        {"task": "factor_expr", "messages": [{"role": "system", "content": "old"},
                                             {"role": "user", "content": "q"}]},
        {"task": "db_query", "messages": [{"role": "user", "content": "q2"}]},
    ]
    rep = ev.evaluate(val_file(rows), content_score=False, max_new_tokens=32)
    assert rep["n"] == 2
    assert rep["json_valid"] == 2
    assert rep["schema_valid"] == 1
    assert rep["json_rate"] == 1.0
    assert rep["schema_rate"] == 0.5
    assert rep["by_task"]["factor_expr"]["schema"] == 1
    assert rep["by_task"]["db_query"]["schema"] == 0
    assert len(rep["failures"]) == 1
    assert rep["failures"][0]["type"] == "schema"
    assert rep["eval_set"]["n"] == 2
    assert len(rep["prompt_sha"]) == 16
    assert rep["seen"] == {"n": 0, "sha1": "", "generated": 0}
    assert "quality" not in rep and model.eval_called
    # 系统提示词以代码为准：旧 system 被换成 live，缺 system 的补在最前
    assert tok.template_calls[0]["msgs"][0]["content"] == "LIVE"
    assert tok.template_calls[1]["msgs"][0] == {"role": "system", "content": "SQL"}
    # 非 kb_qa 用传入预算
    assert model.calls[0]["max_new_tokens"] == 32


def test_evaluate_kb_qa_gets_min_budget(monkeypatch, val_file):
    wire_tasks(monkeypatch)
    _, model = patch_runtime(monkeypatch)
    rows = [{"task": "kb_qa", "messages": [{"role": "user", "content": "q"}]}]
    ev.evaluate(val_file(rows), content_score=False, max_new_tokens=32)
    assert model.calls[0]["max_new_tokens"] == 420


def test_evaluate_counts_json_failure(monkeypatch, val_file):
    wire_tasks(monkeypatch)
    patch_runtime(monkeypatch, tokenizer=FakeTokenizer(text="not json at all"))
    rows = [{"task": "db_query", "messages": [{"role": "user", "content": "q"}]}]
    rep = ev.evaluate(val_file(rows), content_score=False)
    assert rep["json_valid"] == 0
    assert rep["json_rate"] == 0
    assert rep["failures"][0]["type"] == "json"
    assert "output" in rep["failures"][0]


def test_evaluate_quality_path(monkeypatch, val_file):
    wire_tasks(monkeypatch)
    patch_runtime(monkeypatch, tokenizer=FakeTokenizer(texts=['{"ok": true, "name": "f"}']))
    from qwen_tuning import scoring as sc

    monkeypatch.setattr(sc, "synthetic_frame", lambda: object())
    monkeypatch.setattr(sc, "quality_score", lambda obj, frame, ss, se: {
        "name": "", "expr_valid": True, "eval_ok": True, "nonconstant": True,
        "coverage": 0.5, "std": 0.1, "schema_ok": True, "struct_novel": True,
        "exact_novel": True, "struct_key": "K", "expr_norm": "E", "quality": 0.9,
        "errors": [],
    })
    monkeypatch.setattr(sc, "summarize", lambda items: {"n": len(items), "mean": 0.9})
    rows = [{"task": "factor_expr", "messages": [{"role": "user", "content": "q"}]}]
    rep = ev.evaluate(val_file(rows), content_score=True)
    assert rep["quality"] == {"n": 1, "mean": 0.9}
    assert rep["quality_items"][0]["name"] == "f"
    assert rep["seen"]["generated"] == 1


def test_main_writes_out_file(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "evaluate", lambda *a, **k: {"n": 0, "ok": True})
    out = tmp_path / "rep.json"
    rc = ev.main(["--val", str(tmp_path / "v.jsonl"), "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {"n": 0, "ok": True}
