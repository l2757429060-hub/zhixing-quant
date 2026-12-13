"""qwen_tuning/build_dataset.py 单测：清洗/切章/各类样本抽取/去重/切分与落盘。

全程离线，只碰 tmp_path；真实 docs/events/registry 一律用 monkeypatch 顶替。
"""
from __future__ import annotations

import json

import pytest

from qwen_tuning import build_dataset as bd
from qwen_tuning import tasks as tasks_mod


# ---------------------------------------------------------------- _clean
def test_clean_drops_code_fences():
    assert bd._clean("a\n```python\nprint(1)\n```\nb") == "a\nb"


def test_clean_collapses_spaces_and_blank_lines():
    assert bd._clean("  a   b \r\n\r\n  c\t\td  ") == "a b\nc d"


def test_clean_returns_empty_for_blank():
    assert bd._clean("   \n\n \t ") == ""


# ---------------------------------------------------------------- _iter_sections
def test_iter_sections_splits_on_headings(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# T1\n\n" + "x" * 90 + "\n\n## T2\n\n" + "y" * 90 + "\n", encoding="utf-8")
    got = list(bd._iter_sections(p))
    assert [t for t, _ in got] == ["T1", "T2"]
    assert got[0][1] == "x" * 90
    assert got[1][1] == "y" * 90


def test_iter_sections_skips_short_bodies(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# Short\n\ntiny\n\n# Long\n\n" + "z" * 80 + "\n", encoding="utf-8")
    assert [t for t, _ in bd._iter_sections(p)] == ["Long"]


def test_iter_sections_ignores_deep_headings_and_setext(tmp_path):
    p = tmp_path / "a.md"
    body = "w" * 100
    p.write_text(f"# A\n\n{body}\n\n##### Deep\n\n{body}\n\nTitle\n=====\n\n{body}\n",
                 encoding="utf-8")
    assert [t for t, _ in bd._iter_sections(p)] == ["A"]


def test_iter_sections_last_section_runs_to_eof(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# A\n\n" + "a" * 80 + "\n# B\n\n" + "b" * 80, encoding="utf-8")
    got = dict(bd._iter_sections(p))
    assert got["B"] == "b" * 80


def test_iter_sections_tolerates_non_utf8(tmp_path):
    p = tmp_path / "a.md"
    p.write_bytes(("# A\n\n" + "a" * 80 + "\n").encode("utf-8") + b"\xff\xfe\n")
    assert [t for t, _ in bd._iter_sections(p)] == ["A"]


# ---------------------------------------------------------------- _doc_examples
def test_doc_examples_two_templates_per_section(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "PROJECT_ROOT", tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# T\n\n" + "q" * 100 + "\n", encoding="utf-8")
    monkeypatch.setattr(bd, "DOC_PATHS", [docs])
    rows = bd._doc_examples(10)
    assert len(rows) == 2
    assert all(r["task"] == "kb_qa" for r in rows)
    assert "docs/a.md" in rows[0]["user"]
    payload = json.loads(rows[0]["assistant"])
    assert payload["sources"] == ["docs/a.md"]
    assert len(payload["answer"]) == 100


def test_doc_examples_respects_max_kb(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "PROJECT_ROOT", tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(
        "# A\n\n" + "a" * 100 + "\n# B\n\n" + "b" * 100 + "\n", encoding="utf-8")
    monkeypatch.setattr(bd, "DOC_PATHS", [docs])
    assert len(bd._doc_examples(3)) == 3


def test_doc_examples_truncates_long_body(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "PROJECT_ROOT", tmp_path)
    f = tmp_path / "long.md"
    f.write_text("# L\n\n" + "L" * 1500 + "\n", encoding="utf-8")
    monkeypatch.setattr(bd, "DOC_PATHS", [f])
    rows = bd._doc_examples(1)
    assert len(rows[0]["user"]) < 1500
    assert json.loads(rows[0]["assistant"])["answer"] == "L" * 500


def test_doc_examples_empty_when_no_md(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "DOC_PATHS", [tmp_path / "missing"])
    assert bd._doc_examples(5) == []


# ---------------------------------------------------------------- _seed_examples
def test_seed_examples_missing_file(tmp_path):
    assert bd._seed_examples(tmp_path / "none.jsonl") == []


def test_seed_examples_reads_and_skips_blank(tmp_path):
    p = tmp_path / "seeds.jsonl"
    p.write_text("\n".join([
        json.dumps({"task": "kb_qa", "user": "u", "assistant": '{"answer": "a"}'}),
        "   ",
        json.dumps({"task": "db_query", "user": "u2", "assistant": '{"sql": "s"}'}),
    ]), encoding="utf-8")
    rows = bd._seed_examples(p)
    assert [r["task"] for r in rows] == ["kb_qa", "db_query"]


def test_seed_examples_normalizes_announcement(tmp_path):
    p = tmp_path / "seeds.jsonl"
    p.write_text(json.dumps({
        "task": "announcement_extract", "user": "u",
        "assistant": json.dumps({"event_type": "reduce"}),
    }), encoding="utf-8")
    rows = bd._seed_examples(p)
    assert json.loads(rows[0]["assistant"])["event_type"] == "shareholder_decrease"


def test_seed_examples_rejects_non_string_fields(tmp_path):
    p = tmp_path / "seeds.jsonl"
    p.write_text(json.dumps({"task": "kb_qa", "user": 1, "assistant": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="种子格式错误"):
        bd._seed_examples(p)


# ---------------------------------------------------------------- _normalize_event
@pytest.mark.parametrize("raw,expected", [
    ("reduce", "shareholder_decrease"),
    ("shareholder_reduce", "shareholder_decrease"),
    ("INCREASE", "shareholder_increase"),
    (" earnings ", "earnings_forecast"),
    ("contract", "major_contract"),
    ("lawsuit", "other"),
    ("custom_type", "custom_type"),
    (None, "other"),
    ("", "other"),
])
def test_normalize_event_mapping(raw, expected):
    got = bd._normalize_event({"event_type": raw})
    assert got["event_type"] == expected


def test_normalize_event_keeps_other_fields_and_input():
    src = {"event_type": "reduce", "amount": 1}
    got = bd._normalize_event(src)
    assert got["amount"] == 1
    assert src["event_type"] == "reduce"


# ---------------------------------------------------------------- _event_examples
def test_event_examples_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "EVENTS_PATH", tmp_path / "none.jsonl")
    assert bd._event_examples() == []


def test_event_examples_filters_and_truncates(tmp_path, monkeypatch):
    p = tmp_path / "ev.jsonl"
    p.write_text("\n".join([
        json.dumps({"title": "t", "text": "x" * 1300, "event": {"event_type": "reduce"}}),
        json.dumps({"title": "t2", "event": "not-a-dict"}),
        json.dumps({"title": "", "text": "", "event": {"event_type": "other"}}),
        "  ",
    ]), encoding="utf-8")
    monkeypatch.setattr(bd, "EVENTS_PATH", p)
    rows = bd._event_examples()
    assert len(rows) == 1
    assert len(rows[0]["user"]) < 1300
    assert rows[0]["task"] == "announcement_extract"
    assert json.loads(rows[0]["assistant"])["event_type"] == "shareholder_decrease"


# ---------------------------------------------------------------- _factor_examples
def test_factor_examples_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "REGISTRY_PATH", tmp_path / "none.jsonl")
    assert bd._factor_examples() == []


def test_factor_examples_uses_idea_fallback(tmp_path, monkeypatch):
    p = tmp_path / "reg.jsonl"
    p.write_text("\n".join([
        json.dumps({"proposal": {"name": "n", "expression": "rank(close)",
                                 "hypothesis": "h", "direction": "1",
                                 "rationale": "r"}}),
        json.dumps({"idea": "i", "proposal": {"name": "n2", "expression": "e"}}),
        json.dumps({"proposal": "not-a-dict"}),
        json.dumps({"proposal": {"name": "n3", "expression": "e3"}}),
    ]), encoding="utf-8")
    monkeypatch.setattr(bd, "REGISTRY_PATH", p)
    rows = bd._factor_examples()
    assert len(rows) == 2
    assert "h" in rows[0]["user"]
    assert all(r["task"] == "factor_expr" for r in rows)
    assert set(json.loads(rows[0]["assistant"])) == {
        "name", "hypothesis", "expression", "direction", "rationale"}


# ---------------------------------------------------------------- _dedupe / _to_messages
def test_dedupe_by_task_and_user():
    rows = [
        {"task": "kb_qa", "user": "u", "assistant": "a"},
        {"task": "kb_qa", "user": "u", "assistant": "b"},
        {"task": "db_query", "user": "u", "assistant": "a"},
    ]
    out = bd._dedupe(rows)
    assert len(out) == 2
    assert out[0]["assistant"] == "a"


def test_to_messages_shape():
    row = bd._to_messages({"task": "kb_qa", "user": "u", "assistant": "a"}, "SYS")
    assert row["task"] == "kb_qa"
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == "SYS"
    assert "user" not in row


# ---------------------------------------------------------------- build_dataset
def _wire(monkeypatch):
    monkeypatch.setattr(tasks_mod, "TASKS", {
        "kb_qa": type("T", (), {"system_prompt": "SYS_KB"})(),
        "announcement_extract": type("T", (), {"system_prompt": "SYS_EV"})(),
    })
    monkeypatch.setattr(tasks_mod, "validate_output",
                        lambda task, obj: [] if obj.get("ok") else ["bad"])


def test_build_dataset_end_to_end(tmp_path, monkeypatch):
    _wire(monkeypatch)
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("\n".join([
        json.dumps({"task": "kb_qa", "user": "u1", "assistant": '{"ok": true}'}),
        json.dumps({"task": "kb_qa", "user": "u2", "assistant": '{"ok": false}'}),
        json.dumps({"task": "kb_qa", "user": "u3", "assistant": '{"ok": true}'}),
        json.dumps({"task": "kb_qa", "user": "u4", "assistant": '{"ok": true}'}),
        json.dumps({"task": "nope", "user": "u5", "assistant": '{"ok": true}'}),
        json.dumps({"task": "kb_qa", "user": "u6", "assistant": "not json"}),
    ]), encoding="utf-8")
    monkeypatch.setattr(bd, "EVENTS_PATH", tmp_path / "no_ev.jsonl")
    monkeypatch.setattr(bd, "REGISTRY_PATH", tmp_path / "no_reg.jsonl")
    monkeypatch.setattr(bd, "DOC_PATHS", [tmp_path / "no_docs"])

    out = tmp_path / "out"
    stats = bd.build_dataset(out, seeds=seeds, val_ratio=0.25, random_seed=1)
    assert stats["total"] == 3
    assert stats["train"] == 2 and stats["val"] == 1
    assert stats["by_task"] == {"kb_qa": 3}
    assert stats["invalid_count"] == 3
    reasons = {row["reason"] for row in stats["invalid"]}
    assert reasons == {"未知任务", "bad", "assistant 不是 JSON"}
    assert (out / "train.jsonl").exists() and (out / "val.jsonl").exists()
    assert json.loads((out / "stats.json").read_text(encoding="utf-8"))["total"] == 3
    lines = (out / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(first) == {"task", "messages"}
    assert first["messages"][0]["content"] == "SYS_KB"


def test_build_dataset_empty_inputs(tmp_path, monkeypatch):
    _wire(monkeypatch)
    monkeypatch.setattr(bd, "EVENTS_PATH", tmp_path / "x.jsonl")
    monkeypatch.setattr(bd, "REGISTRY_PATH", tmp_path / "y.jsonl")
    monkeypatch.setattr(bd, "DOC_PATHS", [tmp_path / "z"])
    stats = bd.build_dataset(tmp_path / "out", seeds=tmp_path / "no.jsonl")
    assert stats["total"] == 0
    assert stats["train"] == 0 and stats["val"] == 0
    assert (tmp_path / "out" / "val.jsonl").read_text(encoding="utf-8") == ""


def test_main_returns_zero_and_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bd, "build_dataset", lambda out, **k: {"total": 0})
    rc = bd.main(["--output", str(tmp_path / "o"), "--seeds", str(tmp_path / "s.jsonl")])
    assert rc == 0
    assert '"total": 0' in capsys.readouterr().out
