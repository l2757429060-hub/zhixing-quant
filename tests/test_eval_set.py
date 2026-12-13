"""qwen_tuning/eval_set.py 的单测：固定评测集的构造、去重与跨轮复用。

关注点是"跨轮可比"：同一套题必须可复现，不许因为想法池抖动导致分数不可比。
"""
from __future__ import annotations

import json
import sys
import types

import pytest

from qwen_tuning import eval_set


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


@pytest.fixture()
def paths(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    out = tmp_path / "expanded.jsonl"
    mixed = tmp_path / "val.jsonl"
    monkeypatch.setattr(eval_set, "SEEDS", seeds)
    monkeypatch.setattr(eval_set, "OUT", out)
    monkeypatch.setattr(eval_set, "MIXED", mixed)
    return seeds, out, mixed


def _stub_ideas(monkeypatch, ideas):
    mod = types.ModuleType("overnight.optimize")
    mod.base_ideas = lambda: list(ideas)
    monkeypatch.setitem(sys.modules, "overnight.optimize", mod)


def test_ideas_uses_optimize_pool(monkeypatch):
    _stub_ideas(monkeypatch, ["甲", "乙"])
    assert eval_set._ideas() == ["甲", "乙"]


def test_ideas_falls_back_when_optimize_raises(monkeypatch):
    mod = types.ModuleType("overnight.optimize")

    def boom():
        raise RuntimeError("想法池不可用")

    mod.base_ideas = boom
    monkeypatch.setitem(sys.modules, "overnight.optimize", mod)
    assert eval_set._ideas() == list(eval_set.DEFAULT_IDEAS)


def test_ideas_falls_back_when_optimize_empty(monkeypatch):
    _stub_ideas(monkeypatch, ["   ", ""])
    assert eval_set._ideas() == list(eval_set.DEFAULT_IDEAS)


def test_seed_rows_missing_file(paths):
    seeds, _, _ = paths
    assert not seeds.exists()
    assert eval_set._seed_rows() == []


def test_seed_rows_filters_non_factor_and_blank_user(paths):
    seeds, _, _ = paths
    _write_jsonl(
        seeds,
        [
            {"task": "factor_expr", "user": "20日反转 "},
            {"task": "kb_qa", "user": "无关任务"},
            {"task": "factor_expr", "user": ""},
            {"task": "factor_expr"},
            {},
        ],
    )
    assert eval_set._seed_rows() == [{"task": "factor_expr", "user": "20日反转 "}]


def test_seed_rows_skips_blank_lines(paths):
    seeds, _, _ = paths
    seeds.write_text(
        "\n\n" + json.dumps({"task": "factor_expr", "user": "x"}, ensure_ascii=False) + "\n\n",
        encoding="utf-8",
    )
    assert len(eval_set._seed_rows()) == 1


def test_build_factor_prompts_seed_first_then_templates(paths, monkeypatch):
    seeds, _, _ = paths
    _stub_ideas(monkeypatch, ["想法A", "想法B"])
    _write_jsonl(seeds, [{"task": "factor_expr", "user": "种子一"}])

    rows = eval_set.build_factor_prompts(4)
    assert [r["task"] for r in rows] == ["factor_expr"] * 4
    prompts = [r["messages"][1]["content"] for r in rows]
    assert prompts[0] == "种子一"
    assert prompts[1] == eval_set.TEMPLATES[0].format(idea="想法A")
    assert prompts[2] == eval_set.TEMPLATES[1].format(idea="想法B")
    assert prompts[3] == eval_set.TEMPLATES[3].format(idea="想法A")

    from qwen_tuning.tasks import TASKS

    assert rows[0]["messages"][0] == {
        "role": "system",
        "content": TASKS["factor_expr"].system_prompt,
    }


def test_build_factor_prompts_dedups_and_respects_size(paths, monkeypatch):
    _stub_ideas(monkeypatch, list(eval_set.DEFAULT_IDEAS))
    rows = eval_set.build_factor_prompts(30)
    prompts = [r["messages"][1]["content"] for r in rows]
    assert len(prompts) == 30
    assert len(set(prompts)) == 30


def test_build_factor_prompts_zero(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["只有一条"])
    assert eval_set.build_factor_prompts(0) == []


def test_build_factor_prompts_truncates_to_n(paths, monkeypatch):
    seeds, _, _ = paths
    _stub_ideas(monkeypatch, ["x"])
    _write_jsonl(seeds, [{"task": "factor_expr", "user": f"s{i}"} for i in range(5)])
    rows = eval_set.build_factor_prompts(3)
    assert [r["messages"][1]["content"] for r in rows] == ["s0", "s1", "s2"]


def test_build_mixed_rows_missing_file(paths):
    assert eval_set.build_mixed_rows() == []


def test_build_mixed_rows_one_per_task_in_fixed_order(paths):
    _, _, mixed = paths
    _write_jsonl(
        mixed,
        [
            {"task": "kb_qa", "messages": [{"role": "user", "content": "k1"}]},
            {"task": "kb_qa", "messages": [{"role": "user", "content": "k2"}]},
            {"task": "announcement_extract", "messages": [{"role": "user", "content": "a1"}]},
            {"task": "unrelated", "messages": []},
        ],
    )
    # MIXED_PICK 前四条都是 kb_qa，同任务内按 len(rows) 轮转取样本
    rows = eval_set.build_mixed_rows(limit=5)
    assert [r["task"] for r in rows] == ["kb_qa"] * 4 + ["announcement_extract"]
    assert [r["messages"][0]["content"] for r in rows[:4]] == ["k1", "k2", "k1", "k2"]
    assert rows[3]["task"] == "kb_qa"


def test_build_mixed_rows_limit_zero(paths):
    _, _, mixed = paths
    _write_jsonl(mixed, [{"task": "kb_qa", "messages": []}])
    assert eval_set.build_mixed_rows(0) == []


def test_build_eval_set_reuses_existing_and_rewrites_on_force(paths, monkeypatch):
    seeds, out, mixed = paths
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(seeds, [{"task": "factor_expr", "user": "种子"}])
    _write_jsonl(mixed, [{"task": "kb_qa", "messages": [{"role": "user", "content": "q"}]}])

    path = eval_set.build_eval_set(n_factor=3, mixed=1)
    assert path == out
    rows = _read_jsonl(out)
    assert len(rows) == 4
    assert [r["task"] for r in rows].count("factor_expr") == 3
    assert rows[-1]["task"] == "kb_qa"

    out.write_text("SENTINEL\n", encoding="utf-8")
    assert eval_set.build_eval_set(n_factor=3, mixed=1) == out
    assert out.read_text(encoding="utf-8") == "SENTINEL\n"

    assert eval_set.build_eval_set(n_factor=3, mixed=1, force=True) == out
    assert _read_jsonl(out) == rows


def test_build_eval_set_creates_parent_dirs(paths, monkeypatch, tmp_path):
    _stub_ideas(monkeypatch, ["想法A"])
    deep = tmp_path / "a" / "b" / "out.jsonl"
    monkeypatch.setattr(eval_set, "OUT", deep)
    path = eval_set.build_eval_set(n_factor=2, mixed=0, force=True)
    assert path == deep
    assert len(_read_jsonl(deep)) == 2
