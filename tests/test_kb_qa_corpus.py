"""kb_qa 种子的「资料–来源」契约（q-458）。

旧种子只有一句话资料却要求 100~300 字回答，实测 85.9% 来源无法定位（`reports/distill_gap_quality_2026.md`）。
这里的用例把新口径钉死：片段 ≥150 字、逐字来自真文档、sources 能在资料里定位、回答长度合规。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "kb_qa_seed_builder_under_test", ROOT / "research" / "kb_qa_seed_builder.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seeds() -> list[dict]:
    lines = (ROOT / "qwen_tuning" / "seeds.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_committed_seeds_all_locatable():
    builder = _load_builder()
    stats = builder.audit(_seeds())
    assert stats["total"] >= 15, "kb_qa 种子至少 15 条（原有 18 条不该被削）"
    assert stats["ratio"] >= 0.8, f"来源可定位率 {stats['ratio']:.1%} 低于 80%"
    assert stats["min_snippet"] >= builder.MIN_SNIPPET, "存在短于 150 字的资料片段"


def test_builder_output_matches_committed_seeds():
    """种子必须由 builder 生成，不能手改出「审计过但不可复现」的另一种版本。"""
    builder = _load_builder()
    expected = builder.build_records()
    committed = [row for row in _seeds() if row.get("task") == "kb_qa"]
    assert committed == expected


def test_snippet_is_verbatim_slice_of_real_section():
    builder = _load_builder()
    for row in _seeds():
        if row.get("task") != "kb_qa":
            continue
        user = row["user"]
        head = user.split("\n", 1)[0]
        source = head.removeprefix("资料片段（来源：").removesuffix("）")
        snippet = user.split("\n问题：")[0].split("\n", 1)[1]
        body = builder.section_text(*source.split("#", 1))
        assert builder._norm(snippet) in builder._norm(body), f"片段不在原文里: {source}"
        assert len(snippet) >= builder.MIN_SNIPPET


def test_audit_flags_short_snippet_and_fabricated_source():
    builder = _load_builder()
    fake = {
        "task": "kb_qa",
        "user": "资料片段（来源：docs/不存在.md#虚构章节）\n太短。\n问题：这是什么？",
        "assistant": json.dumps({"answer": "资料片段里的一句套话。", "sources": ["资料片段"]},
                                ensure_ascii=False),
    }
    stats = builder.audit([fake])
    assert stats["ratio"] == 0.0
    problems = "；".join(stats["detail"][0]["problems"])
    assert "文件不存在" in problems
    assert "片段仅" in problems
    assert "来源无法定位" in problems


def test_write_seeds_replaces_kb_qa_in_place(tmp_path):
    """写回只动 kb_qa 行：其他任务的顺序与内容一字不变。"""
    builder = _load_builder()
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text((ROOT / "qwen_tuning" / "seeds.jsonl").read_text(encoding="utf-8"),
                     encoding="utf-8")
    builder.SEEDS = seeds
    before = _seeds()
    records = builder.build_records()
    builder.write_seeds(records)
    after = [json.loads(x) for x in seeds.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(before) == len(after)
    for old, new in zip(before, after):
        if old["task"] != "kb_qa":
            assert old == new
    assert [row for row in after if row["task"] == "kb_qa"] == records
