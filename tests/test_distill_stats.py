"""tests/test_distill_stats.py — 蒸馏语料体检的口径（q-355）

钉住三件容易混的事：
1. 传输失败（老师掉线）不能算成「模型输出不合格」，必须单独计数；
2. 分位用最近秩，样本少时也要落在真实值上；
3. 配比缺口的符号：正=要补采，负=已超额（不是「缺口为负所以要删」）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ds = _load("distill_stats_under_test", "scripts/distill_stats.py")


def _write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- 读盘


def test_read_jsonl_skips_blank_and_broken_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a":1}\n\nnot json\n{"b":2}\n', encoding="utf-8")
    assert ds.read_jsonl(path) == [{"a": 1}, {"b": 2}]
    assert ds.read_jsonl(tmp_path / "missing.jsonl") == []


def test_assistant_text_takes_last_assistant_message():
    row = {"messages": [{"role": "system", "content": "s"},
                        {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "第一版"},
                        {"role": "assistant", "content": "最终版"}]}
    assert ds.assistant_text(row) == "最终版"
    assert ds.assistant_text({"messages": [{"role": "user", "content": "u"}]}) == ""


# ---------------------------------------------------------------- 分位


def test_percentile_is_nearest_rank():
    vals = [10, 20, 30, 40, 50]
    assert ds.percentile(vals, 0.5) == 30
    assert ds.percentile(vals, 0.10) == 10
    assert ds.percentile(vals, 1.0) == 50
    assert ds.percentile([], 0.5) is None


def test_length_stats_empty_is_all_none():
    out = ds.length_stats([])
    assert out["n"] == 0 and out["p50"] is None and out["max"] is None


# ---------------------------------------------------------------- 失败拆分


def test_transport_and_content_failures_are_separated():
    failures = [
        {"task": "factor_expr", "kind": "invalid", "error": "expression 未通过白名单校验"},
        {"task": "factor_expr", "kind": "invalid", "error": "ConnectionError: HTTPConnectionPool(...)"},
        {"task": "factor_expr", "kind": "error", "error": "HTTPSConnectionPool: Max retries exceeded"},
        {"task": "kb_qa", "kind": "error", "error": "Connection aborted.'"},
    ]
    out = ds.failure_stats(failures)
    fe = out["by_task"]["factor_expr"]
    assert (fe["total"], fe["transport"], fe["content"]) == (3, 2, 1)
    assert out["by_task"]["kb_qa"]["transport"] == 1
    assert out["transport_total"] == 3


def test_transport_marker_does_not_swallow_validation_errors():
    assert ds.is_transport_failure({"error": "boost 必须是布尔值"}) is False
    assert ds.is_transport_failure({"error": "ConnectionResetError"}) is True


# ---------------------------------------------------------------- 重复


def test_duplicate_stats_counts_within_task_only():
    hashes = [
        {"task": "kb_qa", "assistant_hash": "h1", "hash": "a"},
        {"task": "kb_qa", "assistant_hash": "h1", "hash": "b"},
        {"task": "kb_qa", "assistant_hash": "h2", "hash": "c"},
        {"task": "ai_review", "assistant_hash": "h1", "hash": "d"},
        {"task": "ai_review", "assistant_hash": "h3", "hash": "d"},
    ]
    out = ds.duplicate_stats(hashes)
    assert out["by_task"]["kb_qa"]["dup"] == 1
    assert out["by_task"]["ai_review"]["dup"] == 0   # 跨任务的 hash 相同不算重复
    assert out["sample_hash_dup"] == 1               # 样本 hash 重复 1 条


# ---------------------------------------------------------------- 配比


def test_mix_table_gap_sign_and_extremes():
    counts = {"factor_expr": 60, "announcement_extract": 20, "kb_qa": 10, "ai_review": 10}
    demand = {"factor_expr": 10, "announcement_extract": 60, "kb_qa": 15, "ai_review": 15}
    table = ds.mix_table(counts, demand, 100)
    rows = table["rows"]
    assert rows["factor_expr"]["gap"] == pytest.approx(10 - 60)      # 超额 → 负缺口
    assert rows["announcement_extract"]["gap"] == pytest.approx(60 - 20)
    assert table["max_over"] == "factor_expr"
    assert table["max_under"] == "announcement_extract"
    assert ds.skewed(table) is True


def test_mix_table_balanced_demand_is_not_skewed():
    counts = {t: 25 for t in ds.TASKS}
    table = ds.mix_table(counts, {t: 1 for t in ds.TASKS}, 100)
    assert all(table["rows"][t]["gap"] == 0 for t in ds.TASKS)
    assert ds.skewed(table) is False


# ---------------------------------------------------------------- 报告


def test_render_reports_skew_and_keeps_flags(tmp_path):
    batch = tmp_path / "batch"
    batch.mkdir()
    samples = [
        {"task": "factor_expr", "messages": [{"role": "assistant", "content": "x" * 300}]},
        {"task": "factor_expr", "messages": [{"role": "assistant", "content": "x" * 400}]},
        {"task": "kb_qa", "messages": [{"role": "assistant", "content": "y" * 100}]},
    ]
    _write(batch, "samples.jsonl", samples)
    _write(batch, "failures.jsonl", [
        {"task": "kb_qa", "kind": "error", "error": "ConnectionError: boom"},
        {"task": "factor_expr", "kind": "invalid", "error": "direction 必须是 -1 或 1"},
    ])
    _write(batch, "hashes.jsonl", [{"task": s["task"], "assistant_hash": "h", "hash": str(i)}
                                   for i, s in enumerate(samples)])
    (batch / "manifest.json").write_text(json.dumps({"done": 3, "failed": 1,
                                                     "stop_reason": "teacher_gone"}), encoding="utf-8")
    seeds = _write(tmp_path, "seeds.jsonl", [{"task": "announcement_extract", "user": "u"}] * 3)

    data = ds.build(batch, seeds, total_target=10)
    assert data["n_samples"] == 3 and data["n_failures"] == 2
    assert data["counts"]["factor_expr"] == 2
    text = ds.render(data)
    assert "会偏斜" in text
    assert "传输层 1 条" in text
    assert "promotion_allowed=false" in text and "未重跑蒸馏" in text


def test_real_files_are_only_read(tmp_path):
    """真实目录只读：跑一遍不写任何文件（manifest/samples 的 mtime 不变）。"""
    before = {p.name: p.stat().st_mtime_ns for p in ds.BATCH.iterdir() if p.is_file()}
    _ = ds.build()
    after = {p.name: p.stat().st_mtime_ns for p in ds.BATCH.iterdir() if p.is_file()}
    assert after == before
