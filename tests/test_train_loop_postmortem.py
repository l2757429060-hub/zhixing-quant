"""tests/test_train_loop_postmortem.py — 训练回环 0 晋升归因（q-489）。

守四件事：
1. 门禁逐题判定：老评测集（n<16）没有门禁题 → 记 missing（不过），不能当「通过」；
   现行 16 题评测集里 failures 命中 turn5 → turn5 挂。
2. 判据回放：现行 0 / 只留分数阈值会把「追平」全算上 / 只按排名判只认第一次创新高。
3. 真实产物：56 轮、35 轮有分、门禁 0/56、高于 baseline 0 轮；跑前跑后 rounds.jsonl sha256 不变。
4. 报告必须带 promotion_allowed=false 与「0 / 56」，且题面 59 vs 实测 56 的差异写清。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from research import train_loop_postmortem as tlp

ROOT = Path(__file__).resolve().parents[1]


def _row(no: int, *, run="run_x", score=None, base=None, gate=True,
         eval_key="E1", weights=None) -> dict:
    return {
        "run": run, "round": no, "started_at": "2026-12-05T12:00:00+08:00",
        "score": score, "baseline": base, "promoted": False, "best": -1.0,
        "schema": 0.9, "overall": 0.9, "baseline_schema": None, "baseline_overall": None,
        "weights_changed": weights, "teacher_samples": 12,
        "gate": {"turn5": gate, "golden_cross_vol": gate, "passed": gate},
        "eval_n": 16, "eval_key": eval_key,
    }


def test_gate_state_missing_items_on_old_eval_set():
    old = {"n": 4, "failures": []}
    st = tlp.gate_state(old)
    assert st["passed"] is False and st["turn5"] is None and st["golden_cross_vol"] is None

    hit = {"n": 16, "failures": [{"expected": tlp.GATE_PROMPTS["turn5"], "errors": ["direction 必须是 -1 或 1"]}]}
    st = tlp.gate_state(hit)
    assert st["turn5"] is False and st["golden_cross_vol"] is True and st["passed"] is False

    clean = {"n": 16, "failures": []}
    assert tlp.gate_state(clean)["passed"] is True

    truncated = {"n": 16, "failures": [{"expected": "x", "errors": []}] * 20}
    assert tlp.gate_state(truncated)["passed"] is False


def test_replay_arms_split_half():
    # 15/16 追平但门禁挂、37 低于、38 门禁过且真涨 0.05
    rows = [_row(15, score=0.9, base=0.9, gate=False),
            _row(16, score=0.9, base=0.9, gate=False),
            _row(37, score=0.7, base=0.9, gate=True),
            _row(38, score=0.95, base=0.9, gate=True)]
    assert tlp.replay(rows, use_gate=True) == [38]      # 门禁过得去时，真提升才晋升
    assert tlp.replay(rows, use_gate=False) == [38]
    assert tlp.replay_score_only(rows) == [15, 16, 38]
    assert tlp.replay_rank_only(rows) == [15, 38]       # 同 regime 内 38 真正创新高


def test_summarise_does_not_count_promoted_without_score():
    rows = [_row(i, score=None, base=None, gate=False) for i in range(1, 4)]
    rows += [_row(i, score=0.9, base=0.9, gate=False) for i in range(4, 12)]
    s = tlp.summarise(rows)
    assert s["n_rounds"] == 11 and s["n_scored"] == 8
    assert s["n_gate_pass"] == 0 and s["n_positive"] == 0 and s["n_tie"] == 8


def test_verdict_is_criterion_when_gate_never_passes():
    rows = [_row(i, score=0.9, base=0.9, gate=False) for i in range(1, 20)]
    v = tlp.verdict(tlp.summarise(rows))
    assert v["primary"] == "criterion"
    assert "门禁" in v["criterion"] and "追平" in v["relax"]


def test_real_runs_readonly_and_numbers(tmp_path: Path):
    files = sorted((ROOT / "data" / "reports" / "qwen_tuning" / "self_train").glob("*/rounds.jsonl"))
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    res = tlp.run(tmp_path / "post.md")
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files} == before

    s = res["summary"]
    assert s["n_rounds"] == 56
    assert s["n_scored"] == 35
    assert s["n_gate_pass"] == 0
    assert s["n_positive"] == 0 and s["n_tie"] == 29 and s["n_negative"] == 6
    assert s["arms"]["current"] == []
    assert s["arms"]["score_only"] and s["arms"]["rank_only"] == [15, 18]
    assert s["promotion_allowed"] is False

    text = (tmp_path / "post.md").read_text(encoding="utf-8")
    assert "promotion_allowed=false" in text
    assert "0 / 56" in text
    assert "59" in text and "56" in text            # 口径差异必须写出来
    assert "turn5" in text and "golden_cross_vol" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
