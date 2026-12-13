"""qwen_tuning.round_eval_report 的判账口径测试。

只测纯函数与文件读取，不加载模型、不碰 GPU。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import round_eval_report as R


def _report(*, schema_correct: int = 11, quality: float = 0.8958, failing=None) -> dict:
    return {
        "by_task": {"factor_expr": {"n": 12, "schema": schema_correct, "schema_rate": round(schema_correct / 12, 4)}},
        "schema_rate": round((schema_correct + 4) / 16, 4),
        "quality": {"quality_mean": quality},
        "failures": failing or [],
    }


def _failure(name: str, *, errors=None, task: str = "factor_expr") -> dict:
    return {
        "task": task,
        "type": "schema",
        "errors": errors or ["direction 必须是 -1 或 1"],
        "output": json.dumps({"name": name, "expression": "turnover", "direction": 0},
                             ensure_ascii=False),
        "expected": f"研究想法：{name} 的说明",
    }


def test_score_matches_self_train_loop():
    """判账用的 score 公式必须与训练循环同一口径，不能各写一份。"""
    from qwen_tuning.self_train_loop import SelfTrainLoop

    for rep in (_report(), _report(schema_correct=12, quality=1.0), {}, None):
        assert R.score_of(rep) == SelfTrainLoop.score_of(rep)


def test_failing_names_parses_output_json():
    rows = R.failing_samples({"failures": [
        _failure("turn5"),
        {"task": "factor_expr", "type": "schema", "errors": ["不是 JSON"], "output": "oops"},
    ]})
    assert [r["name"] for r in rows] == ["turn5", ""]
    assert R.failing_names({"failures": [_failure("turn5")]}) == {"turn5"}


def test_gate_matrix_detects_swap():
    """baseline 挂 turn5、本轮挂 golden → 记为互换，且判定两雷互斥。"""
    base = _report(failing=[_failure("turn5")])
    rounds = [(50, _report(failing=[_failure("golden_cross_vol",
                                             errors=["expression 未通过白名单校验"])]))]
    m = R.gate_matrix(base, rounds)
    assert m["both_pass"] == 0
    assert m["flipped"] == ["round_50"]
    assert m["rows"][0]["turn5_failed"] and not m["rows"][0]["golden_failed"]
    assert m["rows"][1]["golden_failed"] and not m["rows"][1]["turn5_failed"]
    assert "互斥" in m["verdict"]


def test_gate_matrix_both_pass():
    base = _report(failing=[_failure("turn5")])
    rounds = [(51, _report(failing=[]))]
    m = R.gate_matrix(base, rounds)
    assert m["both_pass"] == 1
    assert "门禁可过" in m["verdict"]


def test_prompt_fed_rounds_finds_user_message(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    user = "研究想法：短期均线上穿长期均线且成交量温和放大的股票"
    row = {"task": "factor_expr",
           "messages": [{"role": "user", "content": user},
                        {"role": "assistant", "content": "{}"}]}
    (run / "train_round_50.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    (run / "train_round_51.jsonl").write_text(
        json.dumps({"task": "kb_qa", "messages": [{"role": "user", "content": "别的"}]},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    assert R.prompt_fed_rounds(run, user) == [50]
    assert R.prompt_fed_rounds(run, "从未出现过的想法") == []


def test_judge_two_lines(tmp_path: Path):
    """bookkeeping 与 improvement 必须分成两行，且各自独立成立。"""
    run = tmp_path / "run"
    run.mkdir()
    baseline = run / "eval_baseline_20261207.json"
    baseline.write_text(json.dumps(_report(failing=[_failure("turn5")]), ensure_ascii=False),
                        encoding="utf-8")
    (run / "eval_round_50.json").write_text(
        json.dumps(_report(failing=[_failure("golden_cross_vol")]), ensure_ascii=False),
        encoding="utf-8")
    (run / "eval_round_51.json").write_text(
        json.dumps(_report(failing=[_failure("golden_cross_vol")]), ensure_ascii=False),
        encoding="utf-8")
    log = [
        {"round": 15, "best": 1.0, "promoted": False},
        {"round": 50, "best": -1.0, "promoted": False},
        {"round": 51, "best": -1.0, "promoted": False},
    ]
    (run / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in log) + "\n", encoding="utf-8")

    result = R.judge(run, baseline, max_rounds=3)
    # 公式与训练循环一致：schema 0.9167 / quality 0.8958 → 0.9042
    assert result["baseline"]["score"] == pytest.approx(0.9042)
    assert result["improvement"]["target"] == pytest.approx(0.9242)
    # best 只取历史最大值：第 15 轮的 1.0 必须恢复，即使最近两轮都是 -1.0
    assert result["bookkeeping"]["passed"] is True
    assert result["bookkeeping"]["history_best"] == pytest.approx(1.0)
    # 两轮分数与 baseline 完全相同 → improvement 不成立，且不是靠 best 那行判的
    assert result["improvement"]["passed"] is False
    assert "0 晋升" in result["improvement"]["line"]
    assert len(result["rounds"]) == 2
    md = R.render_markdown(result)
    assert "**bookkeeping**" in md and "**improvement**" in md


def test_old_evals_are_ignored(tmp_path: Path):
    """baseline 之前（mtime 更旧）的 eval_round 不能被当成窗口新轮。"""
    import os

    run = tmp_path / "run"
    run.mkdir()
    old = run / "eval_round_40.json"
    old.write_text(json.dumps(_report()), encoding="utf-8")
    os.utime(old, (1_000_000, 1_000_000))
    baseline = run / "eval_baseline_20261207.json"
    baseline.write_text(json.dumps(_report()), encoding="utf-8")
    result = R.judge(run, baseline)
    assert result["rounds"] == []


def test_cli_returns_2_without_baseline(tmp_path: Path):
    assert R.main(["--run-dir", str(tmp_path)]) == 2
