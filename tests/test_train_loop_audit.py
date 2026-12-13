"""tests/test_train_loop_audit.py — 训练回路审计（q-235）。

守四件事：
1. 三选一的主因判定不靠嘴：delta>0 的轮数为 0 且样本 ≥10 → 判 model；出现 ≥min_gain 的
   提升 → 判 criterion；best 从某轮起恒 -1.0 且此前晋升过 → 记账 bug，且带重启间隔数字。
2. 平台段必须按「间断区间」写（18~36、40~42），不能把不连续的轮说成「连续」。
3. 只读：跑前跑后 rounds.jsonl 的 sha256 必须一致。
4. 报告必须写 promotion_allowed=false 与 min_gain 判据行号。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from research import train_loop_audit as tla

ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"


def _row(no: int, *, score=None, base=None, promoted=False, best=-1.0,
         rates=(0.9375, 0.9167, 1.0), start="2026-12-05T12:00:00+08:00") -> dict:
    r = {
        "round": no, "started_at": start, "teacher_samples": 12, "promoted": promoted,
        "best": best,
        "eval": {"schema_rate": rates[0], "factor_schema_rate": rates[1], "json_rate": rates[2]},
    }
    if score is not None:
        r["score"] = {"score": score, "schema": rates[0], "quality": 0.8, "overall": 0.8}
    if base is not None:
        r["baseline_score"] = base
    return r


def _write_run(tmp: Path, rows: list[dict]) -> Path:
    run = tmp / "run"
    run.mkdir()
    (run / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return run


def test_summary_counts_and_primary_model(tmp_path: Path):
    rows = [_row(i, score=0.9, base=0.9, promoted=True, best=1.0, start="2026-12-05T10:00:00+08:00")
            for i in range(1, 4)]
    rows += [_row(i, score=0.9, base=0.9) for i in range(4, 16)]      # 12 轮零提升
    data = tla.load_run(_write_run(tmp_path, rows))
    s = tla.summarise(data)
    assert s["n_rounds"] == 15
    assert s["n_promoted"] == 3
    assert s["n_delta_positive"] == 0 and s["n_delta_zero"] == 15
    assert s["best_flat_from"] == 4
    assert s["promoted_before_flat"] == [1, 2, 3]
    assert s["gap_at_restart"] == pytest.approx(120.0)               # 10:00 → 12:00
    assert tla.verdict(s)["primary"] == "model"


def test_primary_is_criterion_when_a_round_beats_min_gain(tmp_path: Path):
    rows = [_row(i, score=1.15, base=1.0) for i in range(1, 13)]
    s = tla.summarise(tla.load_run(_write_run(tmp_path, rows)))
    assert s["max_delta"] == pytest.approx(0.15, abs=0.001)
    assert tla.verdict(s)["primary"] == "criterion"


def test_ranges_never_claims_contiguity(tmp_path: Path):
    assert tla._ranges([18, 19, 20, 40, 41, 44]) == "18~20、40~41、44"
    rows = [_row(i) for i in (18, 19, 20, 40)]
    s = tla.summarise(tla.load_run(_write_run(tmp_path, rows)))
    assert s["identical_eval_groups"][0] == [18, 19, 20, 40]
    # 模板里必须用 _ranges 拼区间；不能出现「18~40 连续」这种把间断说成连续的写法
    assert "18~20、40" in tla.verdict(s)["model_verdict"]


def test_real_run_is_readonly_and_reproduces_numbers(tmp_path: Path):
    rounds = REAL_RUN / "rounds.jsonl"
    before = hashlib.sha256(rounds.read_bytes()).hexdigest()
    res = tla.run(REAL_RUN, tmp_path / "audit.md")
    assert hashlib.sha256(rounds.read_bytes()).hexdigest() == before
    s = res["summary"]
    assert s["n_rounds"] == 49
    assert s["n_promoted"] == 14
    assert s["n_delta_positive"] == 0
    assert s["best_flat_from"] == 15
    assert s["gap_at_restart"] == pytest.approx(50.1, abs=0.2)
    assert s["identical_eval_groups"][0] == [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                            29, 30, 31, 32, 33, 34, 35, 36, 40, 41, 42,
                                            44, 45, 46, 47, 48, 49]
    text = (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert "promotion_allowed=false" in text
    assert "min_gain" in text and ":1025" in text
