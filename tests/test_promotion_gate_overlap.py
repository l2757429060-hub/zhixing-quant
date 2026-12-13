"""tests/test_promotion_gate_overlap.py — q-760 六道判据重叠矩阵的单测。

守四件事：
1. 矩阵对角线 = 单闸命中、非对角线 = 两闸同时命中（对称）；
2. 每轮 blocked_by 多标签组合分布不丢标签、顺序与 PROMOTION_CRITERIA 一致；
3. 旧轮缺 eval_round 文件时 gate 标 unknown 不崩，也不把 unknown 算成挡；
4. 真 run 回放 gate 计数必须与 q-754 一致（turn5=33、golden_cross_vol=3、阈值=35）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"
REAL_VAL = ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"


def _load():
    spec = importlib.util.spec_from_file_location(
        "promotion_gate_overlap_under_test", ROOT / "scripts" / "promotion_gate_overlap.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


overlap = _load()


def _baseline(schema: float = 0.9, overall: float = 0.9) -> dict:
    return {
        "schema_rate": overall,
        "by_task": {"factor_expr": {"schema_rate": schema}},
        "quality": {"quality_mean": 0.9},
    }


def _write_run(tmp_path: Path, rounds: list[dict], *, baseline: dict | None = None,
               reports: dict[int, dict] | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rounds) + "\n", encoding="utf-8")
    if baseline is not None:
        (run / "eval_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
    for no, report in (reports or {}).items():
        (run / f"eval_round_{no:02d}.json").write_text(json.dumps(report), encoding="utf-8")
    return run


def _round(no: int, *, score=(0.85, 0.85, 0.85), base=0.9, promoted=False,
           control=None) -> dict:
    rec = {"round": no, "promoted": promoted, "teacher_samples": 12}
    if score is not None:
        rec["score"] = {"score": score[0], "schema": score[1], "quality": 0.8,
                        "overall": score[2]}
    if base is not None:
        rec["baseline_score"] = base
    if control is not None:
        rec["control"] = control
    return rec


def test_matrix_counts_pairwise_overlap_symmetrically():
    sets = [{"gate", "threshold"}, {"gate", "threshold"}, {"gate"},
            {"schema", "overall", "threshold"}, set()]
    matrix = overlap.build_matrix(sets)
    crit = overlap.CRITERIA
    idx = {k: i for i, k in enumerate(crit)}
    assert matrix[idx["gate"]][idx["gate"]] == 3
    assert matrix[idx["threshold"]][idx["threshold"]] == 3
    assert matrix[idx["schema"]][idx["schema"]] == 1
    assert matrix[idx["gate"]][idx["threshold"]] == 2
    assert matrix[idx["threshold"]][idx["gate"]] == 2
    assert matrix[idx["schema"]][idx["overall"]] == 1
    assert matrix[idx["no_baseline"]][idx["ruler_b"]] == 0


def test_combo_distribution_keeps_multi_labels_and_order():
    sets = [{"threshold", "gate"}, {"gate", "threshold"}, {"gate"},
            {"overall", "schema", "threshold"}]
    combos = overlap.combo_distribution(sets)
    assert combos[0] == {"labels": ["gate", "threshold"], "count": 2}
    assert {"labels": ["gate"], "count": 1} in combos
    # 标签顺序按 PROMOTION_CRITERIA（schema 在 overall 前），不是集合的随机序
    assert {"labels": ["schema", "overall", "threshold"], "count": 1} in combos


def test_rate_round_legacy_without_eval_report_marks_gate_unknown():
    rec = _round(20)
    rated = overlap.rate_round(rec, None, overlap.SelfTrainLoop.score_of(_baseline()),
                               [], None)
    assert rated["states"]["gate"] == overlap.STATE_UNKNOWN
    assert rated["states"]["no_baseline"] == overlap.STATE_CLEAR
    assert rated["states"]["schema"] == overlap.STATE_BLOCKED
    assert rated["states"]["overall"] == overlap.STATE_BLOCKED
    assert rated["states"]["threshold"] == overlap.STATE_BLOCKED
    assert rated["states"]["ruler_b"] == overlap.STATE_NOT_REACHED
    assert rated["blocked_by"] == ["schema", "overall", "threshold"]
    assert rated["detail"]["gain"] == pytest.approx(-0.05)


def test_rate_round_new_ledger_uses_blocked_by_directly():
    rec = _round(60)
    rec["promotion"] = {"v": 1, "round": 60, "promoted": False, "stage": "gate",
                        "blocked_by": ["gate", "threshold"],
                        "threshold": {"gain": 0.0, "min_gain": 0.02,
                                      "min_gain_source": "control"},
                        "gate": {"failed": [{"name": "turn5"}]}}
    rated = overlap.rate_round(rec, None, None, [], None)
    assert rated["promoted"] is False
    assert rated["blocked_by"] == ["gate", "threshold"]
    assert rated["states"]["schema"] == overlap.STATE_CLEAR
    assert rated["states"]["ruler_b"] == overlap.STATE_NOT_REACHED
    assert rated["detail"]["gate_failed"] == ["turn5"]


def test_analyze_rc0_when_gate_zero_and_threshold_one(tmp_path):
    run = _write_run(tmp_path, [_round(1)], baseline=_baseline())
    result = overlap.analyze_run(run, val_rows=[],
                                 expect_gate={"turn5": 0, "golden_cross_vol": 0},
                                 expect_threshold=1)
    assert result["rc"] == 0
    assert result["evaluated"] == 1
    assert result["criteria_counts"]["threshold"] == 1
    assert result["criteria_counts"]["gate"] == 0
    assert 1 in result["untested"] and "gate" in result["untested"][1]


def test_analyze_rc1_lists_threshold_mismatch(tmp_path):
    run = _write_run(tmp_path, [_round(1)], baseline=_baseline())
    result = overlap.analyze_run(run, val_rows=[],
                                 expect_gate={"turn5": 0, "golden_cross_vol": 0},
                                 expect_threshold=0)
    assert result["rc"] == 1
    assert result["mismatched"]["threshold"] == ["aggregate"]


def test_analyze_rc2_when_rounds_missing(tmp_path):
    run = tmp_path / "empty"
    run.mkdir()
    result = overlap.analyze_run(run)
    assert result["rc"] == 2
    assert "rounds.jsonl" in "；".join(result["errors"])


@pytest.mark.skipif(not REAL_RUN.exists(), reason="真 run 不在本机")
def test_real_run_matches_q754_and_matrix():
    result = overlap.analyze_run(REAL_RUN, val_path=REAL_VAL)
    assert result["rc"] == 0, result["mismatched"]
    assert result["rounds_total"] == 49
    assert result["promoted"] == 14
    assert result["evaluated"] == 35
    assert result["gate_items"] == {"turn5": 33, "golden_cross_vol": 3}
    assert result["threshold_hit"] == 35
    crit = overlap.CRITERIA
    idx = {k: i for i, k in enumerate(crit)}
    assert result["matrix"][idx["gate"]][idx["threshold"]] == 35
    assert result["matrix"][idx["schema"]][idx["overall"]] == 7
    assert result["criteria_counts"]["no_baseline"] == 0
