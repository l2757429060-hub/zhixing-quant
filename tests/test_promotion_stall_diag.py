"""scripts/promotion_stall_diag.py 单测：判据分类、计数、rc 语义必须与账本一致。

覆盖：正常混合 run / 缺 score 键（rc=1）/ NaN / 全不晋升（双墙）/ 并发时间窗重叠 /
输入缺失（rc=2）/ 门禁按 expected 前缀与 output name 两路识别 / 报告渲染。
"""
from __future__ import annotations

import json

import pytest

from scripts import promotion_stall_diag as diag


GATE_TURN5 = diag.GATE_ITEMS[0]["prompt"]
GATE_CROSS = diag.GATE_ITEMS[1]["prompt"]


def _baseline(n=12):
    return {
        "schema_rate": 0.9375,
        "by_task": {"factor_expr": {"n": n, "schema_rate": 0.9167}, "kb_qa": {"n": 4}},
        "quality": {"n": n, "quality_mean": 0.8958},
        "eval_set": {"n": n + 4, "sha1": "x"},
    }


def _report(n=12, failures=None):
    return {
        "schema_rate": 0.9375,
        "by_task": {"factor_expr": {"n": n, "schema_rate": 0.9167}, "kb_qa": {"n": 4}},
        "quality": {"n": n, "quality_mean": 0.8958},
        "failures": failures or [],
        "eval_set": {"n": n + 4, "sha1": "x"},
    }


def _fail(name, prompt):
    return {"task": "factor_expr", "type": "schema", "errors": ["direction 必须是 -1 或 1"],
            "output": json.dumps({"name": name, "direction": 0}),
            "expected": prompt + "\n要求：在单只股票日线上能稳定求值。"}


def _row(no, score, base, *, promoted=False, best=-1.0, n=12,
         start="2026-12-05T11:00:00+08:00", elapsed=600):
    return {
        "round": no, "started_at": start, "elapsed_s": elapsed,
        "promoted": promoted, "best": best, "baseline_score": base,
        "quality": {"n": n, "quality_mean": 0.8958},
        "score": {"score": score, "schema": 0.9167, "quality": 0.8958, "overall": 0.9375},
        "eval": {"factor_schema_rate": 0.9167},
    }


def _reports(rows, failures_by_round=None):
    failures_by_round = failures_by_round or {}
    return {r["round"]: _report(failures=failures_by_round.get(r["round"]))
            for r in rows}


def test_gate_failures_match_by_expected_prefix_and_output_name():
    by_prefix = _report(failures=[_fail("whatever", GATE_TURN5)])
    by_name = _report(failures=[{"task": "factor_expr", "type": "json", "errors": None,
                                "output": json.dumps({"name": "golden_cross_vol"}),
                                "expected": "别的题"}])
    assert diag.gate_failed_items(by_prefix) == ["turn5"]
    assert diag.gate_failed_items(by_name) == ["golden_cross_vol"]
    assert diag.gate_failed_items(_report()) == []


def test_mixed_run_counts_gate_and_threshold_with_overlap():
    rows = [_row(1, 0.96, 0.90, promoted=True, best=0.96),
            _row(2, 0.9042, 0.9042, start="2026-12-05T11:20:00+08:00"),
            _row(3, 0.9042, 0.9042, start="2026-12-05T11:40:00+08:00"),
            _row(4, 0.5833, 0.9042, start="2026-12-05T12:00:00+08:00")]
    reports = _reports(rows, {2: [_fail("turn5", GATE_TURN5)],
                              3: [_fail("turn5", GATE_TURN5)]})
    res = diag.diagnose(rows, reports, _baseline(), 0.02)
    assert res["promoted"] == 1 and res["not_promoted"] == 3
    assert res["criterion_counts"]["gate"] == 2
    assert res["criterion_counts"]["threshold"] == 3
    assert res["criterion_counts"]["sample_insufficient"] == 0
    assert res["multi_blocker_rounds"] == 2 and res["single_blocker_rounds"] == 1
    assert res["primary_counts"] == {"gate": 2, "threshold": 1}
    assert res["rc"] == 0 and res["criterion_gap"] is False
    assert res["verdict"].startswith("阈值单墙")


def test_missing_score_key_is_criterion_gap_with_rc1():
    rows = [_row(1, 0.9042, 0.9042),
            {"round": 2, "started_at": "2026-12-05T11:20:00+08:00", "elapsed_s": 600,
             "promoted": False, "best": -1.0, "baseline_score": 0.9042,
             "score": {"schema": 0.9167, "quality": 0.8958, "overall": 0.9375}}]
    reports = _reports(rows)
    res = diag.diagnose(rows, reports, _baseline(), 0.02)
    missing = [p for p in res["per_round"] if p["round"] == 2][0]
    assert "score.score_missing" in missing["gaps"]
    assert res["criterion_gap"] is True and res["rc"] == 1


def test_nan_score_is_its_own_bucket_not_a_gap():
    rows = [_row(1, float("nan"), 0.9042)]
    res = diag.diagnose(rows, _reports(rows), _baseline(), 0.02)
    item = res["per_round"][0]
    assert "nan" in item["blockers"] and item["primary"] == "nan"
    assert res["criterion_counts"]["nan"] == 1
    assert res["criterion_gap"] is False and res["rc"] == 0


def test_all_not_promoted_is_double_wall_with_rc0():
    rows = [_row(i, 0.9042, 0.9042, start=f"2026-12-05T{11 + i}:00:00+08:00")
            for i in range(3)]
    reports = _reports(rows, {r["round"]: [_fail("turn5", GATE_TURN5)] for r in rows})
    res = diag.diagnose(rows, reports, _baseline(), 0.02)
    assert res["promoted"] == 0 and res["not_promoted"] == 3
    assert res["criterion_counts"]["gate"] == 3
    assert res["criterion_counts"]["threshold"] == 3
    assert res["multi_blocker_rounds"] == 3
    assert res["verdict"].startswith("双墙")
    assert res["rc"] == 0


def test_overlapping_windows_are_flagged_as_concurrency():
    rows = [_row(1, 0.9042, 0.9042, start="2026-12-05T11:00:00+08:00"),
            _row(2, 0.9042, 0.9042, start="2026-12-05T11:02:00+08:00"),
            _row(3, 0.9042, 0.9042, start="2026-12-05T11:20:00+08:00")]
    res = diag.diagnose(rows, _reports(rows), _baseline(), 0.02)
    assert res["criterion_counts"]["concurrency"] == 2
    assert [p["round"] for p in res["per_round"] if "concurrency" in p["blockers"]] == [1, 2]


def test_eval_report_written_outside_window_is_concurrency():
    from datetime import datetime
    rows = [_row(1, 0.9042, 0.9042, start="2026-12-05T11:00:00+08:00", elapsed=600)]
    mtimes = {1: datetime.fromisoformat("2026-12-05T13:00:00+08:00")}
    res = diag.diagnose(rows, _reports(rows), _baseline(), 0.02, mtimes)
    assert "concurrency" in res["per_round"][0]["blockers"]


def test_cli_rc2_when_input_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["promotion_stall_diag", "--run-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        diag.main()
    assert exc.value.code == 2


def test_render_markdown_contains_counts_and_chain():
    rows = [_row(1, 0.96, 0.90, promoted=True, best=0.96),
            _row(2, 0.9042, 0.9042, start="2026-12-05T11:20:00+08:00")]
    res = diag.diagnose(rows, _reports(rows, {2: [_fail("turn5", GATE_TURN5)]}), _baseline(), 0.02)
    md = diag.render_markdown(res, "run_test")
    assert "run_test" in md
    assert "| gate | 1 |" in md
    assert "record.best" in md and "记账症状" in md
