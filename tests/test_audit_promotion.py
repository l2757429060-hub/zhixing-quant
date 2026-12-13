"""scripts/audit_promotion.py 单测：审计口径必须和晋升时用的是同一套数字。

覆盖：score 重算与记录一致/不一致、旧口径轮次单列、按「当时基准」算落榜距离、
best 重置识别、单条修复反事实、三档结论分类、报告渲染。
"""
from __future__ import annotations

import json

from scripts import audit_promotion as ap
from qwen_tuning.self_train_loop import SelfTrainLoop


def _report(schema=0.9167, quality=0.8958, overall=0.9375, n=12, failures=None, items=None):
    return {
        "schema_rate": overall,
        "by_task": {"factor_expr": {"n": n, "schema_rate": schema}},
        "quality": {"n": n, "quality_mean": quality},
        "failures": failures or [],
        "quality_items": items or [],
    }


def _row(no, score=None, baseline=None, promoted=False, best=-1.0, weights=True):
    row = {"round": no, "promoted": promoted, "best": best, "weights_md5_changed": weights}
    if score is not None:
        row["score"] = {"score": score, "schema": 0.9167, "quality": 0.8958, "overall": 0.9375}
        row["baseline_score"] = baseline
    return row


def test_score_of_delegates_to_the_same_implementation():
    report = _report()
    assert ap.score_of(report) == SelfTrainLoop.score_of(report)
    assert ap.score_of(None)["score"] == 0.0


def test_load_rounds_keeps_blank_lines_out_and_reports_bad_json(tmp_path):
    path = tmp_path / "rounds.jsonl"
    path.write_text('{"round": 1}\n\nnot json\n{"round": 2}\n', encoding="utf-8")
    rows, errors = ap.load_rounds(tmp_path)
    assert [r["round"] for r in rows] == [1, 2]
    assert len(errors) == 1 and "rounds.jsonl:3" in errors[0]


def test_recompute_matches_recorded_score(tmp_path):
    rows = [_row(1, 0.9042, 0.9042), _row(2, 0.9042, 0.9042)]
    reports = {1: _report(), 2: _report()}
    res = ap.audit(rows, _report(), reports, 0.02)
    assert res["recompute"] == {"checked": 2, "mismatch": 0, "mismatch_rounds": []}
    assert all(p["match"] is True for p in res["per_round"])


def test_recompute_flags_tampered_eval_file(tmp_path):
    rows = [_row(1, 0.9042, 0.9042)]
    reports = {1: _report(schema=0.5, quality=0.5)}
    res = ap.audit(rows, _report(), reports, 0.02)
    assert res["recompute"]["mismatch"] == 1
    assert res["recompute"]["mismatch_rounds"] == [1]


def test_legacy_rounds_are_listed_separately_not_in_distribution():
    rows = [_row(1, best=1.0, promoted=True), _row(2, best=1.0, promoted=True), _row(3, 0.9042, 0.9042)]
    reports = {1: _report(schema=1.0, quality=0.0, overall=1.0), 3: _report()}
    res = ap.audit(rows, _report(), reports, 0.02)
    assert res["legacy"]["n"] == 2
    assert res["legacy"]["rounds"] == [1, 2]
    assert res["scored"] == 1
    assert res["legacy"]["recomputed_values"] == [0.4]


def test_distance_uses_baseline_at_the_time_of_the_round():
    rows = [_row(1, 0.9042, 0.9042), _row(2, 0.5833, 0.9042), _row(3, 0.8383, 0.8383)]
    reports = {3: _report(schema=0.8333, quality=0.8417, overall=0.8125)}
    res = ap.audit(rows, _report(), reports, 0.02)
    dist = res["dist"]
    assert dist["max_gain"] == 0.0
    assert dist["min_gain_observed"] == -0.3209
    assert dist["min_gap"] == 0.02
    assert dist["max_gap"] == 0.3409
    assert (dist["at_baseline"], dist["below_baseline"], dist["above_baseline"]) == (2, 1, 0)


def test_best_reset_is_detected():
    rows = [_row(1, best=1.0, promoted=True), _row(2, best=-1.0)]
    res = ap.audit(rows, _report(), {}, 0.02)
    assert res["best"]["resets"] == [{"from": 1.0, "to": -1.0, "at_round": 2}]
    assert res["best"]["max_recorded"] == 1.0
    assert res["best"]["current"] == -1.0


def test_single_fix_delta_counts_schema_and_quality_gain():
    failures = [{"task": "factor_expr", "errors": ["direction 必须是 -1 或 1"],
                 "output": json.dumps({"name": "turn5", "direction": 0})}]
    items = [{"name": "turn5", "quality": 0.35}]
    report = _report(failures=failures, items=items)
    fix = ap.single_fix_delta(report, ap.score_of(_report()))
    assert fix["item"] == "turn5"
    assert fix["score"] == 0.9042
    assert fix["score_if_fixed"] == 0.97
    assert fix["delta"] == 0.0658


def test_single_fix_delta_is_none_without_factor_failure():
    kb_only = [{"task": "kb_qa", "errors": ["缺字段"]}]
    assert ap.single_fix_delta(_report(failures=kb_only), ap.score_of(_report())) is None


def test_classify_both_when_bookkeeping_and_model_both_stall():
    rows = [_row(1, best=1.0, promoted=True), _row(2, best=-1.0, score=0.9042, baseline=0.9042)]
    failures = [{"task": "factor_expr", "errors": ["direction 必须是 -1 或 1"],
                 "output": json.dumps({"name": "turn5", "direction": 0})}]
    reports = {2: _report(failures=failures, items=[{"name": "turn5", "quality": 0.35}])}
    res = ap.audit(rows, _report(), reports, 0.02)
    verdict = ap.classify(res)
    assert verdict["verdict"] == "两者"
    assert verdict["threshold_reachable"] is True


def test_classify_model_only_when_judge_is_clean():
    rows = [_row(i, 0.9042, 0.9042, best=-1.0) for i in range(1, 4)]
    reports = {i: _report() for i in range(1, 4)}
    res = ap.audit(rows, _report(), reports, 0.02)
    res["best"]["resets"] = []
    res["blockers"] = {"turn5｜direction 必须是 -1 或 1": 3}
    res["top_blocker"] = "turn5｜direction 必须是 -1 或 1"
    res["single_fix"] = None
    assert ap.classify(res)["verdict"] == "模型问题"


def test_render_markdown_reports_numbers_and_repro_command():
    rows = [_row(1, 0.9042, 0.9042), _row(2, best=1.0, promoted=True)]
    res = ap.audit(rows, _report(), {1: _report()}, 0.02)
    md = ap.render_markdown(res, "run_20261205_0848")
    assert "score = 0.4" in md
    assert "run_20261205_0848" in md
    assert "0.0200" in md or "0.02" in md
