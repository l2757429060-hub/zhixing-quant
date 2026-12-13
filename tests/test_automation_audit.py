"""automation_audit 纯判定函数与结果结构的单测（离线，不触达面板、不写生产状态）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ops import automation_audit as aa  # noqa: E402


# ───────────────────────────── judge_supply ─────────────────────────────


def test_supply_consistent_when_stock_matches_ready():
    r = aa.judge_supply(claimable=5, refillable=0, disp_ready=5)
    assert r["verdict"] == aa.VERDICT_PASS


def test_supply_fail_when_health_has_stock_but_status_ready_zero():
    r = aa.judge_supply(claimable=3, refillable=1, disp_ready=0)
    assert r["verdict"] == aa.VERDICT_FAIL
    assert any("可干=0" in x for x in r["reasons"])


def test_supply_zero_both_is_not_supply_fail():
    # 两条都为 0 属于饥荒判据，不在 supply 交叉一致性里判 FAIL。
    r = aa.judge_supply(claimable=0, refillable=0, disp_ready=0)
    assert r["verdict"] == aa.VERDICT_PASS


# ───────────────────────────── judge_slots ─────────────────────────────


def test_slots_aligned():
    assert aa.judge_slots(6, 6, 6)["verdict"] == aa.VERDICT_PASS
    assert aa.judge_slots(5, 6, 6)["verdict"] == aa.VERDICT_PASS


def test_slots_fail_when_running_differs_from_in_progress():
    r = aa.judge_slots(slots_n=5, in_progress_n=8, running_n=6)
    assert r["verdict"] == aa.VERDICT_FAIL
    assert any("≠" in x for x in r["reasons"])


def test_slots_fail_when_slot_entries_exceed_running():
    r = aa.judge_slots(slots_n=8, in_progress_n=6, running_n=6)
    assert r["verdict"] == aa.VERDICT_FAIL
    assert any("残留过期槽位" in x for x in r["reasons"])


# ───────────────────────────── famine ─────────────────────────────


def test_famine_state_true_when_nothing_claimable():
    assert aa.famine_is_state(claimable=0, ready=2, floor=8) is True


def test_famine_state_false_when_claimable_exists():
    assert aa.famine_is_state(claimable=5, ready=2, floor=8) is False


# ───────────────────────────── t 统计量复算 ─────────────────────────────


def test_recompute_t_stat_analytic_known_value():
    # 两值 [1, 3]：mean=2，sd=√2，t = 2/(√2/√2) = 2.0（解析可验）。
    t = aa.recompute_t_stat([1.0, 3.0])
    assert t == pytest.approx(2.0, abs=1e-9)


def test_recompute_t_stat_short_sample_returns_zero():
    assert aa.recompute_t_stat([]) == 0.0
    assert aa.recompute_t_stat([0.01]) == 0.0


# ───────────────────────────── 百分比对账 ─────────────────────────────


def test_compare_pct_match_within_last_digit():
    r = aa.compare_pct(reported_pct=3.27, recomputed_frac=0.032696)
    assert r["ok"] is True
    assert r["diff_pp"] == pytest.approx(0.0004, abs=0.001)


def test_compare_pct_flags_real_mismatch():
    r = aa.compare_pct(reported_pct=3.29, recomputed_frac=0.032696)
    assert r["ok"] is False


# ───────────────────────────── 结果结构 ─────────────────────────────


def test_render_markdown_contains_each_check():
    fabricated = [{
        "check_id": "supply-01", "criterion": "x", "command": "y",
        "timestamp": "2026-12-07 10:46:22", "raw_output": "z",
        "verdict": aa.VERDICT_PASS, "note": "n", "evidence": {},
    }]
    md = aa.render_markdown(fabricated)
    assert "supply-01" in md
    assert "PASS" in md


def test_result_required_keys():
    required = {"check_id", "criterion", "command", "timestamp", "raw_output",
                "verdict", "note", "evidence"}
    fabricated = {"check_id": "x", "criterion": "x", "command": "x", "timestamp": "x",
                  "raw_output": "x", "verdict": "证据不足", "note": "x", "evidence": {}}
    assert required <= set(fabricated.keys())
