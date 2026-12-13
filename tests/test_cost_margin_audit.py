"""q-318 的口径守门：边际计算、缺档降级、数字直传（16bp 列与 json 差 ≤1e-6）。

不跑回测，全部用合成 payload 验证机制；末尾一条读真实 json，只核对
「表里的数=json 的数」这一条合同（源数据重跑后自动跟着变，不需要改这个文件）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import cost_margin_audit as cm  # noqa: E402


def _row(top_n: int, period: int, be: float | None, net13: float = 0.03,
         net16: float = 0.025, t16: float = 0.5, turn: float = 33.0,
         traded: int = 18) -> dict:
    return {
        "top_n": top_n, "period_months": period,
        "turnover_sum": turn, "turnover_per_year": round(turn / 1.4, 3),
        "alpha_gross_0bp": 0.07, "alpha_annual_16bp": net16, "t_stat_16bp": t16,
        "net_alpha_annual_13_6bp": net13, "breakeven_bp": be,
        "breakeven_zero_cost_bp": None if be is None else be - 6.0,
        "net_alpha_annual_27_2bp": 0.001, "t_stat_13_6bp": 0.6,
        "rebalance_scheduled": traded, "rebalance_traded": traded, "cells": [],
    }


def _fid_row(period: int, ref: float | None, commission: float = 6.99,
             stamp: float = 11.25, slippage: float = 22.29,
             turnover: float | None = 33.4192) -> dict:
    return {"period_months": period, "reference_bp": ref,
            "reference_components": {"commission": commission, "stamp": stamp,
                                     "slippage": slippage},
            "gross": {"turnover_sum": turnover}, "reference_capital": 1_000_000}


def _fid_payload(rows: list[dict]) -> dict:
    return {"meta": {"run_at": "2026-12-07T00:56:02+08:00"}, "rows": rows}


def _payload(rows: list[dict]) -> dict:
    return {"meta": {"run_at": "2026-12-07T02:57:27+08:00", "window": ["2025-07-01", "2026-12-04"],
                     "n_codes": 300, "top_ns": [20, 30], "periods": [1, 3],
                     "promotion_allowed": False},
            "rows": rows, "conclusion": []}


def test_margin_bp_subtracts_literal_cost():
    assert cm.margin_bp(51.2, 13.615) == 37.585
    assert cm.margin_bp(15.9, cm.BASELINE_BP) == -0.1
    assert cm.margin_bp(25.8, 13.615) == 12.185
    # 浮点往返不回到字面量，靠 round 到 3 位收敛
    assert cm.margin_bp(70.9, 13.615) == round(70.9 - 13.615, 3)


def test_margin_bp_degrades_on_missing_values():
    assert cm.margin_bp(None, 13.615) is None
    assert cm.margin_bp(float("nan"), 13.615) is None
    assert cm.margin_bp(float("inf"), 13.615) is None
    assert cm.margin_bp("bad", 13.615) is None


def test_margin_row_headroom_and_missing_flag():
    t = cm.margin_row(_row(20, 1, 51.2, net13=0.12664, net16=0.12122, t16=0.978, turn=34.4663))
    assert t["label"] == "N=20/月度"
    assert t["margin_current_bp"] == 37.585
    assert t["margin_base_bp"] == 35.2
    assert t["headroom_pct"] == 276.1
    assert t["missing"] is False
    # 数字原样带过来，不做任何换算
    assert t["net_16bp"] == 0.12122
    assert t["net_13_6bp"] == 0.12664
    assert t["breakeven_bp"] == 51.2

    miss = cm.margin_row(_row(20, 3, None))
    assert miss["missing"] is True
    assert miss["margin_current_bp"] is None
    assert miss["margin_base_bp"] is None
    assert miss["headroom_pct"] is None


def test_margin_table_keeps_source_order_and_flags_gaps():
    rows = [_row(20, 1, 51.2), _row(20, 3, None), _row(30, 1, 25.8)]
    table = cm.margin_table(rows)
    assert [t["label"] for t in table] == ["N=20/月度", "N=20/季度", "N=30/月度"]
    assert [t["missing"] for t in table] == [False, True, False]
    # 缺档不参与最薄/负边际统计
    assert cm.thinnest(table)["label"] == "N=30/月度"


def test_negative_labels_split_by_cost_path():
    table = cm.margin_table([_row(20, 1, 51.2), _row(20, 3, 15.9), _row(30, 1, 13.0)])
    assert cm.negative_labels(table, "margin_current_bp") == ["N=30/月度"]
    assert cm.negative_labels(table, "margin_base_bp") == ["N=20/季度", "N=30/月度"]
    assert cm.negative_labels(cm.margin_table([_row(20, 1, 51.2)]), "margin_current_bp") == []


def test_verify_copy_passes_exact_copy_and_catches_drift():
    rows = [_row(30, 1, 25.8, net13=0.0379, net16=0.032696, t16=0.309, turn=33.4192)]
    table = cm.margin_table(rows)
    ok = cm.verify_copy(rows, table)
    assert ok["ok"] is True
    assert ok["max_diff"] == 0.0
    assert ok["checked"] == 4

    tampered = [dict(t) for t in table]
    tampered[0]["net_16bp"] = 0.032696 + 1e-4          # 1e-4 > 1e-6
    bad = cm.verify_copy(rows, tampered)
    assert bad["ok"] is False
    assert bad["mismatches"][0]["field"] == "alpha_annual_16bp"

    # 容差内的浮点噪声不算篡改
    near = [dict(t) for t in table]
    near[0]["net_16bp"] = 0.032696 + 5e-7
    assert cm.verify_copy(rows, near)["ok"] is True


def test_render_contains_all_rows_and_named_negatives():
    rows = [_row(20, 1, 51.2), _row(20, 3, 15.9), _row(30, 1, None)]
    payload = _payload(rows)
    table = cm.margin_table(rows)
    text = cm.render(payload, table, cm.verify_copy(rows, table), now="2026-12-07T08:10:00+08:00")
    for label in ("N=20/月度", "N=20/季度", "N=30/月度"):
        assert label in text
    assert "缺档" in text
    assert "N=20/季度" in text.split("## 负边际点名")[1].split("##")[0]
    assert "16bp" in text and "13.615bp" in text
    assert "promotion_allowed=false" in text


@pytest.mark.skipif(not cm.SOURCE_JSON.exists(), reason="网格 json 未落盘")
def test_real_grid_is_eight_rows_and_copied_verbatim():
    payload = cm.load_source()
    rows = payload["rows"]
    assert len(rows) == 8
    table = cm.margin_table(rows)
    check = cm.verify_copy(rows, table)
    assert check["ok"] is True
    assert check["max_diff"] <= 1e-6
    assert check["checked"] == 32
    assert all(math.isfinite(t["margin_current_bp"]) for t in table)
    # 现状口径 8 档全为正；16bp 口径只有最薄的 N=20/季度 翻负
    assert cm.negative_labels(table, "margin_current_bp") == []
    assert cm.negative_labels(table, "margin_base_bp") == ["N=20/季度"]


# ———————————————————— q-326：真实费率 / 2 tick 压力档 ————————————————————

def test_real_unit_bp_halves_round_quote():
    # cost_fidelity 的「一轮买卖」= 2 个双侧单位，所以 per-unit 恰好是一半
    assert cm.real_unit_bp(40.52) == 20.26
    assert cm.real_unit_bp(44.90) == 22.45
    assert cm.real_unit_bp(None) is None
    assert cm.real_unit_bp(float("nan")) is None
    assert cm.real_unit_bp("bad") is None
    assert cm.real_unit_bp(40.52, round_units=0) is None
    # 与 13.615 的差就是旧口径漏掉的真实费用
    assert round(cm.real_unit_bp(44.90) - cm.CURRENT_BP, 3) == 8.835


def test_avg_round_turnover_and_degrades():
    row = _row(30, 1, 25.8, turn=33.4192, traded=18)
    assert round(cm.avg_round_turnover(row), 4) == 1.8566
    assert cm.avg_round_turnover({"turnover_sum": None, "rebalance_traded": 18}) is None
    assert cm.avg_round_turnover({"turnover_sum": 33.0, "rebalance_traded": 0}) is None
    assert cm.avg_round_turnover({"turnover_sum": 33.0}) is None


def test_stress_row_real_and_two_tick_margins():
    row = _row(30, 1, 25.8, turn=33.4192, traded=18)
    t = cm.stress_row(row, _fid_row(1, 40.52))
    assert t["real_unit_bp"] == 20.26
    assert t["margin_real_bp"] == 5.54            # 25.8 − 20.26
    assert t["two_tick_bp"] == 24.23
    assert t["margin_two_tick_bp"] == 1.57        # 25.8 − 24.23
    assert t["tick_headroom"] == 1.15             # (25.8−13.615)/10.615
    assert t["full_extra_ticks"] == 1
    assert t["round_cost_real_bp"] == 37.615      # 20.26 × 1.8566
    assert t["reconcile_diff_bp"] == 0.0
    assert t["missing_fidelity"] is False


def test_stress_row_degrades_without_fidelity_or_breakeven():
    row = _row(20, 3, 15.9, turn=10.5582, traded=6)
    t = cm.stress_row(row, None)
    assert t["real_unit_bp"] is None
    assert t["margin_real_bp"] is None
    assert t["missing_fidelity"] is True
    # 2 tick 不需要真实费率，仍然给边际
    assert t["margin_two_tick_bp"] == -8.33
    assert t["tick_headroom"] == 0.22 and t["full_extra_ticks"] == 0

    miss = cm.stress_row(_row(20, 3, None), _fid_row(3, 44.9))
    assert miss["missing"] is True
    assert miss["margin_real_bp"] is None
    assert miss["margin_two_tick_bp"] is None
    assert miss["tick_headroom"] is None and miss["full_extra_ticks"] is None


def test_verify_fidelity_round_trip_and_drift():
    rows = [_row(30, 1, 25.8, turn=33.4192, traded=18),
            _row(30, 3, 70.9, turn=10.4273, traded=6)]
    fid_map = cm.fidelity_by_period(_fid_payload(
        [_fid_row(1, 40.52, turnover=33.4192), _fid_row(3, 44.9, turnover=10.4273)]))
    table = cm.stress_table(rows, fid_map)
    ok = cm.verify_fidelity(rows, table, fid_map)
    assert ok["ok"] is True
    assert ok["checked"] == 2 and ok["max_diff"] == 0.0
    assert ok["turnover_max_diff"] == 0.0

    tampered = [dict(t) for t in table]
    tampered[0]["real_unit_bp"] = 20.26 + 0.03    # 回折差 0.06 > 0.05
    bad = cm.verify_fidelity(rows, tampered, fid_map)
    assert bad["ok"] is False
    assert bad["mismatches"][0]["field"] == "reference_bp"

    # 容差内的舍入差不算篡改：20.265×2=40.53，与 40.52 差 0.01
    near = [dict(t) for t in table]
    near[0]["real_unit_bp"] = 20.265
    assert cm.verify_fidelity(rows, near, fid_map)["ok"] is True

    # 缺一个期间：不算篡改，但要列出来
    partial = cm.verify_fidelity(rows, table, cm.fidelity_by_period(_fid_payload([_fid_row(1, 40.52)])))
    assert partial["checked"] == 1
    assert partial["missing_periods"] == ["N=30/季度"]


def test_render_stress_names_negatives_and_sources():
    rows = [_row(30, 1, 25.8, turn=33.4192, traded=18),
            _row(20, 3, 15.9, turn=10.5582, traded=6)]
    fid_payload = _fid_payload([_fid_row(1, 40.52, turnover=33.4192),
                                _fid_row(3, 44.9, turnover=10.4273)])
    fid_map = cm.fidelity_by_period(fid_payload)
    table = cm.stress_table(rows, fid_map)
    check = cm.verify_fidelity(rows, table, fid_map)
    text = cm.render_stress(_payload(rows), fid_payload, table, check,
                            cm.verify_copy(rows, table), now="2026-12-07T08:20:00+08:00")
    assert "真实费率" in text and "2 tick" in text
    assert "24.23" in text and "10.615" in text
    assert "N=20/季度" in text.split("## 翻负点名")[1].split("##")[0]
    assert "promotion_allowed=false" in text
    assert "20.260" in text and "22.450" in text


@pytest.mark.skipif(not (cm.SOURCE_JSON.exists() and cm.FIDELITY_JSON.exists()),
                    reason="网格或成本保真 json 未落盘")
def test_real_stress_report_matches_both_sources():
    topn_payload = cm.load_source()
    fid_payload = cm.load_fidelity()
    rows = topn_payload["rows"]
    fid_map = cm.fidelity_by_period(fid_payload)
    table = cm.stress_table(rows, fid_map)
    check = cm.verify_fidelity(rows, table, fid_map)
    assert check["ok"] is True
    assert check["checked"] == 8
    assert check["max_diff"] <= 0.05
    assert check["turnover_max_diff"] <= 1e-4
    assert check["missing_periods"] == []

    by_label = {t["label"]: t for t in table}
    assert by_label["N=30/月度"]["real_unit_bp"] == 20.26
    assert by_label["N=30/季度"]["real_unit_bp"] == 22.45
    assert by_label["N=30/月度"]["margin_real_bp"] == 5.54
    assert by_label["N=20/季度"]["margin_real_bp"] == -6.55
    assert by_label["N=30/月度"]["margin_two_tick_bp"] == 1.57
    # 真实费率与 2 tick 下都只有最薄的 N=20/季度 翻负；8 档现状全正
    real_neg = [t["label"] for t in table if (t.get("margin_real_bp") or 0) < 0]
    two_neg = [t["label"] for t in table if (t.get("margin_two_tick_bp") or 0) < 0]
    assert real_neg == ["N=20/季度"] and two_neg == ["N=20/季度"]
    assert cm.negative_labels(table, "margin_current_bp") == []
    assert by_label["N=20/季度"]["full_extra_ticks"] == 0
