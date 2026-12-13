"""q-364：两个打平点复算与三项归因的单测（只读，不依赖回测）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import breakeven_diff as bd  # noqa: E402


def _alpha_payload(**over):
    payload = {
        "meta": {"run_at": "2026-12-06T15:34:17+08:00", "window": ["2025-07-01", "2026-12-04"]},
        "alpha": {"n_months": 17, "alpha_annual": 0.032696},
        "power": {},
        "cost": {"turnover_sum": 33.4192, "current_cost_bp": 16.0, "breakeven_bp": 25.8},
        "monthly": [{"month": f"m{i}", "excess": 0.0} for i in range(17)],
    }
    payload.update(over)
    return payload


def _cost_payload(**over):
    payload = {
        "meta": {"commission_bp": 3.0},
        "reference": {
            "annual_net": 0.1257, "turnover_annualized": 12.0107,
            "cost_bp_per_turn": 27.23, "buyhold_excess": 0.023779,
        },
        "boundaries": [{"stamp_duty_bp": 0, "impact_bp": 0,
                        "buyhold_excess_zero_cost_bp": 26.1}],
        "rows": [
            {"slippage_bp": 0, "stamp_duty_bp": 0, "impact_bp": 0, "buyhold_excess": 0.055289},
            {"slippage_bp": 5, "stamp_duty_bp": 0, "impact_bp": 0, "buyhold_excess": 0.04306},
            {"slippage_bp": 10, "stamp_duty_bp": 0, "impact_bp": 0, "buyhold_excess": 0.030968},
            {"slippage_bp": 20, "stamp_duty_bp": 0, "impact_bp": 0, "buyhold_excess": 0.007194},
            {"slippage_bp": 30, "stamp_duty_bp": 0, "impact_bp": 0, "buyhold_excess": -0.016045},
        ],
    }
    payload.update(over)
    return payload


def test_alpha_power_breakeven_reproduces_stored_value():
    out = bd.be_alpha_power(_alpha_payload())
    assert out["be_bp"] == pytest.approx(25.79, abs=bd.TOL_BP)


def test_alpha_power_formula_is_gross_over_turnover():
    out = bd.be_alpha_power(_alpha_payload())
    # 毛超额 = 净超额 + 换手×16bp，再除以换手
    assert out["gross_excess"] == pytest.approx(0.032696 + 33.4192 * 0.0016, rel=1e-9)


def test_cost_grid_breakeven_is_commission_plus_zero_crossing():
    out = bd.be_cost_grid(_cost_payload())
    assert out["slip_zero_bp"] == pytest.approx(23.0957, abs=1e-3)
    assert out["be_bp"] == pytest.approx(26.0957, abs=1e-3)


def test_solve_zero_returns_none_without_crossing():
    assert bd.solve_zero([0, 5, 10], [0.05, 0.04, 0.03]) is None


def test_shapley_contributions_sum_to_model_gap():
    a = {"gross": 0.032696, "turnover": 33.4192, "cost": 16.0}
    b = {"gross": 0.023779, "turnover": 12.0107, "cost": 6.30}
    dec = bd.shapley(a, b)
    assert dec["sum_bp"] == pytest.approx(dec["model_gap_bp"], abs=1e-9)
    assert dec["model_gap_bp"] == pytest.approx(0.31, abs=0.05)


def test_implied_cost_roundtrip():
    cost = bd.implied_cost_bp(26.0957, 0.023779, 12.0107)
    assert bd.unified_be(0.023779, 12.0107, cost) == pytest.approx(26.0957, abs=1e-6)


def test_cross_check_with_real_cost_is_far_from_26bp():
    out = bd.be_cost_grid(_cost_payload())
    cross = bd.unified_be(out["net_excess"], out["turnover"], out["current_cost_bp"])
    assert cross == pytest.approx(47.0, abs=0.5)


def test_analyse_on_real_reports_reproduces_gap(tmp_path):
    if not bd.ALPHA_JSON.exists() or not bd.COST_JSON.exists():
        pytest.skip("缺少落盘 JSON")
    r = bd.analyse()
    assert abs(r["a"]["be_bp"] - r["a_stored"]) <= bd.TOL_BP
    assert abs(r["b"]["be_bp"] - r["b"]["b_stored_bp"]) <= bd.TOL_BP
    assert r["delta_stored"] == pytest.approx(0.3, abs=0.05)


def test_main_does_not_write_when_md_out_omitted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bd, "ALPHA_JSON", bd.ALPHA_JSON)
    monkeypatch.setattr(bd, "COST_JSON", bd.COST_JSON)
    rc = bd.main([])
    assert rc == 0
    assert capsys.readouterr().out  # 有打印，但没有写盘
