"""q-180 的闸门测试：逐日成本净值必须与既有实现逐位一致，判读规则不能被事后改写。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import impact_nonlinear as inl  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(n_codes: int = 6, n_days: int = 70, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-07-01", periods=n_days)
    rows = []
    for i, d in enumerate(dates):
        for k in range(n_codes):
            drift = 1.0 + 0.0004 * i + 0.002 * math.sin(i / 5.0 + k)
            rows.append({
                "date": d,
                "code": f"S{k:02d}",
                "factor": float(rng.normal() + 0.1 * k - 0.02 * i),
                "close": float(max(1.0, 10.0 * drift + rng.normal(scale=0.15))),
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mkt_panel() -> tuple[pd.DataFrame, hb.Market]:
    panel = _panel()
    return panel, hb.Market.from_panel(panel)


@pytest.mark.parametrize("cost_bp,period", [(0.0, 1), (16.0, 1), (27.2, 1), (16.0, 3), (0.0, 3)])
def test_nav_dynamic_matches_hold_band(mkt_panel, cost_bp: float, period: int) -> None:
    _, mkt = mkt_panel
    turns_a: list[float] = []
    turns_b: list[float] = []
    mine = inl.nav_dynamic(mkt, inl.fixed_cost(cost_bp), top_n=3, period=period, turns_out=turns_a)
    ref = hb.nav_with_band(mkt, top_n=3, unit_cost=cost_bp / 1e4, period=period, turns_out=turns_b)
    assert len(mine) == len(ref)
    assert np.max(np.abs(np.array(mine) - np.array(ref))) < inl.GATE_TOL
    assert np.max(np.abs(np.array(turns_a) - np.array(turns_b))) < inl.GATE_TOL


@pytest.mark.parametrize("cost_bp", [0.0, 16.0, 13.62])
def test_bench_dynamic_matches_buyhold(mkt_panel, cost_bp: float) -> None:
    panel, _ = mkt_panel
    mine = inl.bench_dynamic(panel, n_codes=6, cost_bp=inl.fixed_cost(cost_bp))
    ref = cc.buyhold_nav(panel, top_n=6, mode="buyhold", unit_cost=cost_bp / 1e4)
    assert len(mine) == len(ref)
    assert np.max(np.abs(np.array(mine) - np.array(ref))) < inl.GATE_TOL


def test_calibration_is_degenerate_at_measured_cost() -> None:
    calib = inl.calibrate_from_measured()
    assert calib["solvable"] is False
    assert calib["measured_bilateral_bp"] == pytest.approx(13.615, abs=1e-3)
    assert calib["fixed_commission_tick_bilateral_bp"] == pytest.approx(13.62, abs=1e-6)
    assert calib["impact_residual_bp"] < 0.1        # 余量≈0（四舍五入后为负）
    assert calib["k_bp_if_solvable"] == 0.0


def test_calibration_can_solve_when_residual_is_real() -> None:
    calib = inl.calibrate_from_measured(measured_single_bp=60.0)
    assert calib["solvable"] is True
    assert calib["impact_residual_bp"] == pytest.approx(30.0 - 13.62, abs=1e-6)


def test_beta_maps_event_size_to_target_participation() -> None:
    for beta, target in zip(inl.BETAS, (0.005, 0.010, 0.020)):
        assert inl.participation(1.9, beta) == pytest.approx(target, rel=0.02)


def test_sqrt_cost_applies_only_to_one_way_notional() -> None:
    beta = inl.BETAS[1]
    fn = inl.sqrt_cost(inl.K_BP, beta, inl.CURRENT_STAMP_BP)
    assert fn(0.0) == pytest.approx(inl.CURRENT_STAMP_BP, abs=1e-12)
    got = fn(1.0) - inl.CURRENT_STAMP_BP
    want = 0.5 * inl.K_BP * math.sqrt(0.5 * 1.0 * beta)
    assert got == pytest.approx(want, rel=1e-12)


def test_sqrt_cost_is_monotone_in_turn() -> None:
    fn = inl.sqrt_cost(inl.K_BP, inl.BETAS[0], inl.CURRENT_STAMP_BP)
    costs = [fn(t) for t in (0.05, 0.5, 0.95, 1.9, 3.0)]
    assert costs == sorted(costs)
    assert costs[0] > inl.CURRENT_STAMP_BP


def test_event_profile_excludes_build_day() -> None:
    prof = inl.event_profile([1.0, 0.0, 1.91, 0.0, 1.88])
    assert prof["build"] == 1.0
    assert prof["n_events"] == 2
    assert prof["median"] == pytest.approx((1.91 + 1.88) / 2, abs=1e-6)
    assert prof["max"] == pytest.approx(1.91, abs=1e-9)


KEYS_FOR_COMPARE = ("current13_6", "current18_6", "sqrt_p0.5%", "sqrt_p1%", "sqrt_p2%")


def _rows(period: int, q_median: float, m_median: float, drag_m: float, drag_q: float) -> list[dict]:
    """构造最小行集合：只填 compare 用到的字段。"""
    out = []
    for key in KEYS_FOR_COMPARE:
        drag = drag_m if period == 1 else drag_q
        out.append({
            "key": key, "period": period, "cost_drag_bp": drag,
            "events": {"n_events": 18 if period == 1 else 6, "median": m_median if period == 1 else q_median,
                       "max": m_median if period == 1 else q_median, "build": 1.0, "min": m_median, "total": 0.0},
        })
    return out


def test_compare_reads_same_size_as_no_penalty() -> None:
    calib = inl.calibrate_from_measured()
    rows_ref = {"p1": _rows(1, 0.0, 1.91, 400.0, 0.0), "p3": _rows(3, 1.90, 0.0, 0.0, 140.0)}
    rows_under = {"p1": _rows(1, 0.0, 1.88, 500.0, 0.0), "p3": _rows(3, 1.87, 0.0, 0.0, 160.0)}
    text = "\n".join(inl.compare(rows_under, rows_ref, calib))
    assert "同倍加价" in text or "同倍" in text
    assert "不被非线性吃掉" in text
    assert "promotion_allowed=false" in text


def test_compare_reads_large_quarter_as_penalty() -> None:
    calib = inl.calibrate_from_measured()
    rows_ref = {"p1": _rows(1, 0.0, 1.91, 400.0, 0.0), "p3": _rows(3, 5.70, 0.0, 0.0, 300.0)}
    rows_under = {"p1": _rows(1, 0.0, 1.88, 500.0, 0.0), "p3": _rows(3, 5.60, 0.0, 0.0, 380.0)}
    text = "\n".join(inl.compare(rows_under, rows_ref, calib))
    assert "被侵蚀" in text or "惩罚集中执行" in text


def test_compare_reports_degenerate_calibration() -> None:
    calib = inl.calibrate_from_measured()
    rows_ref = {"p1": _rows(1, 0.0, 1.91, 400.0, 0.0), "p3": _rows(3, 1.90, 0.0, 0.0, 140.0)}
    rows_under = {"p1": _rows(1, 0.0, 1.88, 500.0, 0.0), "p3": _rows(3, 1.87, 0.0, 0.0, 160.0)}
    text = "\n".join(inl.compare(rows_under, rows_ref, calib))
    assert "没有冲击的空间" in text


def test_cost_models_keys_unique_and_sensitivity_present() -> None:
    models = inl.cost_models()
    keys = [m["key"] for m in models]
    assert len(keys) == len(set(keys))
    assert {"gross", "assumed16", "current13_6", "current18_6"} <= set(keys)
    sens = [k for k in keys if k.startswith("sqrt_sens_")]
    assert len(sens) == 2
