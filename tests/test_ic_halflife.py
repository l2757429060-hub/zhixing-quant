"""tests/test_ic_halflife.py — q-413 因子 IC 半衰期的口径契约（合成面板，不读真实数据）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab import ic_halflife as ih  # noqa: E402
from research import ic_halflife_report as ih_report  # noqa: E402


def _close(n_days: int = 100, n_codes: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.01, (n_days, n_codes))
    prices = 10.0 * np.exp(np.cumsum(steps, axis=0))
    dates = pd.bdate_range("2025-07-01", periods=n_days)
    return pd.DataFrame(prices, index=dates, columns=[f"{i:06d}" for i in range(n_codes)])


def test_wide_matrix_pivots_without_duplicates():
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2025-07-01", "2025-07-01", "2025-07-02"]),
        "code": ["000001", "000002", "000001"],
        "factor": [1.0, 2.0, 3.0],
    })
    wide = ih.wide_matrix(panel, "factor")
    assert wide.loc[pd.Timestamp("2025-07-01"), "000002"] == 2.0
    assert wide.loc[pd.Timestamp("2025-07-02"), "000001"] == 3.0
    assert wide.index.is_monotonic_increasing


def test_forward_return_matches_manual_shift():
    close = _close(n_days=10, n_codes=5)
    fwd = ih.forward_return(close, 3)
    manual = close.iloc[3].values[0] / close.iloc[0].values[0] - 1.0
    assert fwd.iloc[0, 0] == pytest.approx(manual)
    assert fwd.iloc[-3:].isna().all().all()
    with pytest.raises(ValueError):
        ih.forward_return(close, 0)


def test_cross_ic_extremes_and_thin_cross_section():
    fac = pd.Series(np.arange(1.0, 41.0), index=[f"{i:06d}" for i in range(40)])
    assert ih.cross_ic(fac, fac) == pytest.approx(1.0)
    assert ih.cross_ic(fac, -fac) == pytest.approx(-1.0)
    thin = fac.iloc[:5]
    assert ih.cross_ic(thin, thin.iloc[:5]) is None


def test_ic_curve_recovers_perfect_h1_signal():
    close = _close(n_days=30, n_codes=40)
    fwd = {1: ih.forward_return(close, 1)}
    fac = fwd[1].rank(axis=1)
    curve = ih.ic_curve(fac, fwd, horizons=(1,))
    assert curve["by_h"]["1"]["mean"] == pytest.approx(1.0)
    assert curve["by_h"]["1"]["n_days"] == 29


def test_half_life_linear_interpolation_from_peak():
    by_h = {"1": {"mean": 0.01}, "5": {"mean": 0.02}, "20": {"mean": 0.015}, "60": {"mean": 0.008}}
    fit = ih.half_life_from_curve(by_h)
    assert fit["peak_h"] == 5 and fit["peak_ic"] == pytest.approx(0.02)
    assert fit["capped"] is False
    assert fit["half_life_days"] == pytest.approx(48.5714, abs=0.01)


def test_half_life_capped_when_never_crosses():
    by_h = {"1": {"mean": 0.05}, "5": {"mean": 0.06}, "20": {"mean": 0.055}, "120": {"mean": 0.04}}
    fit = ih.half_life_from_curve(by_h)
    assert fit["capped"] is True
    assert fit["reason"] == "no_cross_upto_max_h"
    assert fit["half_life_days"] == pytest.approx(120.0)


def test_half_life_rejects_nonpositive_peak():
    fit = ih.half_life_from_curve({"1": {"mean": -0.02}, "5": {"mean": -0.01}})
    assert fit["half_life_days"] is None
    assert fit["reason"] == "peak_nonpositive"


def test_monthly_series_steps_and_tails():
    close = _close(n_days=100, n_codes=40)
    fwd21 = ih.forward_return(close, 21)
    fac = close.rank(axis=1)
    series = ih.monthly_ic_series(fac, fwd21, step=21)
    assert [p["date"] for p in series] == [str(close.index[i].date()) for i in range(0, 100, 21)]
    assert series[-1]["ic"] is None and series[-2]["ic"] is not None   # 末段缺前瞻价
    assert series[0]["ic"] is not None


def test_ar1_recovers_exact_ratio():
    out = ih.ar1_persistence([1.0, 0.5, 0.25, 0.125])
    assert out["rho"] == pytest.approx(0.5, abs=1e-9)
    assert out["half_life_months"] == pytest.approx(1.0)
    assert out["reason"] == "ok"


def test_ar1_guards_few_points_and_no_persistence():
    assert ih.ar1_persistence([0.1, 0.2, None])["reason"] == "too_few"
    out = ih.ar1_persistence([0.3, -0.2, 0.1, -0.1])
    assert out["rho"] is not None and out["rho"] < 0
    assert out["half_life_months"] == 0.0


def test_ic_at_interpolates_and_clamps():
    by_h = {"1": {"mean": 0.001}, "5": {"mean": 0.002}, "21": {"mean": 0.0015}}
    assert ih.ic_at(by_h, 10) == pytest.approx(0.002 - 0.0005 * 5 / 16)
    assert ih.ic_at(by_h, 1) == pytest.approx(0.001)
    assert ih.ic_at(by_h, 63) == pytest.approx(0.0015)
    assert ih.ic_at({}, 10) is None


def test_retention_reads_curve_relative_to_peak():
    by_h = {"1": {"mean": 0.01}, "5": {"mean": 0.02}, "21": {"mean": 0.015},
            "63": {"mean": 0.008}, "120": {"mean": 0.005}}
    assert ih.retention(5, by_h) == pytest.approx(1.0)
    assert ih.retention(21, by_h) == pytest.approx(0.75)
    assert ih.retention(63, by_h) == pytest.approx(0.4)
    assert ih.retention(10, by_h) == pytest.approx(0.9219, abs=1e-4)
    assert ih.retention(21, {"1": {"mean": -0.01}}) is None


def test_cadence_ceiling_picks_largest_matching_tier():
    by_h = {"1": {"mean": 0.01}, "5": {"mean": 0.02}, "21": {"mean": 0.015},
            "63": {"mean": 0.008}, "120": {"mean": 0.005}}
    got = ih.cadence_ceiling(by_h)
    assert got["ceiling_days"] == 42 and got["matched"] == [5, 10, 21, 42]
    fast = ih.cadence_ceiling({"1": {"mean": 0.02}, "5": {"mean": 0.005}})
    assert fast["ceiling_days"] == 0 and fast["reason"] == "none_matched"
    assert ih.cadence_ceiling({"1": {"mean": -0.01}})["ceiling_days"] is None


CURVE = {"1": {"mean": 0.01}, "5": {"mean": 0.02}, "21": {"mean": 0.015},
         "63": {"mean": 0.008}, "120": {"mean": 0.005}}


def _row(name: str, hl: float | None, capped: bool = False) -> dict:
    return {"name": name,
            "curve": {"half_life_days": hl, "capped": capped, "peak_h": 5, "peak_ic": 0.02},
            "retention": {str(c): ih.retention(c, CURVE) for c in ih.CADENCES},
            "ceiling": ih.cadence_ceiling(CURVE),
            "ar1": {"rho": 0.2}, "monthly_ic": {"mean": 0.01}}


def test_summarize_counts_and_medians():
    rows = [_row("a", 10.0), _row("b", 21.0), _row("c", 30.0), _row("d", None, capped=True)]
    summ = ih_report.summarize(rows)
    assert summ["n_hl_resolved"] == 3 and summ["n_hl_capped"] == 1
    assert summ["half_life_days_median"] == pytest.approx(21.0)
    assert summ["n_shorter_than_month"] == 1
    assert summ["ceiling_days_median"] == pytest.approx(42.0)
    assert summ["retention_median"]["21"] == pytest.approx(0.75)
    assert summ["monthly_rho_median"] == pytest.approx(0.2)


def test_render_marks_unpromoted_and_lists_tiers():
    row = {"name": "synthetic", "n_dates": 100, "n_codes": 40, "ic": CURVE,
           "curve": ih.half_life_from_curve(CURVE),
           "monthly_ic": {"mean": 0.03, "pos_share": 0.6, "t_stat": 1.2, "n": 10, "series": []},
           "ar1": {"rho": 0.6, "se": 0.1, "n": 10, "half_life_months": 1.36, "reason": "ok"},
           "retention": {str(c): ih.retention(c, CURVE) for c in ih.CADENCES},
           "ceiling": ih.cadence_ceiling(CURVE)}
    payload = {"meta": {"window": ["2025-07-01", "2026-12-04"], "horizons": list(ih.HORIZONS),
                        "n_factors": 1},
               "factors": [row], "composite": dict(row), "summary": ih_report.summarize([row]),
               "promotion_allowed": False}
    text = ih_report.render(payload)
    assert "promotion_allowed=false" in text
    for c in ih.CADENCES:
        assert f"| {c} 日 |" in text
    json.dumps(payload, ensure_ascii=False)   # payload 可序列化
    assert "3.6" in text
