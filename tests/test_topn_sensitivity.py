"""topn_sensitivity 的纯函数：拆解项闭合、抗单月剔月、年化窗口。"""
from __future__ import annotations

import pandas as pd
import pytest

from research import topn_sensitivity as ts


def _row(n: int, turn_year: float, gross: float, net: float) -> dict:
    return {"n": n, "turnover_per_year": turn_year,
            "alpha_gross_0bp": gross, "alpha_annual_16bp": net}


def test_decompose_splits_alpha_and_cost_and_closes():
    rows = [_row(30, 23.0, 0.06, 0.03), _row(50, 22.0, 0.10, 0.07)]
    d = ts.decompose(rows, 30)[0]
    assert d["alpha_part"] == pytest.approx(0.04)
    assert d["cost_part"] == pytest.approx(0.0016 * 1.0)
    assert d["delta_net_16bp"] == pytest.approx(d["alpha_part"] + d["cost_part"] + d["residual"], abs=1e-12)


def test_decompose_skips_baseline_row():
    rows = [_row(20, 24.0, 0.15, 0.12), _row(30, 23.0, 0.06, 0.03)]
    out = ts.decompose(rows, 30)
    assert [d["n"] for d in out] == [20]
    assert out[0]["alpha_part"] == pytest.approx(0.09)


def test_stability_drops_shared_best_month_for_every_n():
    rows = [
        {"n": 30, "_pairs": [("2026-01", 0.01), ("2026-02", 0.05), ("2026-03", -0.02)]},
        {"n": 50, "_pairs": [("2026-01", 0.02), ("2026-02", 0.05), ("2026-03", -0.01)]},
    ]
    s = ts.stability(rows)
    assert s["best_month"] == "2026-02"
    assert s["worst_month"] == "2026-03"
    # N=30 剔最好月后只剩 0.01 / -0.02 → 月均 -0.005、年化 -6%
    assert s["rows"][0]["alpha_ex_best"] == pytest.approx(-0.06)
    # N=50 剔最差月后只剩 0.02 / 0.05 → 月均 0.035、年化 +42%
    assert s["rows"][1]["alpha_ex_worst"] == pytest.approx(0.42)


def test_stability_median_and_positive_months():
    rows = [{"n": 30, "_pairs": [("2026-01", -0.02), ("2026-02", 0.01), ("2026-03", 0.05)]}]
    s = ts.stability(rows)["rows"][0]
    assert s["positive_months"] == 2
    assert s["median_monthly"] == pytest.approx(0.01)


def test_years_uses_calendar_span():
    dates = [pd.Timestamp("2025-07-01"), pd.Timestamp("2026-07-01")]
    assert ts.years(dates) == pytest.approx(365 / 365.25, rel=1e-6)
