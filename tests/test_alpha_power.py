"""alpha_power 的单测：月度聚合、超额对齐、t 值/样本需求、成本打平点。"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from scripts import alpha_power as ap
from scripts import combo_cohort as cc


def _dates(n: int, start: str = "2026-01-05") -> list[pd.Timestamp]:
    return [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(n)]


def test_month_end_keeps_last_value_of_month():
    dates = [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-30"),
             pd.Timestamp("2026-02-02"), pd.Timestamp("2026-02-27")]
    assert ap.month_end(dates, [1.0, 1.1, 1.2, 1.32]) == [("2026-01", 1.1), ("2026-02", 1.32)]


def test_monthly_returns_chain_on_month_ends():
    dates = [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-30"),
             pd.Timestamp("2026-02-27"), pd.Timestamp("2026-03-31")]
    out = ap.monthly_returns(dates, [1.0, 1.1, 1.21, 1.331])
    assert [k for k, _ in out] == ["2026-02", "2026-03"]
    assert out[0][1] == pytest.approx(0.1)
    assert out[1][1] == pytest.approx(0.1)


def test_month_end_length_mismatch_raises():
    with pytest.raises(ValueError):
        ap.month_end([pd.Timestamp("2026-01-05")], [1.0, 1.1])


def test_excess_only_keeps_common_months():
    combo = [("2026-01", 0.05), ("2026-02", 0.01)]
    bench = [("2026-02", 0.03), ("2026-03", 0.09)]
    assert ap.excess(combo, bench) == [("2026-02", pytest.approx(-0.02))]


def test_alpha_stats_basic_numbers():
    pairs = [("m1", 0.01), ("m2", 0.03), ("m3", 0.02), ("m4", 0.0)]
    s = ap.alpha_stats(pairs)
    assert s["n_months"] == 4
    assert s["mean_monthly"] == pytest.approx(0.015)
    assert s["alpha_annual"] == pytest.approx(0.18)
    assert s["t_stat"] > 0
    assert 0.0 < s["p_two_sided"] < 1.0
    assert s["hit_rate"] == pytest.approx(0.75)


def test_alpha_stats_too_few_months():
    assert ap.alpha_stats([("m1", 0.01)]) == {"n_months": 1}


def test_alpha_stats_zero_variance_has_no_t():
    s = ap.alpha_stats([("m1", 0.01), ("m2", 0.01)])
    assert s["t_stat"] is None or math.isnan(s["t_stat"]) or s["p_two_sided"] is None


def test_required_months_math():
    # 月均 1%、月波动 3% → ((1.96+0.84)*3/1)^2 = 70.56 → 71
    assert ap.required_months(0.01, 0.03) == 71
    assert ap.required_months(0.0, 0.03) is None
    assert ap.required_months(0.01, 0.0) is None


def test_breakeven_unit_cost():
    # 净超额 2.4%、年换手 24、当前成本 16bp → 毛 2.4%+3.84% = 6.24% → /24 = 26bp
    assert ap.breakeven_unit_cost(0.024, 24.0, current_cost=0.0016) == pytest.approx(0.0026)
    # 不带当前成本时退化为「净额全部被成本吃掉」的阈值
    assert ap.breakeven_unit_cost(0.024, 24.0) == pytest.approx(0.001)
    assert ap.breakeven_unit_cost(0.01, 0.0) is None
    assert ap.breakeven_unit_cost(-1.0, 24.0, current_cost=0.0016) is None


def test_buyhold_nav_records_one_turn_per_day():
    dates = _dates(3)
    rows = []
    for d in dates:
        rows.append((d, "A", 100.0, 1.0))
        rows.append((d, "B", 100.0, 0.5))
    panel = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    turns: list[float] = []
    nav = cc.buyhold_nav(panel, top_n=1, unit_cost=0.0, turns_out=turns)
    assert len(turns) == len(dates) == len(nav)
    assert turns[0] == pytest.approx(1.0)   # 首日建仓，换手 100%
    assert turns[1] == 0.0                  # 同月不调仓


def test_render_contains_sections():
    payload = {
        "meta": {"run_at": "x", "window": ["2025-07-01", "2026-12-04"], "top_n": 30, "n_codes": 300},
        "alpha": {"n_months": 17, "mean_monthly": 0.002, "alpha_annual": 0.024,
                  "std_monthly": 0.03, "t_stat": 0.28, "p_two_sided": 0.78,
                  "info_ratio": 0.23, "hit_rate": 0.53, "worst_month": -0.05,
                  "best_month": 0.07},
        "power": {"required_months": 200, "required_years": 16.67},
        "cost": {"turnover_sum": 24.0, "current_cost_bp": 16.0, "breakeven_bp": 10.0,
                 **ap.breakeven_fields(["2025-07-01", "2026-12-04"], 17)},
        "conclusion": ["方向为正、证据不足。"],
    }
    text = ap.render(payload)
    assert "超额收益有多少" in text
    assert "要跑多久" in text
    assert "成本打平点" in text
    assert "+2.40%" in text
    assert "方向为正、证据不足。" in text
    assert "deprecated" in text


# ---- q-744：打平点字段标注 deprecated 口径 ----

def test_breakeven_fields_has_convention_window_and_deprecated():
    f = ap.breakeven_fields(["2025-07-01", "2026-12-04"], 17)
    assert f["breakeven_convention"] == "bp_per_unit_two_sided_turnover_same_window"
    assert f["breakeven_window_years"] == pytest.approx(17 / 12, abs=1e-4)
    assert f["breakeven_deprecated"] is True
    assert "年化分子除窗口分母" in f["breakeven_deprecated_reason"]


def test_window_years_prefers_months_then_falls_back_to_dates():
    assert ap.window_years(None, 17) == 1.4167
    # 2025-07-01 → 2026-12-04：521 天 ≈ 1.426 年
    assert ap.window_years(["2025-07-01", "2026-12-04"], None) == pytest.approx(521 / 365.25, abs=1e-4)
    assert ap.window_years(None, None) is None
    assert ap.window_years(["2025-07-01"], None) is None


def test_breakeven_bp_guarded_half_year_gross_negative_is_null():
    # 半年档落盘数字：净超额 −0.5638%/年、窗口累计换手 4.557 → 旧口径虚托出 3.6bp
    assert ap.breakeven_bp_guarded(-0.005638, 4.557, 17) is None
    # 同基准毛超额确实是负的（−0.049%/年）
    assert ap.same_basis_gross(-0.005638, 4.557, 17) < 0
    assert ap.same_basis_gross(-0.005638, 4.557, 17) == pytest.approx(-0.0004913, abs=1e-6)


def test_breakeven_bp_guarded_keeps_monthly_and_quarterly_values():
    assert ap.breakeven_bp_guarded(0.032696, 33.4192, 17) == 25.8
    assert ap.breakeven_bp_guarded(0.057277, 10.4273, 17) == 70.9


def test_variant_row_carries_fields_and_window_years():
    row = ap.variant_row("半年", 6, 4.557, -0.005638, -0.055,
                         ["2025-07-01", "2026-12-04"], 17)
    assert row["period"] == 6
    assert row["breakeven_bp"] is None
    assert row["breakeven_convention"] == ap.BREAKEVEN_CONVENTION
    assert row["breakeven_window_years"] == 1.4167
    assert row["breakeven_deprecated"] is True
    assert row["turnover_sum"] == pytest.approx(4.557)

