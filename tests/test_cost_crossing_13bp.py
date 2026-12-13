"""q-268/b-219 单测：反超点重算的纯函数与验收恒等式判定。

不跑真实面板（那要 1~2 分钟、依赖 data/），只喂合成 cells，钉住四类行为：

1. 池化是「按月份等权、同月重复直接抛错」；
2. 16bp 锚点容差是 1e-6，5e-7 过、2e-6 不过；
3. b-219 的换手恒等式在合成数据上判 FAIL，替代的斜率恒等式判 PASS；
4. 反超点两条腿（拟合零点 + 数值首次转正）给的是同一个数。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_crossing_13bp as cc  # noqa: E402


def _months(start_year: int, start_month: int, n: int) -> list[str]:
    out = []
    y, m = start_year, start_month
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def _cell(months: list[str], monthly_alpha: float, quarterly_alpha: float,
          turn_monthly: float = 30.0, turn_quarterly: float = 10.0) -> dict:
    return {
        cc.MONTHLY: {
            "alpha_annual": monthly_alpha,
            "turnover": turn_monthly,
            "detail": [{"month": m, "excess": monthly_alpha / len(months)} for m in months],
        },
        cc.QUARTERLY: {
            "alpha_annual": quarterly_alpha,
            "turnover": turn_quarterly,
            "detail": [{"month": m, "excess": quarterly_alpha / len(months)} for m in months],
        },
    }


def _synthetic_cells() -> dict:
    """两窗各 12 个月；月度 alpha = 0.10 − 0.0010c，季度 = 0.10 − 0.0005c。"""
    a = _months(2024, 7, 12)
    b = _months(2025, 7, 12)
    cells = {"independent": {}, "reference": {}}
    for cost in (0.0, 16.0, 13.615, 27.2):
        monthly = 0.10 - 0.0010 * cost
        quarterly = 0.10 - 0.0005 * cost
        cells["independent"][f"{cost:g}"] = _cell(a, monthly, quarterly)
        cells["reference"][f"{cost:g}"] = _cell(b, monthly, quarterly)
    return cells


def test_window_diff_is_quarterly_minus_monthly():
    cells = _synthetic_cells()
    assert cc.window_diff(cells, "reference", 16.0) == pytest.approx(0.008)
    assert cc.window_diff(cells, "independent", 0.0) == pytest.approx(0.0)


def test_pooled_diff_equal_weight_across_windows():
    cells = _synthetic_cells()
    # 两窗同分布 → 池化等于单窗差值（24 个月等权，均值不变）
    assert cc.pooled_diff(cells, 16.0) == pytest.approx(0.008)
    assert cc.pooled_diff(cells, 27.2) == pytest.approx(0.0005 * 27.2)


def test_pooled_rows_duplicate_month_raises():
    cells = _synthetic_cells()
    dup = cells["independent"]["16"][cc.MONTHLY]["detail"][0]["month"]
    for period in (cc.MONTHLY, cc.QUARTERLY):
        cells["reference"]["16"][period]["detail"][0]["month"] = dup
    with pytest.raises(ValueError, match="同时出现在"):
        cc.pooled_rows_for(cells, 16.0)


def test_secant_slope_two_points():
    assert cc.secant_slope(0.0, 0.016) == pytest.approx(0.001)
    with pytest.raises(ValueError):
        cc.secant_slope(0.0, 0.016, span_bp=0.0)


def test_linear_identity_pass_and_fail():
    ok = cc.linear_identity(0.013585, 0.001)
    assert ok["passed"] and abs(ok["diff"]) <= 1e-6
    bad = cc.linear_identity(0.013585, 0.0009)
    assert not bad["passed"]


def test_turnover_identity_raw_vs_annualized():
    t = cc.turnover_identity(30.0, 10.0, years=1.4)
    assert t["turn_gap"] == pytest.approx(20.0)
    assert t["raw_required"] == pytest.approx(20.0 * 13.585 / 1e4)
    assert t["annualized_required"] == pytest.approx(t["raw_required"] / 1.4)
    assert t["annualized_required"] < t["raw_required"]


def test_anchor_check_tolerance_boundary():
    assert cc.anchor_check(0.123458, 0.123456, tol=1e-6)["passed"] is False   # 2e-6
    assert cc.anchor_check(0.1234564, 0.123456, tol=1e-6)["passed"] is True   # 4e-7


def test_verify_flags_literal_identity_false_but_linear_true():
    cells = _synthetic_cells()
    years = {"independent": 1.4, "reference": 1.4}
    stored = {
        "windows": {tag: {"16": {"1": {"alpha_annual": 0.084, "turnover": 30.0},
                                  "3": {"alpha_annual": 0.092, "turnover": 10.0}}}
                    for tag in ("independent", "reference")},
        "sweep": {"grid_bp": [0.0, 16.0], "pooled_diff_annual": [0.0, 0.008]},
    }
    gate = cc.verify(cells, years, stored)
    assert gate["anchor_ok"] is True
    assert gate["identity_linear_ok"] is True
    assert gate["identity_turnover_literal_ok"] is False
    assert gate["ok"] is True
    ref = gate["identity"]["reference"]
    assert ref["delta_27.2_minus_13.615"] == pytest.approx(0.0005 * 13.585)
    assert abs(ref["linear"]["diff"]) <= 1e-6
    assert abs(ref["turnover"]["raw_required"]
               - ref["delta_27.2_minus_13.615"]) > 1e-6


def test_crossing_block_two_legs_agree():
    xs = [0.0, 10.0, 20.0, 30.0]
    ys = [-0.02, -0.01, 0.0, 0.01]
    block = cc.crossing_block(xs, ys)
    assert block["crossing_fit_bp"] == pytest.approx(20.0, abs=0.05)
    assert block["crossing_numeric"]["crossed"] is True
    assert block["crossing_numeric"]["at_bp"] == pytest.approx(20.0, abs=0.05)
    assert block["within_grid"] is True


def test_crossing_block_no_crossing():
    block = cc.crossing_block([0.0, 50.0], [-0.02, -0.01])
    assert block["crossing_numeric"]["crossed"] is False
    assert block["within_grid"] is False
    # 拟合零点可以在网格外：斜率 0.0002/bp 时零点在 100bp，如实给出但不声称「反超」
    assert block["crossing_fit_bp"] == pytest.approx(100.0, abs=0.1)


def test_round_trip_and_floats_at():
    assert cc.round_trip(13.615) == pytest.approx(27.23)
    assert cc.round_trip(None) is None
    series = [{"cost_bp": 13.615, "diff_annual": 0.5}]
    assert cc.floats_at(series, 13.615, "diff_annual") == pytest.approx(0.5)
    with pytest.raises(ValueError):
        cc.floats_at(series, 16.0, "diff_annual")
