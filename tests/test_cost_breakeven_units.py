"""tests/test_cost_breakeven_units.py — 成本打平点的三种口径（q-210）

守五件事：
1. 窗长三口径（交易日/252、日历日/365.25、月桶×12）各自算对，且月桶必须用月收益对数；
2. 记录式（年化 alpha / 累计换手）与一致式（分子分母同窗长）的差有闭式解，
   与两式相减逐位一致——误差只由窗长决定；
3. 一致式的年化写法与累计写法是同一式子的两种代数形式，必须逐位相等；
4. 二分求零点：穿越才给值、同号返回 None、结果固定 0.1bp 精度；
5. 参照窗/季度档的记录值与落盘对得上，独立窗（<1 年）符号翻转成立。

不读真实行情，全部用纯数字，跑得动 CI。
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cost_breakeven_units_under_test",
                                               ROOT / "research" / "cost_breakeven_units.py")
cbu = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cbu
_spec.loader.exec_module(cbu)

# 落盘锚点（alpha_power_2026.json / pooled_diff_2026.json）
REF_ALPHA16 = 0.032696
REF_TURN = 33.4192
IND_ALPHA16 = 0.232549
IND_TURN = 21.1192
Q_ALPHA16 = 0.057277
Q_TURN = 10.4273


def test_years_three_bases():
    dates = [date(2025, 7, 1), date(2026, 12, 4)]
    # 交易日口径：交易日数 / 252
    assert abs(cbu.years_of(dates, "trade") - 2 / 252) < 1e-12
    # 日历日口径：日历差 / 365.25
    assert abs(cbu.years_of(dates, "calendar") - 521 / 365.25) < 1e-12
    # 月桶口径：必须传月收益对数，不能拿日历月数当
    assert abs(cbu.years_of(dates, "month", n_months=17) - 17 / 12) < 1e-12
    assert abs(cbu.years_of(dates, "month", n_months=11) - 11 / 12) < 1e-12


def test_years_month_requires_n_months():
    # 月桶口径不许从日期序列猜：不传 n_months 直接报错，防止把首尾不完整的月算进去
    dates = [date(2025, 7, 31), date(2026, 12, 31)]
    try:
        cbu.years_of(dates, "month")
    except ValueError:
        return
    raise AssertionError("月桶口径缺 n_months 时必须报错")


def test_years_unknown_basis_raises():
    try:
        cbu.years_of([date(2025, 1, 1)], "week")
    except ValueError:
        return
    raise AssertionError("未知口径必须报错，不能静默返回")


def test_annualized_turnover():
    assert abs(cbu.annualized_turnover(33.4192, 1.3849) - 24.13) < 0.01
    try:
        cbu.annualized_turnover(1.0, 0.0)
    except ValueError:
        return
    raise AssertionError("years=0 必须报错")


def test_recorded_formula_reproduces_258():
    # alpha_power 的现式：年化 alpha / 累计换手 + 16bp
    assert abs(cbu.recorded_breakeven_bp(REF_ALPHA16, REF_TURN, 16.0) - 25.78) < 0.01
    # 季度档 70.9 / 约 63.2 的第二种写法差在「有没有还原 16bp」
    assert abs(cbu.recorded_breakeven_bp(Q_ALPHA16, Q_TURN, 16.0) - 70.93) < 0.02


def test_consistent_two_forms_are_identical():
    for years in (1.3849, 0.9603, 1.0, 1.4264, 1.4167):
        a = cbu.consistent_breakeven_bp(REF_ALPHA16, REF_TURN, years, 16.0)
        b = cbu.cumulative_breakeven_bp(REF_ALPHA16, REF_TURN, years, 16.0)
        assert abs(a - b) < 1e-12, f"years={years} 两种写法不相等：{a} vs {b}"


def test_consistent_reference_window_2955():
    # 参照窗 1.3849 年：一致式 29.55bp（与实测 31.0 差 1.4bp，是基准/复利项）
    assert abs(cbu.consistent_breakeven_bp(REF_ALPHA16, REF_TURN, 1.3849) - 29.55) < 0.02


def test_closed_form_matches_subtraction():
    for alpha, turn, years in ((REF_ALPHA16, REF_TURN, 1.3849),
                               (IND_ALPHA16, IND_TURN, 0.9603),
                               (Q_ALPHA16, Q_TURN, 1.3849)):
        got = cbu.recorded_minus_consistent_bp(alpha, turn, years)
        exp = (cbu.recorded_breakeven_bp(alpha, turn) -
               cbu.consistent_breakeven_bp(alpha, turn, years))
        assert abs(got - exp) < 1e-9, f"闭式与相减不一致：{got} vs {exp}"


def test_error_sign_flips_with_window_length():
    # 窗长 >1 年：记录式低于一致式（-3.8bp）
    assert cbu.recorded_minus_consistent_bp(REF_ALPHA16, REF_TURN, 1.3849) < 0
    # 窗长 <1 年：记录式高于一致式（+4.4bp）
    assert cbu.recorded_minus_consistent_bp(IND_ALPHA16, IND_TURN, 0.9603) > 0
    # 正好 1 年：两式相等（+16bp 的锚点相同）
    assert abs(cbu.recorded_minus_consistent_bp(REF_ALPHA16, REF_TURN, 1.0)) < 1e-12


def test_solve_linear_crossing():
    assert cbu.solve_breakeven_bp(lambda c: 6.0 - c, 0.0, 10.0) == 6.0
    # 二分只收敛到 0.02bp，出口统一 0.1bp：真根 6.03 允许四舍五入到 6.0
    assert cbu.solve_breakeven_bp(lambda c: 6.03 - c, 0.0, 10.0) == 6.0


def test_solve_no_crossing_returns_none():
    assert cbu.solve_breakeven_bp(lambda c: 1.0 + c, 0.0, 10.0) is None
    assert cbu.solve_breakeven_bp(lambda c: -1.0 - c, 0.0, 10.0) is None


def test_solve_endpoint_zero():
    assert cbu.solve_breakeven_bp(lambda c: 0.0 if c == 0.0 else 1.0, 0.0, 10.0) == 0.0


def test_solve_curved_function_precision():
    # 凸函数（成本越高 alpha 掉得越快）：根约 26.48，结果既要落在 0.1bp 内，残差也要小
    f = lambda c: 6.0 - 0.2 * c - 0.001 * c * c
    root = cbu.solve_breakeven_bp(f, 0.0, 40.0)
    assert root is not None
    assert abs(root - 26.48) < 0.15
    assert abs(f(root)) < 0.01, f"零点残差 {f(root)} 超过 0.01"


def test_solve_rounding_is_one_decimal():
    root = cbu.solve_breakeven_bp(lambda c: 30.987654 - c, 0.0, 40.0)
    assert root == 31.0
    assert round(root, 1) == root


def test_quarterly_consistent_9207():
    # 季度档 1.3849 年：一致式 92.07bp（记录式 70.93，实测 122.1）
    assert abs(cbu.consistent_breakeven_bp(Q_ALPHA16, Q_TURN, 1.3849) - 92.07) < 0.05


def test_payload_schema_offline():
    # run() 要读真实数据，CI 不跑；这里只检查测量函数产出的字段名不会漂
    src = (ROOT / "research" / "cost_breakeven_units.py").read_text(encoding="utf-8")
    for key in ("recorded_bp", "consistent_bp", "breakeven_bp",
                "bench_help_bp", "compound_bp", "promotion_allowed"):
        assert key in src
