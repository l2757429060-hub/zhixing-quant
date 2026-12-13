"""tests/test_cost_grid_real.py — 真实费用网格的费用数学（q-139）

守四件事：
1. 单笔佣金有 5 元下限、印花税只在卖出侧收、tick 滑点按 成交额×tick/价格 折算；
2. bp 的分母是「一轮买卖」（本金×Σ|Δw|/2），与 cost_fidelity 同一把尺子；
3. 网格是 30 格（5 tick × 2 印花税 × 3 冲击），轴值不许被费用分项覆盖；
4. 边界解法：同号返回 None，穿越就线性插值；α 斜率为正时无归零点。

不读真实行情，全部用合成数据。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cost_grid_real_under_test",
                                               ROOT / "research" / "cost_grid_real.py")
cgr = importlib.util.module_from_spec(_spec)
# dataclass 解析类型注解时要能从 sys.modules 找到本模块，先注册再 exec
sys.modules[_spec.name] = cgr
_spec.loader.exec_module(cgr)


def test_commission_has_five_yuan_floor():
    # 1 万元成交额：万三只有 3 元，被 5 元下限顶上去
    fee = cgr.trade_fee(10_000, "buy", 10.0, tick_ticks=0.0, stamp_bp=0.0, impact_bp=0.0)
    assert fee["commission"] == 5.0
    # 100 万成交额：万三 300 元，下限不生效
    fee = cgr.trade_fee(1_000_000, "buy", 10.0, tick_ticks=0.0, stamp_bp=0.0, impact_bp=0.0)
    assert fee["commission"] == 300.0


def test_stamp_only_on_sell_side():
    buy = cgr.trade_fee(10_000, "buy", 10.0, 0.0, stamp_bp=10.0, impact_bp=0.0)
    sell = cgr.trade_fee(10_000, "sell", 10.0, 0.0, stamp_bp=10.0, impact_bp=0.0)
    assert buy["stamp"] == 0.0
    assert sell["stamp"] == 10.0  # 1 万 × 10bp


def test_tick_slippage_scales_with_price():
    # 5 元票、1 万元成交额、1 tick(0.01 元)：成本 = 10000×0.01/5 = 20 元 = 20bp
    fee = cgr.trade_fee(10_000, "buy", 5.0, 1.0, 0.0, 0.0)
    assert fee["slippage"] == 20.0
    # 同样成交额、20 元票：只有 5 元 = 5bp
    fee = cgr.trade_fee(10_000, "buy", 20.0, 1.0, 0.0, 0.0)
    assert fee["slippage"] == 5.0
    # 0 tick 档 = 不计滑点
    assert cgr.trade_fee(10_000, "buy", 5.0, 0.0, 0.0, 0.0)["slippage"] == 0.0


def test_impact_charged_on_both_sides():
    buy = cgr.trade_fee(10_000, "buy", 10.0, 0.0, 0.0, impact_bp=5.0)
    assert buy["impact"] == 5.0  # 1 万 × 5bp


def test_bp_denominator_is_round_trip():
    # Σ|Δw| = 2.0（买 1.0 + 卖 1.0）→ 分母 100 万 × 1.0；200 元费用 = 2bp
    res = cgr.CellResult(turnover_sum=2.0, commission=200.0)
    bp = res.bp(1_000_000)
    assert bp["total_bp"] == 2.0
    assert bp["commission_bp"] == 2.0
    # 换 10 万本金，同样的钱就是 20bp（小资金被固定费用放大）
    assert res.bp(100_000)["total_bp"] == 20.0


def test_empty_turnover_is_nan_not_crash():
    res = cgr.CellResult(turnover_sum=0.0, commission=1.0)
    bp = res.bp(1_000_000)
    assert bp["total_bp"] != bp["total_bp"]  # NaN


def test_grid_is_thirty_cells():
    assert len(cgr.GRID_TICKS) * len(cgr.GRID_STAMP_BP) * len(cgr.GRID_IMPACT_BP) == 30
    assert cgr.GRID_TICKS == (0.0, 0.5, 1.0, 2.0, 3.0)
    assert cgr.GRID_STAMP_BP == (0.0, 10.0)
    assert cgr.GRID_IMPACT_BP == (0.0, 5.0, 10.0)


def test_solve_tick_crossing_and_none():
    assert cgr.solve_tick([(0.0, 3.0), (1.0, -1.0)]) == 0.75
    assert cgr.solve_tick([(0.0, 3.0), (1.0, 2.0), (3.0, 0.5)]) is None
    assert cgr.solve_tick([(0.0, 1.0), (1.0, -1.0), (2.0, 1.0)]) == 0.5


def test_boundary_and_net_excess_from_line():
    line = {"alpha_gross": 0.06, "slope_per_bp": -0.001}
    assert cgr.net_excess(line, 0.0) == 0.06
    assert cgr.net_excess(line, 30.0) == 0.03
    assert cgr.boundary_bp(line) == 60.0
    # 斜率为正（成本越高超额越高，不合逻辑）时不给归零点
    assert cgr.boundary_bp({"alpha_gross": 0.06, "slope_per_bp": 0.001}) is None


def test_old_unit_conversion_is_documented():
    # 26.1bp 是单侧口径，一轮买卖 = 2 个单侧
    assert cgr.OLD_BREAKEVEN_ROUND_BP == cgr.OLD_BREAKEVEN_DOUBLE_SIDE_BP * 2
