"""q-119 真实费用口径的单测：佣金最低 5 元、卖出印花税、1 tick 按价格。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_fidelity as cf  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def test_commission_floor():
    assert cf.commission_fee(1_000) == pytest.approx(5.0)      # 万三只有 0.3 元
    assert cf.commission_fee(30_000) == pytest.approx(9.0)
    assert cf.commission_fee(0) == 0.0
    # 负数按绝对值处理，避免调用方符号错误放大成本
    assert cf.commission_fee(-30_000) == pytest.approx(9.0)


def test_stamp_only_on_sell():
    assert cf.stamp_fee(100_000) == pytest.approx(100.0)
    assert cf.stamp_fee(0) == 0.0
    # 买入侧不调用 stamp_fee；这里只保证函数本身只按传入金额收 10bp
    assert cf.stamp_fee(50_000) == pytest.approx(50.0)


def test_tick_slip_by_price():
    assert cf.tick_slip_fee(10_000, 5.0) == pytest.approx(20.0)     # 2000 股 × 0.01
    assert cf.tick_slip_fee(10_000, 50.0) == pytest.approx(2.0)
    assert cf.tick_slip_fee(10_000, float("nan")) == 0.0
    assert cf.tick_bp(5.0) == pytest.approx(20.0)
    assert cf.tick_bp(3.0) == pytest.approx(33.333, rel=1e-3)


def _synthetic_market() -> hb.Market:
    codes = [f"00000{i}" for i in range(1, 9)]
    dates = pd.bdate_range("2025-07-01", periods=62)
    base = np.array([3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 40.0])
    # 价格按月台阶变化，制造漂移；不为选股制造额外信息
    price = np.array([
        base * (1.0 + 0.002 * k) for k in range(len(dates))
    ])
    month = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    rankings: dict[pd.Timestamp, list[str]] = {}
    for d, m in zip(dates, month):
        order = list(codes)
        # 每次换月把首选顺序轮转两位，强制部分换仓
        order = order[m % len(order):] + order[:m % len(order)]
        rankings[d] = order
    return hb.Market(dates=list(dates), codes=codes, price=price,
                     rankings=rankings, cidx={c: i for i, c in enumerate(codes)})


def test_turnover_matches_nav_with_band():
    mkt = _synthetic_market()
    turns: list[float] = []
    hb.nav_with_band(mkt, top_n=3, unit_cost=0.0, turns_out=turns)
    res = cf.simulate_trades(mkt, top_n=3, period=1, capital=500_000, rule="gross")
    assert res.turnover_sum == pytest.approx(sum(turns), abs=1e-9)
    assert res.n_trades > 0
    # 零成本路径应与 nav_with_band 逐日一致
    curve = hb.nav_with_band(mkt, top_n=3, unit_cost=0.0)
    assert res.curve[-1] == pytest.approx(curve[-1], rel=1e-9)


def test_cost_components_and_effective_bp():
    mkt = _synthetic_market()
    real = cf.simulate_trades(mkt, top_n=3, period=1, capital=50_000, rule="real")
    grid = cf.simulate_trades(mkt, top_n=3, period=1, capital=50_000, rule="grid")
    assert real.total_cost == pytest.approx(real.commission + real.stamp + real.slippage)
    assert real.stamp > 0 and grid.stamp == 0
    # 小资金下最低 5 元佣金让小资金更贵
    assert real.bp_per_turn() > grid.bp_per_turn()
    comp = real.component_bp()
    assert sum(comp.values()) == pytest.approx(real.bp_per_turn(), rel=1e-6)
    # 一轮买卖口径：分母是双边换手的一半
    denom = real.capital * real.turnover_sum / 2.0
    assert real.bp_per_turn() == pytest.approx(real.total_cost / denom * 1e4)


def test_capital_scaling_of_min_commission():
    mkt = _synthetic_market()
    small = cf.simulate_trades(mkt, top_n=3, period=1, capital=20_000, rule="real")
    large = cf.simulate_trades(mkt, top_n=3, period=1, capital=2_000_000, rule="real")
    assert small.component_bp()["commission"] > large.component_bp()["commission"]


def test_low_price_buckets_normalized():
    mkt = _synthetic_market()
    res = cf.simulate_trades(mkt, top_n=3, period=1, capital=100_000, rule="real")
    buckets = cf.low_price_buckets(res.trades, 100_000)
    assert sum(b["notional_share"] for b in buckets) == pytest.approx(1.0)
    assert sum(b["slip_cost_share"] for b in buckets) == pytest.approx(1.0)
    assert buckets[0]["bucket"] == "<5元"
    assert buckets[-1]["bucket"] == "≥20元"
