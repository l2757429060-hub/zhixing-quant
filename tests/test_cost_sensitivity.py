"""strategy_lab/cost_sensitivity.py 的单测（q-407）。

锁死五件事：
1. 成本代数：拖累 = 单边费率 × 换手；占毛超额比必须用**年化**换手（用五年累计会放大到假数字）；
2. 归零成本：线性外推 = 年化毛超额 / 年化换手；二分对解析线性函数必须收敛到真值；
3. 四档净值：同一份名单只换成本时，净值按 (1-c)·(1-2c) 逐档精确落位，成本越高净超额越低；
4. 零成交边界：名单不变、价格不变 → 换手恒 0，四档曲线逐位相同（成本不该凭空生效）；
5. 真数据冒烟（有数据才跑）：四档换手必须逐位相同、净超额单调下降。
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import hold_band as hb
from strategy_lab import cost_sensitivity as cs
from strategy_lab import weight_scheme_ab as ws

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_market(prices, codes=None, start="2021-01-04"):
    price = np.asarray(prices, dtype=float)
    if price.ndim == 1:
        price = price[:, None]
    n_days, n_codes = price.shape
    codes = list(codes) if codes is not None else [f"{i:06d}" for i in range(n_codes)]
    dates = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(n_days)]
    return hb.Market(dates=dates, codes=codes, price=price, rankings={},
                     cidx={c: i for i, c in enumerate(codes)})


# ---------------------------------------------------------------- 成本代数
def test_cost_drag_is_linear_in_rate_and_turnover():
    assert cs.cost_drag_fraction(5.0, 20.0) == pytest.approx(0.01)
    assert cs.cost_drag_fraction(10.0, 20.0) == pytest.approx(0.02)
    assert cs.cost_drag_fraction(0.0, 20.0) == 0.0
    assert cs.cost_drag_fraction(30.0, 0.0) == 0.0


def test_cost_share_uses_annualized_turnover():
    """毛超额 10%、年化换手 20、单边 10bp → 吃掉 20%；若误用 5 年累计（100）会算成 100%。"""
    share = cs.cost_share_of_gross(0.10, 10.0, 20.0)
    assert share == pytest.approx(0.02 / 0.10)
    wrong_horizon = cs.cost_share_of_gross(0.10, 10.0, 100.0)
    assert wrong_horizon == pytest.approx(0.10 / 0.10)     # 差 5 倍，就是口径错的样子


def test_cost_share_none_when_gross_not_positive():
    assert cs.cost_share_of_gross(None, 10.0, 20.0) is None
    assert cs.cost_share_of_gross(0.0, 10.0, 20.0) is None
    assert cs.cost_share_of_gross(-0.05, 10.0, 20.0) is None
    assert cs.cost_share_of_gross(0.10, 10.0, 0.0) == 0.0      # 零换手 → 成本不吃超额


def test_linear_breakeven_bp():
    assert cs.linear_breakeven_bp(0.10, 20.0) == pytest.approx(50.0)
    assert cs.linear_breakeven_bp(0.02, 8.0) == pytest.approx(25.0)
    assert cs.linear_breakeven_bp(0.10, 0.0) is None
    assert cs.linear_breakeven_bp(0.0, 20.0) is None
    assert cs.linear_breakeven_bp(None, 20.0) is None


def test_marginal_decay():
    lo = {"cost_bp": 5.0, "alpha_annual": 0.10}
    hi = {"cost_bp": 10.0, "alpha_annual": 0.09}
    assert cs.marginal_decay(lo, hi) == pytest.approx(-0.002)        # 每 bp 掉 0.2%
    assert cs.marginal_decay({"cost_bp": 5.0}, hi) is None
    assert cs.marginal_decay(lo, {"cost_bp": 5.0, "alpha_annual": 0.09}) is None


# ---------------------------------------------------------------- 零点二分
def test_solve_zero_crossing_linear_analytic():
    def f(cost_bp):
        return 0.10 - cost_bp / 1e4 * 20.0        # 真零点 50bp
    res = cs.solve_zero_crossing(f, lo=0.0, hi=100.0, tol=0.01)
    assert res["reason"] == "ok"
    assert res["value"] == pytest.approx(50.0, abs=0.02)
    assert res["iterations"] >= 1


def test_solve_zero_crossing_no_crossing():
    res = cs.solve_zero_crossing(lambda c: 0.05, lo=0.0, hi=200.0)
    assert res["value"] is None and res["reason"] == "区间上端仍未归零"


def test_solve_zero_crossing_bad_start():
    res = cs.solve_zero_crossing(lambda c: -0.01 - c * 1e-9, lo=0.0, hi=200.0)
    assert res["value"] is None and res["reason"] == "起点毛超额已不为正"


def test_solve_zero_crossing_missing_endpoint():
    res = cs.solve_zero_crossing(lambda c: None, lo=0.0, hi=200.0)
    assert res["value"] is None and res["reason"] == "端点缺失"


# ---------------------------------------------------------------- 四档净值 / 零成交
def test_four_tiers_exact_on_full_switch():
    """两只票等权、价格不动、第 10 天整仓换名：净值精确等于 (1-c)·(1-2c)。"""
    mkt = make_market(np.full((20, 2), 10.0))
    dates = [mkt.dates[0], mkt.dates[10]]
    picks = {dates[0]: ["000000"], dates[1]: ["000001"]}
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    for cost_bp in cs.COSTS_BP:
        c = cost_bp / 1e4
        run = ws.nav_with_weights(mkt, weights, picks, c, 0)
        assert run["curve"][0] == pytest.approx(1.0 - c, rel=1e-12)
        assert run["curve"][-1] == pytest.approx((1.0 - c) * (1.0 - 2.0 * c), rel=1e-12)
        # turns 是逐日序列：第 10 天才是换名日（卖旧 1 + 买新 1）
        assert run["turns"][10] == pytest.approx(2.0, rel=1e-12)
        assert all(t == 0.0 for t in run["turns"][1:10])
    # 零成本必须逐位等于 1（没有凭空扣钱）
    run0 = ws.nav_with_weights(mkt, weights, picks, 0.0, 0)
    assert run0["curve"][-1] == pytest.approx(1.0, rel=1e-12)


def test_zero_trade_boundary_cost_is_irrelevant():
    """名单不变、价格不变 → 后续调仓换手恒 0，成本只在首建仓收一次，四档比例恒为 (1-c)。"""
    mkt = make_market(np.full((30, 2), 10.0))
    dates = [mkt.dates[0], mkt.dates[10], mkt.dates[20]]
    picks = {d: ["000000"] for d in dates}
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    base = np.asarray(ws.nav_with_weights(mkt, weights, picks, 0.0, 0)["curve"], dtype=float)
    assert np.allclose(base, 1.0, rtol=1e-12, atol=1e-15)          # 零成本档逐位 = 1
    for cost_bp in cs.COSTS_BP:
        c = cost_bp / 1e4
        run = ws.nav_with_weights(mkt, weights, picks, c, 0)
        assert run["turns"][10] == 0.0 and run["turns"][20] == 0.0, "名单不变不该产生换手"
        assert run["turns"][0] == pytest.approx(1.0, rel=1e-12)     # 只有首建仓收一次
        curve = np.asarray(run["curve"], dtype=float)
        ratio = curve[1:] / base[1:]
        assert np.allclose(ratio, 1.0 - c, rtol=1e-12, atol=1e-15)


def test_turnover_invariant_across_costs():
    """换手是权重分数的事，与费率无关：同一份 picks 四档 Σ|Δw| 必须相同。"""
    mkt = make_market(np.full((20, 2), 10.0))
    dates = [mkt.dates[0], mkt.dates[10]]
    picks = {dates[0]: ["000000"], dates[1]: ["000001"]}
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    sums = [float(sum(ws.nav_with_weights(mkt, weights, picks, c / 1e4, 0)["turns"]))
            for c in cs.COSTS_BP]
    assert sums[0] == pytest.approx(3.0, rel=1e-12)      # 建仓 1 + 换名 2
    assert all(abs(s - sums[0]) <= 1e-12 for s in sums)


# ---------------------------------------------------------------- 真数据冒烟
@pytest.mark.skipif(not (PROJECT_ROOT / "data").exists(), reason="没有 data 目录，跳过真数据冒烟")
def test_real_four_tiers_monotone_and_turnover_identical():
    win = cs.load_window(str(PROJECT_ROOT / "data"))
    rows = [cs.run_cost(win, c) for c in (5.0, 10.0, 20.0, 30.0)]
    turns = [float(r["turnover_sum"]) for r in rows]
    assert all(abs(t - turns[0]) <= cs.TURN_PARITY_TOL for t in turns)
    alphas = [float(r["alpha_annual"]) for r in rows]
    assert all(a > b for a, b in zip(alphas, alphas[1:])), "成本越高端超额必须越低"
    assert turns[0] > 0.0
