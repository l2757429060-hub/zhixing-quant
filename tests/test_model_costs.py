# -*- coding: utf-8 -*-
"""交易成本与组合回测口径测试。"""
import numpy as np
import pandas as pd

from model import backtest, config


def _random_close(n_stock: int = 20, n_days: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_days, freq="B")
    rets = rng.normal(0.0005, 0.02, size=(n_days, n_stock))
    price = 10.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(price, index=idx, columns=[f"s{i}" for i in range(n_stock)])


def test_one_way_unit_cost():
    unit = backtest._one_way_unit(10.0)
    expected = config.COMMISSION + config.SLIPPAGE_TICK / 10.0
    assert abs(unit - expected) < 1e-12
    # 低价股滑点更高
    assert backtest._one_way_unit(2.0) > backtest._one_way_unit(20.0)


def test_portfolio_net_not_above_gross():
    close = _random_close()
    rebal = close.index[[20, 60, 100]]
    rng = np.random.default_rng(1)
    scores = pd.DataFrame(
        rng.normal(size=(len(rebal), close.shape[1])),
        index=rebal, columns=close.columns,
    )
    gate = pd.Series(True, index=close.index)

    port = backtest.run_portfolio(scores, close, gate, "A")
    assert len(port["eq_net"]) == len(port["eq_gross"])
    assert port["eq_net"].iloc[-1] <= port["eq_gross"].iloc[-1] + 1e-12
    rec = port["records"]
    assert (rec["turnover"] >= 0).all()
    assert (rec["cost"] >= 0).all()
    assert (rec["n_hold"] <= config.TOP_N).all()


def test_missing_daily_return_excluded_and_counted():
    close = _random_close(n_stock=6, n_days=80, seed=3)
    rebal = close.index[[20, 60]]
    rng = np.random.default_rng(4)
    scores = pd.DataFrame(
        rng.normal(size=(len(rebal), close.shape[1])),
        index=rebal, columns=close.columns,
    )
    # 强制第一个持仓为 s1
    scores.iloc[0, close.columns.get_loc("s1")] = 10.0
    # s1 在第 30 天后停牌（收盘价 NaN）
    suspend_from = close.index[30]
    close.loc[close.index >= suspend_from, "s1"] = np.nan

    gate = pd.Series(True, index=close.index)
    port = backtest.run_portfolio(scores, close, gate, "A")
    # 净值必须全程有限，缺失事件被记录
    assert np.isfinite(port["eq_net"]).all()
    assert any(i["reason"] == "missing_daily_return" for i in port["issues"])


def test_first_rebalance_turnover_is_one():
    close = _random_close(n_stock=10)
    rebal = close.index[[30, 90]]
    rng = np.random.default_rng(2)
    scores = pd.DataFrame(
        rng.normal(size=(len(rebal), close.shape[1])),
        index=rebal, columns=close.columns,
    )
    gate = pd.Series(True, index=close.index)
    port = backtest.run_portfolio(scores, close, gate, "A")
    # 首期空仓 -> 满仓，单边买入权重合计 = 1，换手 = 1
    assert abs(port["records"].iloc[0]["turnover"] - 1.0) < 1e-9
