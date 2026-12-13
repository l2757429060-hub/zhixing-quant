"""季度错峰执行（q-206）的口径守门。

只钉四件事：
1. lag=1 与 hold_band 的季度净值/逐日换手逐位相同（守门本身）；
2. lag 只是把季调日往后挪交易日，挪出本月的季调日不执行、建仓日不挪；
3. 「打平点 = 0 成本毛年化超额 / 年化换手」的量纲（bp/单位换手）；
4. lag 变大会真的改变换手（名单来自不同交易日的打分），不是「只换价格」的同义反复。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import rebalance_lag as rl  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(days: int = 130) -> pd.DataFrame:
    """两条价格路径 + 每条按日期轮换的 factor，制造真实的名单变动。"""
    dates = list(pd.bdate_range("2024-01-02", periods=days))
    rows = []
    for k, code in enumerate(["A", "B", "C", "D", "E"]):
        rate = 0.004 * (k % 3) - 0.003
        price = 10.0 * (1.0 + rate) ** np.arange(days)
        for i, d in enumerate(dates):
            # factor 随日期轮换 → 每次调仓名单不同
            rows.append({"date": d, "code": code,
                         "factor": float((i + k) % 5),
                         "close": float(price[i])})
    return pd.DataFrame(rows)


def _mkt() -> "hb.Market":
    return hb.Market.from_panel(_panel())


def test_lag_indices_shift_and_skip_month_crossing():
    mkt = _mkt()
    base = rl.scheduled_indices(mkt.dates)
    assert base[0] == 0                                   # 首根日线建仓
    lag2 = rl.lag_indices(mkt.dates, 2)
    assert lag2[0] == 0                                   # 建仓日不挪
    for b, t in zip(base[1:], lag2[1:]):
        assert t == b + 1
        assert mkt.dates[t].month == mkt.dates[b].month   # 不跨月
    lag3 = rl.lag_indices(mkt.dates, 3)
    assert [t - b for b, t in zip(base[1:], lag3[1:])] == [2] * (len(lag3) - 1)


def test_lag_one_is_bitwise_identical_to_hold_band():
    mkt = _mkt()
    g = rl.guard(mkt, top_n=3)
    assert g["ok"] is True
    assert g["curve_rel_diff"] < rl.NAV_TOL
    assert g["turn_diff"] < rl.NAV_TOL


def test_lag_changes_turnover_not_only_prices():
    mkt = _mkt()
    turns1, turns2 = [], []
    rl.nav_with_lag(mkt, top_n=3, lag=1, turns_out=turns1)
    rl.nav_with_lag(mkt, top_n=3, lag=2, turns_out=turns2)
    # 名单来自不同交易日 → 换手序列不必相同（本数据构造下应确实不同）
    assert sum(turns1) != pytest.approx(sum(turns2), abs=1e-12)


def test_run_lag_reports_breakeven_in_bp_per_unit_turnover():
    mkt = _mkt()
    dates = mkt.dates
    benches = {bp: [1.0] * len(dates) for bp in (0.0, 16.0, 18.62)}
    rows = rl.run_lag(mkt, top_n=3, lag=1, benches=benches)
    assert rows["turnover_sum"] > 0
    assert set(rows["net"]) == {"16", "18.62"}
    # 打平点 = 毛年化超额 × 1e4 / 年化换手，量纲 bp/单位换手
    expect = rows["alpha_gross_0bp"] * 1e4 / rows["turnover_per_year"]
    assert rows["breakeven_bp"] == pytest.approx(round(expect, 2), abs=0.011)
    # 净超额不可能高于毛超额（成本至少扣掉 16×换手；常数基准下两者可以相等）
    assert rows["net"]["16"]["alpha_annual"] <= rows["alpha_gross_0bp"]
