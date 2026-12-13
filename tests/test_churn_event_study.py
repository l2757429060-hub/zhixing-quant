"""q-464 调仓事件研究的纯函数单测：分档、网格、窗口边界（无未来函数）、配对差。

重点不是覆盖率，而是三条会被误读的口径：
1. 名次分档的边界（30 / 45 / 60）；
2. 网格与可出收益的节点（必须有上一节点 + 完整 t+1..t+step 窗口）；
3. 收益窗口**不吃信号日之前和信号日当天**的涨跌（lag=0 起点是 t 日收盘，
   lag=1 起点是 t+1 日收盘）——这条错了整张表都会带未来函数。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import churn_event_study as ce
from scripts.hold_band import Market

DATES = [pd.Timestamp(f"2026-01-{d:02d}") for d in (1, 2, 3, 4, 5, 6, 7)]


def make_market(prices: dict[str, list[float]],
                rankings: dict[pd.Timestamp, list[str]]) -> Market:
    codes = list(prices)
    arr = np.array([prices[c] for c in codes], dtype=float).T
    return Market(dates=list(DATES), codes=codes, price=arr,
                  rankings=rankings, cidx={c: i for i, c in enumerate(codes)})


def base_market(price_b1: float = 10.0, price_b2: float = 10.0) -> Market:
    prices = {
        "A": [10, 10, 10, 10, 10, 10, 10],
        "B": [10, price_b1, price_b2, 12, 12, 12, 12],
        "C": [10, 10, 10, 10, 10, 10, 10],
    }
    rankings = {DATES[0]: ["A", "B", "C"], DATES[2]: ["B", "A", "C"],
                DATES[4]: ["B", "A", "C"]}
    return make_market(prices, rankings)


@pytest.mark.parametrize("rank,expected", [
    (1, "≤top"), (30, "≤top"), (31, "31-45"), (45, "31-45"),
    (46, "46-60"), (60, "46-60"), (61, ">60"), (999, ">60"), (None, None),
])
def test_rank_bucket_boundaries(rank, expected):
    assert ce.rank_bucket(rank) == expected


def test_grid_indices_fixed_step():
    assert ce.grid_indices(7, 2) == [0, 2, 4, 6]
    grid = ce.grid_indices(349, 21)
    assert grid[0] == 0 and all(b - a == 21 for a, b in zip(grid, grid[1:]))
    assert len(grid) == len(range(0, 349, 21))
    assert ce.grid_indices(0, 21) == []


def test_signal_indices_need_prev_and_full_window():
    # 需要上一节点（i−step ≥ 0）且 i+step ≤ n−1
    assert ce.signal_indices(7, 2) == [2, 4]
    assert ce.signal_indices(3, 2) == []
    sig = ce.signal_indices(349, 21)
    assert all(i - 21 >= 0 and i + 21 <= 348 for i in sig)


def test_price_return_guards():
    mkt = base_market()
    assert ce.price_return(mkt, 0, 1, "A") == pytest.approx(0.0)
    mkt.price[0, mkt.cidx["B"]] = 0.0
    assert ce.price_return(mkt, 0, 1, "B") is None
    assert ce.price_return(mkt, 0, 1, "ZZZ") is None


def test_pool_return_is_equal_weight_mean():
    mkt = base_market()
    # 期 0→1：A/C 不动，B 10→10 → 0
    assert ce.pool_return(mkt, 0, 1) == pytest.approx(0.0)
    # 期 2→3：B 10→12，A/C 不动 → (1.2+1+1)/3 − 1
    assert ce.pool_return(mkt, 2, 3) == pytest.approx((1.2 + 1.0 + 1.0) / 3 - 1.0)


def test_analyze_window_excludes_day_before_signal():
    """lag=0：窗口从 t 日收盘起算，t−1 日的价格不许影响结果。"""
    base = ce.analyze(base_market(), [2], top_n=1, step=2)
    perturbed = ce.analyze(base_market(price_b1=99.0), [2], top_n=1, step=2)
    assert base[0].entries_all == perturbed[0].entries_all
    assert base[0].exits_all == perturbed[0].exits_all


def test_analyze_lag1_excludes_signal_day():
    """lag=1：t+1 日收盘成交，信号日当天价格只当基准、不进收益区间。"""
    base = ce.analyze(base_market(), [2], top_n=1, step=2, lag=1)
    perturbed = ce.analyze(base_market(price_b2=99.0), [2], top_n=1, step=2, lag=1)
    assert base[0].entries_all == perturbed[0].entries_all
    # 反过来：lag=0 时信号日收盘是进场基准，扰动必须改变结果
    base0 = ce.analyze(base_market(), [2], top_n=1, step=2)
    pert0 = ce.analyze(base_market(price_b2=99.0), [2], top_n=1, step=2)
    assert base0[0].entries_all != pert0[0].entries_all


def test_analyze_entries_exits_split():
    rows = ce.analyze(base_market(), [2], top_n=1, step=2)
    row = rows[0]
    assert row.n_entries == 1 and row.n_exits == 1
    assert row.n_entry_in_top == 0 and row.n_exit_in_top == 0
    # B 在 t−2 日名次 2、A 在 t 日名次 2（top_n=1 → 都落 31-45 档）
    assert len(row.entries_by_bucket["31-45"]) == 1
    assert len(row.exits_by_bucket["31-45"]) == 1
    assert row.entries_all[0] == pytest.approx(0.20 - (1.2 + 1 + 1) / 3 + 1)
    assert row.exits_all[0] == pytest.approx(0.0 - (1.2 + 1 + 1) / 3 + 1)


def test_pair_diff_sign():
    rows = [
        ce.EventRow(date="2026-01-01", end_date="2026-02-01", year=2026,
                    pool_return=0.0, entries_all=[0.05, 0.03], exits_all=[-0.01]),
        ce.EventRow(date="2026-02-01", end_date="2026-03-01", year=2026,
                    pool_return=0.0, entries_all=[0.02], exits_all=[0.06]),
    ]
    pair = ce.pair_diff(rows)
    assert pair["n_periods"] == 2
    assert pair["mean_period"] == pytest.approx(((0.04 - (-0.01)) + (0.02 - 0.06)) / 2)


def test_side_stats_empty_is_safe():
    row = ce.EventRow(date="2026-01-01", end_date="2026-02-01", year=2026, pool_return=0.0)
    stats = ce.side_stats([row], "entries")
    assert stats["all"]["n_periods"] == 0
    assert stats["all"]["mean_period"] is None


def test_held_at_returns_ranking_head():
    mkt = base_market()
    assert ce.held_at(mkt, 0, 1) == ["A"]
    assert ce.held_at(mkt, 2, 2) == ["B", "A"]
    assert ce.held_at(mkt, 0, 10) == ["A", "B", "C"]
