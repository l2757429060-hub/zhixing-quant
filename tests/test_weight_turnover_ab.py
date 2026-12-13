"""tests/test_weight_turnover_ab.py — q-418 换手预算引擎的口径契约（合成市场，不读真实数据）。

钉三件事：
1. `cap=None` 必须与 q-402 的 `nav_with_weights` 逐位相同（加一层预算不能污染原净值路径）；
2. `cap` 给定时，任何滚动窗口的换手都不得超过额度（预算真的拦得住）；
3. 部分成交只花剩余额度、不留「超支」；`yearly_turnover` 按自然年正确归集。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import weight_turnover_ab as wta  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _market(n_days: int = 560, n_codes: int = 40, seed: int = 11) -> "hb.Market":
    """合成市场：随机游走价格 + 按月整体轮换的名次（模拟「每月几乎全换一遍」的名单）。"""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.012, (n_days, n_codes))
    price = 10.0 * np.exp(np.cumsum(steps, axis=0))
    dates = list(pd.bdate_range("2023-01-02", periods=n_days))
    codes = [f"{i:06d}" for i in range(n_codes)]
    rankings: dict[pd.Timestamp, list[str]] = {}
    month_idx = 0
    prev_month = dates[0].month
    for d in dates:
        if d.month != prev_month:
            month_idx += 1
            prev_month = d.month
        order = sorted(range(n_codes), key=lambda i: (i + month_idx * 7) % n_codes)
        rankings[d] = [codes[i] for i in order]
    return hb.Market(dates=dates, codes=codes, price=price, rankings=rankings,
                     cidx={c: i for i, c in enumerate(codes)})


def _picks(mkt: "hb.Market", top_n: int = 10):
    idx = ws.rebalance_indices(mkt, 0)
    return {mkt.dates[i]: [c for c in (mkt.rankings.get(mkt.dates[i]) or [])[:top_n]
                           if c in mkt.cidx] for i in idx}


def test_no_cap_matches_reference_engine():
    mkt = _market()
    picks = _picks(mkt)
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    cost = 16.0 / 1e4
    mine = wta.nav_with_cap(mkt, weights, picks, cost, 0, cap=None)
    ref = ws.nav_with_weights(mkt, weights, picks, cost, 0)
    n = min(len(mine["curve"]), len(ref["curve"]))
    curve_diff = float(np.max(np.abs(np.asarray(mine["curve"][:n]) - np.asarray(ref["curve"][:n])))
                       ) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(mine["turns"][:n]) - np.asarray(ref["turns"][:n])))
                      ) if n else float("inf")
    assert curve_diff < 1e-12, curve_diff
    assert turn_diff < 1e-12, turn_diff


def test_cap_never_exceeded_on_any_rolling_window():
    mkt = _market()
    picks = _picks(mkt)
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    cap = 20.0
    info = wta.nav_with_cap(mkt, weights, picks, 0.0, 0, cap=cap)
    day_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(mkt.dates)}
    trades = [(day_idx[t["date"]], float(t["turn"])) for t in info["trades"]]
    worst = 0.0
    for k in range(len(trades)):
        lo = trades[k][0] - wta.TRAILING
        window = sum(t for j, t in trades if lo < j <= trades[k][0])
        worst = max(worst, window)
    assert worst <= cap + 1e-9, (worst, cap)
    # 预算真的被用掉：至少一次调仓贴近额度
    assert max(t for _j, t in trades) > 0.5


def test_partial_fill_never_overspends():
    mkt = _market(n_days=300)
    picks = _picks(mkt)
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    cap = 3.0
    info = wta.nav_with_cap(mkt, weights, picks, 0.0, 0, cap=cap)
    first = info["trades"][0]
    assert float(first["turn"]) <= cap + 1e-9
    assert info["rebalances"][0]["remain_before"] == pytest.approx(cap)


def test_yearly_turnover_groups_by_calendar_year():
    trades = [{"date": "2024-03-01", "turn": 1.5}, {"date": "2024-11-01", "turn": 0.5},
              {"date": "2025-01-02", "turn": 2.0}]
    out = wta.yearly_turnover(trades)
    assert out == {"2024": 2.0, "2025": 2.0}


def test_lagged_picks_shifts_list_by_one_period():
    d0, d1, d2 = (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-02-01"),
                  pd.Timestamp("2024-03-01"))
    picks = {d0: ["a", "b"], d1: ["c", "d"], d2: ["e", "f"]}
    lag = wta.lagged_picks(picks)
    assert lag[d0] == ["a", "b"]
    assert lag[d1] == ["a", "b"]
    assert lag[d2] == ["c", "d"]
