"""q-497 成交价口径 A/B 的纯函数单测（不读生产数据，全部合成面板）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import exec_open as eo  # noqa: E402
from research import exec_price_ab as ab  # noqa: E402
from research import quarterly_permutation_test as qp  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

COST = 0.0016


def _panel(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _mk(dates, prices, opens=None, factors=None) -> hb.Market:
    """dates × codes 的价格面板；opens 缺省 = 收盘（无缺口）。"""
    codes = list(prices[0].keys())
    opens = opens or prices
    rows = []
    for i, d in enumerate(dates):
        for k, c in enumerate(codes):
            rows.append({"date": pd.Timestamp(d), "code": c,
                         "open": opens[i][c], "close": prices[i][c],
                         "factor": (factors or prices)[i][c]})
    return hb.Market.from_panel(_panel(rows))


def test_decision_indices_matches_exec_open_and_month_first():
    dates = [pd.Timestamp(x) for x in
             ("2024-01-02", "2024-01-05", "2024-02-01", "2024-02-05", "2024-03-04")]
    assert ab.decision_indices(dates) == [0, 2, 4]
    assert ab.decision_indices(dates) == eo.decision_indices(dates)


def test_nav_close_fill_matches_nav_from_picks_bitwise():
    dates = ["2024-01-02", "2024-01-03", "2024-02-01", "2024-02-02", "2024-03-01", "2024-03-04"]
    prices = [{"A": 10.0, "B": 10.0, "C": 10.0},
              {"A": 10.5, "B": 9.8, "C": 10.2},
              {"A": 10.1, "B": 10.4, "C": 9.9},
              {"A": 10.7, "B": 10.0, "C": 10.5},
              {"A": 10.3, "B": 10.9, "C": 10.8},
              {"A": 10.6, "B": 11.0, "C": 10.4}]
    mkt = _mk(dates, prices)
    by_date = {pd.Timestamp("2024-01-02"): ["A", "B"],
               pd.Timestamp("2024-02-01"): ["B", "C"],
               pd.Timestamp("2024-03-01"): ["C", "A"]}
    curve, turns = ab.nav_close_fill(mkt, by_date, COST)
    ref_curve, ref_turns = qp.nav_from_picks(mkt, by_date, COST)
    assert np.max(np.abs(np.asarray(curve) - np.asarray(ref_curve))) < 1e-12
    assert np.max(np.abs(np.asarray(turns) - np.asarray(ref_turns))) < 1e-12


def test_flat_prices_two_arms_agree_after_first_execution():
    dates = ["2024-01-02", "2024-01-03", "2024-02-01", "2024-02-02"]
    prices = [{c: 10.0 for c in "ABC"} for _ in dates]
    mkt = _mk(dates, prices)                     # open == close
    decisions = ab.decision_indices(mkt.dates)              # [0, 2]
    picks = [["A", "B"], ["B", "C"]]
    opens, _ = eo.open_matrix(_panel([{"date": mkt.dates[i], "code": c,
                                       "open": 10.0, "close": 10.0, "factor": 1.0}
                                      for i in range(len(dates)) for c in "ABC"]), mkt)
    by_date = {mkt.dates[i]: p for i, p in zip(decisions, picks)}
    exec_map = {int(dec) + 1: list(p) for dec, p in zip(decisions, picks)}
    c_close, t_close = ab.nav_close_fill(mkt, by_date, COST)
    c_open, t_open = ab.nav_next_open_fill(mkt, opens, exec_map, COST)
    assert c_close[0] == pytest.approx(1.0 - COST)          # 收盘臂首日建仓
    assert c_open[0] == pytest.approx(1.0)                  # 开盘臂首夜还是现金
    for i in range(1, len(dates)):                          # 开盘臂总是晚一期付成本 → 不会更差
        assert c_open[i] >= c_close[i] - 1e-12
    assert c_close[-1] == pytest.approx(c_open[-1], abs=1e-12)   # 期数用尽后成本次数相同
    assert sum(t_close) == pytest.approx(sum(t_open), abs=1e-12)


def test_open_arm_does_not_capture_entry_overnight_gap():
    """决策日买 A，次日 A 开盘跳 +10%、盘中不动：收盘臂吃到缺口，开盘臂吃不到。"""
    dates = ["2024-01-02", "2024-01-03"]
    prices = [{"A": 10.0, "B": 10.0}, {"A": 11.0, "B": 10.0}]
    opens = [{"A": 10.0, "B": 10.0}, {"A": 11.0, "B": 10.0}]
    mkt = _mk(dates, prices, opens)
    decisions = ab.decision_indices(mkt.dates)              # [0]
    picks = [["A"]]
    by_date = {mkt.dates[0]: ["A"]}
    c_close, _ = ab.nav_close_fill(mkt, by_date, COST)
    opens_arr, missing = eo.open_matrix(_panel([{"date": mkt.dates[i], "code": c,
                                                 "open": opens[i][c], "close": prices[i][c],
                                                 "factor": 1.0}
                                                for i in range(len(dates)) for c in "AB"]), mkt)
    c_open, _ = ab.nav_next_open_fill(mkt, opens_arr, {1: ["A"]}, COST)
    assert missing == 0
    assert c_close[-1] == pytest.approx(1.1 * (1 - COST), rel=1e-12)
    assert c_open[-1] == pytest.approx(1.0 * (1 - COST), rel=1e-12)
    gaps = ab.exec_gaps(mkt, opens_arr, decisions, picks)
    assert gaps[0]["buy_gap"] == pytest.approx(0.1, abs=1e-12)
    assert gaps[0]["sell_gap"] is None                      # 首期没有卖出名单


def test_open_matrix_falls_back_to_close_and_counts_missing():
    dates = ["2024-01-02", "2024-01-03"]
    panel = _panel([
        {"date": "2024-01-02", "code": "A", "open": 10.0, "close": 10.2, "factor": 1.0},
        {"date": "2024-01-03", "code": "A", "open": np.nan, "close": 10.5, "factor": 1.0},
        {"date": "2024-01-02", "code": "B", "open": 9.0, "close": 9.1, "factor": 2.0},
        {"date": "2024-01-03", "code": "B", "open": 9.2, "close": 9.3, "factor": 2.0},
    ])
    mkt = hb.Market.from_panel(panel)
    arr, missing = eo.open_matrix(panel, mkt)
    assert missing == 1
    j = mkt.cidx["A"]
    assert arr[1, j] == pytest.approx(mkt.price[1, j])


def test_gap_stats_with_no_sells():
    rows = [{"decision": "2024-01-02", "exec": "2024-01-03", "buy_gap": 0.01, "sell_gap": None},
            {"decision": "2024-02-01", "exec": "2024-02-02", "buy_gap": -0.02, "sell_gap": None}]
    g = ab.gap_stats(rows)
    assert g["n"] == 2
    assert g["buy_mean"] == pytest.approx(-0.005, abs=1e-9)
    assert g["sell_mean"] is None and g["net_mean"] is None
    assert g["buy_positive"] == 1
