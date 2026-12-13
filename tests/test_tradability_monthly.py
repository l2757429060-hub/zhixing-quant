"""tests/test_tradability_monthly.py — 调仓日不可买月度时序的纯函数（q-423）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import tradability_monthly as tm  # noqa: E402


class FakeMarket:
    """只带 day_counts/monthly_tally 需要的三样：dates / codes / cidx / rankings。"""

    def __init__(self, dates, codes, rankings):
        self.dates = [pd.Timestamp(d) for d in dates]
        self.codes = list(codes)
        self.cidx = {c: i for i, c in enumerate(codes)}
        self.rankings = {pd.Timestamp(d): list(r) for d, r in rankings.items()}


def make_flags(n_days: int, n_codes: int, *, suspend=(), limit_up=(), st=()):
    flags = {k: np.zeros((n_days, n_codes), dtype=bool) for k in ("suspend", "limit_up", "st")}
    for i, j in suspend:
        flags["suspend"][i, j] = True
    for i, j in limit_up:
        flags["limit_up"][i, j] = True
    for i, j in st:
        flags["st"][i, j] = True
    flags["buy_blocked"] = flags["suspend"] | flags["limit_up"] | flags["st"]
    flags["shares"] = {}
    return flags


def test_classify_cell_priority_suspend_over_limit_up_over_st():
    flags = make_flags(2, 3, suspend=[(0, 0)], limit_up=[(0, 0), (0, 1)], st=[(0, 1), (0, 2)])
    assert tm.classify_cell(flags, 0, 0) == "suspend"
    assert tm.classify_cell(flags, 0, 1) == "limit_up"
    assert tm.classify_cell(flags, 0, 2) == "st"
    assert tm.classify_cell(flags, 1, 0) is None


def test_day_counts_caps_at_top_n_and_skips_unknown_codes():
    mkt = FakeMarket(["2024-01-02"],
                    ["000001", "000002", "000003"],
                    {"2024-01-02": ["000001", "999999", "000002", "000003"]})
    flags = make_flags(1, 3, limit_up=[(0, 0)], st=[(0, 2)])
    c = tm.day_counts(mkt, flags, 0, top_n=2)
    # 前 2 名 = 000001（涨停）、999999（不在池内，跳过）→ cells 只有 1，ST 那只进不了计数
    assert c["cells"] == 1
    assert c["limit_up"] == 1 and c["st"] == 0 and c["suspend"] == 0
    assert c["pool_susp"] == 0


def test_day_counts_reports_pool_suspension_as_environment():
    mkt = FakeMarket(["2024-01-02"], ["000001", "000002"], {"2024-01-02": ["000001"]})
    flags = make_flags(1, 2, suspend=[(0, 1)])
    c = tm.day_counts(mkt, flags, 0, top_n=30)
    assert c["cells"] == 1
    assert c["pool_susp"] == 1


def test_monthly_tally_one_row_per_rebalance_with_month_label():
    mkt = FakeMarket(["2024-01-02", "2024-02-01"], ["000001", "000002"], {
        "2024-01-02": ["000001", "000002"],
        "2024-02-01": ["000002", "000001"],
    })
    flags = make_flags(2, 2, limit_up=[(0, 0)], st=[(1, 0)])
    rows = tm.monthly_tally(mkt, flags, [0, 1])
    assert [r["month"] for r in rows] == ["2024-01", "2024-02"]
    assert [r["date"] for r in rows] == ["2024-01-02", "2024-02-01"]
    assert rows[0]["limit_up"] == 1 and rows[0]["st"] == 0
    assert rows[1]["limit_up"] == 0 and rows[1]["st"] == 1
    assert rows[0]["cells"] == 2 and rows[1]["cells"] == 2


def test_totals_splits_pit_from_hindsight_st():
    rows = [
        {"cells": 30, "limit_up": 1, "suspend": 0, "st": 2},
        {"cells": 30, "limit_up": 0, "suspend": 0, "st": 3},
    ]
    t = tm.totals(rows)
    assert t["rebalances"] == 2 and t["cells"] == 60
    assert (t["limit_up"], t["suspend"], t["st"]) == (1, 0, 5)
    assert t["blocked"] == 6
    assert t["pit_blocked"] == 1  # ST 不算 PIT：它是当前名称回填的后视口径


def test_extreme_picks_largest_and_ignores_zero_months():
    rows = [{"month": "2024-01", "limit_up": 0}, {"month": "2024-02", "limit_up": 2},
            {"month": "2024-03", "limit_up": 2}, {"month": "2024-04", "limit_up": 1}]
    best = tm.extreme(rows, "limit_up")
    assert best["month"] == "2024-02"  # 并列取最早
    assert tm.extreme([{"month": "2024-01", "limit_up": 0}], "limit_up") is None


def test_year_tally_groups_by_natural_year():
    rows = [{"month": "2023-12", "cells": 30, "limit_up": 1, "suspend": 0, "st": 0},
            {"month": "2024-01", "cells": 30, "limit_up": 0, "suspend": 0, "st": 3},
            {"month": "2024-02", "cells": 30, "limit_up": 0, "suspend": 0, "st": 0}]
    got = tm.year_tally(rows)
    assert [y["year"] for y in got] == ["2023", "2024"]
    assert got[0]["cells"] == 30 and got[0]["limit_up"] == 1
    assert got[1]["rebalances"] == 2 and got[1]["st"] == 3 and got[1]["pit_blocked"] == 0


def test_share_handles_zero_denominator():
    assert tm.share(1, 4) == 0.25
    assert tm.share(0, 0) == 0.0
