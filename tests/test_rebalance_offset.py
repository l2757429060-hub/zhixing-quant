"""research/rebalance_offset.py 的日历纯函数单测（q-126）。

只钉三件事：每月首个交易日的下标、±offset 的夹紧、offset=0 与基线清单完全相同。
净值引擎本身由对照组（与 hold_band 逐位相同、与 alpha_power 落盘数字对账）守，不在这里重算。
"""
from __future__ import annotations

import pandas as pd
import pytest

from research import rebalance_offset as ro


@pytest.fixture()
def dates():
    """三个月、每月 10 个交易日（1 号~10 号）：月首下标应为 [0, 10, 20]。"""
    out: list[pd.Timestamp] = []
    for month in ("2025-07-01", "2025-08-01", "2025-09-01"):
        first = pd.Timestamp(month)
        out += [first + pd.Timedelta(days=k) for k in range(10)]
    return out


def test_month_starts_are_first_trading_day_of_each_month(dates):
    idx = ro.month_starts(dates)
    assert idx == [0, 10, 20]
    assert [dates[i].day for i in idx] == [1, 1, 1]


def test_offset_zero_equals_base_schedule(dates):
    """offset=0 必须与基线清单逐项相同，否则对照组无法逐位复现。"""
    assert ro.offset_schedule(dates, 0) == ro.month_starts(dates)


def test_offset_shifts_and_clamps(dates):
    assert ro.offset_schedule(dates, 5) == [5, 15, 25]
    assert ro.offset_schedule(dates, -5) == [0, 5, 15]   # 首个锚点越界夹到 0


def test_offset_dedupes_and_keeps_monotonic(dates):
    """锚点很密时偏移可能撞成同一天：只留一次，且顺序不倒。"""
    sched = ro.offset_schedule(dates, -2)
    assert sched == [0, 8, 18]
    assert len(set(sched)) == len(sched) and sched == sorted(sched)


def test_empty_dates_safe():
    assert ro.month_starts([]) == []
    assert ro.offset_schedule([], 3) == []
