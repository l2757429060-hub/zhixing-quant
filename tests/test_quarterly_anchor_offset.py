"""research/quarterly_anchor_offset.py 的单测 + hold_band.period_offset 的相位语义。

守三件事：

1. ``period_offset`` 只挪「哪些月份换仓」，``offset=0``（含不传）与改造前逐位一致；
2. 换仓月列表复现 `nav_with_band` 的判定——首日建仓单独算一次、不计入相位月份；
3. 相位名字按实际落月判（季末/季初/季中），不硬套任务里的日历标签。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import quarterly_anchor_offset as qao  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "code", "close", "factor"])


def _rows(days, factors, close=100.0) -> list[tuple]:
    out = []
    for d, f in zip(days, factors):
        for code, val in f.items():
            out.append((d, code, close, val))
    return out


def _month_factors(days, per_month: dict[int, dict[str, float]]) -> list[dict[str, float]]:
    return [per_month[d.month] for d in days]


# 1) 相位月份：offset=−1 与 +1 各自挪一个月，首日建仓不列进来
def test_schedule_months_shifts_phase_and_skips_initial():
    days = list(pd.bdate_range("2025-01-02", "2025-12-31"))
    base = qao.schedule_months(days, 3, 0, start="2025-07-01")
    early = qao.schedule_months(days, 3, -1, start="2025-07-01")
    late = qao.schedule_months(days, 3, 1, start="2025-07-01")

    assert base == ["2025-07", "2025-10"]
    assert early == ["2025-09", "2025-12"]   # 6 月落在 start 之前，被裁掉
    assert late == ["2025-08", "2025-11"]
    assert qao.schedule_months(days, 3, 2, start="2025-07-01") == early  # −1 ≡ +2（mod 3）


# 2) 相位标签按落月判
def test_phase_label_by_calendar_months():
    assert qao.phase_label(["2025-09", "2025-12"]) == "季末月"
    assert qao.phase_label(["2025-10", "2026-01"]) == "季初月"
    assert qao.phase_label(["2025-08", "2025-11"]) == "季中月"
    assert qao.phase_label(["2025-07", "2025-10"]) == "季初月"
    assert qao.phase_label(["2025-07", "2025-09"]) == "混合"
    assert qao.phase_label([]) == "混合"


# 3) 默认 offset 与显式 0 逐位一致（改造不能动原口径）
def test_offset_default_is_bitwise_identical():
    days = (list(pd.bdate_range("2025-01-02", "2025-01-31"))
            + list(pd.bdate_range("2025-02-03", "2025-02-28"))
            + list(pd.bdate_range("2025-03-03", "2025-03-31"))
            + list(pd.bdate_range("2025-04-01", "2025-04-30")))
    per_month = {1: {"A": 1.0, "B": 0.9}, 2: {"B": 1.0, "A": 0.9},
                 3: {"A": 1.0, "B": 0.9}, 4: {"B": 1.0, "A": 0.9}}
    panel = _panel(_rows(days, _month_factors(days, per_month)))
    mkt = hb.Market.from_panel(panel)

    t_ref: list[float] = []
    c_ref = hb.nav_with_band(mkt, top_n=1, period=3, turns_out=t_ref)
    t0: list[float] = []
    c0 = hb.nav_with_band(mkt, top_n=1, period=3, period_offset=0, turns_out=t0)

    assert c_ref == c0
    assert t_ref == t0


# 4) 相位真的挪了换仓月：offset=0 在 4 月换、offset=+1 在 2 月换、offset=−1 在 3 月换
def test_period_offset_moves_rebalance_month():
    days = (list(pd.bdate_range("2025-01-02", "2025-01-31"))
            + list(pd.bdate_range("2025-02-03", "2025-02-28"))
            + list(pd.bdate_range("2025-03-03", "2025-03-31"))
            + list(pd.bdate_range("2025-04-01", "2025-04-30")))
    per_month = {1: {"A": 1.0}, 2: {"B": 1.0}, 3: {"C": 1.0}, 4: {"D": 1.0}}
    panel = _panel(_rows(days, _month_factors(days, per_month)))

    def trade_months(offset: int) -> set[int]:
        mkt = hb.Market.from_panel(panel)
        turns: list[float] = []
        hb.nav_with_band(mkt, top_n=1, period=3, period_offset=offset, turns_out=turns)
        return {days[i].month for i, v in enumerate(turns) if v > 0}

    # 首日建仓在 1 月；此后只在相位月换仓
    assert trade_months(0) == {1, 4}
    assert trade_months(1) == {1, 2}
    assert trade_months(-1) == {1, 3}
