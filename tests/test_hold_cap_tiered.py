"""research/hold_cap_tiered.py 的单测（q-188）：分档上限的语义与守门。

不跑真实数据，只钉四件事：
1. ``caps=(None, None)`` 与 ``scripts.hold_band.nav_with_band(period=3)`` 逐位相同；
2. 分档按「调仓当日名次」判：前 10 留 2 季、其余留 1 季；
3. 强制换出的票当季不回补（由名次更低的票补位）；
4. 非法 caps（0/负数）直接拒绝，不静默当 None。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import hold_cap_tiered as ht  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

# 四个季度调仓日：2026-01（建仓）/04/07/10；A 永远第一，B 第二，C 第三
DATES = ["2026-01-05", "2026-01-06", "2026-04-02", "2026-04-03",
         "2026-07-02", "2026-07-03", "2026-10-02"]
FACTOR = {"A": 1.0, "B": 0.95, "C": 0.9}


def _mkt(codes=("A", "B", "C")) -> "hb.Market":
    rows = [(d, c, 10.0, FACTOR[c]) for d in DATES for c in codes]
    panel = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    return hb.Market.from_panel(panel)


def _run(caps, top_n=2, unit_cost=0.0, band=1):
    turns: list[float] = []
    stats: dict[str, int] = {}
    entries: list[dict] = []
    curve = ht.nav_with_rank_cap(_mkt(), top_n=top_n, unit_cost=unit_cost, caps=caps,
                                 top_band=band, turns_out=turns, stats_out=stats,
                                 entries_out=entries)
    return curve, turns, stats, entries


def test_no_cap_is_bitwise_identical_to_hold_band():
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(_mkt(), top_n=1, unit_cost=0.0016, period=3, turns_out=turns_ref)
    curve_new, turns_new, _, _ = _run((None, None), top_n=1, unit_cost=0.0016)
    assert len(curve_ref) == len(curve_new)
    assert max(abs(a - b) for a, b in zip(curve_ref, curve_new)) == 0.0
    assert max(abs(a - b) for a, b in zip(turns_ref, turns_new)) == 0.0


def test_band_cap_forces_rest_after_one_quarter_but_keeps_top():
    """top_band=1、caps=(2,1)：A 第一名可在季 1 留下，B 第二名持满 1 季即被换出。"""
    curve, turns, stats, entries = _run((2, 1), top_n=2, band=1)
    assert stats["forced_rest"] >= 1, "11~30 档持满 1 季必须触发"
    # 2026-04-02 那次调仓：B 被强制，且当日不回补（C 补位）
    e0 = entries[1]
    assert e0["date"].startswith("2026-04-02")
    assert "B" in e0["forced"] and "B" not in e0["held"] and "C" in e0["held"]


def test_top_band_keeps_two_quarters_then_forced():
    """A 一直排第一：季 1 不被踢（cap=2），季 2 触发 forced_top。"""
    _, _, stats, entries = _run((2, 1), top_n=2, band=1)
    assert stats["forced_top"] >= 1
    e1 = next(e for e in entries if e["date"].startswith("2026-07-02"))
    assert "A" in e1["forced"]


def test_invalid_caps_rejected():
    with pytest.raises(ValueError):
        ht.nav_with_rank_cap(_mkt(), top_n=2, caps=(0, 1))
    with pytest.raises(ValueError):
        ht.nav_with_rank_cap(_mkt(), top_n=2, caps=(2, -1))


def test_bitwise_guard_passes_on_small_market():
    guard = ht.bitwise_guard(_mkt(), top_n=1)
    assert guard["ok"] is True
    assert guard["curve_max_abs_diff"] == 0.0 and guard["turn_max_abs_diff"] == 0.0
