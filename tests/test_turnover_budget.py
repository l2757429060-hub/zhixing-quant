"""research/turnover_budget 的单期换手上限（合成面板，不加载行情）。

这批数字的意义全在「硬换手预算」与基线是不是同一把尺子上，所以这里钉死：
1. `max_changes=None` 必须与 `hold_band.nav_with_band(period=1, buffer=0)` 的净值与逐日换手逐位相同；
2. N=0 时调仓日只做首次建仓，之后一期不换；
3. N>0 时每期真实买入票数 ≤ N，且被砍掉的是名次最差的那一端（从后往前砍）；
4. 持仓恒为 30 只；重合率函数口径明确。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from research import turnover_budget as tb  # noqa: E402


def _panel(codes: int = 48, days: int = 130, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=days)
    rows = []
    price = {f"{i:06d}": 10.0 for i in range(codes)}
    for d in dates:
        for c in price:
            price[c] *= float(np.exp(rng.normal(0, 0.02)))
            rows.append({"date": d, "code": c, "close": price[c], "factor": float(rng.normal(0, 1))})
    return pd.DataFrame(rows)


def _market(days: int = 40, codes: int = 40) -> hb.Market:
    dates = list(pd.bdate_range("2026-01-01", periods=days))
    cs = [f"c{i:02d}" for i in range(codes)]
    price = np.ones((len(dates), len(cs)))
    tags = [d.strftime("%Y-%m") for d in dates]
    ranking_a = list(cs)
    ranking_b = cs[30:32] + cs[:28] + cs[28:30] + cs[32:]   # 两只新票挤进前二，旧票 c28/c29 掉到最后
    rankings = {}
    for d, tag in zip(dates, tags):
        rankings[d] = ranking_a if tag == "2026-01" else ranking_b
    return hb.Market(dates=dates, codes=cs, price=price, rankings=rankings,
                     cidx={c: i for i, c in enumerate(cs)})


def test_baseline_matches_hold_band_exactly():
    panel = _panel()
    mkt = hb.Market.from_panel(panel)
    t_new, t_ref = [], []
    new = tb.nav_with_turnover_budget(mkt, top_n=30, unit_cost=hb.BASELINE_COST,
                                      max_changes=None, turns_out=t_new)
    ref = hb.nav_with_band(mkt, top_n=30, period=1, unit_cost=hb.BASELINE_COST,
                           turns_out=t_ref)
    n = min(len(new), len(ref))
    assert np.max(np.abs(np.asarray(new[:n]) - np.asarray(ref[:n]))) / abs(ref[0]) < 1e-12
    assert np.max(np.abs(np.asarray(t_new[:n]) - np.asarray(t_ref[:n]))) < 1e-12


def test_zero_budget_freezes_the_book():
    """N=0：首月建仓后一期都不换，换手只发生在建仓日。"""
    mkt = _market()
    turns, entries = [], []
    tb.nav_with_turnover_budget(mkt, top_n=30, unit_cost=0.0, max_changes=0,
                                turns_out=turns, entries_out=entries)
    assert abs(sum(turns[1:])) < 1e-12
    assert len(entries) >= 2 and all(len(e) == 30 for e in entries)
    assert set(entries[1]) == set(entries[0])


def test_budget_caps_changes_and_keeps_worst_out():
    """N=1 时只买名次最好的那只新票，另一只新票被砍掉，被迫留下的是次差的旧票。"""
    mkt = _market()
    turns, entries, changes = [], [], []
    tb.nav_with_turnover_budget(mkt, top_n=30, unit_cost=0.0, max_changes=1,
                                turns_out=turns, entries_out=entries, changes_out=changes)
    assert all(c <= 1 for c in changes), changes
    assert changes[0] == 0                       # 首日建仓不算换仓
    second = set(entries[1])
    assert "c30" in second and "c31" not in second, "买入必须按名次从优到劣"
    assert "c28" in second and "c29" not in second, "被迫留仓按名次从优到劣补位"


def test_holdings_always_top_n():
    mkt = _market()
    entries = []
    tb.nav_with_turnover_budget(mkt, top_n=30, unit_cost=0.0, max_changes=10,
                                entries_out=entries)
    assert all(len(e) == 30 and len(set(e)) == 30 for e in entries)


def test_stats_flag_capping():
    mkt = _market()
    stats = {}
    tb.nav_with_turnover_budget(mkt, top_n=30, unit_cost=0.0, max_changes=1, stats_out=stats)
    assert stats["scheduled"] >= 2 and stats["capped"] >= 1
    assert stats["forced_kept"] == 1, "砍掉一个买入就要多留一只旧票，计数必须对得上"
    assert stats["dropped_no_rank"] == 0, "本例所有旧票当日都有名次"


def test_overlap_rate_edges():
    assert tb.overlap_rate(["a", "b"], ["a", "b"]) == 1.0
    assert tb.overlap_rate(["a", "b"], ["b", "c"]) == 0.5
    assert tb.overlap_rate([], []) == 1.0


def test_five_cost_anchors_are_reported():
    """五锚点（0/16/27.2/40.5/44.9bp）必须逐档落进 cell 结果，缺一列就没跑全。"""
    panel = _panel()
    mkt = hb.Market.from_panel(panel)
    benches = {c: cc.buyhold_nav(panel, top_n=48, mode="buyhold", unit_cost=c) for c in tb.COSTS}
    row = tb.cell(mkt, benches, top_n=30, max_changes=10)
    for key in ("alpha_gross_0bp", "alpha_annual_16bp", "net_alpha_annual_27_2bp",
                "alpha_annual_40_5bp", "alpha_annual_44_9bp"):
        assert row[key] is not None, key
    # 成本越高超额越低：44.9bp 必须低于 16bp（否则说明成本没乘进净值）
    assert row["alpha_annual_44_9bp"] < row["alpha_annual_16bp"]
