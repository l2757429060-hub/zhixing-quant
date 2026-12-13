"""q-131 分数变化阈值带的单测：规则、退化、单调性、与基线逐位一致。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import gap_band as gb  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _synthetic_panel(n_dates: int = 8, n_codes: int = 12) -> pd.DataFrame:
    """月度调仓的合成面板：分数每月小幅漂移，价格确定性上涨/下跌。"""
    dates = pd.date_range("2025-01-02", periods=n_dates, freq="MS")
    codes = [f"c{i:02d}" for i in range(n_codes)]
    rows = []
    base = np.linspace(1.5, 0.2, n_codes)          # c00 最强
    for k, d in enumerate(dates):
        for i, c in enumerate(codes):
            # 每月把最前两名的分数往下压一点，制造名次擦边换仓
            drift = 0.0
            if i in (0, 1):
                drift = -0.06 * k
            if i in (2, 3) and k >= 2:
                drift = 0.01 * k
            score = float(base[i] + drift)
            close = 10.0 * (1.0 + 0.01 * (i + 1) * (k + 1))
            rows.append({"date": d, "code": c, "factor": score, "close": close})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def market():
    panel = _synthetic_panel()
    mkt = hb.Market.from_panel(panel)
    scores = gb.Scores.from_panel(panel)
    return panel, mkt, scores


def test_gap_zero_reproduces_baseline_topn():
    scores = {"a": 3.0, "b": 2.0, "c": 1.5, "d": 1.0, "e": 0.5}
    ranked = list(scores)
    picks, kept = gb.gap_picks(held=["d", "e"], ranked=ranked, scores=scores, top_n=3, gap=0.0)
    assert picks == ["a", "b", "c"]
    assert kept == []


def test_small_gap_keeps_incumbent_inside_band():
    scores = {"a": 3.0, "b": 2.0, "c": 1.50, "d": 1.45, "e": 0.5}
    ranked = list(scores)
    # d 被挤出前 3（基线补 c），但 c 只比 d 高 0.05 → gap=0.10 时留下 d
    picks, kept = gb.gap_picks(held=["b", "d"], ranked=ranked, scores=scores, top_n=3, gap=0.10)
    assert picks == ["a", "b", "d"]
    assert kept == ["d"]


def test_large_gap_still_swaps_when_drop_is_deep():
    scores = {"a": 3.0, "b": 2.0, "c": 1.50, "d": 0.90, "e": 0.5}
    ranked = list(scores)
    picks, kept = gb.gap_picks(held=["b", "d"], ranked=ranked, scores=scores, top_n=3, gap=0.10)
    assert picks == ["a", "b", "c"]
    assert kept == []


def test_gap_zero_nav_matches_band_baseline(market):
    panel, mkt, scores = market
    turns_a: list[float] = []
    turns_b: list[float] = []
    curve_a = gb.nav_with_gap(mkt, scores, top_n=3, unit_cost=0.0016, gap=0.0, turns_out=turns_a)
    curve_b = hb.nav_with_band(mkt, top_n=3, unit_cost=0.0016, buffer=0.0, min_hold_days=0,
                               turns_out=turns_b)
    assert np.max(np.abs(np.asarray(curve_a) - np.asarray(curve_b))) < 1e-12
    assert np.max(np.abs(np.asarray(turns_a) - np.asarray(turns_b))) < 1e-12


def test_turnover_monotone_in_gap(market):
    _, mkt, scores = market
    turns = []
    for gap in (0.0, 0.05, 0.20, 0.50):
        t: list[float] = []
        gb.nav_with_gap(mkt, scores, top_n=3, unit_cost=0.0, gap=gap, turns_out=t)
        turns.append(round(float(sum(t)), 10))
    assert turns == sorted(turns, reverse=True)


def test_frozen_portfolio_when_gap_is_huge(market):
    _, mkt, scores = market
    stats: dict = {}
    turns: list[float] = []
    entries: list[list[str]] = []
    gb.nav_with_gap(mkt, scores, top_n=3, unit_cost=0.0, gap=99.0, turns_out=turns,
                    stats_out=stats, entries_out=entries)
    # 名单冻结：每期持仓与首期相同；剩下的换手只来自等权复位（不是换票）
    assert all(set(e) == set(entries[0]) for e in entries)
    assert stats["gap_kept"] > 0, "冻结必须靠 gap 把掉出前 3 的持仓留住"
    assert max(turns[1:]) < 0.02, "名单不变时只剩权重复位的小额换手"


def test_gap_kept_names_come_from_outside_top_n(market):
    _, mkt, scores = market
    stats: dict = {}
    gb.nav_with_gap(mkt, scores, top_n=3, unit_cost=0.0, gap=0.5, stats_out=stats)
    if stats["kept_ranks"]:
        assert min(stats["kept_ranks"]) >= 3, "被留下的票必须原本掉出了前 top_n"
        assert stats["gap_kept"] == len(stats["kept_ranks"])


def test_cost_does_not_change_picks(market):
    _, mkt, scores = market
    entries0, entries1 = [], []
    gb.nav_with_gap(mkt, scores, top_n=3, unit_cost=0.0, gap=0.2, entries_out=entries0)
    gb.nav_with_gap(mkt, scores, top_n=3, unit_cost=0.00272, gap=0.2, entries_out=entries1)
    assert entries0 == entries1


def test_negative_gap_rejected():
    with pytest.raises(ValueError):
        gb.gap_picks(held=[], ranked=["a"], scores={"a": 1.0}, top_n=1, gap=-0.01)
    _, mkt, scores = market_fixtureless()
    with pytest.raises(ValueError):
        gb.nav_with_gap(mkt, scores, gap=-0.01)


def market_fixtureless():
    panel = _synthetic_panel()
    return panel, hb.Market.from_panel(panel), gb.Scores.from_panel(panel)


def test_marginal_gap_distribution_nonempty(market):
    _, mkt, scores = market
    gaps = gb.marginal_gap_distribution(mkt, scores, top_n=3)
    assert len(gaps) >= 1
    assert all(np.isfinite(gaps))
