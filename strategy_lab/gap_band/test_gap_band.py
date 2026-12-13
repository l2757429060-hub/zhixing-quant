"""gap band 的口径单测：选票规则、引擎对账、换手行为（q-131）。

跑法：``python -m pytest strategy_lab/gap_band/test_gap_band.py -q``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import hold_band as hb  # noqa: E402
from strategy_lab.gap_band import eval_gap as eg  # noqa: E402


def _panel(n_codes: int = 40, n_days: int = 80, seed: int = 7) -> pd.DataFrame:
    """合成面板：确定性随机游走价格 + 每日随机打分（各票分数稳定但不完全静态）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    codes = [f"S{i:03d}" for i in range(n_codes)]
    base = 10.0 + rng.random(n_codes) * 20
    rets = rng.normal(0.0, 0.01, size=(n_days, n_codes))
    close = base * np.cumprod(1 + rets, axis=0)
    # 分数：每票一个缓慢漂移的基准分 + 每日小噪声，模拟排名寿命短的现实
    anchor = rng.random(n_codes)
    score = anchor + rng.normal(0.0, 0.03, size=(n_days, n_codes))
    rows = [
        {"date": d, "code": c, "close": float(close[i, j]), "factor": float(score[i, j])}
        for i, d in enumerate(dates) for j, c in enumerate(codes)
    ]
    return pd.DataFrame(rows)


@pytest.fixture()
def panel() -> pd.DataFrame:
    return _panel()


def test_gap_zero_is_exact_rank_top_n():
    ranking = [f"S{i:03d}" for i in range(40)]
    scores = {c: 1.0 - i / 100 for i, c in enumerate(ranking)}
    picks, st = eg.gap_picks(ranking, scores, ["S035", "S037"], top_n=30, gap=0.0)
    assert picks == ranking[:30]
    assert st["kept"] == 0          # S035/S037 都在 30 名之外，gap=0 不留


def test_gap_huge_keeps_held_even_if_ranked_far_out():
    ranking = [f"S{i:03d}" for i in range(40)]
    scores = {c: 1.0 - i / 1000 for i, c in enumerate(ranking)}
    held = [f"S{i:03d}" for i in range(30)]        # 持有票全在前 30 名
    picks, st = eg.gap_picks(ranking, scores, held, top_n=30, gap=5.0)
    assert picks == held
    assert st["kept"] == 30 and st["swapped"] == 0


def test_gap_replaces_only_when_score_gap_exceeded():
    ranking = [f"S{i:03d}" for i in range(40)]
    scores = {c: 1.0 - i / 1000 for i, c in enumerate(ranking)}
    # 持有票里混一张跌到第 36 名的，候选第 30 名比它高 0.006 分
    held = [f"S{i:03d}" for i in range(29)] + ["S035"]
    picks_lo, st_lo = eg.gap_picks(ranking, scores, held, top_n=30, gap=0.010)
    picks_hi, st_hi = eg.gap_picks(ranking, scores, held, top_n=30, gap=0.0005)
    assert len(picks_lo) == 30 and len(picks_hi) == 30
    assert len(set(picks_hi) - set(held)) == 1        # 0.0005 档换掉 S035
    assert set(picks_lo) == set(held)                 # 0.010 档挡在门外


def test_gap_picks_fills_when_held_shrinks():
    ranking = [f"S{i:03d}" for i in range(40)]
    scores = {c: 1.0 - i / 100 for i, c in enumerate(ranking)}
    picks, st = eg.gap_picks(ranking, scores, ["S025"], top_n=30, gap=0.05)
    assert len(picks) == 30 and len(set(picks)) == 30
    assert picks[0] == "S025"
    assert st["filled"] == 29


def test_book_score_alignment(panel):
    book = eg.Book.from_panel(panel)
    assert book.score.shape == (len(book.dates), len(book.codes))
    d = book.dates[-1]
    assert set(book.score_by_day[d]) <= set(book.codes)


def test_nav_gap_zero_matches_hold_band_bitwise(panel):
    book = eg.Book.from_panel(panel)
    mkt = hb.Market.from_panel(panel)
    tr_ref, tr_ours = [], []
    ref = hb.nav_with_band(mkt, top_n=30, unit_cost=hb.BASELINE_COST, period=1, turns_out=tr_ref)
    ours = eg.nav_with_gap(book, top_n=30, gap=0.0, unit_cost=hb.BASELINE_COST, turns_out=tr_ours)
    assert len(ref) == len(ours) == len(book.dates)
    assert np.max(np.abs(np.asarray(ref) - np.asarray(ours))) < 1e-12
    assert np.max(np.abs(np.asarray(tr_ref) - np.asarray(tr_ours))) < 1e-12


def test_nav_huge_gap_stops_name_changes(panel):
    """gap 极大时只留旧票（不再换名），换手只剩「等权重置」那一部分，必须低于基线总换手。"""
    book = eg.Book.from_panel(panel)
    turns_big: list[float] = []
    stats: dict[str, int] = {}
    eg.nav_with_gap(book, top_n=30, gap=10.0, unit_cost=hb.BASELINE_COST,
                    turns_out=turns_big, stats_out=stats)
    turns_base: list[float] = []
    eg.nav_with_gap(book, top_n=30, gap=0.0, unit_cost=hb.BASELINE_COST, turns_out=turns_base)
    assert turns_big[0] > 0                      # 建仓那次必然有换手
    assert stats["swapped"] == 0                 # 一张票都没被换掉
    assert sum(turns_big) < sum(turns_base)      # 总换手更低（只余等权重置）


def test_nav_cost_must_be_monotone(panel):
    book = eg.Book.from_panel(panel)
    nav0 = eg.nav_with_gap(book, top_n=30, gap=0.02, unit_cost=0.0)
    nav1 = eg.nav_with_gap(book, top_n=30, gap=0.02, unit_cost=0.00272)
    assert (np.asarray(nav1) <= np.asarray(nav0) + 1e-12).all()


def test_nav_equal_weight_drift(panel):
    """首日建仓后等权：无调仓月份里，权重漂移应使净值 = 各票涨幅的等权和。"""
    book = eg.Book.from_panel(panel)
    nav = eg.nav_with_gap(book, top_n=10, gap=10.0, unit_cost=0.0)
    m0 = book.dates[0].month
    i = next(i for i, d in enumerate(book.dates) if d.month != m0) - 1
    picks = book.rankings[book.dates[0]][:10]
    rel = []
    for c in picks:
        j = book.cidx[c]
        p0, p1 = book.price[0, j], book.price[i, j]
        rel.append(p1 / p0)
    assert nav[i] == pytest.approx(float(np.mean(rel)), rel=1e-12)
