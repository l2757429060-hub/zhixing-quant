"""scripts/combo_cohort.py 的单测：远期收益计算、统计口径、覆盖率与渲染。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from scripts import combo_cohort as cc


def _panel(rows):
    return pd.DataFrame(rows, columns=["date", "code", "close", "factor"])


def _dates(n, start="2026-01-05"):
    return pd.bdate_range(start, periods=n)


def test_cohort_basic_returns():
    dates = _dates(3)
    panel = _panel([
        (dates[0], "A", 100.0, 1.0), (dates[0], "B", 100.0, 0.9),
        (dates[1], "A", 110.0, 1.0), (dates[1], "B", 100.0, 0.9),
        (dates[2], "A", 121.0, 1.0), (dates[2], "B", 100.0, 0.9),
    ])
    out = cc.cohort_returns(panel, top_n=2, horizons=(1, 2))
    # 两天都各涨 10%/0%，等权 5%；2 日窗口只有第一根有样本
    assert [v for _, v in out[1]] == [pytest.approx(0.05), pytest.approx(0.05)]
    assert [v for _, v in out[2]] == [pytest.approx(0.105)]    # A +21%, B 0% → 10.5%
    assert len(out[1]) == 2 and len(out[2]) == 1                # 末端不够天数就没有样本


def test_cohort_picks_top_n_only():
    dates = _dates(2)
    panel = _panel([
        (dates[0], "A", 100.0, 1.0), (dates[0], "B", 100.0, 0.5),
        (dates[1], "A", 200.0, 1.0), (dates[1], "B", 100.0, 0.5),
    ])
    out = cc.cohort_returns(panel, top_n=1, horizons=(1,))
    assert [v for _, v in out[1]] == [pytest.approx(1.0)]


def test_cohort_drops_low_coverage():
    dates = _dates(2)
    panel = _panel([
        (dates[0], "A", 100.0, 1.0), (dates[0], "B", 100.0, 0.9),
        (dates[0], "C", 100.0, 0.8), (dates[0], "D", 100.0, 0.7),
        (dates[1], "A", 110.0, 1.0),
    ])
    out = cc.cohort_returns(panel, top_n=4, horizons=(1,))
    assert out[1] == []          # 只有 1/4 可定价，低于 80%


def test_cohort_treats_zero_close_as_unpricable():
    dates = _dates(2)
    panel = _panel([
        (dates[0], "A", 100.0, 1.0), (dates[0], "B", 100.0, 0.9),
        (dates[1], "A", 0.0, 1.0), (dates[1], "B", 120.0, 0.9),
    ])
    out = cc.cohort_returns(panel, top_n=2, horizons=(1,))
    assert out[1] == []          # A 停牌/坏数据 → 覆盖率 1/2 不足，整日剔除


def test_stats_empty():
    assert cc.stats([], 5) == {"n": 0}


def test_stats_numbers_and_t():
    rows = [(pd.Timestamp("2026-01-05"), 0.01), (pd.Timestamp("2026-01-06"), 0.03),
            (pd.Timestamp("2026-01-07"), -0.01), (pd.Timestamp("2026-01-08"), 0.05)]
    s = cc.stats(rows, 5)
    vals = np.array([0.01, 0.03, -0.01, 0.05])
    assert s["n"] == 4
    assert s["mean"] == pytest.approx(vals.mean(), abs=1e-9)
    assert s["median"] == pytest.approx(float(np.median(vals)), abs=1e-9)
    assert s["hit_rate"] == 0.75
    assert s["t_naive"] == pytest.approx(round(vals.mean() / (vals.std(ddof=1) / math.sqrt(4)), 3))
    assert s["t_overlap_adj"] == pytest.approx(round(s["t_naive"] / math.sqrt(5), 3))
    assert s["annualized"] == pytest.approx(round(vals.mean() * 252 / 5, 6))
    assert s["p10"] <= s["median"] <= s["p90"]


def test_stats_single_sample_no_t():
    s = cc.stats([(pd.Timestamp("2026-01-05"), 0.02)], 5)
    assert s["n"] == 1 and s["hit_rate"] == 1.0
    assert s["std"] is None


def test_by_year_splits():
    rows = [(pd.Timestamp("2025-07-01"), 0.01), (pd.Timestamp("2026-01-05"), -0.02)]
    out = cc.by_year(rows)
    assert list(out) == ["2025", "2026"]
    assert out["2026"]["mean"] == pytest.approx(-0.02)


def test_render_contains_tables():
    payload = {
        "meta": {"run_at": "2026-12-06T15:00:00+08:00", "window": ["2025-07-01", "2026-12-04"],
                 "top_n": 30},
        "cohort": {"5": cc.stats([(pd.Timestamp("2026-01-05"), 0.01)], 5),
                   "20": {"n": 0}},
        "by_year": {"20": {"2026": cc.stats([(pd.Timestamp("2026-01-05"), 0.01)], 20)}},
    }
    text = cc.render(payload)
    assert "每日 cohort 分布" in text
    assert "| 5 日 | 1 |" in text
    assert "| 2026 |" in text
    assert "不是收益承诺" in text


# ---------- NAV 口径 ----------

def test_nav_metrics_basic():
    m = cc.nav_metrics([1.0, 1.1, 1.21])
    assert m["n_days"] == 3
    assert m["total"] == pytest.approx(0.21, abs=1e-9)
    assert m["max_dd"] == pytest.approx(0.0)
    assert m["annual"] > 0


def test_nav_metrics_short_or_bad():
    assert cc.nav_metrics([1.0]) == {"n_days": 1}
    assert cc.nav_metrics([0.0, 1.0]) == {"n_days": 2}
    assert cc.nav_metrics([]) == {"n_days": 0}


def test_buyhold_nav_drifts_weights_and_charges_cost():
    dates = _dates(3)
    panel = _panel([
        (dates[0], "A", 100.0, 1.0), (dates[0], "B", 100.0, 0.9),
        (dates[1], "A", 200.0, 1.0), (dates[1], "B", 100.0, 0.9),
        (dates[2], "A", 200.0, 1.0), (dates[2], "B", 100.0, 0.9),
    ])
    nav = cc.buyhold_nav(panel, top_n=2, unit_cost=0.0016, mode="buyhold")
    assert nav[0] == pytest.approx(1.0 - 0.0016, abs=1e-9)      # 建仓换手 100%
    assert nav[1] == pytest.approx((1.0 - 0.0016) * 1.5, abs=1e-9)  # A 翻倍、B 不动
    assert nav[2] == pytest.approx(nav[1], abs=1e-9)


def test_buyhold_nav_empty_panel():
    panel = _panel([(pd.Timestamp("2026-01-05"), "A", 100.0, float("nan"))])
    assert cc.buyhold_nav(panel, top_n=1) == []


def test_buyhold_nav_period_controls_rebalance_count():
    """period=1 每月调仓 6 次；period=3 只在第 0/3 月调仓 2 次。"""
    months = ["2026-01-05", "2026-02-02", "2026-03-02",
              "2026-04-01", "2026-05-04", "2026-06-01"]
    rows = []
    growth = {"A": 0.05, "B": 0.0, "C": -0.02}
    for i, d in enumerate(months):
        for k, code in enumerate(("A", "B", "C")):
            # 三只票涨跌不同，持仓权重才会漂移，调仓日才有真实换手
            rows.append((pd.Timestamp(d), code, 100.0 * (1 + growth[code] * i), float(k)))
    panel = _panel(rows)
    t_m: list[float] = []
    t_q: list[float] = []
    cc.buyhold_nav(panel, top_n=2, unit_cost=0.0, turns_out=t_m, period=1)
    cc.buyhold_nav(panel, top_n=2, unit_cost=0.0, turns_out=t_q, period=3)
    assert sum(1 for x in t_m if x > 0) == 6
    assert sum(1 for x in t_q if x > 0) == 2
    assert len(t_q) == len(months)


def test_buyhold_nav_full_pool_equals_equal_weight():
    """top_n 覆盖全部代码时，基准就是等权：一涨一跌各 20% 必然回到 1.0。"""
    dates = _dates(2)
    panel = _panel([
        (dates[0], "A", 100.0, 1.0), (dates[0], "B", 100.0, 0.0),
        (dates[1], "A", 120.0, 1.0), (dates[1], "B", 80.0, 0.0),
    ])
    nav = cc.buyhold_nav(panel, top_n=2, unit_cost=0.0, mode="buyhold")
    assert nav[0] == pytest.approx(1.0)
    assert nav[1] == pytest.approx(1.0, abs=1e-12)


# ---------- 基准对照段 ----------

def test_render_shows_bench_gap_only_when_present():
    base = {
        "meta": {"run_at": "x", "window": ["a", "b"], "top_n": 30},
        "cohort": {"5": {"n": 0}, "20": {"n": 0}},
        "by_year": {"20": {}},
        "nav": {},
    }
    assert "相对基准" not in cc.render(base)
    text = cc.render(dict(base, bench={
        "label": "池内等权", "n_codes": 300, "annual_gap": -0.031, "relative_total": -0.04}))
    assert "相对基准" in text
    assert "-3.10%" in text and "-4.00%" in text
    assert "不构成跑赢全市场的证据" in text

