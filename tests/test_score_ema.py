"""research/score_ema.py 的单测：span=1 短路、EMA 只用过去、抖动被抹平、结论只说两窗同向。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import score_ema as se
from scripts import hold_band as hb


def _panel(days, factors) -> pd.DataFrame:
    rows = []
    for d, f in zip(days, factors):
        for code, val in f.items():
            rows.append((d, code, 100.0, float(val)))
    return pd.DataFrame(rows, columns=["date", "code", "close", "factor"])


def _days(n: int = 12) -> list[pd.Timestamp]:
    return list(pd.bdate_range("2026-01-05", periods=n))


# 1) span=1 必须逐位等于原值（对照组不允许任何改动）
def test_span_one_is_bitwise_identity():
    days = _days(6)
    panel = _panel(days, [{"A": 1.0, "B": 0.5}, {"A": 0.9, "B": 0.6},
                          {"A": 0.7, "B": 0.8}, {"A": 0.6, "B": 0.9},
                          {"A": 0.8, "B": 0.7}, {"A": 0.5, "B": 1.0}])
    out = se.smooth_factor(panel, 1)
    assert np.array_equal(out["factor"].to_numpy(), panel["factor"].to_numpy())
    assert list(out["code"]) == list(panel["code"])


# 2) EMA 只依赖当日及以前：截断数据重算，前缀必须完全相同
def test_ema_prefix_is_causal():
    days = _days(10)
    vals = [1.0, 0.4, 0.9, 0.2, 0.8, 0.3, 0.7, 0.1, 0.6, 0.5]
    panel = _panel(days, [{"A": v} for v in vals])
    full = se.smooth_factor(panel, 5).set_index("date")["factor"]
    for cut in (4, 7):
        part = se.smooth_factor(panel.iloc[:cut], 5).set_index("date")["factor"]
        assert np.allclose(full.iloc[:cut].to_numpy(), part.to_numpy(), rtol=0, atol=1e-12)


# 3) 平滑确实抹平日度抖动：交替序列的逐日变化幅度必须变小
def test_ema_smooths_daily_jitter():
    days = _days(12)
    vals = [1.0 if i % 2 == 0 else 0.0 for i in range(12)]
    panel = _panel(days, [{"A": v} for v in vals])
    raw = panel["factor"].to_numpy()
    smooth = se.smooth_factor(panel, 5)["factor"].to_numpy()
    assert np.abs(np.diff(smooth)).sum() < np.abs(np.diff(raw)).sum()
    assert smooth[1:].max() < raw.max() and smooth[1:].min() > raw.min()


# 4) 平滑后的排名与原排名在稳定票上一致；只在抖动票上变化
def test_ranking_keeps_stable_names():
    days = _days(8)
    stable = {"S1": 1.0, "S2": 0.95}
    jitter = [0.90, 0.10, 0.85, 0.15, 0.80, 0.20, 0.75, 0.25]
    panel = _panel(days, [{**stable, "J": v} for v in jitter])
    base = hb.Market.from_panel(panel)
    smooth = hb.Market.from_panel(se.smooth_factor(panel, 5))
    for d in base.dates:
        assert base.rankings[d][:2] == smooth.rankings[d][:2]


# 5) 结论只写两窗同向：换手升、超额两窗都降 → 必须明确说「换手没降但 alpha 掉了」
def _row(span: int, turn: float, alpha: float) -> dict:
    return {"span": span, "turnover_sum": turn, "alpha_annual_16bp": alpha}


def test_conclusions_require_both_windows_same_sign():
    ref = [_row(1, 33.0, 0.03), _row(5, 34.0, -0.01)]
    under = [_row(1, 21.0, 0.23), _row(5, 22.0, 0.15)]
    text = "\n".join(se.conclusions(ref, under))
    assert "没有任何 span 在两个窗口同时把换手降下来" in text
    assert "换手没降但 alpha 掉了" in text


def test_conclusions_single_window_gain_is_not_a_conclusion():
    ref = [_row(1, 33.0, 0.03), _row(5, 34.0, 0.05)]
    under = [_row(1, 21.0, 0.23), _row(5, 22.0, 0.10)]
    text = "\n".join(se.conclusions(ref, under))
    assert "两窗不同向" in text
    assert "两窗同向改善" not in text
