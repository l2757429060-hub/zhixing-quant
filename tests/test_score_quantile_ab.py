"""strategy_lab/score_quantile_ab.py 的映射、并列、极端值与尺度敏感性（q-398）。

只测纯计算与合成面板，不跑真实行情；实跑证据在
`reports/score_quantile_ab_2026.md`（脚本头写了重跑命令）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "strategy_lab_score_quantile_ab", ROOT / "strategy_lab" / "score_quantile_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SA = _load()


# ── 分位映射 ───────────────────────────────────────────────────────────────
def test_order_is_preserved_on_random_scores():
    rng = np.random.default_rng(7)
    s = pd.Series(rng.normal(size=200))
    q = SA.quantile_scores(s)
    assert np.all(np.diff(q.to_numpy()[np.argsort(s.to_numpy())]) > 0)
    assert list(q.rank()) == list(s.rank())


def test_ties_get_identical_value():
    s = pd.Series([0.9, 0.5, 0.5, 0.5, 0.1])
    q = SA.quantile_scores(s)
    assert q.iloc[1] == q.iloc[2] == q.iloc[3]
    assert q.iloc[0] > q.iloc[1] > q.iloc[4]


def test_single_element_is_zero_and_bounded():
    q = SA.quantile_scores(pd.Series([42.0]))
    assert abs(float(q.iloc[0])) < 1e-12
    # top30 这种小截面也不许出现 ±inf（p=(r-0.5)/n 的作用就在这）
    small = SA.quantile_scores(pd.Series(np.arange(30.0)))
    assert np.isfinite(small.to_numpy()).all()
    assert abs(float(small.iloc[15])) < 0.05


def test_non_finite_is_dropped_not_ranked():
    s = pd.Series([1.0, np.inf, -np.inf, np.nan, 2.0])
    q = SA.quantile_scores(s)
    assert int(q.isna().sum()) == 3
    assert q.iloc[4] > q.iloc[0]  # 2.0 仍高于 1.0，inf 没有抢走名次


def test_large_sample_is_standard_normal():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.exponential(size=5000))
    q = SA.quantile_scores(s).dropna()
    assert abs(float(q.mean())) < 0.05
    assert abs(float(q.std(ddof=0)) - 1.0) < 0.1


def test_quantile_panel_keeps_raw_and_preserves_order():
    rows = []
    for d in pd.date_range("2024-01-01", periods=5):
        for i, c in enumerate(["000001", "000002", "000003", "000004"]):
            rows.append({"date": d, "code": c, "close": 10.0 + i, "factor": [0.9, 0.7, 0.7, 0.2][i]})
    panel = pd.DataFrame(rows)
    out = SA.quantile_panel(panel)
    assert (out["factor_raw"] == panel["factor"]).all()
    for d, sub in out.groupby("date"):
        a = sub.sort_values("factor", ascending=False)["code"].tolist()
        b = sub.sort_values("factor_raw", ascending=False)["code"].tolist()
        assert a == b


# ── 尺度只在权重里收费 ─────────────────────────────────────────────────────
def _panel(n_codes=40, n_days=40, skew=True):
    rng = np.random.default_rng(11)
    rows = []
    for k, d in enumerate(pd.date_range("2024-01-01", periods=n_days, freq="B")):
        scores = np.linspace(0.0, 1.0, n_codes) ** (3 if skew else 1)
        for i, c in enumerate([f"{i:06d}" for i in range(n_codes)]):
            rows.append({"date": d, "code": c, "close": 10.0 + 0.1 * i + 0.01 * k,
                         "factor": float(scores[i]) + 1e-9})
    return pd.DataFrame(rows)


def test_top_n_picks_are_identical_under_monotone_map():
    panel = _panel()
    q = SA.quantile_panel(panel)
    d = panel["date"].iloc[0]
    a = panel[panel["date"] == d].nlargest(10, "factor")["code"].tolist()
    b = q[q["date"] == d].nlargest(10, "factor")["code"].tolist()
    assert a == b


def test_weight_profile_is_more_concentrated_in_quantile_space():
    panel = _panel(skew=True)
    q = SA.quantile_panel(panel)
    raw = SA.weight_profile(panel, 10)
    z = SA.weight_profile(q, 10)
    assert z["p90"] > raw["p90"] and z["max"] > raw["max"]
    assert z["p10"] < raw["p10"]


def test_weighted_nav_weights_sum_to_one_and_costs_bite():
    panel = _panel(n_codes=10, n_days=25)
    turns: list[float] = []
    curve = SA.weighted_nav(panel, top_n=10, unit_cost=0.0016, turns_out=turns)
    assert len(curve) == panel["date"].nunique()
    # 价格单调上行、权重固定 → 净值上行；首期建仓只付一次成本
    assert curve[-1] > 1.0
    assert turns[0] > 0 and abs(turns[0] - 1.0) < 1e-9
    assert abs(curve[0] - (1 - 0.0016 * turns[0])) < 1e-9


def test_weighted_nav_flat_prices_erodes_by_cost_only():
    panel = _panel(n_codes=5, n_days=25)
    panel["close"] = 10.0
    turns: list[float] = []
    curve = SA.weighted_nav(panel, top_n=5, unit_cost=0.0016, turns_out=turns)
    assert abs(curve[0] - (1 - 0.0016 * turns[0])) < 1e-9
    # 月度再平衡，若权重没漂移，后续换手应接近 0
    assert sum(turns[1:]) < 1e-6


def test_self_check_properties_pass():
    for line in SA.self_check():
        assert line
