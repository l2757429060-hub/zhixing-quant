"""tests/test_exec_open.py — 次日开盘成交口径的口径守卫（q-172）。

守五件事：

1. 决策日 = 每月第一个交易日；执行日 = 次一交易日，最后一期没有次日就不成对；
2. 价格全平时，开盘口径与收盘口径逐位相同（成本与换手算法没跑偏）；
3. 隔夜跳空时，开盘建仓必须真的吃到「开盘比前收盘贵」的代价；
4. 缺开盘价退回收盘，而不是悄悄丢掉这只票（名单不许变）；
5. 名单守门、alpha_power 锚点与报告尾注（样本内 / promotion_allowed=false）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location("exec_open_under_test",
                                               ROOT / "research" / "exec_open.py")
eo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eo)

DATES = [pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-02"), pd.Timestamp("2026-07-31"),
         pd.Timestamp("2026-08-01"), pd.Timestamp("2026-08-04")]


def _mkt(codes: list[str], price: np.ndarray, rankings: dict | None = None) -> hb.Market:
    dates = DATES[: len(price)]
    return hb.Market(dates=list(dates), codes=codes, price=np.asarray(price, dtype=float),
                     rankings=rankings or {d: list(codes) for d in dates},
                     cidx={c: i for i, c in enumerate(codes)})


def _panel(mkt: hb.Market, opens: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(mkt.dates):
        for j, c in enumerate(mkt.codes):
            rows.append({"date": d, "code": c, "open": opens[i][j],
                         "close": mkt.price[i][j], "factor": 1.0})
    return pd.DataFrame(rows)


def test_decision_and_exec_pairs():
    assert eo.decision_indices(DATES) == [0, 3]
    assert eo.exec_pairs(DATES) == [(0, 1), (3, 4)]
    # 最后一个决策日没有次日 → 不成对，不许凭空多算一期成交
    shorter = DATES[:4]
    assert eo.exec_pairs(shorter) == [(0, 1)]


def test_flat_prices_parity_with_close_execution():
    """全平价格：两口径的成交笔数与换手必须一样、最终净值逐位相同。

    曲线在决策日当天会差一位——收盘口径当天收盘已成交，开盘口径还持有老仓/现金，
    第二天开盘才换手，这是 T+1 的固有差别，不是口径错。
    """
    codes = ["c0", "c1", "c2"]
    price = np.full((5, 3), 10.0)
    rankings = {DATES[0]: codes, DATES[1]: codes, DATES[2]: codes,
                DATES[3]: ["c2", "c0", "c1"], DATES[4]: ["c2", "c0", "c1"]}
    mkt = _mkt(codes, price, rankings)

    entries: list[list[str]] = []
    turns_close: list[float] = []
    curve_close = hb.nav_with_band(mkt, top_n=2, unit_cost=eo.BASELINE_COST,
                                   buffer=0.0, min_hold_days=0, period=1,
                                   turns_out=turns_close, entries_out=entries)
    picks = {d: p for d, p in zip(eo.decision_indices(mkt.dates), entries)}
    curve_open, turns_open, spreads = eo.nav_with_open_exec(mkt, picks, price, eo.BASELINE_COST)

    assert curve_open[-1] == pytest.approx(curve_close[-1], abs=1e-12)
    assert [t for t in turns_open if t] == pytest.approx([t for t in turns_close if t], abs=1e-12)
    assert len(spreads) == 2


def test_overnight_gap_is_charged_to_open_execution():
    """同一只票：收盘 10 买 vs 次日开盘 12 买，净值必须差出 10/12。"""
    mkt = _mkt(["c0"], np.array([[10.0], [10.0]]))
    opens = np.array([[10.0], [12.0]])
    entries: list[list[str]] = []
    turns_close: list[float] = []
    curve_close = hb.nav_with_band(mkt, top_n=1, unit_cost=0.0,
                                   turns_out=turns_close, entries_out=entries)
    curve_open, turns_open, spreads = eo.nav_with_open_exec(
        mkt, {0: ["c0"]}, opens, 0.0)

    assert turns_open[0] == 0.0 and turns_open[1] == pytest.approx(1.0)
    assert curve_open[-1] == pytest.approx(10.0 / 12.0, abs=1e-12)
    assert curve_open[-1] < curve_close[-1]
    assert spreads[0]["mean_gap"] == pytest.approx(0.2)
    assert spreads[0]["hit_rate"] == 1.0


def test_missing_open_falls_back_to_close_and_keeps_names():
    """缺 open 的格子退回收盘：矩阵对齐，名单一只不少。"""
    codes = ["c0", "c1"]
    price = np.array([[10.0, 20.0], [11.0, 19.0]])
    mkt = _mkt(codes, price)
    opens = np.array([[10.0, np.nan], [np.nan, 19.0]])
    arr, missing = eo.open_matrix(_panel(mkt, opens), mkt)

    assert missing == 2
    assert np.isfinite(arr).all()
    assert arr[0, 1] == pytest.approx(20.0)   # 缺失列退回收盘
    assert arr[1, 0] == pytest.approx(11.0)

    curve_fallback, _, _ = eo.nav_with_open_exec(mkt, {0: codes}, arr, 0.0)
    curve_close, _, _ = eo.nav_with_open_exec(mkt, {0: codes}, price, 0.0)
    assert curve_fallback == pytest.approx(curve_close, abs=1e-12)


def test_picks_guard_blocks_on_any_mismatch():
    codes = ["c0", "c1", "c2"]
    mkt = _mkt(codes, np.full((5, 3), 10.0), {d: codes for d in DATES})
    decisions = eo.decision_indices(mkt.dates)
    good = eo.pick_blocks(mkt, decisions, 2)
    assert eo.guard_picks(mkt, decisions, good, 2)["ok"] is True
    bad = [["c2", "c1"], good[1]]
    out = eo.guard_picks(mkt, decisions, bad, 2)
    assert out["ok"] is False and out["mismatch"]


def test_anchor_check_passes_and_fails_honestly():
    good = {"close": {"alpha_annual_16bp": 0.032696, "turnover_sum": 33.4192}}
    assert eo.anchor_check(good)["passed"] is True
    bad = {"close": {"alpha_annual_16bp": 0.04, "turnover_sum": 33.4192}}
    out = eo.anchor_check(bad)
    assert out["passed"] is False and out["checks"]["alpha_16"] is False


def _payload(anchor_ok: bool = True) -> dict:
    block = {"n_months": 17, "alpha_annual_16bp": 0.032696, "t_stat_16bp": 0.309,
             "p_two_sided_16bp": 0.7572, "alpha_annual_13_6bp": 0.0379, "t_stat_13_6bp": 0.358,
             "alpha_annual_27_2bp": 0.0512, "t_stat_27_2bp": 0.595,
             "turnover_sum": 33.4192, "turnover_per_year": 22.0, "breakeven_bp": 25.8,
             "max_dd": -0.296, "sharpe": 0.18, "annualized": 0.0753}
    p = {
        "meta": {"run_at": "2026-12-07T02:00:00+08:00", "window": ["2025-07-01", "2026-12-04"],
                 "top_n": 30, "n_codes": 300, "open_missing": 3},
        "picks_guard": {"ok": True, "periods": 17, "mismatch": []},
        "control": {"ok": True, "turnover_got": 33.4192, "turnover_expected": 33.4192,
                    "turnover_diff": 0.0, "alpha_got": 0.032696, "alpha_expected": 0.032696,
                    "alpha_diff": 0.0, "curve_rel_diff_vs_buyhold_nav": 0.0},
        "close": block,
        "open": {**block, "alpha_annual_16bp": 0.0020, "alpha_annual_13_6bp": 0.0075,
                 "alpha_annual_27_2bp": 0.02},
        "diff": {"alpha_16bp": -0.030696, "alpha_13_6bp": -0.0304,
                 "alpha_27_2bp": -0.0312, "breakeven_bp": "-1.2 bp"},
        "spreads": [{"decision": "2025-07-01", "exec": "2025-07-02",
                     "mean_gap": -0.004, "hit_rate": 0.4}],
        "gap_stats": {"n": 1, "mean": -0.004, "median": -0.004, "positive": 0, "hit_rate": 0.0},
        "verdict": eo.verdict(-0.030696, -0.0312),
        "anchor": {"passed": anchor_ok, "checks": {"alpha_16": anchor_ok, "turnover": True}},
        "conclusion": ["x"],
    }
    return p


def test_render_keeps_sample_in_wording_and_anchor_gate():
    text = eo.render(_payload())
    assert "promotion_allowed=false" in text
    assert "次日开盘口径 16bp 后年化超额低" in text
    assert "| 逐期名单 30/30 一致 | PASS |" in text

    blocked = eo.render(_payload(anchor_ok=False))
    assert "BLOCKED" in blocked
