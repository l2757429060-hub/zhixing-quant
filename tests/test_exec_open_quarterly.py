"""tests/test_exec_open_quarterly.py — 季度 T+1 开盘口径的口径守卫（q-198）。

守六件事：① 季度调仓日与 ``nav_with_band(period=3)`` 同源（7/10/1/4 月）且等于 landed
锚点；② 全平价格时两口径最终净值逐位相同、非零换手笔笔相同（曲线只差首个建仓日一位）；
③ 隔夜跳空时开盘建仓真吃到代价；④ 守门对换手/超额/旧列/n_months/调仓次数/打平点/名单
任一项对不上都判 BLOCKED；⑤ ±2pp 阈值：超出写「不稳健」；⑥ 尾注 ``promotion_allowed=false``。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "exec_open_quarterly_under_test", ROOT / "research" / "exec_open_quarterly.py")
eq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eq)


def _mkt(dates: list[pd.Timestamp], codes: list[str], price: np.ndarray,
         rankings: dict | None = None) -> hb.Market:
    return hb.Market(dates=list(dates), codes=codes, price=np.asarray(price, dtype=float),
                     rankings=rankings or {d: list(codes) for d in dates},
                     cidx={c: i for i, c in enumerate(codes)})


def test_rebalance_cadence_matches_hold_band_and_anchor_months():
    dates = list(pd.bdate_range("2024-07-01", "2025-06-30"))
    idx = eq.rebalance_indices(dates, eq.PERIOD)
    months = eq.decision_months(dates, idx)
    assert months == qw.rebalance_months(dates, 3)
    assert months == ["2024-07", "2024-10", "2025-01", "2025-04"]
    assert idx[0] == 0
    # 每个调仓日都是该月第一个交易日
    for i in idx:
        assert dates[i].day <= 3

    ref = list(pd.bdate_range("2025-07-01", "2026-12-04"))
    assert eq.ANCHOR_MONTHS["reference"] == qw.rebalance_months(ref, 3)
    und = list(pd.bdate_range("2024-07-01", "2025-06-30"))
    assert eq.ANCHOR_MONTHS["under_test"] == qw.rebalance_months(und, 3)


def test_flat_prices_parity_with_close_execution():
    """全平价格：季度两口径最终净值逐位相同，换手事件一一对应。"""
    dates = list(pd.bdate_range("2024-06-03", "2025-07-31"))
    codes = ["c0", "c1", "c2"]
    price = np.full((len(dates), len(codes)), 10.0)
    mkt = _mkt(dates, codes, price)

    turns_close: list[float] = []
    entries: list[list[str]] = []
    curve_close = hb.nav_with_band(mkt, top_n=2, unit_cost=eq.hb.BASELINE_COST, buffer=0.0,
                                   min_hold_days=0, period=eq.PERIOD,
                                   turns_out=turns_close, entries_out=entries)
    decisions = eq.rebalance_indices(mkt.dates)
    assert len(entries) == len(decisions)
    picks = {d: list(p) for d, p in zip(decisions, entries)}
    curve_open, turns_open, spreads = eq.xo.nav_with_open_exec(
        mkt, picks, price, eq.hb.BASELINE_COST)

    assert curve_open[-1] == pytest.approx(curve_close[-1], abs=1e-12)
    assert [t for t in turns_open if t] == pytest.approx([t for t in turns_close if t], abs=1e-12)
    assert len(spreads) == len(decisions)


def test_overnight_gap_is_charged_to_open_execution():
    """同一只票：收盘 10 买 vs 次日开盘 12 买，净值必须差出 10/12。"""
    dates = [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02")]
    mkt = _mkt(dates, ["c0"], np.array([[10.0], [10.0]]))
    opens = np.array([[10.0], [12.0]])
    decisions = eq.rebalance_indices(mkt.dates)
    assert decisions == [0]
    curve_open, turns_open, spreads = eq.xo.nav_with_open_exec(mkt, {0: ["c0"]}, opens, 0.0)

    assert turns_open[0] == 0.0 and turns_open[1] == pytest.approx(1.0)
    assert curve_open[-1] == pytest.approx(10.0 / 12.0, abs=1e-12)
    assert spreads[0]["mean_gap"] == pytest.approx(0.2)
    assert spreads[0]["hit_rate"] == 1.0


def test_control_vs_anchor_blocks_on_any_mismatch():
    good_close = {"turnover_sum": 10.4273, "alpha_annual_16bp": 0.057277,
                  "alpha_annual_legacy": 0.051231, "n_months": 17, "breakeven_bp": 63.2}
    good_picks = {"ok": True, "periods": 6, "mismatch": []}
    ok = eq.control_vs_anchor("reference", good_close, good_picks, 6,
                              eq.ANCHOR_MONTHS["reference"],
                              expected_months=eq.ANCHOR_MONTHS["reference"])
    assert ok["ok"] is True and all(ok["checks"].values())

    bad_alpha = {**good_close, "alpha_annual_16bp": 0.060000}
    out = eq.control_vs_anchor("reference", bad_alpha, good_picks, 6,
                               eq.ANCHOR_MONTHS["reference"],
                               expected_months=eq.ANCHOR_MONTHS["reference"])
    assert out["ok"] is False and out["checks"]["alpha_16bp"] is False

    bad_legacy = {**good_close, "alpha_annual_legacy": 0.060000}
    out = eq.control_vs_anchor("reference", bad_legacy, good_picks, 6,
                               eq.ANCHOR_MONTHS["reference"],
                               expected_months=eq.ANCHOR_MONTHS["reference"])
    assert out["checks"]["alpha_legacy"] is False and out["ok"] is False

    bad_turn = {**good_close, "turnover_sum": 10.9000}
    out = eq.control_vs_anchor("reference", bad_turn, good_picks, 6,
                               eq.ANCHOR_MONTHS["reference"],
                               expected_months=eq.ANCHOR_MONTHS["reference"])
    assert out["ok"] is False and out["checks"]["turnover"] is False

    bad_months = eq.control_vs_anchor("reference", good_close, good_picks, 6,
                                      ["2025-08", "2025-11"], expected_months=["2025-07"])
    assert bad_months["checks"]["months"] is False and bad_months["ok"] is False

    bad_picks = eq.control_vs_anchor("reference", good_close,
                                     {"ok": False, "periods": 6, "mismatch": ["第2期 29/30"]},
                                     6, eq.ANCHOR_MONTHS["reference"],
                                     expected_months=eq.ANCHOR_MONTHS["reference"])
    assert bad_picks["checks"]["picks"] is False and bad_picks["ok"] is False

    und = eq.control_vs_anchor(
        "under_test",
        {"turnover_sum": 6.4955, "alpha_annual_16bp": 0.045789,
         "alpha_annual_legacy": 0.040073, "n_months": 11, "breakeven_bp": 83.1},
        {"ok": True}, 4, eq.ANCHOR_MONTHS["under_test"],
        expected_months=eq.ANCHOR_MONTHS["under_test"])
    assert und["ok"] is True


def test_verdict_threshold_is_two_pp():
    assert eq.verdict(None)["code"] == "no_data"
    assert eq.verdict(0.0)["code"] == "negligible"
    assert eq.verdict(-0.0199)["code"] == "negligible"
    assert eq.verdict(-0.0201)["code"] == "degraded"
    assert eq.verdict(0.0201)["code"] == "improved"


def _win(tag: str, diff16: float) -> dict:
    a = eq.ANCHORS[tag]
    block = {"n_months": a["n_months"], "turnover_sum": a["turnover"],
             "alpha_gross_0bp": 0.065913, "alpha_annual_16bp": a["alpha16"],
             "t_stat_16bp": 0.661, "alpha_annual_current": 0.0586,
             "t_stat_current": 0.68, "alpha_annual_legacy": a["alpha_legacy"],
             "t_stat_legacy": 0.59, "breakeven_bp": a["breakeven"], "max_dd": -0.12}
    picks_guard = {"ok": True, "periods": a["periods"], "mismatch": []}
    ctl = eq.control_vs_anchor(tag, block, picks_guard, a["periods"],
                               eq.ANCHOR_MONTHS[tag], expected_months=eq.ANCHOR_MONTHS[tag])
    return {
        "tag": tag, "label": eq.WINDOW_LABELS[tag],
        "periods": a["periods"], "months": eq.ANCHOR_MONTHS[tag], "open_missing": 2,
        "picks_guard": picks_guard,
        "control": ctl,
        "close": block,
        "open": {**block, "alpha_annual_16bp": a["alpha16"] + diff16,
                 "alpha_annual_current": 0.0586 + diff16},
        "diff": {"alpha_16bp": diff16, "alpha_current": diff16, "breakeven_bp": -0.2},
        "spreads": [{"decision": "2025-07-01", "exec": "2025-07-02",
                     "mean_gap": -0.004, "hit_rate": 0.4}],
        "gap_stats": {"n": 1, "mean": -0.004, "median": -0.004, "positive": 0, "hit_rate": 0.0},
        "verdict": eq.verdict(diff16),
    }


def _payload(ref_diff: float, und_diff: float, gates_ok: bool = True) -> dict:
    windows = {"reference": _win("reference", ref_diff), "under_test": _win("under_test", und_diff)}
    return {
        "meta": {"run_at": "2026-12-07T02:40:00+08:00", "period": 3, "top_n": 30,
                 "n_factors": 8, "windows": {"reference": ["2025-07-01", "2026-12-04"],
                                             "under_test": ["2024-07-01", "2025-06-30"]}},
        "gates_ok": gates_ok,
        "windows": windows,
        "overall": eq.overall_verdict(windows),
        "baseline": {"available": True, "consistent": True},
    }


def test_overall_verdict_is_robust_only_when_both_windows_within_tol():
    p = _payload(-0.004, 0.006)
    assert p["overall"]["code"] == "robust"
    assert eq.overall_verdict({"reference": _win("reference", -0.004),
                               "under_test": _win("under_test", -0.03)})["code"] == "not_robust"


def test_render_keeps_sample_in_wording_and_gate():
    text = eq.render(_payload(-0.004, 0.006))
    assert "promotion_allowed=false" in text
    assert "| 逐期名单 30/30 一致 | PASS |" in text or "逐期名单 30/30 一致" in text
    assert "执行口径差可忽略" in text
    assert "逐期成交价差" in text

    weak = eq.render(_payload(0.001, -0.03))
    assert "不稳健" in weak

    blocked = eq.render(_payload(0.0, 0.0, gates_ok=False))
    assert "BLOCKED" in blocked
