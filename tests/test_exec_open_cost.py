"""tests/test_exec_open_cost.py — 执行价×成本网格的归零点口径守卫（q-184）。

守六件事：

1. 成本档就是任务规定的八档 0/5/10/16/20/27.2/35/50bp；
2. 归零点线性插值算得对，且只认第一次由正转负；首档为负、全网格为正都有明确输出；
3. 两口径差 <1bp 才判「执行时点不改变成本安全边际」，差得多必须写清方向；
4. `alpha_power` 同式在本仓落盘数字上复现 25.8bp（口径对照列不是随便写的）；
5. 全平价格下，收盘与开盘两口径在每个成本档逐位相同；成本越高净值越低；
6. 16bp 守门吃 alpha_power 落盘值，报告必须带 promotion_allowed=false，守门不过写 BLOCKED。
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

_spec = importlib.util.spec_from_file_location("exec_open_cost_under_test",
                                               ROOT / "research" / "exec_open_cost.py")
eoc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eoc)

DATES = [pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-02"), pd.Timestamp("2026-07-31"),
         pd.Timestamp("2026-08-01"), pd.Timestamp("2026-08-04")]


def _mkt(codes: list[str], price: np.ndarray, rankings: dict | None = None) -> hb.Market:
    dates = DATES[: len(price)]
    return hb.Market(dates=list(dates), codes=codes, price=np.asarray(price, dtype=float),
                     rankings=rankings or {d: list(codes) for d in dates},
                     cidx={c: i for i, c in enumerate(codes)})


def test_cost_tiers_are_the_task_spec():
    assert tuple(eoc.COSTS_BP) == (0.0, 5.0, 10.0, 16.0, 20.0, 27.2, 35.0, 50.0)


def test_zero_crossing_interpolates_linearly_to_one_decimal():
    z = eoc.zero_crossing([0.0, 16.0, 35.0], [0.08, 0.04, -0.02])
    # 16 + 0.04/(0.04+0.02) * (35-16) = 16 + 12.6667 → 28.7
    assert z["bp"] == 28.7
    assert z["bracket"] == [16.0, 35.0]
    assert z["slope_per_bp"] == pytest.approx(-0.06 / 19.0, abs=1e-6)


def test_zero_crossing_edges():
    dead = eoc.zero_crossing([0.0, 16.0, 35.0], [-0.01, -0.02, -0.03])
    assert dead["bp"] == 0.0 and dead["bracket"] is None

    alive = eoc.zero_crossing([0.0, 16.0, 35.0], [0.08, 0.04, 0.01])
    assert alive["bp"] is None and "仍为正" in alive["note"]


def test_zero_crossing_skips_missing_tiers():
    z = eoc.zero_crossing([0.0, 16.0, 35.0], [0.08, None, 0.02, -0.01][:3])
    assert z["bp"] is None
    z2 = eoc.zero_crossing([0.0, 16.0, 35.0, 50.0], [0.08, None, -0.02, -0.04])
    # 跳过 16bp 的空档，第一次由正转负在 0→35 之间：0 + 0.08/(0.08+0.02)*35 = 28.0
    assert z2["bp"] == 28.0


def test_verdict_requires_one_bp_threshold():
    same = eoc.verdict(31.0, 30.9)
    assert same["code"] == "same_margin"
    assert "执行时点不改变成本安全边际" in same["text"]

    bad = eoc.verdict(31.0, 29.0)
    assert bad["code"] == "margin_differs" and "-2.0bp" in bad["text"]

    assert eoc.verdict(31.0, None)["code"] == "no_crossing"


def test_formula_breakeven_reproduces_landed_25_8():
    be = eoc.formula_breakeven(0.032696, 33.4192)
    assert be == 25.8
    # 16bp 档已经 -6%，毛超额为负 → 打平点在 16bp 之前就死了，公式口径返回 None
    assert eoc.formula_breakeven(-0.06, 33.4192) is None
    assert eoc.formula_breakeven(0.032696, 0.0) is None


def test_flat_prices_close_and_open_identical_at_every_cost():
    codes = ["c0", "c1", "c2"]
    price = np.full((5, 3), 10.0)
    rankings = {DATES[0]: codes, DATES[1]: codes, DATES[2]: codes,
                DATES[3]: ["c2", "c0", "c1"], DATES[4]: ["c2", "c0", "c1"]}
    mkt = _mkt(codes, price, rankings)
    entries: list[list[str]] = []
    turns16: list[float] = []
    curve16 = hb.nav_with_band(mkt, top_n=2, unit_cost=hb.BASELINE_COST,
                               buffer=0.0, min_hold_days=0, period=1,
                               turns_out=turns16, entries_out=entries)
    picks = {d: p for d, p in zip(eoc.eo.decision_indices(mkt.dates), entries)}

    for cost in (0.0, hb.BASELINE_COST, 0.01):
        curve_close, turns_close = eoc.close_curve(mkt, 2, cost)
        curve_open, turns_open, _ = eoc.eo.nav_with_open_exec(mkt, picks, price, cost)
        assert curve_open[-1] == pytest.approx(curve_close[-1], abs=1e-12)
        # 换手发生在决策日（收盘）还是次日（开盘），时点差一天，金额必须一样
        assert [t for t in turns_open if t] == pytest.approx(
            [t for t in turns_close if t], abs=1e-12)
        assert sum(turns_open) == pytest.approx(sum(turns_close), abs=1e-12)


def test_higher_cost_lowers_terminal_nav():
    mkt = _mkt(["c0", "c1"], np.full((5, 2), 10.0))
    curve_free, _, _ = eoc.eo.nav_with_open_exec(mkt, {0: ["c0", "c1"]}, mkt.price, 0.0)
    curve_cost, _, _ = eoc.eo.nav_with_open_exec(mkt, {0: ["c0", "c1"]}, mkt.price, 0.01)
    assert curve_cost[-1] < curve_free[-1]


def test_gate_16bp_reads_alpha_power_baseline():
    good = {"alpha_annual": 0.032696, "turnover_sum": 33.4192}
    assert eoc.gate_16bp(good)["passed"] is True

    bad = {"alpha_annual": 0.04, "turnover_sum": 33.4192}
    out = eoc.gate_16bp(bad)
    assert out["passed"] is False and out["checks"]["alpha_16bp"] is False


def _payload(gate_ok: bool = True, be_close: float = 31.0, be_open: float = 30.9) -> dict:
    def block(alpha: float, t: float) -> dict:
        return {"alpha_annual": alpha, "t_stat": t, "n_months": 17,
                "p_two_sided": 0.5, "turnover_sum": 33.4192}

    rows = [
        {"cost_bp": 0.0, "close": block(0.0676, 0.638), "open": block(0.0674, 0.674),
         "diff_alpha": -0.0002},
        {"cost_bp": 16.0, "close": block(0.032696, 0.309), "open": block(0.0325, 0.326),
         "diff_alpha": -0.0002},
        {"cost_bp": 27.2, "close": block(0.0083, 0.078), "open": block(0.0081, 0.081),
         "diff_alpha": -0.0002},
        {"cost_bp": 35.0, "close": block(-0.0088, -0.083), "open": block(-0.009, -0.09),
         "diff_alpha": -0.0002},
    ]
    be = {
        "close": {"bp": be_close, "bracket": [27.2, 35.0], "slope_per_bp": -0.0022,
                  "note": None, "formula_bp": 25.8},
        "open": {"bp": be_open, "bracket": [27.2, 35.0], "slope_per_bp": -0.0022,
                 "note": None, "formula_bp": 25.7},
        "diff_bp": round(be_open - be_close, 1),
    }
    return {
        "meta": {"run_at": "2026-12-07T02:15:00+08:00", "window": ["2025-07-01", "2026-12-04"],
                 "top_n": 30, "n_codes": 300, "open_missing": 3, "years": 1.43,
                 "costs_bp": [0.0, 5.0, 10.0, 16.0, 20.0, 27.2, 35.0, 50.0]},
        "picks_guard": {"ok": True, "periods": 18, "mismatch": []},
        "control": {"ok": True, "curve_rel_diff_vs_buyhold_nav": 0.0},
        "gate_16bp": {"passed": gate_ok,
                      "checks": {"turnover": gate_ok, "alpha_16bp": gate_ok},
                      "got": {"turnover": 33.4192, "alpha_16bp": 0.032696},
                      "diff": {"turnover": 0.0, "alpha_16bp": 0.0}},
        "grid": rows,
        "breakeven": be,
        "verdict": eoc.verdict(be_close, be_open),
        "conclusion": ["x"],
    }


def test_render_keeps_sample_in_wording_and_gate():
    text = eoc.render(_payload())
    assert "promotion_allowed=false" in text
    assert "执行时点不改变成本安全边际" in text
    assert "| 16bp 档复现超额 +3.2696% | PASS |" in text
    assert "31.0 bp" in text

    blocked = eoc.render(_payload(gate_ok=False))
    assert "BLOCKED" in blocked
