"""tests/test_neutral_cost_curve_window2024.py — 独立窗中性成本曲线守卫（q-193）。

守四件事：

1. 八档成本与参照窗 q-178 完全同口径；
2. 中性 vs 原始名单的重合数逐期算对（不能空口说「同名单」）；
3. 16bp 原始锚点三查（alpha / t / 换手）该 PASS 的 PASS、该 FAIL 的 FAIL；
4. 报告必须带 promotion_allowed=false，门禁不过写 BLOCKED。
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

_spec = importlib.util.spec_from_file_location(
    "neutral_cost_curve_window2024_under_test",
    ROOT / "research" / "neutral_cost_curve_window2024.py")
ncw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ncw)

DATES = [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02"), pd.Timestamp("2024-07-31"),
         pd.Timestamp("2024-08-01")]


def test_costs_match_reference_curve():
    assert tuple(ncw.COSTS_BP) == (0.0, 8.0, 16.0, 24.0, 27.2, 32.0, 40.0, 50.0)
    assert ncw.COSTS_BP == ncw.ncc.COSTS_BP


def test_overlap_counts_are_exact_per_rebalance():
    neutral = {DATES[0]: ["a", "b", "c"], DATES[3]: ["a", "d", "e"]}
    raw = {DATES[0]: ["a", "b", "x"], DATES[3]: ["a", "b", "c"], DATES[2]: ["z"]}
    out = ncw.overlap_counts(neutral, raw)
    assert [r["date"] for r in out] == ["2024-07-01", "2024-08-01"]
    assert out[0]["overlap"] == 2 and out[0]["overlap_ratio"] == pytest.approx(2 / 3, abs=1e-4)
    assert out[1]["overlap"] == 1


def test_raw_anchor_checks_alpha_t_turnover():
    got = {"16": {"alpha_annual": 0.232549, "t_stat": 3.063, "turnover_sum": 21.1192}}
    anchor = {"alpha_16": 0.232549, "t_16": 3.063, "turnover_16": 21.1192}
    assert ncw.check_raw_anchor(got, anchor)["passed"] is True

    bad = {"16": {"alpha_annual": 0.24, "t_stat": 3.063, "turnover_sum": 21.1192}}
    out = ncw.check_raw_anchor(bad, anchor)
    assert out["passed"] is False and out["checks"]["alpha_16"] is False


def test_parity_with_hold_band_on_synthetic_market():
    codes = ["c0", "c1", "c2"]
    mkt = hb.Market(dates=list(DATES), codes=codes, price=np.full((4, 3), 10.0),
                    rankings={d: list(codes) for d in DATES},
                    cidx={c: i for i, c in enumerate(codes)})
    picks = {d: ncw.qp.picks_at(mkt, i)
             for i, d in enumerate(DATES) if i in ncw.qp.quarterly_indices(mkt, 1)}
    out = ncw.parity_for_period(mkt, picks, 1)
    assert out["ok"] is True
    assert out["curve_max_abs_diff"] == 0.0


def _payload(gate_ok: bool = True) -> dict:
    def series(alpha: float, turn: float) -> dict:
        return {"alpha_annual": alpha, "t_stat": 0.5, "n_months": 11, "turnover_sum": turn}

    paired = {}
    for i, c in enumerate(ncw.COSTS_BP):
        diff = -0.1112 + 0.00167 * c
        paired[f"{c:g}"] = {
            "cost_bp": c,
            "quarterly": {"alpha_annual": 0.0369, "t_stat": 0.3},
            "monthly": {"alpha_annual": 0.1481, "t_stat": 1.2},
            "diff_annual_point": diff,
            "paired_stats": {"t_stat": -1.06 + i * 0.1},
            "primary": {"ci_low": -0.2551, "ci_high": 0.0449,
                        "p_diff_positive": 0.09 + i * 0.04},
        }
    cross = {"crossed": False, "bp": None, "bracket": [50.0, None],
             "mode": "none_in_grid", "extrapolated_bp": 66.4}
    return {
        "meta": {"run_at": "2026-12-07T02:28:00+08:00", "window": ["2024-07-01", "2025-06-30"],
                 "n_codes": 293, "top_n": 30, "costs_bp": list(ncw.COSTS_BP),
                 "n_boot": 1000, "seed": 20261207, "primary_block": 3},
        "gate": {"ok": gate_ok,
                 "raw_anchors": {
                     "monthly": {"passed": gate_ok, "got": {"alpha_annual": 0.232549,
                                                            "turnover_sum": 21.1192},
                                 "anchor": {"alpha_16": 0.232549, "turnover_16": 21.1192}},
                     "quarterly": {"passed": gate_ok, "got": {"alpha_annual": 0.045789,
                                                              "turnover_sum": 6.4955},
                                   "anchor": {"alpha_16": 0.045789, "turnover_16": 6.4955}},
                 },
                 "parity": {"period1": {"ok": gate_ok, "curve_max_abs_diff": 0.0,
                                        "turnover_max_abs_diff": 0.0},
                            "period3": {"ok": gate_ok, "curve_max_abs_diff": 0.0,
                                        "turnover_max_abs_diff": 0.0}},
                 "anchors_source": "reports/pooled_diff_2026.json", "n_codes_anchor": 293},
        "overlaps": {"quarterly": [{"date": "2024-07-01", "neutral_n": 30, "raw_n": 30,
                                    "overlap": 17, "overlap_ratio": 0.5667}],
                     "monthly": [{"date": "2024-07-01", "neutral_n": 30, "raw_n": 30,
                                  "overlap": 18, "overlap_ratio": 0.6}]},
        "series": {"neutral_quarterly": {"16": series(0.0289, 6.4955)},
                   "neutral_monthly": {"16": series(0.1133, 21.1192)}},
        "paired": paired,
        "verdict": {"code": "no_overtake",
                    "text": "**0–50bp 八档里中性季度−月度全部为负，任何档位都不反超**："
                            "0bp -11.12pp → 50bp -2.75pp；按末段斜率线性外推归零点约 66.4bp。",
                    "crossing": cross,
                    "slope": {"avg_pp_per_bp": 0.1674, "last_pp_per_bp": 0.1674},
                    "diff_16bp": -0.0844, "turnover_diff": 14.49},
        "reference_window": {"crossing": {"crossed": False, "extrapolated_bp": 70.4}},
        "conclusion": ["x"],
    }


def test_render_keeps_sample_label_and_gate():
    text = ncw.render(_payload())
    assert "promotion_allowed=false" in text
    assert "任何档位都不反超" in text
    assert "| 原始月度 16bp 复现 q-169/q-174 | PASS |" in text
    assert "重合" in text

    blocked = ncw.render(_payload(gate_ok=False))
    assert "BLOCKED" in blocked
