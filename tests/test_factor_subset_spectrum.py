"""tests/test_factor_subset_spectrum.py — 因子子集谱的排序、门槛与报告口径（q-154）。

守四件事：

1. ρ1 升序就是 q-109/q-132 同一把尺子（同值用 ρ5、再用名字），子集不能挑错；
2. k=8 档必须逐位复现（半衰期 3.60 / 换手 31.2667 / 16bp +3.2696% t=0.309），
   任一项漂移就 BLOCKED，不许带着歪尺子出结论；
3. 报告的「怎么读」必须把三项判据逐条写成 是/否，并明确给出「少因子这条路不成立」——
   不能只摆一张表让读者自己猜；
4. 门槛未过时报告直接 BLOCKED，不出现判决段。
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("factor_subset_spectrum_under_test",
                                               ROOT / "research" / "factor_subset_spectrum.py")
fss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fss)


def _fits(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame([{"factor": n, "rho1": r1, "rho5": r5, "rho10": r10, "half_life": 1.0}
                         for n, r1, r5, r10 in rows])


def _stat(half_life=3.60, turnover=31.2667, replaced=28.38,
          a16=0.032696, t16=0.309, a272=0.008254, t272=0.078,
          factors=("a", "b"), a136=0.0379, t136=0.36) -> dict:
    return {"half_life": half_life, "rho1": 0.8263, "rho5": 0.34,
            "turnover_sum": turnover, "replaced_mean": replaced,
            "factors": list(factors),
            "grid": {"16.0": {"alpha_annual": a16, "t_stat": t16, "n_months": 17},
                     "27.2": {"alpha_annual": a272, "t_stat": t272, "n_months": 17},
                     "13.615": {"alpha_annual": a136, "t_stat": t136, "n_months": 17}}}


def _payload(*, landed=True, base8=True) -> dict:
    variants = {
        "k2": {"stat": _stat(3.10, 30.6667, 27.81, 0.1136, 1.34, 0.0889, 1.049, ("a", "b")),
               "overlap": {"mean_overlap": 15.03, "rate": 0.501, "mean_replaced": 14.97}},
        "k4": {"stat": _stat(3.33, 31.1333, 28.25, 0.0627, 0.70, 0.0386, 0.432, ("a", "b", "c", "d")),
               "overlap": {"mean_overlap": 18.42, "rate": 0.614, "mean_replaced": 11.58}},
        "k6": {"stat": _stat(3.31, 30.7333, 27.88, 0.1434, 1.56, 0.1189, 1.296, ("a", "b", "c", "d", "e", "f")),
               "overlap": {"mean_overlap": 19.20, "rate": 0.64, "mean_replaced": 10.8}},
        "k8": {"stat": _stat(factors=("a", "b", "c", "d", "e", "f", "g", "h")),
               "overlap": {"mean_overlap": 30.0, "rate": 1.0, "mean_replaced": 0.0}},
    }
    return {
        "meta": {"generated_at": "2026-12-07T01:30:00+08:00",
                 "window": ["2025-07-01", "2026-12-04"], "n_codes": 300, "n_dates": 8,
                 "top_n": 30, "costs_bp": [0.0, 16.0, 26.1, 27.2, 31.5, 13.615], "ks": [2, 4, 6, 8],
                 "promotion_allowed": False},
        "landed_check": {"passed": landed, "rows": [{"factor": "x", "max_diff": 0.0}]},
        "gate": {"landed": landed, "base8": {"passed": base8, "checks": {
            "half_life": base8, "turnover_sum": base8, "alpha_16": base8,
            "t_16": base8, "alpha_27_2": base8}}},
        "variants": variants,
    }


def test_order_names_ascending_rho1_with_tiebreaks():
    fits = _fits([
        ("adv_combo_mul_02", 0.0314, 0.0268, 0.0280),
        ("bowl_upper_band_squeeze", 0.0120, 0.0094, 0.0126),
        ("adv_combo_mean_01", 0.0116, 0.0029, -0.0041),
        ("amount_price_divergence", 0.0130, 0.0155, 0.0165),
    ])
    assert fss.order_names(fits) == [
        "adv_combo_mean_01", "bowl_upper_band_squeeze", "amount_price_divergence", "adv_combo_mul_02"]


def test_order_names_tie_on_rho1_breaks_by_rho5():
    fits = _fits([
        ("b", 0.0120, 0.0100, 0.01),
        ("a", 0.0120, 0.0050, 0.01),
        ("c", 0.0120, 0.0020, 0.01),
    ])
    assert fss.order_names(fits) == ["c", "a", "b"]


def test_equal_weights_normalised_and_sized():
    w = fss.equal_weights(["a", "b", "c"])
    assert len(w) == 3 and math.isclose(float(w.sum()), 1.0)
    assert set(np.round(w.to_numpy(), 12)) == {round(1 / 3, 12)}
    assert fss.equal_weights([]).empty


def test_check_base8_passes_only_on_pinned_numbers():
    assert fss.check_base8(_stat())["passed"]
    off = fss.check_base8(_stat(turnover=31.50))
    assert not off["passed"] and off["checks"]["turnover_sum"] is False
    assert not fss.check_base8(_stat(a16=0.042))["checks"]["alpha_16"]


def test_overlap_rate_and_delta_pct():
    assert fss.overlap_rate(15.03) == 0.501
    assert fss.overlap_rate(None) is None
    assert fss.delta_pct(31.13, 31.2667) == -0.44
    assert fss.delta_pct(None, 1.0) is None and fss.delta_pct(1.0, 0) is None


def test_render_lays_out_four_tiers_and_verdict():
    text = fss.render(_payload())
    for k in (2, 4, 6, 8):
        assert f"| {k} |" in text
    assert "**PASS**" in text
    assert "+11.36%" in text and "+14.34%" in text
    assert "半衰期更高 **否**" in text      # 3.10/3.33/3.31 全低于 3.60
    assert "换手更低 **是**" in text        # 30.67/31.13/30.73 全低于 31.2667
    assert "单调上升 **否**" in text
    assert "少因子这条路不成立" in text
    assert "15.03/30（50.1%）" in text and "30.00/30（100.0%）" in text
    assert "13.615bp 超额(现状)" in text and "27.2bp 超额（旧乘子·对照）" in text
    assert "已重跑" in text


def test_render_blocks_when_gate_fails():
    text = fss.render(_payload(base8=False))
    assert "BLOCKED" in text
    assert "少因子这条路不成立" not in text
    assert "| k |" not in text            # 不出谱表


def test_render_blocks_when_landed_fit_drifts():
    assert "BLOCKED" in fss.render(_payload(landed=False))


def test_landed_json_is_the_ruler(monkeypatch):
    """门槛读的是 q-109 落盘 json，不是随手写死的常数。"""
    payload = json.loads(fss.LANDED_JSON.read_text(encoding="utf-8"))
    assert len(payload["factor_fits"]) == 8
    assert all("rho1" in row for row in payload["factor_fits"])
