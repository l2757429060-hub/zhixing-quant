"""tests/test_pooled_diff.py — 两窗合并降频证据的方法学（q-174）。

守六件事：

1. 月份等权拼接按日历排序；同一个月重复出现要抛错，不能静默覆盖；
2. 覆盖登记必须数出接缝缺月（28 期 ≠ 日历 29 个月），不能把「拼起来」说成「连续」；
3. pooled 点估计是逐月差值的等权均值 ×12，不是两窗年化差的简单平均；
4. 成本反超点用最小二乘拟合 + 数值插值两条腿，斜率非正时不许凭空给零点；
5. 配对 bootstrap 同一组下标索引两条序列（给两条同时加常数，差值不变）、固定种子可复现；
6. pooled CI 跨 0 时报告必须写「全部现有样本仍不能判降频为结构性优势」，门槛不过则 BLOCKED。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import pooled_diff as pdl  # noqa: E402
from research.bootstrap_diff import paired_block_bootstrap  # noqa: E402


MONTHS_INDEP = [f"2024-{m:02d}" for m in range(8, 13)] + [f"2025-{m:02d}" for m in range(1, 7)]
MONTHS_REF = [f"2025-{m:02d}" for m in range(8, 13)] + [f"2026-{m:02d}" for m in range(1, 13)]


def _detail(months, diffs):
    return [{"month": m, "quarterly_excess": d, "monthly_excess": 0.0} for m, d in zip(months, diffs)]


def _rows(diffs_indep, diffs_ref):
    return pdl.pool_rows({"independent": _detail(MONTHS_INDEP, diffs_indep),
                          "reference": _detail(MONTHS_REF, diffs_ref)})


# ── 池化与覆盖 ──────────────────────────────────────────────────────────────


def test_pool_rows_sorts_by_calendar_month():
    rows = _rows([0.01] * 11, [0.02] * 17)
    assert rows[0]["month"] == "2024-08" and rows[-1]["month"] == "2026-12"
    assert len(rows) == 28
    assert [r["month"] for r in rows] == MONTHS_INDEP + MONTHS_REF


def test_pool_rows_rejects_duplicate_month():
    dup = {"independent": _detail(["2024-08"], [0.01]),
           "reference": _detail(["2024-08"], [0.02])}
    with pytest.raises(ValueError):
        pdl.pool_rows(dup)


def test_coverage_counts_seam_gap():
    rows = _rows([0.0] * 11, [0.0] * 17)
    cov = pdl.coverage_of(rows)
    assert cov["n_obs"] == 28
    assert cov["calendar_months"] == 29          # 2024-08 ~ 2026-12
    assert cov["missing_months"] == ["2025-07"]  # 两窗各自丢掉首月
    assert cov["per_window"] == {"independent": 11, "reference": 17}


def test_month_index_roundtrip():
    assert pdl.month_label(pdl.month_index("2025-07")) == "2025-07"
    assert pdl.month_index("2026-01") - pdl.month_index("2025-12") == 1


# ── 点估计与成本反超 ────────────────────────────────────────────────────────


def test_pooled_point_is_equal_weight_month_mean():
    """等权是「按月份」不是「按窗口」：参照窗 17/28 的权重必须体现出来。"""
    q, m = pdl.pooled_series(_rows([0.001] * 11, [0.002] * 17))
    expected = (11 * 0.001 + 17 * 0.002) / 28 * 12
    assert np.mean(np.asarray(q) - np.asarray(m)) * 12 == pytest.approx(expected, abs=1e-12)
    window_mean = (0.001 + 0.002) / 2 * 12          # 若按窗口等权会得到这个（错的）
    assert abs(expected - window_mean) > 1e-4


def test_fit_linear_recovers_slope_and_r2():
    xs = [float(x) for x in range(0, 51)]
    ys = [-0.0852 + 0.0019700 * x for x in xs]     # 每 bp 约 +0.197pp
    fit = pdl.fit_linear(xs, ys)
    assert fit["slope_annual_per_bp"] == pytest.approx(0.0019700, abs=1e-9)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-9)
    assert fit["max_abs_resid"] < 1e-12


def test_crossing_bp_requires_positive_slope():
    fit = {"slope_annual_per_bp": 0.002, "intercept_annual": -0.0852}
    assert pdl.crossing_bp(fit) == pytest.approx(42.6, abs=1e-9)
    assert pdl.crossing_bp({"slope_annual_per_bp": -0.002, "intercept_annual": 0.05}) is None
    assert pdl.crossing_bp({"slope_annual_per_bp": 0.0, "intercept_annual": 0.05}) is None


def test_first_sign_change_interpolates_and_reports_none():
    got = pdl.first_sign_change([0, 1, 2, 3], [-0.01, -0.004, 0.002, 0.008])
    assert got["crossed"] and got["at_bp"] == pytest.approx(1.67, abs=0.02)
    miss = pdl.first_sign_change([0, 1, 2], [-0.01, -0.02, -0.03])
    assert not miss["crossed"] and miss["at_bp"] is None


# ── bootstrap ────────────────────────────────────────────────────────────


def test_paired_bootstrap_shared_indices_cancel_common_shift():
    q = [0.01, -0.02, 0.03, -0.01, 0.02]
    m = [0.00, 0.01, -0.02, 0.00, -0.03]
    base = paired_block_bootstrap(q, m, n_boot=500, block=3, seed=20261207)
    shifted = paired_block_bootstrap([v + 0.5 for v in q], [v + 0.5 for v in m],
                                     n_boot=500, block=3, seed=20261207)
    assert base["diff_annual"] == pytest.approx(shifted["diff_annual"], abs=1e-12)
    assert base["ci_low"] == pytest.approx(shifted["ci_low"], abs=1e-12)
    assert base["p_diff_positive"] == shifted["p_diff_positive"]


def test_paired_bootstrap_is_seed_deterministic():
    q = [0.01, -0.02, 0.03, -0.01, 0.02, 0.00, 0.01]
    m = [0.00, 0.01, -0.02, 0.00, -0.03, 0.01, 0.00]
    a = paired_block_bootstrap(q, m, n_boot=500, block=3, seed=20261207)
    b = paired_block_bootstrap(q, m, n_boot=500, block=3, seed=20261207)
    assert a["ci_low"] == b["ci_low"] and a["ci_high"] == b["ci_high"]


def test_segmented_bootstrap_matches_point_and_shape():
    q = list(np.linspace(0.02, -0.02, 11)) + list(np.linspace(-0.03, 0.01, 17))
    m = [0.0] * 28
    seg = pdl.segmented_paired_bootstrap(q, m, [11, 17], n_boot=500, block=3, seed=20261207)
    assert seg["n_obs"] == 28 and seg["segmented"] is True
    assert seg["diff_annual"] == pytest.approx(np.mean(q) * 12, abs=1e-12)
    assert seg["ci_low"] < seg["diff_annual"] < seg["ci_high"]
    with pytest.raises(ValueError):
        pdl.segmented_paired_bootstrap(q, m, [11, 16], n_boot=100, block=3)


# ── 判决 ──────────────────────────────────────────────────────────────────


def test_verdict_crossing_zero_forces_structural_fail_sentence():
    v = pdl.verdict(pooled_net=-0.0584, ci_low=-0.2041, ci_high=0.0783, p_pos=0.21,
                    n_obs=28, missing=["2025-07"], breakeven_pooled=50.99,
                    indep_net=-0.1868, ref_net=0.0246,
                    breakeven_indep=124.98, breakeven_ref=1.03)
    assert v["code"] == "indistinguishable" and v["includes_zero"]
    assert pdl.STRUCTURAL_FAIL_TEXT in v["text"]
    assert v["sentence"] == pdl.STRUCTURAL_FAIL_TEXT
    assert "2025-07" in v["text"] and "异号" in v["text"]


def test_verdict_positive_and_negative_branches():
    pos = pdl.verdict(pooled_net=0.03, ci_low=0.01, ci_high=0.05, p_pos=0.9,
                      n_obs=28, missing=[], breakeven_pooled=20.0)
    assert pos["code"] == "positive_but_thin" and pos["sentence"] is None
    neg = pdl.verdict(pooled_net=-0.05, ci_low=-0.09, ci_high=-0.01, p_pos=0.0,
                      n_obs=28, missing=[], breakeven_pooled=None)
    assert neg["code"] == "negative" and "偏向月度" in neg["text"]


def test_anchor_check_tolerates_landed_rounding_and_flags_drift():
    ok = pdl.anchor_check({"alpha_16": 0.032696, "turnover_16": 33.4192},
                          {"alpha_16": 0.032696, "turnover_16": 33.4192})
    assert ok["passed"]
    bad = pdl.anchor_check({"alpha_16": 0.0327, "turnover_16": 33.4192},
                           {"alpha_16": 0.032696, "turnover_16": 33.4192})
    assert not bad["passed"] and not bad["checks"]["alpha_16"]


# ── 报告 ──────────────────────────────────────────────────────────────────


def _series(curve):
    """给定成本档的差值（fraction），造出 sweep 的形状；网格含 13.615（现状）与 27.2（旧乘子）。"""
    xs = sorted({float(x) for x in range(0, 51)} | {27.2, 13.615})
    return [{"cost_bp": x, "diff_annual": curve(x)} for x in xs]


def _payload(gate_ok: bool = True) -> dict:
    rows = _rows([0.001] * 11, [0.001] * 17)
    pooled_cost = {
        "0": {"quarterly_annual": 0.0612, "monthly_annual": 0.1464,
              "diff_annual_point": -0.0852,
              "paired_stats": {"t_stat": -1.12, "n_obs": 28, "hit_rate": 0.5,
                               "worst_month": -0.104, "best_month": 0.0708,
                               "std_monthly_diff": 0.033},
              "primary": {"ci_low": -0.2301, "ci_high": 0.051, "p_diff_positive": 0.11},
              "bootstrap": {f"block{b}": {"ci_low": -0.2301, "ci_high": 0.051,
                                          "p_diff_positive": 0.11} for b in pdl.BLOCKS},
              "segmented": {f"block{b}": {"ci_low": -0.2245, "ci_high": 0.0438,
                                          "p_diff_positive": 0.11} for b in pdl.BLOCKS},
              "coverage": pdl.coverage_of(rows),
              "monthly_detail": [{"month": r["month"], "window": r["window"],
                                  "quarterly_excess": 0.01, "monthly_excess": 0.0,
                                  "diff": 0.01} for r in rows]},
    }
    for cost in ("16", "13.615", "27.2", "50"):
        pooled_cost[cost] = dict(pooled_cost["0"], diff_annual_point=-0.0584,
                                 quarterly_annual=0.0528, monthly_annual=0.1112)
        pooled_cost[cost]["primary"] = {"ci_low": -0.2041, "ci_high": 0.0783,
                                        "p_diff_positive": 0.21}
        pooled_cost[cost]["bootstrap"] = {
            f"block{b}": {"ci_low": -0.2041, "ci_high": 0.0783, "p_diff_positive": 0.21}
            for b in pdl.BLOCKS}
        pooled_cost[cost]["segmented"] = {
            f"block{b}": {"ci_low": -0.1964, "ci_high": 0.0706, "p_diff_positive": 0.21}
            for b in pdl.BLOCKS}
    win = {tag: {c: {1: {"alpha_annual": 0.0327, "n_months": 17},
                     3: {"alpha_annual": 0.0573, "n_months": 17}}
                 for c in ("0", "16", "13.615", "27.2", "50")}
           for tag in ("reference", "independent")}
    win["independent"]["16"] = {1: {"alpha_annual": 0.2325, "n_months": 11},
                                3: {"alpha_annual": 0.0458, "n_months": 11}}
    be = {
        "pooled": {"fit": {"r2": 1.0}, "crossing_numeric": {"crossed": False, "at_bp": None},
                   "crossing_fit": 50.99, "within_grid": False},
        "reference": {"fit": {"r2": 1.0}, "crossing_numeric": {"crossed": True, "at_bp": 1.03},
                      "crossing_fit": 1.03, "within_grid": True},
        "independent": {"fit": {"r2": 1.0}, "crossing_numeric": {"crossed": False, "at_bp": None},
                        "crossing_fit": 124.98, "within_grid": False},
    }
    return {
        "meta": {"run_at": "2026-12-07T02:10:00+08:00", "command": "research/pooled_diff.py",
                 "top_n": 30, "windows": {k: list(v) for k, v in pdl.WINDOWS.items()},
                 "n_codes": {"reference": 300, "independent": 293}, "periods": [1, 3],
                 "report_costs_bp": [13.615, 16.0, 27.2, 50.0, 0.0],
                 "grid_bp": [float(x) for x in range(0, 51)] + [13.615, 27.2],
                 "n_boot": 1000, "seed": 20261207, "blocks": list(pdl.BLOCKS),
                 "primary_block": 3, "sample_label": "in_sample_mixed",
                 "promotion_allowed": False},
        "gate": {"ok": gate_ok,
                 "anchors": {k: {"passed": gate_ok, "got": {"alpha_16": 0.032696,
                                                            "turnover_16": 33.4192},
                                 "expected": {"alpha_16": 0.032696, "turnover_16": 33.4192}}
                             for k in ("reference:monthly", "reference:quarterly",
                                       "independent:monthly", "independent:quarterly")},
                 "passports": [{"window": "reference", "n_codes_got": 300,
                                "n_codes_landed": 300, "n_codes_ok": gate_ok},
                               {"window": "independent", "n_codes_got": 293,
                                "n_codes_landed": 293, "n_codes_ok": gate_ok}]},
        "windows": win,
        "sweep": {"grid_bp": [float(x) for x in range(0, 51)],
                  "pooled": _series(lambda x: -0.0852 + 0.001675 * x),
                  "by_window": {"reference": _series(lambda x: -0.001698 + 0.0016428 * x),
                                "independent": _series(lambda x: -0.2142 + 0.00171 * x)}},
        "breakeven": be,
        "pooled": pooled_cost,
        "verdict": {"code": "indistinguishable", "includes_zero": True,
                    "sentence": pdl.STRUCTURAL_FAIL_TEXT,
                    "text": "pooled 差值 -5.84pp/年……" + pdl.STRUCTURAL_FAIL_TEXT},
    }


def test_render_ok_case_has_pooled_numbers_and_gap():
    text = pdl.render(_payload())
    assert "| 16bp（旧假设锚点） | +5.28% | +11.12% | -5.84pp |" in text
    assert "| 13.615bp（现状，双边单位） |" in text and "| 27.2bp（旧乘子·对照） |" in text
    assert "缺 2025-07" in text and "28 期" in text
    assert pdl.STRUCTURAL_FAIL_TEXT in text
    assert "124.98bp" in text and "50.99bp" in text
    assert "| 参照窗 | -0.17pp | +2.07pp | +2.46pp | +4.30pp | +8.04pp | 1.03bp |" in text


def test_render_blocks_when_gate_fails():
    text = pdl.render(_payload(gate_ok=False))
    assert "**BLOCKED**" in text
    assert "## 二、两窗并联读数" not in text
    assert "全部现有样本仍不能判降频为结构性优势" not in text
