"""tests/test_neutral_cost_curve.py — 中性化后成本反超点的方法学（q-178）。

守六件事：

1. 八档成本网格固定为 0/8/16/24/27.2/32/40/50，升序且包含 16 与 27.2；
2. 16bp 差值对账按 1e-3 容差判 PASS/FAIL（q-170 的 −8.91pp 是主锚点）；
3. 反超点只认「第一个负→正」的相邻两档做线性内插，非单调不平均；
4. 采样区间内无反超时，外推值必须标注「采样外、不作结论」，不能冒充结论；
5. 判决措辞：无反超写「任何档位都不反超」，有反超写「约 X bp 才反超」；
6. 门禁未过时报告 BLOCKED，不出现八档表与结论句。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import neutral_cost_curve as ncc  # noqa: E402


# ── 成本网格 ────────────────────────────────────────────────────────────


def test_cost_grid_is_eight_levels_ascending_and_contains_anchors():
    assert len(ncc.COSTS_BP) == 8
    assert list(ncc.COSTS_BP) == sorted(ncc.COSTS_BP)
    assert 0.0 in ncc.COSTS_BP and 16.0 in ncc.COSTS_BP
    assert 27.2 in ncc.COSTS_BP and 50.0 in ncc.COSTS_BP


# ── 门禁 ────────────────────────────────────────────────────────────────


def test_check_diff_16_reproduces_landed_within_tolerance():
    landed = -0.08907187289077367
    ok = ncc.check_diff_16(landed + 5e-4, landed)
    assert ok["passed"] and abs(ok["delta"]) <= 1e-3
    bad = ncc.check_diff_16(landed + 2e-3, landed)
    assert not bad["passed"] and bad["delta"] > 1e-3


def test_check_anchor16_three_checks_and_tolerances():
    block = {"16.0": {"alpha_annual": -0.011626, "t_stat": -0.144, "turnover_sum": 10.1177}}
    anchor = {"alpha_16": -0.011626, "t_16": -0.144, "turnover_16": 10.1177}
    assert ncc.check_anchor16(block, anchor)["passed"]
    bad = {"16.0": {"alpha_annual": -0.011626, "t_stat": -0.144, "turnover_sum": 10.5}}
    got = ncc.check_anchor16(bad, anchor)
    assert not got["passed"] and not got["checks"]["turnover_16"]


# ── 反超点 ──────────────────────────────────────────────────────────────


def test_crossing_interpolates_between_bracket():
    got = ncc.crossing_bp([0, 8, 16], [-0.10, -0.02, 0.03])
    assert got["crossed"] and got["mode"] == "interpolated"
    # -2pp → +3pp 跨 8bp：8 + 2/5*8 = 11.2
    assert got["bp"] == pytest.approx(11.2, abs=1e-9)
    assert got["bracket"] == [8, 16]


def test_crossing_at_first_level_when_gross_positive():
    got = ncc.crossing_bp([0, 16, 50], [0.01, 0.02, 0.03])
    assert got["crossed"] and got["mode"] == "at_first_level" and got["bp"] == 0


def test_crossing_none_in_grid_extrapolates_from_last_segment():
    got = ncc.crossing_bp([0, 16, 50], [-0.115, -0.089, -0.033])
    assert not got["crossed"] and got["bp"] is None
    assert got["mode"] == "none_in_grid"
    # 末段 40→50 等价：(-0.033+0.089)/34 = 0.001647 pp/bp；剩 0.033 → +20bp ≈ 70
    assert got["extrapolated_bp"] == pytest.approx(50 + 0.033 / ((0.089 - 0.033) / 34), abs=1e-6)


def test_crossing_non_monotone_takes_first_crossing_only():
    got = ncc.crossing_bp([0, 8, 16, 24], [-0.05, 0.01, -0.02, 0.03])
    assert got["crossed"] and got["bracket"] == [0, 8]
    assert got["bp"] == pytest.approx(0 + 0.05 / 0.06 * 8, abs=1e-9)


def test_marginal_slope_reports_avg_and_last_in_pp_per_bp():
    got = ncc.marginal_slope([0, 16, 50], [-0.115, -0.089, -0.033])
    # 小数差转 pp：(-0.033+0.115)×100/50 = 0.164pp/bp
    assert got["avg_pp_per_bp"] == pytest.approx((-0.033 - -0.115) * 100 / 50, abs=1e-9)
    assert got["last_pp_per_bp"] == pytest.approx((-0.033 - -0.089) * 100 / 34, abs=1e-9)
    assert got["avg_pp_per_bp"] == pytest.approx(0.164, abs=1e-9)


# ── 判决措辞 ────────────────────────────────────────────────────────────


def _series(diffs: dict[str, float]) -> dict:
    return {k: {"diff_annual_point": v} for k, v in diffs.items()}


def test_verdict_no_overtake_explicit_and_marks_extrapolation():
    diffs = {"0": -0.115, "16": -0.089, "27.2": -0.071, "50": -0.033}
    ver = ncc.crossing_bp([0, 16, 27.2, 50], list(diffs.values()))
    slope = ncc.marginal_slope([0, 16, 27.2, 50], list(diffs.values()))
    out = ncc.verdict(ver, _series(diffs), slope, turn_diff=22.76)
    assert out["code"] == "no_overtake"
    assert "任何档位都不反超" in out["text"] and "不作结论" in out["text"]


def test_verdict_interpolated_wording():
    diffs = {"0": -0.10, "16": 0.02, "50": 0.05}
    ver = ncc.crossing_bp([0, 16, 50], list(diffs.values()))
    slope = ncc.marginal_slope([0, 16, 50], list(diffs.values()))
    out = ncc.verdict(ver, _series(diffs), slope, turn_diff=22.76)
    assert out["code"] == "crossed_in_grid" and "才反超" in out["text"]


# ── 报告 ────────────────────────────────────────────────────────────────


def _payload(*, gate_ok: bool = True, crossed: bool = False) -> dict:
    costs = list(ncc.COSTS_BP)
    series = {}
    for name in ("neutral_quarterly", "neutral_monthly"):
        series[name] = {f"{c:g}": {"alpha_annual": -0.01 if name.endswith("quarterly") else 0.07,
                                   "t_stat": -0.14 if name.endswith("quarterly") else 1.29,
                                   "turnover_sum": 10.1177 if name.endswith("quarterly") else 32.8817,
                                   "n_months": 17} for c in costs}
    paired = {}
    for i, c in enumerate(costs):
        diff = -0.115 + i * 0.016
        paired[f"{c:g}"] = {
            "cost_bp": c,
            "quarterly": {"alpha_annual": -0.0116},
            "monthly": {"alpha_annual": 0.0774},
            "diff_annual_point": diff,
            "primary": {"ci_low": -0.23, "ci_high": 0.06, "p_diff_positive": 0.11},
            "paired_stats": {"t_stat": -0.82},
        }
    diffs = [paired[f"{c:g}"]["diff_annual_point"] for c in costs]
    cross = ncc.crossing_bp(costs, diffs)
    slope = ncc.marginal_slope(costs, diffs)
    v = ncc.verdict(cross, paired, slope, 22.764)
    return {
        "meta": {"run_at": "2026-12-07T02:30:00+08:00", "command": "research/neutral_cost_curve.py",
                 "window": ["2025-07-01", "2026-12-04"], "n_codes": 300, "top_n": 30,
                 "periods": [1, 3], "costs_bp": costs, "n_boot": 1000, "seed": 20261207,
                 "primary_block": 3, "industry": {}, "promotion_allowed": False, "in_sample": True},
        "gate": {"ok": gate_ok,
                 "parity": {"period1": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0, "ok": gate_ok},
                            "period3": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0, "ok": gate_ok}},
                 "diff_16": {"passed": gate_ok, "actual": -0.0891, "landed": -0.0891,
                             "delta": 0.0, "tol": 1e-3},
                 "anchors": {"neutral_quarterly": {"passed": gate_ok, "checks": {"alpha_16": gate_ok}},
                             "neutral_monthly": {"passed": gate_ok, "checks": {"alpha_16": gate_ok}}},
                 "landed_present": True},
        "series": series,
        "paired": paired,
        "verdict": {**v, "diff_16bp": -0.0891, "turnover_diff": 22.764, "slope": slope,
                    "crossing": cross},
        "structure": {"quarter_dates": ["2025-07-01"], "month_dates": ["2025-07-01"],
                      "fill_by_global_rank": {"quarterly": [0], "monthly": [0]},
                      "dev_neutral_quarterly": [0.4], "dev_neutral_monthly": [0.4]},
        "neighbours": {"pooled_q174": None},
    }


def test_render_shows_eight_rows_and_conclusion():
    text = ncc.render(_payload())
    assert "| 0bp |" in text and "| 16bp |" in text and "| 27.2bp |" in text and "| 50bp |" in text
    assert "任何档位都不反超" in text
    assert "promotion_allowed=false" in text
    assert "BLOCKED" not in text


def test_render_blocks_when_gate_fails():
    text = ncc.render(_payload(gate_ok=False))
    assert "BLOCKED" in text
    assert "## 二、八档成本曲线" not in text
    assert "任何档位都不反超" not in text


# ── q-174 并排读取 ──────────────────────────────────────────────────────


def test_pooled_reference_missing_file_returns_none(tmp_path):
    assert ncc.pooled_reference(tmp_path / "nope.json") is None


def test_pooled_reference_finds_nested_points(tmp_path):
    payload = {"windows": {"ref": {"costs": [
        {"cost_bp": 16.0, "diff_annual_point": 0.0246},
        {"cost_bp": 16.0, "diff_annual_point": 0.0246},
        {"cost_bp": 50.0, "diff_annual_point": 0.05},
    ]}}}
    path = tmp_path / "pooled.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    got = ncc.pooled_reference(path)
    assert got and len(got["points"]) == 2
    assert got["points"][0]["cost_bp"] == 16.0


def test_pooled_reference_reads_sweep_and_breakeven(tmp_path):
    payload = {
        "sweep": {"pooled": [{"cost_bp": 0.0, "diff_annual": -0.085},
                             {"cost_bp": 50.0, "diff_annual": -0.006}]},
        "breakeven": {"pooled": {"crossing_fit": 51.0, "within_grid": False,
                                 "fit": {"slope_annual_per_bp": 0.00167}}},
        "verdict": {"text": "pooled 不可区分"},
    }
    path = tmp_path / "pooled.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    got = ncc.pooled_reference(path)
    assert [p["cost_bp"] for p in got["points"]] == [0.0, 50.0]
    assert got["points"][1]["diff"] == pytest.approx(-0.006)
    assert got["breakeven"]["pooled"]["crossing_fit"] == 51.0
    assert got["verdict_text"] == "pooled 不可区分"
