"""tests/test_neutral_diff.py — 中性化后季度−月度差值的方法学（q-170）。

守五件事：

1. 三道门槛的单项对账按容差判 PASS/FAIL，任一不过 gate 就不能放行；
2. 「理论省成本上限」= 换手差 × 单位成本（单位 pp/年），不是拍出来的数；
3. 判决四分支（cost_intact / gross_reversal / dividend_gone / unclear）按阈值切换，
   措辞不能把「不显著的反转」说成结论；
4. 剔极值后的年化差按差值排序剔除，不能误伤别的月份；
5. 门槛未过时报告 BLOCKED，不出现对比表与结论句。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import neutral_diff as nd  # noqa: E402


ANCHOR = {"alpha_16": 0.057277, "t_16": 0.661, "turnover_16": 10.4273, "alpha_tol": 1e-6}


def _block(alpha0: float, alpha16: float, alpha27: float, t: float,
           turnover: float, ret: float = 0.05) -> dict:
    return {
        "0.0": {"alpha_annual": alpha0, "t_stat": t, "annualized_return": ret,
                "turnover_sum": turnover, "n_months": 17},
        "16.0": {"alpha_annual": alpha16, "t_stat": t, "annualized_return": ret,
                 "turnover_sum": turnover, "n_months": 17},
        "13.615": {"alpha_annual": alpha16, "t_stat": t, "annualized_return": ret,
                   "turnover_sum": turnover, "n_months": 17},
        "27.2": {"alpha_annual": alpha27, "t_stat": t, "annualized_return": ret,
                 "turnover_sum": turnover, "n_months": 17},
    }


# ── 门槛 ────────────────────────────────────────────────────────────────


def test_check_anchor_passes_within_tolerance_and_fails_beyond():
    ok = nd.check_anchor(_block(0.066, 0.057277, 0.051, 0.661, 10.4273), ANCHOR)
    assert ok["passed"] and all(ok["checks"].values())

    bad_alpha = nd.check_anchor(_block(0.066, 0.0573, 0.051, 0.661, 10.4273), ANCHOR)
    assert not bad_alpha["passed"] and not bad_alpha["checks"]["alpha_16"]

    bad_turn = nd.check_anchor(_block(0.066, 0.057277, 0.051, 0.661, 10.5), ANCHOR)
    assert not bad_turn["passed"] and not bad_turn["checks"]["turnover_16"]

    bad_t = nd.check_anchor(_block(0.066, 0.057277, 0.051, 0.70, 10.4273), ANCHOR)
    assert not bad_t["passed"] and not bad_t["checks"]["t_16"]


def test_check_anchor_tolerates_neutral_landed_rounding():
    """q-162 落盘中性锚点用 1e-3 的 alpha 容差（6 位小数的落盘只按它自己的精度放行）。"""
    anchor = dict(ANCHOR, alpha_16=-0.011626, alpha_tol=1e-3,
                  t_16=-0.144, turnover_16=10.1177)
    got = nd.check_anchor(_block(-0.0034, -0.01163, -0.0174, -0.144, 10.1177), anchor)
    assert got["passed"]


# ── 成本尺度 ────────────────────────────────────────────────────────────


def test_cost_scale_is_turnover_gap_times_unit_cost():
    # 22.76 个换手单位 × 16bp = 3.64pp，与报告里的「理论上限」一致
    assert nd.cost_scale_pp(33.4, 10.6, 16.0) == pytest.approx(0.03648 * 100, abs=1e-9)
    assert nd.cost_scale_pp(33.4, 33.4, 16.0) == 0.0


# ── 剔极值 ──────────────────────────────────────────────────────────────


def test_trimmed_diff_drops_best_and_worst_months():
    q = [0.01, 0.02, -0.03, 0.005, 0.01]
    m = [0.00, 0.00, 0.00, 0.00, 0.00]
    base = nd.trimmed_diff(q, m, drop=0)
    assert base["diff_annual"] == pytest.approx(sum(q) / 5 * 12, abs=1e-12)
    assert base["n_kept"] == 5

    one = nd.trimmed_diff(q, m, drop=1)   # 剔掉 -0.03 与 +0.02
    assert one["n_kept"] == 3
    assert one["diff_annual"] == pytest.approx((0.01 + 0.005 + 0.01) / 3 * 12, abs=1e-12)

    two = nd.trimmed_diff(q, m, drop=2)   # 5 个点最多各剔 2 个，剩 1 个
    assert two["n_kept"] == 1 and two["diff_annual"] == pytest.approx(0.01 * 12, abs=1e-12)


def test_trimmed_diff_rejects_length_mismatch():
    with pytest.raises(ValueError):
        nd.trimmed_diff([0.01, 0.02], [0.01], drop=0)
    with pytest.raises(ValueError):
        nd.trimmed_diff([], [], drop=0)


# ── 判决 ────────────────────────────────────────────────────────────────


def test_verdict_cost_intact_keeps_distribution_conclusion():
    v = nd.verdict(neutral_net=0.025, neutral_gross=-0.002, raw_net=0.0246,
                   cost_saving=0.026, turn_monthly=33.0, turn_quarterly=10.0)
    assert v["code"] == "cost_intact"
    assert "不改变" in v["text"] and "+2.50pp" in v["text"]


def test_verdict_gross_reversal_blames_gross_and_keeps_uncertainty():
    v = nd.verdict(neutral_net=-0.089, neutral_gross=-0.1153, raw_net=0.0246,
                   cost_saving=0.0262, turn_monthly=32.8817, turn_quarterly=10.1177,
                   gross_q=-0.0034, gross_m=0.1119,
                   ci_low=-0.2323, ci_high=0.0626, p_pos=0.11)
    assert v["code"] == "gross_reversal"
    assert "-11.53pp" in v["text"] and "+11.19%" in v["text"]
    assert "不显著" in v["text"] and v["expected_saving_pp"] == pytest.approx(3.6416, abs=1e-3)


def test_verdict_dividend_gone_when_diff_collapses():
    v = nd.verdict(neutral_net=0.003, neutral_gross=-0.001, raw_net=0.0246,
                   cost_saving=0.001, turn_monthly=12.0, turn_quarterly=10.0)
    assert v["code"] == "dividend_gone" and "+0.30pp" in v["text"]


def test_verdict_unclear_between_branches():
    v = nd.verdict(neutral_net=0.012, neutral_gross=-0.004, raw_net=0.0246,
                   cost_saving=0.026, turn_monthly=33.0, turn_quarterly=10.0)
    assert v["code"] == "unclear" and "只记账" in v["text"]


# ── 报告闸门 ────────────────────────────────────────────────────────────


def _payload(*, gate_ok: bool = True) -> dict:
    series = {
        "raw_quarterly": _block(0.0659, 0.0573, 0.0512, 0.661, 10.4273, 0.1088),
        "raw_monthly": _block(0.0676, 0.0327, 0.0083, 0.309, 33.4192, 0.0730),
        "neutral_quarterly": _block(-0.0034, -0.0116, -0.0174, -0.144, 10.1177, 0.0367),
        "neutral_monthly": _block(0.1119, 0.0774, 0.0533, 1.296, 32.8817, 0.1307),
    }
    paired = {}
    for fam in ("neutral", "raw"):
        paired[fam] = {}
        for cost in ("16", "13.615", "27.2"):
            paired[fam][cost] = {
                "quarterly": {"alpha_annual": 0.0, "t_stat": 0.0},
                "monthly": {"alpha_annual": 0.0, "t_stat": 0.0},
                "diff_annual_point": 0.0,
                "paired_stats": {"t_stat": 0.0, "n_obs": 17, "hit_rate": 0.41,
                                 "worst_month": -0.09, "best_month": 0.07,
                                 "std_monthly_diff": 0.037},
                "primary": {"ci_low": -0.2, "ci_high": 0.1, "p_diff_positive": 0.5},
                "bootstrap": {f"block{b}": {"ci_low": -0.2, "ci_high": 0.1,
                                           "p_diff_positive": 0.5} for b in nd.BLOCKS},
                "monthly_detail": [{"month": "2025-08", "quarterly_excess": 0.01,
                                    "monthly_excess": -0.02, "diff": 0.03}],
            }
    dec = {fam: {"gross_quarterly_annual": 0.0, "gross_monthly_annual": 0.0,
                 "gross_diff_annual": 0.0, "cost_saving_16bp": 0.0,
                 "net_diff_16bp_check": 0.0} for fam in ("neutral", "raw")}
    return {
        "meta": {"run_at": "2026-12-07T01:57:00+08:00", "command": "research/neutral_diff.py",
                 "window": ["2025-07-01", "2026-12-04"], "n_codes": 300, "top_n": 30,
                 "periods": [1, 3], "costs_bp": [0.0, 16.0, 27.2, 13.615], "n_boot": 1000,
                 "seed": 20261207, "blocks": list(nd.BLOCKS), "primary_block": 3,
                 "promotion_allowed": False, "in_sample": True, "industry": {}},
        "gate": {"ok": gate_ok,
                 "parity": {"period1": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0,
                                        "ok": gate_ok},
                            "period3": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0,
                                        "ok": gate_ok}},
                 "anchors": {k: {"passed": gate_ok, "checks": {"alpha_16": gate_ok}} for k in
                             ("raw_quarterly", "raw_monthly", "neutral_quarterly")}},
        "quotas": {"A": 2},
        "series": series,
        "paired": paired,
        "decomposition": dec,
        "structure": {"quarter_dates": [], "month_dates": [],
                      "overlap_raw_neutral_quarterly": [19, 18],
                      "overlap_raw_neutral_monthly": [19, 18],
                      "fill_by_global_rank": {"quarterly": [0, 0], "monthly": [0, 0]},
                      "dev_neutral_quarterly": [0.4, 0.4], "dev_neutral_monthly": [0.4, 0.4]},
        "verdict": {"code": "cost_intact", "expected_saving_pp": 3.64,
                    "text": "行业中性化没有改变降频的逻辑：……",
                    "neutral_net_16bp": 0.025, "neutral_ci_16bp": [-0.23, 0.06],
                    "neutral_p_positive_16bp": 0.11, "raw_net_16bp": 0.0246,
                    "neutral_gross_16bp": -0.002,
                    "neutral_turnover_monthly": 32.88, "neutral_turnover_quarterly": 10.12,
                    "trimmed": {"drop1": {"drop_each_side": 1, "n_kept": 15, "diff_annual": -0.05},
                                "drop2": {"drop_each_side": 2, "n_kept": 13, "diff_annual": -0.04}}},
    }


def test_render_ok_case_has_four_rows_and_conclusion():
    text = nd.render(_payload())
    assert "| 原始季度 | +6.59% | +5.73% | +5.73% | 0.661 |" in text
    assert "| 中性月度 | +11.19% | +7.74% | +7.74% | 1.296 |" in text
    assert "行业中性化没有改变降频的逻辑" in text
    assert "剔除" not in text and "稳健性" in text
    assert "| 中性 | 16bp |" in text and "| 原始 | 16bp |" in text
    assert "| 中性 | 13.615bp（现状） |" in text and "| 中性 | 27.2bp（旧乘子·对照） |" in text


def test_render_blocks_when_gate_fails():
    text = nd.render(_payload(gate_ok=False))
    assert "BLOCKED" in text
    assert "## 二、四条路径的水平" not in text
    assert "行业中性化没有改变降频的逻辑" not in text
