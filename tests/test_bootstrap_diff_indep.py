"""research/bootstrap_diff_indep.py 的单测：锚点闸门与两窗判决口径。

重点守三件事：
1. 独立窗月度锚点必须与 `quarterly_window_2024.json` 逐位一致，差一点就作废；
2. 两窗差值异号 / 两窗区间都跨 0 → 必须说「无法判为结构性优势」，不许只报有利的一窗；
3. 「结构性」只在两窗同号且至少一窗区间不跨 0 时才成立。
"""
from __future__ import annotations

from research import bootstrap_diff_indep as bi

MANDATED = bi.STRUCTURAL_FAIL_TEXT


def _anchor_payload(turn: float = 21.1192, alpha: float = 0.232549, q_turn: float = 6.4955,
                    q_alpha: float = 0.045789) -> dict:
    return {
        "rows": {
            "under_test": [
                {"period_months": 1, "turnover_sum": turn,
                 "net_by_cost_bp": {"16": alpha}},
                {"period_months": 3, "turnover_sum": q_turn,
                 "net_by_cost_bp": {"16": q_alpha}},
            ]
        }
    }


def _row(diff: float, lo: float, hi: float, p: float = 0.5, t: float = 0.0,
         alpha_q: float = 0.0458, alpha_m: float = 0.2325, n: int = 11) -> dict:
    return {
        "quarterly": {"n_months": n, "alpha_annual": alpha_q},
        "monthly": {"n_months": n, "alpha_annual": alpha_m},
        "paired_stats": {"t_stat": t, "hit_rate": 0.36, "worst_month": -0.0732,
                         "best_month": 0.0103, "std_monthly_diff": 0.024},
        "diff_annual_point": diff,
        "primary": {"ci_low": lo, "ci_high": hi, "p_diff_positive": p,
                    "n_obs": n, "block": 3},
    }


# 1) 独立窗月度锚点：对上才过，动一点就不过
def test_anchor_check_gate_on_monthly_only():
    payload = _anchor_payload()
    ok = bi.anchor_check(payload, 21.1192, 0.232549)
    assert ok["ok"] is True
    assert ok["turnover_diff"] < 1e-6 and ok["alpha_diff"] < 1e-6
    bad_turn = bi.anchor_check(payload, 21.1300, 0.232549)
    assert bad_turn["ok"] is False and bad_turn["turnover_diff"] > 1e-3
    bad_alpha = bi.anchor_check(payload, 21.1192, 0.232600)
    assert bad_alpha["ok"] is False and bad_alpha["alpha_diff"] > 1e-5


# 2) 季度档是对账读数
def test_quarterly_anchor_read():
    payload = _anchor_payload()
    ok = bi.quarterly_anchor_check(payload, 6.4955, 0.045789)
    assert ok["ok"] is True
    bad = bi.quarterly_anchor_check(payload, 6.4955, 0.050000)
    assert bad["ok"] is False


# 3) 两窗异号：结构性必须判否，且必须写出那句话
def _indep_opposite() -> dict:
    return {
        "16": _row(-0.1868, -0.3260, -0.0605, p=0.00, t=-2.12),
        "13.615": _row(-0.1676, -0.3068, -0.0432, p=0.00, t=-1.92),
    }


def _ref_positive_crossing() -> dict:
    return {
        "16": _row(0.0246, -0.1859, 0.2096, p=0.62, t=0.23, alpha_q=0.0573,
                   alpha_m=0.0327, n=17),
        "13.615": _row(0.0430, -0.1675, 0.2298, p=0.67, t=0.40, alpha_q=0.0512,
                     alpha_m=0.0083, n=17),
    }


def test_judge_opposite_signs_is_not_structural():
    out = bi.judge_two_windows(_indep_opposite(), _ref_positive_crossing())
    assert out["structural"] is False
    assert out["costs"]["16"]["opposite_sign"] is True
    assert MANDATED in out["statement"]
    assert "异号" in out["statement"]


# 4) 两窗都跨 0：即使同号也不能称结构性
def test_judge_both_crossing_zero_is_not_structural():
    indep = {
        "16": _row(0.0200, -0.1000, 0.1400, p=0.60, t=0.50),
        "13.615": _row(0.0300, -0.0900, 0.1500, p=0.62, t=0.55),
    }
    out = bi.judge_two_windows(indep, _ref_positive_crossing())
    assert out["structural"] is False
    assert MANDATED in out["statement"]
    assert "两窗均跨 0" in out["statement"]


# 5) 同号且至少一窗不跨 0 才算方向站住
def test_judge_same_sign_off_zero_is_structural():
    indep = {
        "16": _row(0.0500, 0.0100, 0.0900, p=0.97, t=2.00),
        "13.615": _row(0.0600, 0.0200, 0.1000, p=0.98, t=2.20),
    }
    out = bi.judge_two_windows(indep, _ref_positive_crossing())
    assert out["structural"] is True
    assert MANDATED not in out["statement"]


# 6) CI 是否跨 0 的判定不能把边界当通过
def test_ci_edges_are_inclusive():
    row = _row(0.01, 0.0, 0.02)
    assert bi._ci_includes_zero(row) is True


# 7) 窗口与口径常量：独立窗是 2024-07~2025-06，参照窗沿用 q-166
def test_window_constants():
    assert bi.WINDOW == ("2024-07-01", "2025-06-30")
    assert bi.REFERENCE_WINDOW == ("2025-07-01", "2026-12-04")
    assert bi.PRIMARY_BLOCK in bi.BLOCKS
    assert bi.BASELINE_BP == 16.0 and bi.CURRENT_BP == 13.615 and bi.LEGACY_BP == 27.2
    assert set(bi.COSTS_BP) == {0.0, 16.0, 13.615, 27.2}
