"""tests/test_industry_neutral_cost.py — q-417 行业中性化 × 成本档 纯函数单测

只测能单独判对错的纯函数（名额分配 / 名额取票 / 成本斜率 / 打平成本 / 结论分流 / 闸③对账），
真实面板的净值与超额由 `strategy_lab/industry_neutral_cost.py` 的三道闸守门，不进单测。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab import industry_neutral_cost as inc  # noqa: E402


# ---------------------------------------------------------------- quota_seats
def test_quota_seats_sums_to_top_n():
    seats = inc.quota_seats({"A": 120, "B": 90, "C": 60, "D": 30}, 30)
    assert sum(seats.values()) == 30


def test_quota_seats_proportional():
    # 单行业占 60/300 → 30 个名额里应当拿 6 个
    seats = inc.quota_seats({"A": 60, "B": 240}, 30)
    assert seats == {"A": 6, "B": 24}


def test_quota_seats_largest_remainder_is_deterministic():
    # 三行业各 1/3 → 整数部分各 1，剩 1 个按小数余额并列、行业名字典序破平 → "A"
    seats = inc.quota_seats({"A": 1, "B": 1, "C": 1}, 4)
    assert seats == {"A": 2, "B": 1, "C": 1}
    assert seats == inc.quota_seats({"C": 1, "B": 1, "A": 1}, 4)   # 键顺序不影响结果


def test_quota_seats_small_industry_gets_one():
    # A/B 几乎均分，C 只有一个票但余额最大 → C 拿到那 1 个边界名额
    seats = inc.quota_seats({"A": 20, "B": 10, "C": 1}, 30)
    assert seats["C"] == 1
    assert sum(seats.values()) == 30


def test_quota_seats_guards():
    assert inc.quota_seats({}, 30) == {}
    assert inc.quota_seats({"A": 5}, 0) == {"A": 0}
    assert inc.quota_seats({"A": 0}, 30) == {"A": 0}


# ---------------------------------------------------------------- quota_picks
def test_quota_picks_takes_best_inside_each_industry():
    ranked = ["a1", "b1", "a2", "b2", "a3", "b3"]
    imap = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "b3": "B"}
    picks = inc.quota_picks(ranked, imap, {"A": 3, "B": 3}, top_n=4)
    # 名额 A=2、B=2 → 各自取行业内前两名（a1,a2 / b1,b2），不按全市场名次硬切
    assert set(picks) == {"a1", "a2", "b1", "b2"}


def test_quota_picks_fills_shortfall_by_global_rank():
    # B 只有 1 只票、名额 1 → 组合仍要满仓，不满仓测的就不是中性化而是仓位漂移
    ranked = ["a1", "b1", "a2", "a3", "a4", "a5"]
    imap = {"a1": "A", "a2": "A", "a3": "A", "a4": "A", "a5": "A", "b1": "B"}
    picks = inc.quota_picks(ranked, imap, {"A": 5, "B": 1}, top_n=6)
    assert picks[0] == "a1" and "b1" in picks
    assert len(picks) == 6


def test_quota_picks_skips_ineligible_and_respects_length():
    ranked = ["a1", "a2", "b1", "b2", "c1"]
    imap = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C"}
    picks = inc.quota_picks(ranked, imap, {"A": 2, "B": 2, "C": 2}, top_n=3,
                            eligible={"a1", "a2", "b2", "c1"})
    assert "b1" not in picks
    assert len(picks) == 3


def test_quota_picks_returns_fewer_when_eligible_is_short():
    ranked = ["a1", "a2", "b1"]
    imap = {"a1": "A", "a2": "A", "b1": "B"}
    picks = inc.quota_picks(ranked, imap, {"A": 3, "B": 3}, top_n=5, eligible={"a1", "b1"})
    assert set(picks) == {"a1", "b1"}
    assert len(picks) == 2


def test_quota_picks_no_duplicates_and_stable():
    ranked = [f"{ind}{k}" for ind in "ABCD" for k in range(5)]
    imap = {code: code[0] for code in ranked}
    pool = {"A": 40, "B": 30, "C": 20, "D": 10}
    first = inc.quota_picks(ranked, imap, pool, top_n=10)
    second = inc.quota_picks(list(ranked), imap, dict(pool), top_n=10)
    assert first == second
    assert len(first) == len(set(first)) == 10


def test_quota_picks_unknown_industry_goes_to_unknown_bucket():
    ranked = ["x1", "x2"]
    picks = inc.quota_picks(ranked, {}, {"UNKNOWN": 2}, top_n=2)
    assert picks == ["x1", "x2"]


# ---------------------------------------------------------------- 成本斜率 / 打平
def test_fit_recovers_exact_line():
    # 三点共线：alpha = 0.13 - 0.00375 * cost
    slope, intercept = inc.fit_alpha_vs_cost([0.10, 0.07, 0.04], [8.0, 16.0, 24.0])
    assert slope == pytest.approx(-0.00375, rel=1e-9)
    assert intercept == pytest.approx(0.13, rel=1e-9)


def test_breakeven_cost_exact():
    # 归零点 0.13 / 0.00375 = 34.667bp
    assert inc.breakeven_cost([0.10, 0.07, 0.04], [8.0, 16.0, 24.0]) == pytest.approx(0.13 / 0.00375)


def test_breakeven_cost_none_when_cost_does_not_hurt():
    assert inc.breakeven_cost([0.05, 0.055, 0.06], [8.0, 16.0, 24.0]) is None
    assert inc.breakeven_cost([0.05, 0.05, 0.05], [8.0, 16.0, 24.0]) is None


def test_cost_slope_pp_per_10bp_is_negative_for_real_decay():
    assert inc.cost_slope_pp_per_10bp([0.10, 0.07, 0.04], [8.0, 16.0, 24.0]) == pytest.approx(-3.75, rel=1e-9)


def test_fit_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        inc.fit_alpha_vs_cost([0.05], [16.0])
    with pytest.raises(ValueError):
        inc.fit_alpha_vs_cost([0.05, 0.06], [16.0, 16.0])


# ---------------------------------------------------------------- verdict 分流
def _arm(alpha_by_cost, t=1.5):
    return {str(c): {"alpha_annual": a, "t_stat": t} for c, a in zip(inc.COSTS_BP, alpha_by_cost)}


def test_verdict_no_gain_when_neutral_loses_at_24bp():
    v = inc.verdict(_arm([0.08, 0.05, 0.02]), _arm([0.06, 0.03, 0.00]), _arm([0.05, 0.02, -0.01]))
    assert v["code"] == "no_gain_after_cost"
    assert "24bp" in v["text"]


def test_verdict_cost_resilient_needs_positive_24bp_and_t():
    v = inc.verdict(_arm([0.0502, 0.0327, 0.0152]), _arm([0.109, 0.0917, 0.0744], t=1.495),
                    _arm([0.0947, 0.0774, 0.0602], t=1.30))
    assert v["code"] == "cost_resilient"
    assert "行业内打分" in v["text"]


def test_verdict_unclear_when_gain_exists_but_t_is_low():
    v = inc.verdict(_arm([0.05, 0.03, 0.01]), _arm([0.06, 0.04, 0.02], t=0.4),
                    _arm([0.05, 0.03, 0.01], t=0.3))
    assert v["code"] == "unclear"


def test_verdict_quota_can_be_the_best_arm():
    v = inc.verdict(_arm([0.05, 0.03, 0.01]), _arm([0.06, 0.04, 0.02], t=1.4),
                    _arm([0.09, 0.08, 0.07], t=1.6))
    assert "行业配额" in v["text"]


# ---------------------------------------------------------------- 闸③ 对账
def test_cross_check_pass(tmp_path, monkeypatch):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"treat": {"16.0": {"alpha_annual": 0.09172,
                                                 "turnover_sum": 32.9496}}}), encoding="utf-8")
    monkeypatch.setattr(inc, "Q403_JSON", ref)
    out = inc.cross_check_q403({}, {"16.0": 0.09172}, 32.9496)
    assert out["ok"] is True and out["alpha_gap"] == 0.0


def test_cross_check_fails_on_drift(tmp_path, monkeypatch):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"treat": {"16.0": {"alpha_annual": 0.09172,
                                                 "turnover_sum": 32.9496}}}), encoding="utf-8")
    monkeypatch.setattr(inc, "Q403_JSON", ref)
    out = inc.cross_check_q403({}, {"16.0": 0.09173}, 32.9496)
    assert out["ok"] is False and out["alpha_gap"] == pytest.approx(1e-5)


def test_cross_check_missing_reference_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(inc, "Q403_JSON", tmp_path / "nope.json")
    out = inc.cross_check_q403({}, {"16.0": 0.0}, 0.0)
    assert out["ok"] is False and "不存在" in out["why"]


# ---------------------------------------------------------------- 报告守门
def _fake_payload(gate_ok):
    arms = {name: {str(c): {"alpha_annual": 0.02, "t_stat": 1.0,
                            "annualized_return": 0.1, "n_months": 17, "turnover_sum": 33.0}
                   for c in inc.COSTS_BP} for name in ("base", "score", "quota")}
    return {
        "meta": {"generated_at": "2026-12-07T10:00:00+08:00",
                 "window": ["2025-07-01", "2026-12-04"], "n_codes": 300, "top_n": 30,
                 "period": 1, "n_rebalance": 18, "n_months": 17,
                 "costs_bp": list(inc.COSTS_BP), "primary_bp": inc.PRIMARY,
                 "industry": {"source": "tdx"}, "promotion_allowed": False},
        "gate": {"parity": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0, "ok": gate_ok},
                 "control_matches_picks_at": gate_ok,
                 "score_matches_q403": {"ok": gate_ok, "alpha_gap": 0.0, "turnover_gap": 0.0,
                                        "ref_file": "reports/industry_neutral_ab_2026.json"},
                 "ok": gate_ok},
        "arms": arms,
        "cost": {"slope_pp_per_10bp": {"base": -1.0, "score": -1.0, "quota": -1.0},
                 "breakeven_bp": {"base": 30.0, "score": None, "quota": 40.0},
                 "gap_vs_base": {"score": {str(c): 0.0 for c in inc.COSTS_BP},
                                 "quota": {str(c): 0.0 for c in inc.COSTS_BP}}},
        "structure": {"overlap": {"score_vs_base": [20], "quota_vs_base": [10]},
                      "industry_dev": {name: [0.4] for name in ("base", "score", "quota")},
                      "quota_share": {"A": 0.5}, "pool_share": {"A": 0.5}},
        "probe_quarterly": {"period": 3, "n_rebalance": 6, "quota_alpha_annual": -0.0116,
                            "quota_t_stat": -0.14, "quota_turnover_sum": 10.1177,
                            "q162_reference_alpha_annual": -0.0116,
                            "q162_reference_source": "reports/industry_neutral_2026.json"},
        "verdict": {"code": "unclear", "text": "只记账"},
    }


def test_render_blocked_when_gate_fails():
    md = inc.render(_fake_payload(gate_ok=False))
    assert "BLOCKED" in md
    assert "三档成本下的净超额" not in md


def test_render_contains_cost_dimensions_when_gate_passes():
    md = inc.render(_fake_payload(gate_ok=True))
    assert "打平成本" in md
    assert "每 10bp" in md
    assert "行业中性化" in md
    assert "不归零" in md      # score 臂 breakeven=None 要如实写出来
    assert "旁证" in md and "季度调仓" in md
