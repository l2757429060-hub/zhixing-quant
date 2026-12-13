"""tests/test_cost_shift_significance.py — q-511：成本三档平移显著性的可核对性。

钉五件事：① 零偏移必须复现落盘 t=0.309（差 ≤0.005）、μ 原样不动；
② 方向：成本降 → μ/t 升，成本升 → μ/t 降，27.2bp 档翻负；
③ n*(t=1.96) 与手算 ceil((1.96·σ/μ)^2) 一致，且 n*−1 个月确实到不了 1.96；
④ 80% 把握口径在零偏移处复现 alpha_power 的 1396、打平点处 μ≈0；
⑤ 报告落文本时带三档表、线性假设与「不构成收益判断」。
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "cost_shift_under_test", ROOT / "research" / "cost_shift_significance.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

ALPHA_JSON = ROOT / "reports" / "alpha_power_2026.json"


@pytest.fixture(scope="module")
def payload() -> dict:
    return cs.analyze(json.loads(ALPHA_JSON.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def alpha() -> dict:
    return json.loads(ALPHA_JSON.read_text(encoding="utf-8"))


def _synthetic(mean: float = 0.01, sd: float = 0.04, n: int = 17,
               cost: float = 16.0, turnover: float = 24.0, t_pub: float = 0.0) -> dict:
    return {
        "alpha": {"mean_monthly": mean, "std_monthly": sd, "n_months": n,
                  "alpha_annual": mean * 12, "t_stat": t_pub},
        "cost": {"turnover_sum": turnover, "current_cost_bp": cost},
    }


# ---------- ① 零偏移复现 ----------

def test_zero_shift_reproduces_published_t(payload, alpha):
    base = payload["base"]
    assert base["t_check_pass"] is True
    assert base["t_diff"] <= 0.005
    assert base["t_recomputed"] == pytest.approx(alpha["alpha"]["t_stat"], abs=0.005)
    row16 = next(r for r in payload["rows"] if r["cost_bp"] == 16.0)
    assert row16["mu_monthly"] == pytest.approx(alpha["alpha"]["mean_monthly"], abs=1e-12)
    assert row16["delta_mu_bp"] == pytest.approx(0.0, abs=1e-9)


def test_shift_mu_is_identity_at_base_cost():
    assert cs.shift_mu(0.002725, 16.0, 16.0, 33.4192) == pytest.approx(0.002725, abs=1e-15)


# ---------- ② 方向与单调 ----------

def test_lower_cost_raises_mu_and_t(payload):
    rows = [r for r in payload["rows"] if r["cost_bp"] != 0.0]
    r16, r13, r27 = rows
    assert r13["mu_monthly"] > r16["mu_monthly"] > r27["mu_monthly"]
    assert r13["t_stat"] > r16["t_stat"] > r27["t_stat"]


def test_higher_cost_flips_sign(payload):
    r27 = next(r for r in payload["rows"] if r["cost_bp"] == 27.2)
    assert r27["alpha_annual"] < 0
    assert r27["t_stat"] < 0
    # μ≤0 时「显著为正」所需月数不存在
    assert r27["n_months_to_t196"] is None
    assert r27["n_months_power80"] is None


def test_one_bp_cost_moves_mu_and_t_by_turnover(payload):
    s = payload["sensitivity"]
    turn = payload["meta"]["turnover_sum"]
    n = payload["meta"]["n_months"]
    assert s["mu_bp_per_cost_bp"] == pytest.approx(turn / 12.0, rel=1e-12)
    se = payload["base"]["std_monthly"] / math.sqrt(n)
    assert s["t_per_cost_bp"] == pytest.approx((turn / 12.0 / 1e4) / se, rel=1e-12)


# ---------- ③ n* 与手算一致 ----------

def test_months_to_t_matches_hand_calc(payload):
    r16 = next(r for r in payload["rows"] if r["cost_bp"] == 16.0)
    sd = payload["base"]["std_monthly"]
    hand = math.ceil((1.96 * sd / r16["mu_monthly"]) ** 2)
    assert r16["n_months_to_t196"] == hand == 684


def test_months_to_t_is_exactly_the_crossing(payload):
    r16 = next(r for r in payload["rows"] if r["cost_bp"] == 16.0)
    nstar = r16["n_months_to_t196"]
    mu, sd = r16["mu_monthly"], payload["base"]["std_monthly"]
    assert cs.t_stat(mu, sd, nstar) >= 1.96
    assert cs.t_stat(mu, sd, nstar - 1) < 1.96


def test_months_to_t_none_when_mu_not_positive():
    assert cs.months_to_t(0.0, 0.03) is None
    assert cs.months_to_t(-0.001, 0.03) is None
    assert cs.months_to_t(0.01, 0.0) is None
    assert cs.months_for_power(-0.001, 0.03) is None


# ---------- ④ 与 alpha_power / 打平点互证 ----------

def test_power80_reproduces_alpha_power_at_base(payload):
    r16 = next(r for r in payload["rows"] if r["cost_bp"] == 16.0)
    assert r16["n_months_power80"] == 1396


def test_breakeven_cost_zeroes_mu(payload):
    be = payload["base"]["breakeven_bp"]
    assert be == pytest.approx(25.8, abs=0.05)
    assert payload["sensitivity"]["mu_at_breakeven"] == pytest.approx(0.0, abs=1e-6)
    t = cs.t_stat(payload["sensitivity"]["mu_at_breakeven"],
                  payload["base"]["std_monthly"], payload["meta"]["n_months"])
    assert abs(t) < 1e-3


def test_zero_cost_still_far_from_196(payload):
    s = payload["sensitivity"]
    assert s["t_at_zero_cost"] < 1.96
    assert s["t_at_zero_cost"] == pytest.approx(0.815, abs=0.01)
    # 需要的 μ 是现值的数倍，成本侧不可能给到
    assert s["mu_monthly_needed_for_t196"] / payload["base"]["mean_monthly"] > 5
    assert s["mu_monthly_needed_for_t196_bp"] == pytest.approx(
        s["mu_monthly_needed_for_t196"] * 1e4, rel=1e-12)
    assert s["mu_monthly_needed_for_t196_bp"] == pytest.approx(172.7, abs=0.2)
    assert s["cost_bp_needed_for_t196"] < 0


# ---------- 守卫：源数据变了要标红而不是静默 ----------

def test_guard_flags_when_source_t_mismatches():
    p = cs.analyze(_synthetic(mean=0.0027, sd=0.036, n=17, turnover=33.4, t_pub=0.5))
    assert p["base"]["t_check_pass"] is False
    assert p["base"]["t_diff"] > 0.1


def test_synthetic_payload_table_is_internally_consistent():
    p = cs.analyze(_synthetic(mean=0.01, sd=0.04, n=17, turnover=24.0, t_pub=1.0308))
    assert p["base"]["t_check_pass"] is True
    for r in p["rows"]:
        mu = cs.shift_mu(0.01, 16.0, r["cost_bp"], 24.0)
        assert r["mu_monthly"] == pytest.approx(mu, abs=1e-15)
        assert r["delta_mu_bp"] == pytest.approx((16.0 - r["cost_bp"]) * 24.0 / 12.0, abs=1e-9)


# ---------- ⑤ 渲染与 CLI ----------

def test_render_carries_three_tiers_and_caveats(payload):
    md = cs.render(payload)
    for label in ("假设档", "实测档", "压力档"):
        assert f"| {label} |" in md
    for phrase in ("线性", "不构成", "promotion_allowed=false", "strategy/"):
        assert phrase in md


def test_cli_writes_md(tmp_path):
    out = tmp_path / "cost_shift.md"
    rc = cs.main(["--alpha-json", str(ALPHA_JSON), "--md-out", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "成本假设三档平移后的 alpha 显著性" in text
    assert "n*(t=1.96)" in text and "684" in text
