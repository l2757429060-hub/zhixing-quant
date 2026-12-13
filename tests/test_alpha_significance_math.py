"""tests/test_alpha_significance_math.py — q-354：116 年换算的可核对性。

钉四件事：① 公式本身（月度 n、年化 years、由 t 直算 years）在三个档位上自洽；
② 用 `alpha_power_2026.json` 落盘 μ/σ 重算的月度年数，与 GOAL 的「≈116 年」差 ≤5%；
③ 季度档显著所需年数、半年档 μ≤0 返回 None；④ 渲染出的 md 带公式与三档表。
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "alpha_sig_math_under_test", ROOT / "research" / "alpha_significance_math.py")
asm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asm)


@pytest.fixture(scope="module")
def payload() -> dict:
    alpha = json.loads((ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
    return asm.analyze(alpha)


def test_required_months_matches_alpha_power():
    # alpha_power 落盘：mean 0.002725、std 0.036339、required_months 1396
    assert asm.required_months(0.002725, 0.036339) == 1396
    assert asm.required_months(None, 0.036339) is None
    assert asm.required_months(0.01, 0.0) is None


def test_three_tiers_are_self_consistent(payload):
    rows = payload["rows"]
    assert [r["label"] for r in rows] == ["月度", "季度", "半年"]
    monthly, quarterly, half = rows
    # 月度：年化公式与由 t 直算必须同值（同一 t、同一 n）
    assert monthly["required_years"] == pytest.approx(
        monthly["required_years_from_t"], rel=1e-6)
    assert monthly["required_years"] == pytest.approx(116.4, rel=0.01)
    # 季度：降频缩短距离，但仍在几十年量级
    assert quarterly["required_years"] == pytest.approx(25.4, rel=0.05)
    assert quarterly["required_years"] < monthly["required_years"]
    # 半年：年化超额为负 → 「显著为正」所需年数不存在
    assert half["alpha_annual"] < 0
    assert half["required_years"] is None and half["required_years_from_t"] is None


def test_monthly_anchor_within_5pct_of_goal(payload):
    a = payload["monthly_anchor"]
    goal_text = (ROOT / "GOAL.md").read_text(encoding="utf-8")
    goal_years = float(re.search(r"≈\s*(\d+)\s*年", goal_text).group(1))
    assert goal_years == 116
    assert a["goal_years"] == 116
    assert a["goal_diff_pct"] <= 5.0
    assert a["recomputed_months"] == a["payload_required_months"] == 1396


def test_t_formula_equals_annual_formula():
    # 任意一组 μ/σ 与 t：years(t) == years(annual)（代数等价）
    n = 17
    t = 0.309
    mu = 0.032696
    sigma = asm.annual_vol_from_t(mu, t, n)
    assert asm.required_years_from_t(t, n) == pytest.approx(
        asm.required_years_from_annual(mu, sigma), rel=1e-6)


def test_render_carries_formula_and_three_rows(payload):
    md = asm.render(payload)
    assert "z_{0.975} + z_{0.80}" in md
    assert "years  = n / 12" in md
    for label in ("月度", "季度", "半年"):
        assert f"| {label} |" in md
    assert "116" in md and "promotion_allowed=false" in md
