"""tests/test_forward_power_analysis.py —— q-501 前瞻检验力测算的可核对性。

钉四件事：① 从落盘 17 条月度序列重算的 μ/σ/t 与 `alpha_power_2026.json` 一致（t 差 ≤0.005）；
② n*=12*(1.96/IR)^2 的边界自洽（n* 过线、n*-1 不过线），三档随 IR 单调；
③ 日历终点按「现有 17 条、第 18 条落 2027-01」折算，跨年不出错；
④ 渲染的报告带上三档数字与 6 个月反解 IR，且仍是 promotion_allowed=false。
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
    "forward_power_under_test", ROOT / "research" / "forward_power_analysis.py")
fpa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fpa)

ALPHA = json.loads((ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def payload() -> dict:
    return fpa.analyze(ALPHA)


def test_stats_recompute_matches_payload():
    stats = fpa.monthly_stats([r["excess"] for r in ALPHA["monthly"]])
    base = ALPHA["alpha"]
    assert stats["n"] == base["n_months"] == 17
    assert stats["mean_monthly"] == pytest.approx(base["mean_monthly"], abs=1e-6)
    assert stats["std_monthly"] == pytest.approx(base["std_monthly"], abs=1e-6)
    assert stats["t_stat"] == pytest.approx(base["t_stat"], abs=5e-3)
    assert stats["ir_annual"] == pytest.approx(base["info_ratio"], abs=5e-3)


def test_required_months_boundary_and_monotonic():
    for ir in (0.26, 0.50, 0.80):
        n = fpa.months_for_t(ir=ir)
        assert fpa.t_at(n, ir) >= fpa.T_TARGET
        assert fpa.t_at(n - 1, ir) < fpa.T_TARGET
    assert fpa.months_for_t(ir=0.26) == 682
    assert fpa.months_for_t(ir=0.50) == 185
    assert fpa.months_for_t(ir=0.80) == 73
    assert fpa.months_for_t(ir=0.26) > fpa.months_for_t(ir=0.50) > fpa.months_for_t(ir=0.80)
    # 边界入参：IR≤0 / None 不返回数字
    assert fpa.months_for_t(ir=None) is None
    assert fpa.months_for_t(ir=0) is None
    assert fpa.months_for_t(ir=-0.3) is None
    assert fpa.t_at(0, 0.5) is None


def test_calendar_end_rollover_and_scenarios(payload):
    assert fpa.add_months(2026, 12, 1) == (2027, 1)
    assert fpa.add_months(2026, 12, 12) == (2027, 12)
    assert fpa.add_months(2026, 12, 13) == (2028, 1)
    sc = payload["scenarios"]
    assert [s["ir"] for s in sc] == [0.26, 0.50, 0.80]
    assert sc[0]["extra_months"] == 682 - 17
    assert sc[0]["calendar_end"] == "2082-05"
    assert sc[1]["calendar_end"] == "2040-12"
    assert sc[2]["calendar_end"] == "2031-08"
    assert sc[0]["years_from_anchor"] == pytest.approx(665 / 12)


def test_ir_needed_horizons(payload):
    h6 = payload["horizons"][0]
    assert h6["months"] == 6 and h6["n_total"] == 23
    assert h6["end"] == "2027-06"
    # 6 个月内到 1.96 需要 IR≈1.415，现状 0.26 的 5 倍以上
    assert h6["ir_needed"] == pytest.approx(fpa.T_TARGET / math.sqrt(23 / 12), abs=1e-9)
    assert h6["ir_needed"] > 5 * 0.26
    # 期限越长，要求越低
    irs = [h["ir_needed"] for h in payload["horizons"]]
    assert all(a > b for a, b in zip(irs, irs[1:]))


def test_render_has_three_tier_numbers(payload):
    md = fpa.render(payload)
    assert "682" in md and "2082-05" in md
    assert "185" in md and "2040-12" in md
    assert "73" in md and "2031-08" in md
    assert "1.415" in md or "1.42" in md
    assert "promotion_allowed=false" in md
    assert payload["meta"]["promotion_allowed"] is False


def test_degenerate_series_is_safe():
    flat = fpa.monthly_stats([0.0, 0.0, 0.0])
    assert flat["std_monthly"] == 0.0
    assert flat["t_stat"] == 0.0
    assert flat["ir_annual"] == 0.0
