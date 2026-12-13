"""q-236 单测：三档单位换算与阶梯边际。纯函数，不跑净值。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_triplet as ct  # noqa: E402


def test_roundtrip_identity():
    # 13.615bp/单位 × 2 边 = 27.23bp/轮买卖
    assert abs(ct.UNIT_13615 * 1e4 * 2 - 27.23) < 0.01


def test_legacy_272_is_double_count():
    assert abs(ct.UNIT_272 - 2 * ct.UNIT_13615) < 1e-5


def test_16bp_is_18pct_above_measured():
    assert abs(ct.UNIT_16 / ct.UNIT_13615 - 16 / 13.615) < 1e-6


def test_tiers_cover_three_names():
    assert [t[0] for t in ct.TIERS] == ["16bp/单位", "13.615bp/单位", "27.2bp/单位"]


def test_ladder_deltas_are_pp_differences():
    rows = {
        "weekly": {"tiers": {n: {"alpha": 0.10} for n, _, _ in ct.TIERS}},
        "monthly": {"tiers": {n: {"alpha": 0.13} for n, _, _ in ct.TIERS}},
        "quarterly": {"tiers": {n: {"alpha": 0.12} for n, _, _ in ct.TIERS}},
    }
    out = ct.ladder(rows)
    assert abs(out["weekly_to_monthly"]["16bp/单位"] - 3.0) < 1e-9
    assert abs(out["monthly_to_quarterly"]["27.2bp/单位"] + 1.0) < 1e-9


def test_ladder_keys():
    rows = {
        "weekly": {"tiers": {n: {"alpha": 0.0} for n, _, _ in ct.TIERS}},
        "monthly": {"tiers": {n: {"alpha": 0.0} for n, _, _ in ct.TIERS}},
        "quarterly": {"tiers": {n: {"alpha": 0.0} for n, _, _ in ct.TIERS}},
    }
    assert set(ct.ladder(rows)) == {"weekly_to_monthly", "monthly_to_quarterly"}
