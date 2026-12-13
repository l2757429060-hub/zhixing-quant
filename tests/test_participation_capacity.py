"""q-220 单测：容量公式、资金→beta、边界插值。纯函数，不碰数据与净值。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import participation_capacity as pc  # noqa: E402

EVENTS = [
    {"date": "2025-10-09", "turn": 1.9, "adv": 120e8, "m": 1.20},
    {"date": "2026-01-05", "turn": 1.8, "adv": 90e8, "m": 0.52},
    {"date": "2026-04-01", "turn": 1.0, "adv": 60e8, "m": 1.00},
]


def test_capacity_takes_the_tightest_event():
    got = pc.capacity_for(0.01, EVENTS)
    per_event = [2 * 0.01 * e["adv"] / (e["turn"] * e["m"]) for e in EVENTS]
    assert got["cap"] == min(per_event)
    assert got["date"] == EVENTS[per_event.index(min(per_event))]["date"]


def test_capacity_scales_linearly_with_participation():
    a = pc.capacity_for(0.01, EVENTS)["cap"]
    b = pc.capacity_for(0.02, EVENTS)["cap"]
    assert abs(b - 2 * a) < 1e-6


def test_at_capacity_worst_participation_equals_bound():
    cap = pc.capacity_for(0.01, EVENTS)["cap"]
    assert abs(pc.max_participation(cap, EVENTS) - 0.01) < 1e-12
    assert pc.max_participation(cap * 2, EVENTS) > 0.02


def test_beta_by_capital_folds_m():
    cap = 1e8
    betas = pc.beta_by_capital(cap, EVENTS)
    first = betas[pc.pd.Timestamp("2025-10-09")]
    assert abs(first - cap / 120e8 * 1.20) < 1e-15


def test_find_max_advantage_interpolates_crossing():
    caps = [1.0, 2.0, 4.0]
    gaps = [2.0, 1.0, -1.0]        # 在 2~4 亿之间穿越 0 → 3.0
    levels = [5.0, 4.0, 2.0]
    out = pc.find_max_advantage(caps, gaps, levels)
    assert out["capital_yi"] == 2.0
    assert abs(out["crossing_yi"] - 3.0) < 1e-9


def test_find_max_advantage_none_when_always_negative():
    assert pc.find_max_advantage([1.0, 2.0], [-1.0, -2.0], [3.0, 2.0]) is None


def test_quarterly_level_zero_is_also_a_boundary():
    caps = [1.0, 2.0, 4.0]
    gaps = [3.0, 2.0, 1.0]         # 相对优势一直在
    levels = [1.0, 0.5, -0.5]      # 绝对净超额在 2~4 亿之间归零 → 3.0
    out = pc.find_max_advantage(caps, gaps, levels)
    assert out["capital_yi"] == 2.0
    assert abs(out["crossing_yi"] - 3.0) < 1e-9


def test_zero_crossing():
    assert pc.zero_crossing([1.0, 2.0, 3.0], [1.0, -1.0, -2.0]) == 1.5
    assert pc.zero_crossing([1.0, 2.0], [1.0, 2.0]) is None
    assert pc.zero_crossing([1.0, 2.0], [-1.0, 2.0]) is None
