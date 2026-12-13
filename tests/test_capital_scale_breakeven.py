"""capital_scale_breakeven 的纯函数：临界本金插值与同号判定。"""
from __future__ import annotations

import pytest

from research import capital_scale_breakeven as cb


def _pt(cap: float, net: float) -> dict:
    return {"capital_yuan": int(cap), "net_real": net}


def test_crossing_interpolates_on_inverse_capital():
    # 100k 为 -0.0018、150k 为 +0.0009：1/c 线性零点应落在两档之间
    pts = [_pt(50_000, -0.03), _pt(100_000, -0.0018), _pt(150_000, 0.0009)]
    cross = cb.crossing_capital(pts, be_bp=61.96)
    assert cross is not None
    assert 100_000 < cross["capital"] < 150_000
    assert cross["positive_above"] is True


def test_crossing_returns_none_when_all_same_sign():
    pts = [_pt(50_000, 0.01), _pt(100_000, 0.02), _pt(500_000, 0.03)]
    assert cb.crossing_capital(pts, be_bp=61.96) is None


def test_crossing_returns_none_without_breakeven():
    pts = [_pt(50_000, -0.01), _pt(100_000, 0.02)]
    assert cb.crossing_capital(pts, be_bp=None) is None


def test_crossing_handles_negative_above():
    # 本金越大越差（例如冲击成本主导）：零点上方为负
    pts = [_pt(100_000, 0.01), _pt(500_000, -0.02)]
    cross = cb.crossing_capital(pts, be_bp=61.96)
    assert cross is not None
    assert cross["positive_above"] is False
    assert 100_000 < cross["capital"] < 500_000
