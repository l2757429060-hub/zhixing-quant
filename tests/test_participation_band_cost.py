"""q-205 闸门测试：事件分母只能改成本，不能改净值路径、名单与 q-180 口径。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import impact_nonlinear as inl  # noqa: E402
from research import participation_band_cost as pbc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(n_codes: int = 6, n_days: int = 70, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i, d in enumerate(pd.bdate_range("2025-07-01", periods=n_days)):
        for k in range(n_codes):
            drift = 1.0 + 0.0004 * i + 0.002 * math.sin(i / 5.0 + k)
            rows.append({
                "date": d, "code": f"S{k:02d}",
                "factor": float(rng.normal() + 0.1 * k - 0.02 * i),
                "close": float(max(1.0, 10.0 * drift + rng.normal(scale=0.15))),
                "amount": float(1e8 * (1 + 0.3 * math.sin(i / 3.0 + k)) * (1 + 0.1 * k)),
                "adv20": float(1e8 * (1 + 0.25 * math.cos(i / 4.0 + k)) * (1 + 0.1 * k)),
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def market_panel() -> tuple[pd.DataFrame, hb.Market]:
    panel = _panel()
    return panel, hb.Market.from_panel(panel)


@pytest.mark.parametrize("cost_bp,period", [(0.0, 1), (16.0, 1), (18.62, 3)])
def test_nav_event_matches_hold_band_at_constant_cost(market_panel, cost_bp, period) -> None:
    _, mkt = market_panel
    mine = pbc.nav_event(mkt, pbc.fixed_cost(cost_bp), top_n=3, period=period)
    ref = hb.nav_with_band(mkt, top_n=3, unit_cost=cost_bp / 1e4, period=period)
    assert np.max(np.abs(np.array(mine) - np.array(ref))) < pbc.GATE_TOL


@pytest.mark.parametrize("period", [1, 3])
def test_nav_event_matches_q180_sqrt_when_multiplier_is_one(market_panel, period) -> None:
    _, mkt = market_panel
    cost = pbc.sqrt_cost(pbc.K_BP, pbc.BETA_PRIMARY, pbc.FIXED_BP)
    mine = pbc.nav_event(mkt, cost, top_n=3, period=period)
    ref = inl.nav_dynamic(mkt, inl.sqrt_cost(pbc.K_BP, pbc.BETA_PRIMARY, pbc.FIXED_BP),
                          top_n=3, period=period)
    assert np.max(np.abs(np.array(mine) - np.array(ref))) < pbc.GATE_TOL


def test_multiplier_only_scales_participation_and_impact() -> None:
    turn, beta, cost = 1.9, pbc.BETA_PRIMARY, pbc.sqrt_cost(
        pbc.K_BP, pbc.BETA_PRIMARY, pbc.FIXED_BP)
    p_nom = 0.5 * turn * beta
    assert p_nom == pytest.approx(0.01, rel=1e-3)          # 1% 档：单边 0.95 ≈ 双边 1.9
    for m in (0.206, 1.0, 1.583):
        assert cost(turn, m) == pytest.approx(
            pbc.FIXED_BP + 0.5 * pbc.K_BP * math.sqrt(p_nom * m), rel=1e-12)
    assert cost(turn, 0.206) < cost(turn, 1.0) < cost(turn, 1.583)
    assert pbc.impact_bp(turn, beta, 0.206) < pbc.impact_bp(turn, beta, 1.0) < \
        pbc.impact_bp(turn, beta, 1.583)


def test_zero_turn_costs_only_fixed() -> None:
    assert pbc.sqrt_cost(pbc.K_BP, pbc.BETA_PRIMARY, pbc.FIXED_BP)(0.0, 9.9) == \
        pytest.approx(pbc.FIXED_BP, abs=1e-12)


def test_rebalance_positions_exclude_build_and_respect_period(market_panel) -> None:
    _, mkt = market_panel
    monthly, quarterly = pbc.rebalance_positions(mkt.dates, 1), pbc.rebalance_positions(mkt.dates, 3)
    assert 0 not in monthly and 0 not in quarterly
    assert set(quarterly).issubset(set(monthly))
    for i in monthly:
        assert mkt.dates[i].month != mkt.dates[i - 1].month


def test_q192_anchors_are_the_documented_range() -> None:
    q = [m for rows in pbc.Q192_QUARTER.values() for _, m in rows]
    m = [x for rows in pbc.Q192_MONTH.values() for _, x in rows]
    assert len(q) == 8 and len(m) == 28
    assert min(q) == pytest.approx(0.206) and max(q) == pytest.approx(1.583)
    assert len({d for rows in pbc.Q192_QUARTER.values() for d, _ in rows}) == 8


def test_event_table_uses_traded_names_and_positive_multiplier(market_panel) -> None:
    panel, mkt = market_panel
    turns, entries = [], []
    pbc.nav_event(mkt, pbc.fixed_cost(pbc.FIXED_BP), top_n=3, period=1,
                  turns_out=turns, entries_out=entries)
    rows = pbc.event_table({"mkt": mkt}, panel.pivot_table(index="date", columns="code",
                                                          values="amount", aggfunc="first"),
                           panel.pivot_table(index="date", columns="code", values="adv20",
                                             aggfunc="first"),
                           top_n=3, period=1, turns=turns, entries=entries)
    assert len(rows) == len(pbc.rebalance_positions(mkt.dates, 1))
    assert all(r["picks_ok"] and r["m"] > 0 and r["turn"] > 0 for r in rows)


def test_band_extremes_bound_every_event_cost() -> None:
    turn, events = 1.88, [0.206, 0.52, 1.025, 1.583]
    cost = pbc.sqrt_cost(pbc.K_BP, pbc.BETA_PRIMARY, pbc.FIXED_BP)
    assert all(cost(turn, min(events)) <= cost(turn, m) <= cost(turn, max(events)) for m in events)


def test_promotion_is_never_allowed() -> None:
    assert pbc.FIXED_BP == pytest.approx(18.62, abs=1e-9)
    assert "promotion_allowed=false" in pbc.__doc__
