"""scripts/cost_grid.py 的单测：成本口径、边界插值、矩阵完整性。

不读真实行情、不联网；合成面板直接驱动 run_grid / run_simulation。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from scripts import cost_grid as cg
from scripts import oos_validate as ov


def _make_panel(n_codes: int = 40, days: int = 120, adv: float = 1e7) -> pd.DataFrame:
    """价格温和上行、因子随时间轮转的合成面板。

    因子必须随时间变化，否则 top30 的名单恒定、每次再平衡换手为 0，
    成本参数就测不出差别（这条坑在 q-048 里实际踩过）。
    """
    dates = pd.bdate_range(ov.OOS_START, periods=days)
    rows: list[dict] = []
    for c in range(n_codes):
        code = f"{c:06d}"
        price = 10.0
        for i, d in enumerate(dates):
            price *= 1.002
            rows.append({
                "date": d, "code": code, "name": f"测试{code}",
                "open": price, "high": price * 1.01, "low": price * 0.99,
                "close": price, "volume": 1e6, "amount": adv,
                "turnover": 1.0, "ret": 0.002 + 0.001 * math.sin(i / 2.0),
                "adv20": adv,
                "factor": math.sin(i / 9.0 + c / 3.0),
            })
    return pd.DataFrame(rows)


# ── 工具函数 ────────────────────────────────────────────────────────────────
def test_turnover_cost_bp_adds_stamp_on_sell_side_only():
    # 佣金 3 + 滑点 10 + 冲击 5 + 印花税 10/2 = 23
    assert cg.turnover_cost_bp(10, stamp_duty_bp=10, impact_bp=5) == pytest.approx(23.0)
    assert cg.turnover_cost_bp(0) == pytest.approx(3.0)


def test_solve_zero_interpolates_crossing():
    assert cg.solve_zero([0, 10, 20], [1.0, 0.5, -0.5]) == pytest.approx(15.0)


def test_solve_zero_returns_hit_point():
    assert cg.solve_zero([0, 10], [1.0, 0.0]) == pytest.approx(10.0)


def test_solve_zero_none_without_crossing():
    assert cg.solve_zero([0, 10, 30], [0.2, 0.1, 0.05]) is None
    assert cg.solve_zero([0, 10], [-0.1, -0.2]) is None


# ── run_simulation 的成本入参 ───────────────────────────────────────────────
def test_default_cost_params_equal_explicit_legacy_values():
    panel = _make_panel()
    default = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="d")
    explicit = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="e",
                                 commission_rate=ov.COMMISSION_RATE,
                                 slippage_tick=ov.SLIPPAGE_TICK)
    assert default.annual_net == explicit.annual_net
    assert default.cost_drag == explicit.cost_drag


def test_slippage_bp_replaces_tick_model():
    panel = _make_panel()
    zero_bp = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="z",
                                slippage_bp=0)
    zero_tick = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="z",
                                  slippage_tick=0)
    assert zero_bp.annual_net == pytest.approx(zero_tick.annual_net, abs=1e-12)


def test_higher_cost_lowers_net_annual():
    panel = _make_panel()
    cheap = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="c",
                              slippage_bp=0, impact_bp=0)
    dear = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="c",
                             slippage_bp=30, impact_bp=10, stamp_duty_bp=10)
    assert dear.annual_net < cheap.annual_net
    assert dear.annual_gross == pytest.approx(cheap.annual_gross)


def test_stamp_duty_only_hurts_net():
    panel = _make_panel()
    no_stamp = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="s",
                                 slippage_bp=10, stamp_duty_bp=0)
    with_stamp = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="s",
                                   slippage_bp=10, stamp_duty_bp=10)
    assert with_stamp.annual_net < no_stamp.annual_net


# ── run_grid / 渲染 ─────────────────────────────────────────────────────────
def test_run_grid_covers_every_combination_and_boundary():
    panel = _make_panel()
    panel_oos = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    payload = cg.run_grid(panel, panel_oos)
    expect_rows = len(cg.SLIPPAGE_BP_GRID) * len(cg.STAMP_DUTY_BP_GRID) * len(cg.IMPACT_BP_GRID)
    assert len(payload["rows"]) == expect_rows
    assert len(payload["boundaries"]) == len(cg.STAMP_DUTY_BP_GRID) * len(cg.IMPACT_BP_GRID)
    for row in payload["rows"]:
        assert row["turnover_cost_bp"] == pytest.approx(
            cg.turnover_cost_bp(row["slippage_bp"], row["stamp_duty_bp"], row["impact_bp"]))
    # 同档位下净年化应随滑点单调不升
    for stamp in cg.STAMP_DUTY_BP_GRID:
        for impact in cg.IMPACT_BP_GRID:
            sub = sorted((r for r in payload["rows"]
                          if r["stamp_duty_bp"] == stamp and r["impact_bp"] == impact),
                         key=lambda r: r["slippage_bp"])
            nets = [r["annual_net"] for r in sub]
            assert nets == sorted(nets, reverse=True)


def test_render_points_at_unwrapped_grid():
    panel = _make_panel()
    panel_oos = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    payload = cg.run_grid(panel, panel_oos)
    text = cg.render(payload)
    assert "成本敏感性网格" in text
    assert "归零边界" in text
    assert "不是实盘收益" in text
    if any(b["net_zero_slippage_bp"] is None for b in payload["boundaries"]):
        assert "未穿越" in text
