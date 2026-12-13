"""cost_reconcile 的单测：口径换算、双聚合零点、报告必须点名的单位错配。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import cost_reconcile as cr  # noqa: E402


def _measurement() -> dict:
    rows = [
        {"bp": 0.0, "arith": 0.0676, "geo": 0.0627},
        {"bp": 8.0, "arith": 0.0502, "geo": 0.0431},
        {"bp": 16.0, "arith": 0.0327, "geo": 0.0238},
        {"bp": 24.0, "arith": 0.0152, "geo": 0.0048},
        {"bp": 26.0, "arith": 0.0109, "geo": 0.0002},
        {"bp": 32.0, "arith": -0.0022, "geo": -0.0137},
    ]
    return {
        "years": 1.4264,
        "t2_total": 33.4192,
        "t2_year": 23.4287,
        "t1_year": 11.7143,
        "rows": rows,
        "arith_zero": 30.98,
        "geo_zero": 26.07,
        "alpha": {"turnover_sum": 33.4192, "current_cost_bp": 16.0, "breakeven_bp": 25.8},
        "published_bp": 25.8,
        "alpha_t2_total": 33.4192,
        "alpha_recalc_window": 25.78,
        "linear_t2_year_arith": 29.96,
        "linear_t2_year_geo": 26.15,
        "arith_at_16": 0.0327,
        "geo_at_16": 0.0238,
        "ref_cost_bp": 27.23,
        "ref_t1_year": 12.0107,
        "commission_bp": 3.0,
        "implied_tick_bp": 21.23,
    }


def test_render_flags_unit_mismatch():
    text = cr.render(_measurement())
    assert "单位错配" in text
    assert "13.62" in text          # 27.23bp/单边 折成双边
    assert "26.07" in text          # 几何零点
    assert "52.1" in text           # 26.07×2
    assert "32bp" in text           # 16bp 乘双边换手 = 一轮对倒 32bp
    assert "26.10" in text          # cost_grid 自己的插值，避免"各写一套"


def test_render_reports_margins_in_both_units():
    text = cr.render(_measurement())
    # 26.07 - 13.62 = 12.45（双边）；52.14 - 27.23 = 24.91（单边）
    assert "+12.46" in text
    assert "+24.91" in text
    # 加印花：18.62 双边 / 37.23 单边，余量 7.46 / 14.91
    assert "18.62" in text
    assert "37.23" in text
    stamp_margin = f"{26.07 - (27.23 / 2.0 + 5.0):.2f}"
    assert f"+{stamp_margin}" in text


def test_slippage_tier_table_is_derivable():
    text = cr.render(_measurement())
    assert "滑点档位" in text
    # 佣金6 + 滑点两侧：滑点 10bp/侧 → 26bp/单边；加印花 → 36bp/单边
    assert "| 10 | 26.00 | 36.00" in text


def test_alpha_published_matches_window_formula():
    """25.8 = 净α(16bp)/窗口累计换手 + 16，用真实落盘数字复算应落在 0.1bp 内。"""
    published = 0.032696 / 33.4192 * 10000.0 + 16.0
    assert published == pytest.approx(25.8, abs=0.1)


def test_geo_zero_bracket():
    m = _measurement()
    assert next(r for r in m["rows"] if r["bp"] == 26.0)["geo"] > 0
    assert next(r for r in m["rows"] if r["bp"] == 32.0)["geo"] < 0
    assert 26.0 < m["geo_zero"] < 32.0
