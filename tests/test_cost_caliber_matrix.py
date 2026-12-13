"""scripts/cost_caliber_matrix.py 的单测：每个数都必须跟着代码常量走，不许写成字面量。"""
from __future__ import annotations

import pytest

from pipeline import forward_ledger as fl
from pipeline import forward_score as fs
from research import capacity as cm
from scripts import cost_caliber_matrix as ccm


def test_main_metric_is_two_times_one_side():
    assert ccm.main_metric_double_bp() == pytest.approx(50.0, abs=1e-9)
    assert ccm.main_metric_double_bp() == pytest.approx(2 * fs.COST_ONE_SIDE * 1e4, abs=1e-12)


def test_main_metric_follows_constant(monkeypatch):
    """把手写 50.0 的写法挡在门外：改 COST_ONE_SIDE，输出必须跟着变。"""
    monkeypatch.setattr(fs, "COST_ONE_SIDE", 0.004)
    assert ccm.main_metric_double_bp() == pytest.approx(80.0, abs=1e-9)


def test_fixed_follows_ledger_constant(monkeypatch):
    assert ccm.fixed_unit_bp() == pytest.approx(19.7379, abs=5e-4)
    monkeypatch.setattr(fl, "COST_FIXED_BP", fl.COST_FIXED_BP + 2.0)
    assert ccm.fixed_unit_bp() == pytest.approx(21.7379, abs=5e-4)


def test_event_uses_m_and_kappa(monkeypatch):
    assert ccm.event_unit_bp(ccm.M_1204) == pytest.approx(19.6456, abs=5e-4)
    # 冲击系数归零 → event 必须退化成固定成本；写死 19.6456 的实现过不了这条
    monkeypatch.setattr(fl, "COST_K_BP", 0.0)
    assert ccm.event_unit_bp(ccm.M_1204) == pytest.approx(fl.COST_FIXED_BP, abs=1e-9)


def test_event_equals_fixed_when_m_is_one():
    assert ccm.event_unit_bp(1.0) == pytest.approx(ccm.fixed_unit_bp(), abs=1e-9)


def test_breakeven_comes_from_capacity_constant(monkeypatch):
    assert ccm.breakeven_bp() == pytest.approx(25.8, abs=1e-9)
    monkeypatch.setattr(cm, "CROSS_CHECK_BP", 30.0)
    assert ccm.breakeven_bp() == pytest.approx(30.0, abs=1e-12)


def test_resolve_event_m_prefers_snapshot_then_falls_back():
    records = [{"trade_date": "2026-12-04",
                "predicted_cost": {"liquidity": {"m_adv_over_day": 0.900001}}}]
    m, src = ccm.resolve_event_m(records)
    assert m == pytest.approx(0.900001)
    assert "predicted_cost" in src
    m2, src2 = ccm.resolve_event_m([])
    assert m2 == pytest.approx(ccm.M_1204)
    assert "常量输入" in src2 or "归档" in src2


def test_1204_matrix_checks_pass():
    rows = ccm.build_rows(ccm.M_1204, "12-04 生产归档")
    result = ccm.run_checks(rows, ccm.M_1204)
    assert result["ok"] is True
    values = {r["key"]: r["value_bp"] for r in rows}
    assert values["main_metric"] == pytest.approx(50.0, abs=1e-9)
    assert values["ledger_fixed"] == pytest.approx(19.7379, abs=5e-4)
    assert values["ledger_event"] == pytest.approx(19.6456, abs=5e-4)
    assert values["breakeven"] == pytest.approx(25.8, abs=1e-9)


def test_rows_carry_units_and_basket():
    rows = ccm.build_rows(ccm.M_1204, "12-04 生产归档")
    assert len(rows) == 4
    for r in rows:
        for key in ("caliber", "basket", "dimension", "in_main_metric", "source"):
            assert r[key], f"{r['key']} 缺 {key}"
    assert [r["key"] for r in rows if r["in_main_metric"].startswith("是")] == ["main_metric"]


def test_render_marks_values_as_derived():
    rows = ccm.build_rows(ccm.M_1204, "12-04 生产归档")
    result = ccm.run_checks(rows, ccm.M_1204)
    md = ccm.render(rows, result, "12-04 生产归档")
    assert "50.0000" in md and "19.7379" in md and "19.6456" in md and "25.8000" in md
    assert "口径矩阵" in md
