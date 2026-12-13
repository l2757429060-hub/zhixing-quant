"""scripts/oos_validate.py 的离线单测：切分顺序、成本/容量口径、四类死因判定。

不读真实行情、不发网络请求；合成面板驱动组合模拟，判定逻辑直接喂 SimResult。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from scripts import oos_validate as ov


def _make_panel(n_codes: int = 30, days: int = 120, adv: float = 1e7,
                low_adv_codes: set[str] | None = None) -> pd.DataFrame:
    """构造合成日线面板：价格温和上行，因子按代码轮转。"""
    low_adv_codes = low_adv_codes or set()
    dates = pd.bdate_range(ov.OOS_START, periods=days)
    rows: list[dict] = []
    for c in range(n_codes):
        code = f"{c:06d}"
        price = 10.0
        code_adv = 1e5 if code in low_adv_codes else adv
        for i, d in enumerate(dates):
            price *= 1.001
            rows.append({
                "date": d, "code": code, "name": f"测试{code}",
                "open": price, "high": price * 1.01, "low": price * 0.99,
                "close": price, "volume": 1e6, "amount": code_adv,
                "turnover": 1.0, "ret": 0.001 + 0.0015 * math.sin(i / 2.0),
                "adv20": code_adv,
                "factor": (c % 10) / 10.0,
            })
    return pd.DataFrame(rows)


def _adequate(**overrides) -> ov.SimResult:
    base = dict(
        window="oos", start=ov.OOS_START, end=ov.OOS_END,
        n_days=120, n_rebalances=6, avg_candidates=200.0,
        annual_net=0.05, annual_gross=0.08, max_dd_net=-0.10,
        max_dd_gross=-0.08, turnover_avg=0.3, turnover_annualized=3.0,
        cost_drag=0.03, limited_slots=0, total_slots=180, limited_share=0.0,
    )
    base.update(overrides)
    return ov.SimResult(**base)


# ── 切分口径 ────────────────────────────────────────────────────────────────
def test_windows_are_chronological_and_nonoverlapping():
    assert pd.Timestamp(ov.TRAIN_END) < pd.Timestamp(ov.OOS_START)
    assert pd.Timestamp(ov.OOS_START) <= pd.Timestamp(ov.OOS_END)


def test_simulation_filters_to_oos_window():
    panel = _make_panel(days=120)
    res = ov.run_simulation(panel, direction=1, start=ov.OOS_START,
                            end=ov.OOS_END, window="oos")
    assert res.n_days > 0
    assert res.n_rebalances >= 3
    assert res.error is None


def test_simulation_net_nav_not_above_gross_after_costs():
    panel = _make_panel(days=120)
    res = ov.run_simulation(panel, direction=1, start=ov.OOS_START,
                            end=ov.OOS_END, window="oos")
    # 扣费口径下净年化不应高于毛年化（成本拖累 ≥ 0）
    assert np.isfinite(res.annual_net) and np.isfinite(res.annual_gross)
    assert res.annual_net <= res.annual_gross + 1e-9


# ── 容量口径 ────────────────────────────────────────────────────────────────
def test_capacity_truncates_low_adv_slot():
    panel = _make_panel(n_codes=30, low_adv_codes={"000001"})
    res = ov.run_simulation(panel, direction=1, start=ov.OOS_START,
                            end=ov.OOS_END, window="oos")
    assert res.total_slots > 0
    assert res.limited_slots > 0
    assert res.limited_share > 0.0


# ── 四类死因判定 ───────────────────────────────────────────────────────────
def test_judge_insufficient_sample():
    res = _adequate(n_days=20, n_rebalances=1, avg_candidates=5)
    v = ov.judge(res)
    assert not v.passed
    assert v.cause == "insufficient_sample"


def test_judge_decay_when_gross_edge_absent():
    res = _adequate(annual_gross=-0.05, annual_net=-0.08)
    v = ov.judge(res)
    assert not v.passed
    assert v.cause == "decay"


def test_judge_cost_when_gross_positive_net_negative():
    res = _adequate(annual_gross=0.06, annual_net=-0.01)
    v = ov.judge(res)
    assert not v.passed
    assert v.cause == "cost"


def test_judge_capacity_dominates():
    res = _adequate(annual_gross=0.10, annual_net=0.08,
                    limited_slots=60, total_slots=180, limited_share=0.333)
    v = ov.judge(res)
    assert not v.passed
    assert v.cause == "capacity"


def test_judge_pass():
    res = _adequate(annual_net=0.08, annual_gross=0.10, max_dd_net=-0.10)
    v = ov.judge(res)
    assert v.passed
    assert v.cause is None


def test_judge_weak_positive_maps_to_decay_or_cost_not_pending():
    res = _adequate(annual_net=0.005, annual_gross=0.01, max_dd_net=-0.20,
                    turnover_annualized=1.0, cost_drag=0.005)
    v = ov.judge(res)
    assert not v.passed
    assert v.cause in ("decay", "cost")


def test_expression_failure_maps_to_insufficient_sample():
    panel = _make_panel(n_codes=10, days=60)
    item = {"id": "x1", "name": "bad", "kind": "single", "direction": 1,
            "expression": "unknown_field + close"}  # 白名单外字段，表达式非法
    rec = ov.evaluate_factor(item, panel, "data")
    assert rec["verdict"]["passed"] is False
    assert rec["verdict"]["cause"] == "insufficient_sample"


# ── 分组 / 衰减比 / 新增指标 ──────────────────────────────────────────────────


def test_classify_expression_price_volume():
    assert ov.classify_expression("rank(close/ts_max(high,20))") == "price_volume"


def test_classify_expression_fundamental():
    assert ov.classify_expression("net_profit / revenue") == "fundamental"


def test_decay_ratio_guards():
    assert ov.decay_ratio(0.05, 0.10) == 0.5
    assert not np.isfinite(ov.decay_ratio(0.05, 0.0))
    assert not np.isfinite(ov.decay_ratio(float("nan"), 0.1))
    assert not np.isfinite(ov.decay_ratio(0.05, -0.02))


def test_fundamental_factor_marked_insufficient():
    item = {"id": "f1", "name": "fin", "kind": "single", "direction": 1,
            "expression": "net_profit / revenue"}
    rec = ov.evaluate_factor(item, pd.DataFrame(), "data")
    assert rec["group"] == "fundamental"
    assert rec["verdict"]["cause"] == "insufficient_sample"
    assert "PIT" in rec["verdict"]["reason"]
    assert rec["oos"] is None
    assert not np.isfinite(rec["decay_ratio"])


def test_simulation_sharpe_and_capacity_fields():
    panel = _make_panel(days=120)
    res = ov.run_simulation(panel, direction=1, start=ov.OOS_START,
                            end=ov.OOS_END, window="oos")
    assert np.isfinite(res.sharpe_net)
    assert np.isfinite(res.sharpe_gross)
    assert np.isfinite(res.capacity_capital_yuan)
    assert res.capacity_capital_yuan > 0


def test_window_assertion_rejects_overlap():
    import pytest as _pt
    with _pt.raises(AssertionError):
        ov.run_simulation(_make_panel(days=120), direction=1,
                          start=ov.OOS_END, end=ov.OOS_START, window="bad")


# ── 报告渲染 ──────────────────────────────────────────────────────────────────
def test_render_markdown_has_table_and_no_pending_phrase():
    payload = {
        "meta": {
            "train_window": [ov.TRAIN_START, ov.TRAIN_END],
            "oos_window": [ov.OOS_START, ov.OOS_END],
            "universe_n": 300, "top_n": 30, "rebalance": "monthly",
            "cost": {}, "n_promoted": 1,
        },
        "results": [{
            "id": "x1", "name": "demo_factor", "kind": "combo", "direction": 1,
            "expression": "ts_mean(close,20)",
            "oos": {"annual_net": -0.01, "annual_gross": 0.02, "max_dd_net": -0.2,
                    "turnover_annualized": 4.0, "cost_drag": 0.03,
                    "limited_slots": 0, "total_slots": 30, "limited_share": 0.0,
                    "n_days": 120, "n_rebalances": 6, "avg_candidates": 200,
                    "segments": []},
            "train_reference": {"annual_net": 0.01, "max_dd_net": -0.1},
            "verdict": {"passed": False, "cause": "cost", "reason": "成本侵蚀"},
        }],
    }
    md = ov.render_markdown(payload)
    assert "demo_factor" in md
    assert "成本" in md
    assert "待观察" not in md
    assert "暂不定论" not in md
