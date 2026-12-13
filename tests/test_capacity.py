"""scripts/capacity.py 的单测：容量口径、参与率、冲击模型与换手反解。

不读真实行情、不联网；ADV 与 picks 都用合成数据驱动。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import capacity as cap


# ── 容量上限 ────────────────────────────────────────────────────────────────
def test_cap_notional_formula():
    # 单票仓位 = C/30 ≤ 5%×ADV → C ≤ 30×5%×ADV
    assert cap.cap_notional(1e7) == pytest.approx(30 * 0.05 * 1e7)
    assert cap.cap_notional(2e8, top_n=20, pct=0.10) == pytest.approx(20 * 0.10 * 2e8)


@pytest.mark.parametrize("adv", [float("nan"), 0.0, -1.0, float("inf")])
def test_cap_notional_rejects_bad_adv(adv):
    assert math.isnan(cap.cap_notional(adv))


def test_portfolio_capacity_takes_min_and_reports_binding_index():
    advs = [1e8, 2e7, 5e7, 3e7]
    got = cap.portfolio_capacity(advs)
    assert got["c_star"] == pytest.approx(30 * 0.05 * 2e7)
    assert got["binding_index"] == 1
    assert got["n_valid"] == 4
    # 中位数按有效档位的「组合 C」取，不是 ADV 中位数
    assert got["median"] == pytest.approx(np.median([cap.cap_notional(a) for a in advs]))


def test_portfolio_capacity_skips_nan_but_keeps_position():
    advs = [float("nan"), 9e7, 4e7]
    got = cap.portfolio_capacity(advs)
    assert got["binding_index"] == 2
    assert got["n_valid"] == 2
    assert got["n"] == 3


def test_portfolio_capacity_all_invalid():
    got = cap.portfolio_capacity([float("nan"), 0.0])
    assert math.isnan(got["c_star"])
    assert got["binding_index"] is None


# ── 参与率 ──────────────────────────────────────────────────────────────────
def test_participation_scales_with_utilization_and_turnover():
    # p = 单边换手 × 5% × utilization
    assert cap.participation(0.9241, 1.0) == pytest.approx(0.9241 * 0.05)
    assert cap.participation(0.9241, 0.5) == pytest.approx(0.9241 * 0.05 * 0.5)
    assert cap.participation(0.0, 1.0) == 0.0


@pytest.mark.parametrize("tv,util", [(float("nan"), 1.0), (1.0, float("nan")), (1.0, 0.0), (1.0, -0.2)])
def test_participation_rejects_bad_inputs(tv, util):
    assert math.isnan(cap.participation(tv, util))


# ── 冲击模型 ────────────────────────────────────────────────────────────────
def test_impact_bp_anchors_at_one_percent():
    assert cap.impact_bp(0.01, 10.0) == pytest.approx(10.0)
    assert cap.impact_bp(0.04, 20.0) == pytest.approx(40.0)  # sqrt(4)=2


def test_impact_bp_is_zero_for_nonpositive_participation():
    assert cap.impact_bp(0.0, 20.0) == 0.0
    assert cap.impact_bp(float("nan"), 20.0) == 0.0


def test_cost_per_turnover_adds_impact_to_base():
    # T=12 → 每次再平衡单边 1.0；util=1 → p=5%，κ=10 → 10*sqrt(5)≈22.36bp
    got = cap.cost_per_turnover(12.0, 1.0, 10.0)
    assert got == pytest.approx(16.0 + 10.0 * math.sqrt(5.0))


# ── 换手反解 ────────────────────────────────────────────────────────────────
def test_required_turnover_without_impact_returns_base():
    assert cap.required_turnover(1.0, 12.0, 0.0) == pytest.approx(12.0)


def test_required_turnover_satisfies_budget_and_is_below_base():
    base, kappa, util = 12.0, 10.0, 1.0
    t = cap.required_turnover(util, base, kappa)
    assert 0 < t < base
    drag = t * cap.cost_per_turnover(t, util, kappa) / 10000.0
    assert drag == pytest.approx(base * 16.0 / 10000.0, rel=1e-6)


def test_required_turnover_falls_as_capacity_is_used_more():
    ts = [cap.required_turnover(u, 12.0, 10.0) for u in (0.25, 0.5, 1.0)]
    assert ts[0] > ts[1] > ts[2]


def test_required_turnover_falls_as_kappa_rises():
    assert (cap.required_turnover(1.0, 12.0, 20.0)
            < cap.required_turnover(1.0, 12.0, 10.0))


@pytest.mark.parametrize("util", [float("nan"), 0.0, -1.0])
def test_required_turnover_rejects_bad_utilization(util):
    assert math.isnan(cap.required_turnover(util, 12.0, 10.0))


def test_breakeven_turnover_matches_closed_form():
    # 冲击预算 = 归零边界 26.1bp − 16bp = 10.1bp；κ=10 → p_max=0.01×(1.01)²
    # （25.8bp 的 alpha_power 互证件只在报表里对照，不参与这里的默认解）
    budget = cap.BREAKEVEN_BP - cap.BASE_COST_BP
    p_max = 0.01 * (budget / 10.0) ** 2
    # 显式传边界，避免「模块常量」与「函数默认值」两处各自漂移时测试假绿
    got = cap.breakeven_turnover(1.0, 10.0, breakeven_bp=cap.BREAKEVEN_BP)
    assert got == pytest.approx(12.0 * p_max / 0.05)
    assert cap.breakeven_turnover(1.0, 0.0, breakeven_bp=cap.BREAKEVEN_BP) == 0.0


def test_breakeven_budget_shrinks_the_more_capacity_is_used():
    # 参与率按 utilization 线性放大 → 同一冲击预算下允许换手与本钱利用倍数成反比
    t_full = cap.breakeven_turnover(1.0, 10.0)
    t_half = cap.breakeven_turnover(0.5, 10.0)
    assert t_half == pytest.approx(2.0 * t_full)


# ── tick 滑点（与规模无关的那一项）────────────────────────────────────────────
def test_tick_cost_bp_is_price_dependent_only():
    # 每单位（买+卖）换手的滑点 = 1 tick / 价格：run_simulation 里
    # slippage = Σ|Δw|×tick/price，而 traded = Σ|Δw|，分子分母同源，所以是 1 倍不是 2 倍。
    # 10 元 → 10bp；3.44 元 → 29.07bp（与 cost_grid 的 27.2bp 同量级，那边还含佣金与几何年化差）
    assert cap.tick_cost_bp(10.0) == pytest.approx(10.0)
    assert cap.tick_cost_bp(3.44) == pytest.approx(0.01 / 3.44 * 1e4)


def test_tick_cost_bp_falls_as_price_rises():
    assert cap.tick_cost_bp(3.0) > cap.tick_cost_bp(10.0) > cap.tick_cost_bp(50.0)


def test_tick_cost_bp_does_not_depend_on_size():
    # 同一股价下，成交多少都不改变 tick 滑点（这里只验证函数没有规模参数）
    assert cap.tick_cost_bp(10.0) == cap.tick_cost_bp(10.0, tick_yuan=0.01)


@pytest.mark.parametrize("close", [float("nan"), 0.0, -1.0, float("inf")])
def test_tick_cost_bp_rejects_bad_price(close):
    assert math.isnan(cap.tick_cost_bp(close))


# ── adv_table 取数 ──────────────────────────────────────────────────────────
def test_adv_table_keeps_signal_date_adv_and_skips_missing_codes():
    panel = pd.DataFrame([
        {"date": pd.Timestamp("2026-12-04"), "code": "000001", "name": "A",
         "close": 10.0, "amount": 1e8, "adv20": 5e7},
        {"date": pd.Timestamp("2026-12-04"), "code": "000002", "name": "B",
         "close": 20.0, "amount": 2e8, "adv20": 4e7},
        {"date": pd.Timestamp("2026-12-03"), "code": "000001", "name": "A",
         "close": 9.9, "amount": 9e7, "adv20": 4.5e7},
    ])
    picks = [{"rank": 1, "code": "000001", "name": "A"},
             {"rank": 2, "code": "000002", "name": "B"},
             {"rank": 3, "code": "999999", "name": "缺口"}]
    table = cap.adv_table(panel, picks, "2026-12-04")
    assert len(table) == 2  # 缺行情的 code 被跳过，不补 0
    row = table.set_index("code").loc["000001"]
    assert row["adv20"] == pytest.approx(5e7)  # 用的是 adv20 列（已 shift(1)），不是 amount
    assert table["rank"].tolist() == [1, 2]


# ── 与报表绑定：报告里的数必须能从函数直接算出 ───────────────────────────────
REPORT_JSON = Path(__file__).resolve().parent.parent / "reports" / "capacity_2026.json"


def test_participation_at_capacity_line_is_five_percent():
    # 用满 C*、单边换手 100% 时，单票正好吃 5% ADV——这是容量口径的定义，不是巧合
    assert cap.participation(1.0, 1.0) == pytest.approx(0.05)
    assert cap.cap_notional(1.0) == pytest.approx(1.5)  # 30×5%×1 元


@pytest.mark.skipif(not REPORT_JSON.exists(), reason="报表尚未生成（离线环境）")
def test_report_capacity_matches_tightest_pick():
    payload = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    cur = payload["current"]
    caps = [r["cap"] for r in cur["tightest"] if r["adv20"] > 0]
    assert caps, "报表里应有有效 ADV 的候选"
    assert cur["c_star"] == pytest.approx(min(caps), rel=1e-9)


@pytest.mark.skipif(not REPORT_JSON.exists(), reason="报表尚未生成（离线环境）")
def test_report_turnover_numbers_recompute():
    payload = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    scen = payload["scenarios"]
    row = next(r for r in scen["rows"] if r["utilization"] == 1.0)
    recomputed = cap.required_turnover(1.0, scen["base_turnover"], 10.0)
    assert row["required_turnover_k10"] == pytest.approx(recomputed, rel=1e-3)
    # 结论里的 6.03 / 4.45 必须能从函数直接算出（防止报告与代码脱钩）
    assert round(recomputed, 2) == 6.03
    assert round(cap.required_turnover(1.0, scen["base_turnover"], 20.0), 2) == 4.45
