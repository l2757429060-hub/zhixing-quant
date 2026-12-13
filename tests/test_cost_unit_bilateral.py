"""q-190 成本单位归一的单测：钉死「unit_cost 乘在双边 Σ|Δw| 上」这件事。

这些测试不读真实数据，全部是手算可复核的常量与两只票的最小市场。
若哪天 `nav_with_band`/`buyhold_nav` 的乘子改回单边（或有人把 0.00272 当成
「每轮买卖」直接乘），这里的断言会先炸，而不是等某份报告的净超额悄悄变好。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_unit_bilateral as cub  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _swap_market() -> hb.Market:
    """两只票、两个月：第 1 期买 A，第 2 期换成 B —— 满仓对倒，Σ|Δw| = 2.0。"""
    dates = [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-02-02")]
    codes = ["A", "B"]
    price = np.array([[1.0, 1.0], [1.0, 1.0]])
    rankings = {dates[0]: ["A", "B"], dates[1]: ["B", "A"]}
    return hb.Market(dates=dates, codes=codes, price=price, rankings=rankings,
                     cidx={c: i for i, c in enumerate(codes)})


# ---- 单位换算（纯函数） ------------------------------------------------------------
def test_bilateral_multiple_is_two():
    assert cub.PER_SWAP_UNITS == 2.0
    assert cub.bp_per_swap(0.00272) == pytest.approx(54.4, abs=1e-9)
    assert cub.bp_per_swap(cub.PHYSICAL_NO_STAMP) == pytest.approx(27.23, abs=1e-9)


def test_swap_bp_to_unit_cost_roundtrip():
    for bp in (0.0, 16.0, 27.23, 40.52):
        unit = cub.unit_cost_from_swap_bp(bp)
        assert cub.bp_per_swap(unit) == pytest.approx(bp, abs=1e-9)


def test_physical_cost_constants():
    # 佣金万三 + 1 tick 10.615bp = 13.615bp/单位 Σ|Δw|；印花税 10bp/轮买卖 折 5bp
    assert cub.physical_cost_bp() == pytest.approx(13.615, abs=1e-9)
    assert cub.physical_cost_bp(stamp=True) == pytest.approx(18.615, abs=1e-9)
    assert cub.PHYSICAL_NO_STAMP == pytest.approx(0.0013615, abs=1e-12)
    assert cub.PHYSICAL_WITH_STAMP == pytest.approx(0.0018615, abs=1e-12)


def test_unit_table_shows_legacy_double_charge():
    rows = {r["label"]: r for r in cub.unit_table()}
    legacy = next(r for k, r in rows.items() if k.startswith("旧"))
    assert legacy["per_side_bp"] == pytest.approx(27.2, abs=1e-9)
    assert legacy["per_swap_bp"] == pytest.approx(54.4, abs=1e-9)
    assert rows["现状：佣金+滑点"]["per_swap_bp"] == pytest.approx(27.23, abs=1e-9)


# ---- 真实净值路径：两只票市场，逐次收费精确可算 --------------------------------------
def test_nav_with_band_charges_unit_cost_on_sum_abs_dw():
    """满仓对倒时 Σ|Δw| = 2.0，所以第二次调仓实收 2 × unit_cost。"""
    mkt = _swap_market()
    unit = 0.00272
    curve = hb.nav_with_band(mkt, top_n=1, unit_cost=unit)
    after_first = 1.0 - unit * 1.0              # 建仓：只买，turn = 1.0
    after_second = after_first * (1.0 - unit * 2.0)  # 对倒：turn = 2.0
    assert curve[0] == pytest.approx(after_first, rel=1e-12)
    assert curve[1] == pytest.approx(after_second, rel=1e-12)
    # 也就是「旧乘子」一次满仓对倒收 54.4bp，不是 27.2bp
    assert (1.0 - curve[1] / after_first) == pytest.approx(0.00544, rel=1e-9)


def test_physical_unit_reproduces_measured_27bp_per_swap():
    mkt = _swap_market()
    curve = hb.nav_with_band(mkt, top_n=1, unit_cost=cub.PHYSICAL_NO_STAMP)
    per_swap = 1.0 - curve[1] / curve[0]
    assert per_swap == pytest.approx(0.002723, rel=1e-6)


def test_zero_cost_is_untouched_path():
    mkt = _swap_market()
    curve = hb.nav_with_band(mkt, top_n=1, unit_cost=0.0)
    assert curve == [pytest.approx(1.0), pytest.approx(1.0)]


def test_realized_cost_bp_inverts_the_charge():
    gross = [1.0, 1.0]
    net = [1.0 - 0.00272 * 1.0, (1.0 - 0.00272) * (1.0 - 0.00272 * 2.0)]
    got = cub.realized_cost_bp(net, gross, [1.0, 2.0])
    # 复利后略低于 27.2，但必须落在同量级（两倍分母的证据）
    assert 26.0 < got < 27.3
    assert got * cub.PER_SWAP_UNITS > 52.0


def test_realized_cost_bp_handles_empty_turnover():
    assert np.isnan(cub.realized_cost_bp([1.0], [1.0], [0.0]))


# ---- 判决函数 ----------------------------------------------------------------------
def test_breakeven_matches_alpha_power_definition():
    # alpha_power 落盘：毛超额 8.62% / 双边换手 33.4192 = 25.8bp
    assert cub.breakeven_bp(0.0862, 33.4192) == pytest.approx(25.8, abs=0.05)
    assert cub.breakeven_bp(0.0862, 0.0) is None
    assert cub.breakeven_bp(None, 33.0) is None


def test_margin_and_judge_same_unit_only():
    be = 25.78
    assert cub.margin_bp(be, 13.615) == pytest.approx(12.17, abs=1e-9)
    assert "余量" in cub.judge(be, 13.615)
    assert "越界" in cub.judge(13.6, 27.2)          # 错口径相比才会「越界」
    assert cub.judge(None, 13.6) == "无打平点"


def test_judge_exact_tie():
    assert cub.judge(13.615, 13.615) == "恰好打平"


# ---- 报告渲染：结构不能崩、关键结论必须在 -------------------------------------------
def test_render_keeps_the_flip_and_the_caveat():
    j = {
        "window": ["2025-07-01", "2026-12-04"], "turnover_sum": 33.4192,
        "alpha_gross_0bp": 0.0862, "breakeven_per_side_bp": 25.78,
        "breakeven_per_swap_bp": 51.56, "cost_per_side_bp": 13.615,
        "cost_per_side_bp_with_stamp": 18.615, "cost_per_swap_bp": 27.23,
        "cost_per_swap_bp_with_stamp": 37.23, "margin_per_side_bp": 12.17,
        "margin_per_side_bp_with_stamp": 7.16, "margin_per_swap_bp": 24.33,
        "verdict_per_side": "余量 +12.17bp", "verdict_per_side_with_stamp": "余量 +7.16bp",
    }
    payload = {
        "meta": {"generated_at": "2026-12-07T02:30:00", "top_n": 30, "n_codes": 300},
        "units": cub.unit_table(),
        "realized": [{"label": "旧 CURRENT_COST", "unit_cost": 0.00272,
                      "set_per_side_bp": 27.2, "realized_per_side_bp": 26.06,
                      "realized_per_swap_bp": 52.13, "multiple_vs_measured_27_2": 1.91},
                     {"label": "双边 13.615bp", "unit_cost": 0.0013615,
                      "set_per_side_bp": 13.615, "realized_per_side_bp": 13.33,
                      "realized_per_swap_bp": 26.65, "multiple_vs_measured_27_2": 0.98}],
        "judgment": j,
        "hold_band": [{"buffer": 0.0, "min_hold": 0,
                       "old": {"alpha_annual": 0.008254, "t_stat": 0.078, "months": 17},
                       "new": {"alpha_annual": 0.0379, "t_stat": 0.358, "months": 17},
                       "delta": 0.0296}],
        "rebalance": [{"period_months": 1, "turnover_sum": 33.4192, "alpha_gross_0bp": 0.0862,
                       "breakeven_bp": 25.78,
                       "old": {"alpha_annual": 0.008254, "t_stat": 0.078, "months": 17},
                       "new": {"alpha_annual": 0.0379, "t_stat": 0.358, "months": 17},
                       "delta": 0.0296},
                      {"period_months": 3, "turnover_sum": 10.4273, "alpha_gross_0bp": 0.074,
                       "breakeven_bp": 70.93,
                       "old": {"alpha_annual": 0.0512, "t_stat": 0.59, "months": 17},
                       "new": {"alpha_annual": 0.0586, "t_stat": 0.63, "months": 17},
                       "delta": 0.0074}],
        "gap_band": [{"gap": 0.0, "turnover_sum": 33.4192, "breakeven_bp": 25.8,
                      "old_alpha": 0.008254, "old_t": 0.078,
                      "new_alpha": 0.0379, "new_t": 0.358, "delta": 0.0296}],
        "checks": ["乘子反解 … → PASS"],
    }
    text = cub.render(payload)
    assert "成本单位归一" in text
    assert "余量 +12.17bp" in text
    assert "24.33bp/轮买卖" in text or "24.33" in text
    assert "行业上限" in text
    assert "promotion_allowed=false" in text
    # 空值不能崩成 "nan" 之外的异常：None 的打平点应打印成 "—"
    j2 = dict(j, breakeven_per_side_bp=None, breakeven_per_swap_bp=None,
              margin_per_side_bp=None, margin_per_swap_bp=None)
    payload2 = dict(payload, judgment=j2)
    assert "—" in cub.render(payload2)
