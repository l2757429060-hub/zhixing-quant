"""打平点三口径分解（q-583）的公式、单位与只读性单测。

这里不重跑任何净值；钉住四件事，任何一条坏了报告里的 bp 就不能读：

1. **同分子换分母**：分子不动、分母从窗口累计换成窗口年化，涨 Y 倍（不是 2 倍、也不是 1 倍）；
2. **同分母换分子**：分母不动、分子从「净+线性回补」换成「真 0 成本毛超额」，差正好等于
   分子差 ÷ 累计换手——两条方向闭合到落盘值；
3. **单位**：bp/单位 Σ|Δw| 与 bp/轮买卖只差 2 倍；26.1 与 27.23 相减得到的 −1.1bp 是两单位相减；
4. **只读**：`decompose` 前后三份 JSON 的 sha256 必须逐位不变（不重跑、不改落盘）。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import breakeven_gap_attrib as bga  # noqa: E402
from research import cost_units as cu  # noqa: E402

ALPHA = ROOT / "reports" / "alpha_power_2026.json"
GRID = ROOT / "reports" / "cost_grid_2026.json"
PHASE = ROOT / "reports" / "breakeven_phase_robust_2026.json"


@pytest.fixture(scope="module")
def payload() -> dict:
    alpha, grid, phase = bga.load_inputs(ALPHA, GRID, PHASE)
    return bga.decompose(alpha, grid, phase)


# ── 1. 同分子换分母 ─────────────────────────────────────────────────────────
def test_same_numerator_switch_denominator_scales_by_window_years():
    """分子不变，分母从 T_sum 换成 T_sum/Y：结果放大 Y 倍，且等于闭式的比例。"""
    t_sum = 33.4192
    years = 349 / 252.0
    alpha_annual = 0.032696
    c0 = cu.BASELINE_16BP
    recorded = bga.recorded_breakeven_bp(alpha_annual, t_sum, c0)
    consistent = bga.consistent_breakeven_bp(alpha_annual, t_sum, years, c0)
    # 成本项随分母一起按 Y 放大，所以整体不是纯 Y 倍：
    # consistent − recorded = alpha/(T/Y) − alpha/T（闭式），成本项两边相等抵消。
    assert consistent - recorded == pytest.approx(
        (alpha_annual / (t_sum / years) - alpha_annual / t_sum) * 1e4, abs=1e-9)
    assert consistent == pytest.approx((alpha_annual * years + c0 * t_sum) / t_sum * 1e4, abs=1e-9)
    # 纯零成本项（c0=0）时必须正好是 Y 倍
    zero_rec = bga.recorded_breakeven_bp(alpha_annual, t_sum, 0.0)
    zero_cons = bga.consistent_breakeven_bp(alpha_annual, t_sum, years, 0.0)
    assert zero_cons == pytest.approx(zero_rec * years, rel=1e-12)
    assert bga.annual_turnover(t_sum, years) == pytest.approx(t_sum / years)


def test_same_numerator_switch_denominator_on_zero_anchor():
    """0bp 锚的同分子换分母：gross/T → gross/(T/Y)，就是 ×Y。"""
    gross = 0.067612
    t_sum = 33.4192
    years = 349 / 252.0
    out = bga.zero_anchor_bp(gross, t_sum, years)
    assert out["consistent_bp"] / out["recorded_bp"] == pytest.approx(years, rel=1e-12)
    assert out["consistent_bp"] - out["recorded_bp"] == pytest.approx(gross * (years - 1) / t_sum * 1e4,
                                                                    abs=1e-9)


# ── 2. 同分母换分子 ─────────────────────────────────────────────────────────
def test_same_denominator_switch_numerator_pins_both_reports():
    """25.78 与 20.23 共用分母 33.4192，差恰好是 (毛回补 − 真毛) ÷ 累计换手。"""
    alpha_annual, gross0, t_sum = 0.032696, 0.067612, 33.4192
    gross_recon = alpha_annual + t_sum * cu.BASELINE_16BP
    a = bga.recorded_breakeven_bp(alpha_annual, t_sum)
    b = bga.zero_anchor_bp(gross0, t_sum, 349 / 252.0)["recorded_bp"]
    assert a == pytest.approx(25.78, abs=0.01)
    assert b == pytest.approx(20.23, abs=0.01)
    assert a - b == pytest.approx((gross_recon - gross0) / t_sum * 1e4, abs=1e-9)
    # 同一个分子差，换到年化分母后变大（×Y），不是变小：分子差本身含「窗口换手当成年」的放大部分
    annual_gap = (gross_recon - gross0) / bga.annual_turnover(t_sum, 349 / 252.0) * 1e4
    assert annual_gap == pytest.approx((a - b) * (349 / 252.0), rel=1e-12)
    assert annual_gap > a - b
    # 其中真正属于「回补多于实测拖累」的那一截，年化分母下才值 1.53bp
    annual_credit = t_sum / (349 / 252.0) * cu.BASELINE_16BP
    true_drag = 0.067612 - 0.032696
    assert (annual_credit - true_drag) / bga.annual_turnover(t_sum, 349 / 252.0) * 1e4 == pytest.approx(1.53, abs=0.02)


# ── 3. 单位 ────────────────────────────────────────────────────────────────
def test_unit_bridge_is_exactly_two():
    """13.615bp/单位 Σ|Δw| ↔ 27.23bp/轮买卖；26.1 与 27.23 相减是两单位相减。"""
    assert bga.per_unit_to_per_round_bp(13.615) == pytest.approx(27.23)
    assert bga.per_round_to_per_unit_bp(27.23) == pytest.approx(13.615)
    assert bga.per_round_to_per_unit_bp(0.0) == 0.0
    margin_unit = bga.margin_bp(26.1, bga.per_round_to_per_unit_bp(27.23))
    margin_literal = bga.margin_bp(26.1, 27.23)
    assert margin_unit == pytest.approx(12.485)
    assert margin_literal == pytest.approx(-1.13, abs=1e-9)
    assert margin_unit > 0 > margin_literal


def test_cost_units_source_is_shared():
    """不许写裸字面量：16bp 与 13.615bp 必须来自 cost_units 单一来源。"""
    assert cu.BASELINE_16BP_BP == 16.0
    assert cu.BILATERAL_1TICK_BP == 13.615
    assert cu.BILATERAL_1TICK * 1e4 == pytest.approx(13.615)


# ── 4. 插值 ────────────────────────────────────────────────────────────────
def test_linear_and_quad_zero_close_on_real_grid(payload):
    """5bp 档线性 vs 二次：26.10 vs 26.07，插值误差 < 0.1bp。"""
    c = payload["c"]
    assert c["linear_zero_bp"] == pytest.approx(26.105, abs=0.02)
    assert c["quad_zero_bp"] == pytest.approx(26.07, abs=0.02)
    assert abs(payload["blocks"]["interp_c"]) < 0.1


def test_quad_solver_recovers_known_parabola():
    """二次求解器在解析已知的抛物线上必须回到精确根（不是只会大体接近）。"""
    a, b, c = 1.0, -10.0, 21.0  # (x-3)(x-7)：根 3 与 7
    pts = [(x, a * x * x + b * x + c) for x in (2.0, 5.0, 8.0)]
    assert bga.quad_zero_cost(pts) == pytest.approx(3.0, abs=1e-6)
    assert bga.linear_zero_cost([(2.0, 4.0), (8.0, -4.0)]) == pytest.approx(5.0)
    assert bga.linear_zero_cost([(2.0, 4.0), (8.0, 6.0)]) is None


# ── 5. 只读性与分解闭合 ────────────────────────────────────────────────────
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_decompose_does_not_touch_landed_files():
    """只读：读入前后三份 JSON 的 sha256 逐位不变。"""
    before = {p: _sha(p) for p in (ALPHA, GRID, PHASE)}
    alpha, grid, phase = bga.load_inputs(ALPHA, GRID, PHASE)
    bga.decompose(alpha, grid, phase)
    after = {p: _sha(p) for p in (ALPHA, GRID, PHASE)}
    assert before == after


def test_blocks_close_to_landed_values(payload):
    """三块相加必须闭合到落盘值；差超过 0.1bp 就说明归因表讲错了。"""
    bl, a, b, c = payload["blocks"], payload["a"], payload["b"], payload["c"]
    base = b["consistent_bp"]
    assert base + bl["num_linear"] - bl["den_a"] == pytest.approx(a["reported_bp"], abs=0.05)
    assert base - bl["den_b"] == pytest.approx(b["reported_bp"], abs=0.05)
    assert base + bl["num_c"] + (bl["interp_c"] or 0.0) == pytest.approx(c["breakeven_bp"], abs=0.05)
    # ① 与 ③ 的 0.32bp 必须由三块抵消得到，不是巧合
    gap = c["breakeven_bp"] - a["recorded_bp"]
    assert gap == pytest.approx((bl["num_c"] - bl["num_linear"]) + bl["den_a"]
                                + (bl["interp_c"] or 0.0), abs=0.05)
    assert gap < 0.4


def test_payload_reports_recorded_and_reported_agree(payload):
    """记录式与落盘值同源：25.8 / 20.2 / 26.1 三个都在 0.05bp 内。"""
    a, b, c = payload["a"], payload["b"], payload["c"]
    assert a["recorded_bp"] == pytest.approx(a["reported_bp"], abs=0.05)
    assert b["recorded_bp"] == pytest.approx(b["reported_bp"], abs=0.05)
    assert c["linear_zero_bp"] == pytest.approx(c["breakeven_bp"], abs=0.05)
    assert a["consistent_bp"] > a["recorded_bp"]  # 窗长 > 1 年 → 记录式偏低
    assert b["consistent_bp"] > b["recorded_bp"]


def test_guard_rails_raise_on_zero_denominator():
    with pytest.raises(ValueError):
        bga.window_years(0)
    with pytest.raises(ValueError):
        bga.annual_turnover(33.4, 0.0)
    with pytest.raises(ValueError):
        bga.recorded_breakeven_bp(0.03, 0.0)
    with pytest.raises(ValueError):
        bga.zero_anchor_bp(0.06, 0.0, 1.0)


def test_render_contains_key_sentences(payload):
    """报告必须写清三件事：单位相减作废、线性回补多算、插值可忽略。"""
    text = bga.render(payload)
    for needle in ("安全边际 −1.1bp", "线性回补", "插值", "一致式", "promotion_allowed=false"):
        assert needle in text
    assert "25.78" in text and "20.23" in text


def test_curve_points_come_from_landed_grid():
    """曲线五个点直接来自 cost_grid 的零印花/零冲击行，不许自己造数。"""
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    curve = bga._grid_curve(grid)
    assert [x for x, _ in curve] == [3.0, 8.0, 13.0, 23.0, 33.0]
    assert curve[0][1] == pytest.approx(0.055289)
    assert curve[-1][1] == pytest.approx(-0.016045)
