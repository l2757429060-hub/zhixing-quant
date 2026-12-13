"""q-738 tests：两段拆分、基准缺键、负超额、分母伪影、-1.08pp 拆解。

全部离线：合成 JSON 夹具 + 只读真实 cost_grid_2026.json（不跑回测、不写盘）。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cost_excess_nonlinear_attr as m

REAL = Path(__file__).resolve().parent.parent / "reports" / "cost_grid_2026.json"


def _row(cost, net, bench, gross=0.1584, slip=0, stamp=0, impact=0):
    return {"slippage_bp": slip, "stamp_duty_bp": stamp, "impact_bp": impact,
            "turnover_cost_bp": cost, "annual_net": net, "annual_gross": gross,
            "bench_annual": bench, "excess_annual": net - bench}


def _doc(rows, reference=None, top_n=30, legacy=0.0016):
    return {"meta": {"run_at": "2026-01-01T00:00:00+08:00", "window": ["a", "b"],
                     "top_n": top_n, "legacy_bench_unit_cost": legacy},
            "reference": reference or {}, "rows": rows}


def _write(tmp_path, doc, name="g.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return str(p)


# ---------- 1. 两段拆分：斜率可加 ----------

def test_two_legs_add_up_exactly(tmp_path):
    # 策略 12%->9% 每 10bp；基准 5%->4.9% 每 10bp
    rows = [_row(c, 0.12 - 0.003 * (c // 10), 0.05 - 0.0001 * (c // 10)) for c in (10, 20, 30)]
    d = m.analyze(_write(tmp_path, _doc(rows)))["decompose"]
    assert d["strategy"]["slope_pp_per_bp"] == pytest.approx(-0.03, abs=1e-9)
    assert d["benchmark"]["slope_pp_per_bp"] == pytest.approx(-0.001, abs=1e-9)
    assert d["excess"]["slope_pp_per_bp"] == pytest.approx(-0.029, abs=1e-9)
    assert d["bench_offset_ratio"] == pytest.approx(0.001 / 0.03, rel=1e-6)


def test_excess_equals_net_minus_bench_per_cell():
    a = m.analyze(str(REAL))
    assert a["checks"]["excess_equals_net_minus_bench"] < 1e-9
    for c in a["cells"]:
        assert c["recomputed_excess"] == pytest.approx(c["excess_annual"])


# ---------- 2. 基准缺键：跳过并留痕，不补值 ----------

def test_missing_bench_key_is_skipped(tmp_path):
    rows = [_row(10, 0.12, 0.05), _row(20, 0.10, 0.05), _row(30, 0.09, 0.05)]
    broken = rows[2].copy()
    broken.pop("bench_annual")
    p = _write(tmp_path, _doc([rows[0], rows[1], broken]))
    doc, kept, skipped = m.load_grid(p)
    assert len(kept) == 2 and skipped and "bench_annual" in skipped[0]["missing"]
    a = m.analyze(p)
    assert a["n_cells"] == 2


def test_missing_all_cells_raises(tmp_path):
    rows = [_row(10, 0.12, 0.05)]
    rows[0].pop("excess_annual")
    p = _write(tmp_path, _doc(rows))
    with pytest.raises(ValueError):
        m.load_grid(p)


# ---------- 3. 负超额 ----------

def test_negative_excess_detected(tmp_path):
    rows = [_row(10, 0.12, 0.05), _row(40, 0.04, 0.045), _row(50, 0.03, 0.046)]
    a = m.analyze(_write(tmp_path, _doc(rows)))
    assert a["negatives"]["count"] == 2
    assert [c["cost_bp"] for c in a["negatives"]["cells"]] == [40.0, 50.0]
    assert a["negatives"]["cells"][-1]["excess_pct"] == pytest.approx(-1.6, abs=0.01)


def test_no_negative_when_all_positive(tmp_path):
    rows = [_row(10, 0.12, 0.05), _row(20, 0.10, 0.05)]
    assert m.analyze(_write(tmp_path, _doc(rows)))["negatives"]["count"] == 0


# ---------- 4. 分母伪影：q-731 口径 vs 修正分母 ----------

def test_q731_denominator_inflates_span(tmp_path):
    # 直线数据（真实斜率恒定）：q-731 口径仍会造出跨度，修正分母后应≈0
    rows = [_row(c, 0.15 - 0.0002 * c, 0.05) for c in (3, 8, 13, 23, 33)]
    a = m.analyze(_write(tmp_path, _doc(rows)))
    ks = a["k_span"]
    assert ks["k_span_q731_pct"] > 20          # 分母伪影把它放大
    assert ks["k_span_secant_pct"] < 1e-6      # 修分母后真凸性为 0
    assert ks["base_cost_bp"] == 3


def test_secant_span_matches_linear_when_curvature_zero(tmp_path):
    rows = [_row(c, 0.10 - 0.001 * (c - 3), 0.05) for c in (3, 8, 13, 18)]
    a = m.analyze(_write(tmp_path, _doc(rows)))
    assert a["k_span"]["marginal_span_pct"] < 1e-6


# ---------- 5. -1.08pp 拆解：三项相加等于总差 ----------

def test_anchor_gap_components_sum_to_total():
    a = m.analyze(str(REAL))
    ag = a["anchor_gap"]
    assert ag["total_gap_pp"] == pytest.approx(
        ag["axis_level_pp"] + ag["anchor_above_line_pp"] + ag["rounding_pp"], abs=1e-9)
    assert ag["reference_round_trip_bp"] == 27.23
    assert ag["unit_bp_used"] == pytest.approx(13.615)


def test_anchor_gap_absent_reference_gives_none(tmp_path):
    rows = [_row(c, 0.15 - 0.0002 * c, 0.05) for c in (3, 8)]
    a = m.analyze(_write(tmp_path, _doc(rows)))
    assert a["anchor_gap"]["declared_pct"] is None
    assert a["anchor_gap"]["total_gap_pp"] is None


# ---------- 6. 真实文件端到端 ----------

def test_real_grid_end_to_end():
    a = m.analyze(str(REAL))
    assert a["n_cells"] == 30 and a["k_span"]["n_cost_levels"] == 10
    assert a["k_span"]["k_span_q731_pct"] == pytest.approx(34.75, abs=0.5)
    assert a["anchor_gap"]["alpha16_recalc_pct"] == pytest.approx(6.34, abs=0.05)
    assert a["anchor_gap"]["declared_pct"] == pytest.approx(7.4206, abs=1e-4)
    assert a["anchor_gap"]["total_gap_pp"] == pytest.approx(-1.08, abs=0.02)
    # 基准段几乎是直线，超额残差由策略段带过来
    assert a["decompose"]["benchmark"]["max_resid_pp"] < 0.01
    assert a["decompose"]["excess"]["max_resid_pp"] == pytest.approx(
        a["decompose"]["strategy"]["max_resid_pp"], abs=0.02)
    # 基准抵消比例全场约 5%
    shares = [c["bench_offset_share"] for c in a["cells"] if c["bench_offset_share"]]
    assert all(0.04 < s < 0.06 for s in shares)
    assert a["negatives"]["count"] == 3


def test_cell_bench_drag_telescopes_to_benchmark_drop():
    a = m.analyze(str(REAL))
    cells = a["cells"]
    lo = min(cells, key=lambda c: c["cost_bp"])
    hi = max(cells, key=lambda c: c["cost_bp"])
    # 基准拖累是相对 0 成本锚的差值：端点差就等于基准从 3bp 到 48bp 的下落
    assert (hi["bench_drag"] - lo["bench_drag"]) == pytest.approx(
        lo["bench_annual"] - hi["bench_annual"], abs=1e-9)


# ---------- 7. 报告渲染 ----------

def test_render_markdown_has_no_none_or_empty_values():
    a = m.analyze(str(REAL))
    md = m.render_markdown(a)
    assert "None" not in md and "nan" not in md
    assert "| 滑点 | 印花 | 冲击 |" in md
    assert "基准抵消占比" in md
    assert md.count("\n|") > 30          # 逐格表 30 行都在
