"""q-737 tests：小资金安全边际区间化的单位换算、端点判定、缺键、下限锚点与真实落盘端到端。

全部离线：小 JSON 夹具 + 只读真实落盘；不跑回测、不写报告。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import small_capital_margin_band as m


def _row(capital, total_bp, penalty_bp, **kw):
    row = {"capital_yuan": capital, "total_bp": total_bp, "commission_penalty_bp": penalty_bp,
           "turnover_sum": 33.42}
    row.update(kw)
    return row


def _period(months=1, unit_breakeven=30.98, rows=None, crossing=None):
    return {"period_months": months, "breakeven_unit_bp": unit_breakeven,
            "breakeven_round_bp": unit_breakeven * 2,
            "rows": rows or [], "crossing": crossing or {}}


def _doc(periods, promotion_allowed=False, floor_bind=500000):
    return {"meta": {"promotion_allowed": promotion_allowed, "floor_bind_capital": floor_bind},
            "periods": periods}


# ---------- 单位换算 / 缺失键 ----------

def test_per_unit_cost_halves_round_trip():
    assert m.per_unit_cost_bp({"total_bp": 63.60}) == pytest.approx(31.80)
    assert m.per_unit_cost_bp({"total_bp": 40.61}, round_units=1.0) == pytest.approx(40.61)
    with pytest.raises(KeyError):
        m.per_unit_cost_bp({"turnover_sum": 33.42})          # 缺 total_bp 不许静默回退


def test_consumed_and_floor_penalty_need_their_keys():
    assert m.consumed_bp(31.80) == pytest.approx(15.80)
    assert m.floor_penalty_per_unit({"commission_penalty_bp": 24.64}) == pytest.approx(12.32)
    with pytest.raises(KeyError):
        m.floor_penalty_per_unit({"total_bp": 63.6})


# ---------- 5 元下限锚点 ----------

def test_floor_bind_capital_is_500k_for_30_legs():
    assert m.floor_bind_capital() == pytest.approx(500000.0)
    assert m.floor_bind_capital(legs=15) == pytest.approx(250000.0)     # 笔数减半 -> 线下移一半
    assert m.floor_bind_capital(rate=0.0002) == pytest.approx(750000.0)
    with pytest.raises(ValueError):
        m.floor_bind_capital(legs=0)


def test_anchor_row_skips_residual_floor_bite():
    # 500k 已在下限线之上（残余 0.54bp/单位），700k 起压平到 0.51 -> 锚点仍取 500k
    rows = [_row(500000, 40.61, 1.08), _row(700000, 40.55, 1.02), _row(1000000, 40.52, 0.99),
            _row(100000, 63.60, 24.64)]
    p = _period(rows=rows)
    assert float(m.anchor_row(p, m.floor_bind_capital())["capital_yuan"]) == 500000.0
    with pytest.raises(KeyError):
        m.anchor_row(_period(rows=[_row(100000, 63.60, 24.64)]), m.floor_bind_capital())


# ---------- 端点判定 ----------

def test_classify_endpoints_are_inclusive():
    assert m.classify(0.0) == m.INSIDE
    assert m.classify(9.8) == m.INSIDE                       # 端点：9.8 仍算两界都在
    assert m.classify(9.8001) == m.LO_BREACHED
    assert m.classify(15.0) == m.LO_BREACHED                 # 端点：15.0 只破下界
    assert m.classify(15.0001) == m.OUTSIDE
    assert m.classify(75.61) == m.OUTSIDE
    assert m.breach(31.80, 15.0) == pytest.approx(16.80)


# ---------- 缺档 / 缺周期 ----------

def test_row_for_capital_missing_lists_available_tiers():
    p = _period(rows=[_row(20000, 183.22, 147.21), _row(100000, 63.60, 24.64)])
    assert m.row_for_capital(p, 20000)["total_bp"] == pytest.approx(183.22)
    with pytest.raises(KeyError) as ei:
        m.row_for_capital(p, 70000)
    assert "70000" in str(ei.value) and "20000" in str(ei.value)


def test_period_by_months_missing_raises():
    doc = _doc([_period(months=3, unit_breakeven=122.11)])
    with pytest.raises(KeyError):
        m.period_by_months(doc, 1)


def test_load_report_rejects_promotion_allowed_true(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_doc([_period(rows=[])], promotion_allowed=True)), encoding="utf-8")
    with pytest.raises(ValueError, match="promotion_allowed"):
        m.load_report(str(bad))
    with pytest.raises(BaseException):
        m.load_report(str(tmp_path / "nope.json"))            # 缺文件


# ---------- 反算临界本金 ----------

def test_crossing_capital_interpolates_on_inverse_capital():
    rows = [_row(100000, 63.60, 24.64), _row(150000, 53.63, 14.43), _row(200000, 48.65, 9.32)]
    c = m.crossing_capital(rows, 9.8)
    assert c is not None
    assert c["between"] == [150000.0, 200000.0]
    # 1/本金 线性插值：w=(10.815-9.8)/(10.815-8.325)
    w = (10.815 - 9.8) / (10.815 - 8.325)
    expected_inv = 1 / 150000 + w * (1 / 200000 - 1 / 150000)
    assert c["capital"] == pytest.approx(1 / expected_inv, rel=1e-9)
    assert c["capital"] > 150000 and c["capital"] < 200000


def test_crossing_capital_returns_none_out_of_range_and_rejects_nonmonotone():
    rows = [_row(100000, 63.60, 24.64), _row(200000, 48.65, 9.32)]
    assert m.crossing_capital(rows, 100.0) is None            # 超出落盘档位范围
    assert m.crossing_capital(rows, 1.0) is None
    with pytest.raises(ValueError):
        m.crossing_capital([_row(100000, 50.0, 5.0), _row(200000, 70.0, 10.0)], 9.8)


# ---------- 真实落盘（只读）端到端 ----------

def _real_doc():
    root = Path(__file__).resolve().parent.parent
    return m.load_report(str(root / m.DEFAULT_JSON))


def test_real_four_tiers_all_outside_band():
    res = m.evaluate(_real_doc())
    tiers = [v["capital"] for v in res["verdicts"]]
    assert tiers == [20000, 50000, 70000, 100000]
    assert all(v["band_state"] == m.OUTSIDE for v in res["verdicts"])
    v10 = res["verdicts"][-1]
    assert v10["unit_cost_bp"] == pytest.approx(31.80, abs=0.01)
    assert v10["consumed_bp"] == pytest.approx(15.80, abs=0.01)
    assert v10["breach_hi_bp"] == pytest.approx(0.80, abs=0.01)     # 只比上界多 0.8bp
    assert res["verdicts"][2]["breach_hi_bp"] == pytest.approx(7.21, abs=0.01)


def test_real_crossing_matches_persisted_crossing_and_band_drift():
    res = m.evaluate(_real_doc())
    lo_c, hi_c = res["crossing"]["lo"], res["crossing"]["hi"]
    assert lo_c["capital"] == pytest.approx(167021, abs=200)
    assert hi_c["capital"] == pytest.approx(105652, abs=200)
    main = float(res["meta"]["crossing_main_capital"])
    assert abs(hi_c["capital"] - main) / main < 0.02          # 上界 15.0 -> 主打平点 105,800
    assert abs(res["meta"]["band_drift_bp"]) < m.BAND_TOL_BP   # 30.98 vs 31.0 只差 -0.02
    assert res["meta"]["anchor_capital"] == 500000
    assert res["meta"]["anchor_consumed_bp"] == pytest.approx(4.30, abs=0.02)


def test_find_flags_catches_band_drift_and_bad_band():
    res = m.evaluate(_real_doc())
    assert m.find_flags(res) == []
    drifted = m.evaluate(_real_doc(), band=(9.8, 16.5))        # 上界改成 16.5 -> 与 30.98 差 1.48bp
    assert any(f.startswith("BAND_DRIFT") for f in m.find_flags(drifted))


def test_render_markdown_has_tier_rows_and_layer_warning():
    md = m.render_markdown(m.evaluate(_real_doc()))
    for cap in ("20,000", "50,000", "70,000", "100,000"):
        assert f"| {cap} |" in md
    assert md.count("已越界（两界都破）") == 4
    assert "季度" in md and "not" not in md.lower()
    assert "promotion_allowed=false" in md
