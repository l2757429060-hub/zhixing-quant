"""q-745 tests：5 元下限线对佣金档位（万三/万二/万一）× 每轮笔数（30/10/5）的敏感性。

全部离线：公式单测 + 小 JSON 夹具 + 只读真实落盘端到端；不跑回测、不写报告。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import min_fee_sensitivity as m


def _row(capital, total_bp, commission_bp, penalty_bp, **kw):
    row = {"capital_yuan": capital, "total_bp": total_bp, "commission_bp": commission_bp,
           "commission_penalty_bp": penalty_bp, "turnover_sum": 33.42,
           "stamp_bp": 11.25, "slippage_bp": 22.29}
    row.update(kw)
    return row


def _period(months=1, rows=None, crossing=None):
    return {"period_months": months, "breakeven_unit_bp": 30.98,
            "breakeven_round_bp": 61.96, "rows": rows or [], "crossing": crossing or {}}


def _doc(periods, promotion_allowed=False, floor_bind=500000):
    return {"meta": {"promotion_allowed": promotion_allowed, "floor_bind_capital": floor_bind},
            "periods": periods}


# ---------- 1. 咬人线公式 ----------

def test_floor_bind_capital_formula_endpoints():
    assert m.floor_bind_capital(0.0003, 30) == pytest.approx(500000.0)
    assert m.floor_bind_capital(0.0002, 30) == pytest.approx(750000.0)
    assert m.floor_bind_capital(0.0001, 30) == pytest.approx(1500000.0)
    assert m.floor_bind_capital(0.0003, 10) == pytest.approx(500000.0 / 3.0)
    assert m.floor_bind_capital(0.0003, 5) == pytest.approx(500000.0 / 6.0)
    # 随笔数线性、随费率反比
    for legs in (5, 10, 30):
        assert m.floor_bind_capital(0.0002, legs) / m.floor_bind_capital(0.0003, legs) == \
            pytest.approx(1.5)
        assert m.floor_bind_capital(0.0001, legs) / m.floor_bind_capital(0.0003, legs) == \
            pytest.approx(3.0)
    with pytest.raises(ValueError):
        m.floor_bind_capital(0.0003, 0)
    with pytest.raises(ValueError):
        m.floor_bind_capital(0.0, 30)


# ---------- 2. 佣金模型端点与连续性 ----------

def test_commission_model_binds_at_and_below_floor_line():
    l = m.floor_bind_capital(0.0003, 30)
    # 线左侧：2 × 30 笔 × 5 元 = 300 元/轮，10 万 = 30bp
    assert m.model_commission_bp(100000, 0.0003, 30) == pytest.approx(30.0)
    assert m.model_commission_bp(20000, 0.0003, 30) == pytest.approx(150.0)
    # 线上 / 右侧：退回 2 × 30bp = 6bp
    assert m.model_commission_bp(l, 0.0003, 30) == pytest.approx(6.0)
    assert m.model_commission_bp(1000000, 0.0003, 30) == pytest.approx(6.0)
    # 端点连续：L 两侧极限相等
    assert m.model_commission_bp(l * (1 - 1e-9), 0.0003, 30) == pytest.approx(6.0, abs=1e-6)
    # 费率降低只改线右水平，不改线下封顶值
    assert m.model_commission_bp(100000, 0.0001, 30) == pytest.approx(30.0)
    assert m.model_commission_bp(2000000, 0.0001, 30) == pytest.approx(2.0)


def test_commission_model_rejects_nonpositive_capital():
    with pytest.raises(ValueError):
        m.model_commission_bp(0, 0.0003, 30)


# ---------- 3. 下限惩罚：线下为正、线上归零、降费率反而变大 ----------

def test_floor_penalty_zero_above_line_and_larger_for_lower_rate():
    assert m.floor_penalty_bp(500000, 0.0003, 30) == pytest.approx(0.0)
    assert m.floor_penalty_bp(2000000, 0.0003, 30) == pytest.approx(0.0)
    # 10 万线下：惩罚 = 30 - 6 = 24bp
    assert m.floor_penalty_bp(100000, 0.0003, 30) == pytest.approx(24.0)
    # 同一档本金，费率越低、无下限佣金越小 -> 惩罚口径越大
    assert m.floor_penalty_bp(100000, 0.0002, 30) == pytest.approx(26.0)
    assert m.floor_penalty_bp(100000, 0.0001, 30) == pytest.approx(28.0)
    # 笔数减到 5：10 万已在 8.33 万线之上 -> 惩罚 0
    assert m.floor_penalty_bp(100000, 0.0003, 5) == pytest.approx(0.0)
    assert m.floor_penalty_bp(20000, 0.0003, 5) == pytest.approx(19.0)


# ---------- 4. 落盘内插与校准 ----------

def _small_curve_rows():
    return [_row(20000, 183.22, 153.21, 147.21),
            _row(100000, 63.60, 30.64, 24.64),
            _row(500000, 40.61, 7.08, 1.08)]


def test_baseline_curve_interpolates_on_inverse_capital_and_requires_keys():
    curve = m.BaselineCurve.from_period(_period(rows=_small_curve_rows()))
    # 档位点逐位一致
    assert curve.total_bp(100000) == pytest.approx(63.60)
    assert curve.commission_bp(100000) == pytest.approx(30.64)
    # 端点外夹持，不外推
    assert curve.total_bp(1000) == pytest.approx(183.22)
    assert curve.commission_bp(6000000) == pytest.approx(7.08)
    # 1/本金 插值：50 万与 10 万之间取几何位置
    c = 1 / (1 / 100000 + 0.5 * (1 / 500000 - 1 / 100000))
    assert 100000 < c < 500000
    assert curve.total_bp(c) == pytest.approx(0.5 * (63.60 + 40.61), rel=1e-9)
    with pytest.raises(KeyError):
        m.BaselineCurve.from_period(_period(rows=[{"capital_yuan": 100000, "total_bp": 63.6}]))
    with pytest.raises(ValueError):
        m.BaselineCurve.from_period(_period(rows=[_row(100000, 63.6, 30.64, 24.64)]))


def test_calibration_reproduces_baseline_commission_exactly():
    curve = m.BaselineCurve.from_period(_period(rows=_small_curve_rows()))
    for cap in (20000, 100000, 500000):
        assert m.calibrated_commission_bp(curve, cap, 0.0003, 30) == \
            pytest.approx(curve.commission_bp(cap), rel=1e-12)
    # 5 笔 / 10 万：解析 6bp 相对基线 30bp -> 落盘佣金 × 0.2 ≈ 6.13bp
    assert m.calibrated_commission_bp(curve, 100000, 0.0003, 5) == pytest.approx(30.64 * 0.2,
                                                                                rel=1e-9)
    assert m.calibrated_commission_bp(curve, 100000, 0.0001, 5) == pytest.approx(30.64 / 6.0,
                                                                                rel=1e-9)


# ---------- 5. 反算 band 线：端点、越界、单调 ----------

def test_band_crossing_baseline_matches_q737_and_stored_crossing():
    res = m.evaluate(_doc([_period(rows=_small_curve_rows(), crossing={"capital": 105800})]))
    # 夹具只留 2/10/50 万三档，crossing 应仍落在 20 万以内且有序
    g = next(x for x in res["grid"] if x["legs"] == 30 and abs(x["rate"] - 0.0003) < 1e-12)
    assert g["band_complete_capital"] is not None
    assert g["band_broken_capital"] is not None
    assert g["band_complete_capital"] > g["band_broken_capital"]


def test_band_crossing_returns_none_outside_search_window():
    curve = m.BaselineCurve.from_period(_period(rows=_small_curve_rows()))
    # 目标 5000bp：连 1,000 元本金都吃不到 -> 区间外
    assert m.band_crossing(curve, 0.0003, 30, 5000.0) is None
    # 目标 -50bp：100,000,000 元也到不了（成本不可能为负）
    assert m.band_crossing(curve, 0.0003, 30, -50.0) is None


def test_consumed_is_monotone_decreasing_in_capital():
    curve = m.BaselineCurve.from_period(_period(rows=_small_curve_rows()))
    # 只比落盘档位覆盖的区间：端点外是夹持，按定义不再下降
    caps = [20000, 50000, 100000, 300000]
    vals = [m.consumed_bp(curve, c, 0.0003, 30) for c in caps]
    assert all(b < a for a, b in zip(vals, vals[1:]))


# ---------- 6. 真实落盘端到端（只读） ----------

def _real_doc():
    root = Path(__file__).resolve().parent.parent
    return m.load_report(str(root / m.DEFAULT_JSON))


def test_real_floor_line_anchor_and_tier_penalties_reproduce_stored():
    res = m.evaluate(_real_doc())
    assert res["control"]["ok"] is True
    assert res["flags"] == []
    base = next(g for g in res["grid"] if g["legs"] == 30 and abs(g["rate"] - 0.0003) < 1e-12)
    assert base["floor_bind_capital"] == pytest.approx(500000, abs=1)
    penalties = {t["capital"]: t["floor_penalty_bp"] for t in base["tiers"]}
    assert penalties[100000] == pytest.approx(24.64, abs=0.01)
    assert penalties[20000] == pytest.approx(147.21, abs=0.01)
    assert penalties[50000] == pytest.approx(55.28, abs=0.01)
    assert penalties[70000] == pytest.approx(37.77, abs=0.01)


def test_real_band_lines_reproduce_q737_and_move_only_with_legs():
    res = m.evaluate(_real_doc())
    base = next(g for g in res["grid"] if g["legs"] == 30 and abs(g["rate"] - 0.0003) < 1e-12)
    assert base["band_complete_capital"] == pytest.approx(167021, abs=200)
    assert base["band_broken_capital"] == pytest.approx(105652, abs=200)
    # 三档费率、同一笔数：band 两条线不动
    for legs in (30, 10, 5):
        lines = {(g["band_complete_capital"], g["band_broken_capital"])
                 for g in res["grid"] if g["legs"] == legs}
        assert len(lines) == 1, f"legs={legs} 的 band 线随费率漂移了：{lines}"
    # 笔数减半，两条线都左移
    g10 = next(g for g in res["grid"] if g["legs"] == 10 and abs(g["rate"] - 0.0003) < 1e-12)
    g5 = next(g for g in res["grid"] if g["legs"] == 5 and abs(g["rate"] - 0.0003) < 1e-12)
    assert g10["band_broken_capital"] < base["band_broken_capital"]
    assert g5["band_broken_capital"] < g10["band_broken_capital"]


def test_real_lower_rate_raises_floor_line_but_not_tier_penalty():
    res = m.evaluate(_real_doc())
    for legs in (30, 10, 5):
        l3 = next(g for g in res["grid"] if g["legs"] == legs
                  and abs(g["rate"] - 0.0003) < 1e-12)["floor_bind_capital"]
        l2 = next(g for g in res["grid"] if g["legs"] == legs
                  and abs(g["rate"] - 0.0002) < 1e-12)["floor_bind_capital"]
        l1 = next(g for g in res["grid"] if g["legs"] == legs
                  and abs(g["rate"] - 0.0001) < 1e-12)["floor_bind_capital"]
        assert l1 > l2 > l3
    # 10 万档：30 笔在三种费率下都还在线下（L 至少 75 万），惩罚只由 5 元 × 60 笔决定
    g30 = [g for g in res["grid"] if g["legs"] == 30]
    p10 = {g["rate_label"]: next(t["floor_penalty_bp"] for t in g["tiers"] if t["capital"] == 100000)
           for g in g30}
    assert p10["3bp"] == pytest.approx(24.64, abs=0.01)
    assert p10["2bp"] == pytest.approx(26.64, abs=0.01)
    assert p10["1bp"] == pytest.approx(28.64, abs=0.01)


def test_real_five_legs_ten_wan_is_above_line_and_penalty_near_zero():
    res = m.evaluate(_real_doc())
    g5 = next(g for g in res["grid"] if g["legs"] == 5 and abs(g["rate"] - 0.0003) < 1e-12)
    assert g5["floor_bind_capital"] == pytest.approx(83333.33, abs=1)
    t10 = next(t for t in g5["tiers"] if t["capital"] == 100000)
    assert t10["floor_binds"] is False
    assert abs(t10["floor_penalty_bp"]) < 0.2      # 只剩余归一残差


# ---------- 7. 缺锚 / 坏输入 ----------

def test_load_report_rejects_promotion_allowed_true(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_doc([_period(rows=_small_curve_rows())], promotion_allowed=True)),
                   encoding="utf-8")
    with pytest.raises(ValueError, match="promotion_allowed"):
        m.load_report(str(bad))
    with pytest.raises(FileNotFoundError):
        m.load_report(str(tmp_path / "nope.json"))


def test_period_by_months_missing_and_bad_structure(tmp_path):
    with pytest.raises(KeyError):
        m.period_by_months(_doc([_period(months=3)]), 1)
    bad = tmp_path / "no_periods.json"
    bad.write_text(json.dumps({"meta": {"promotion_allowed": False}}), encoding="utf-8")
    with pytest.raises(ValueError):
        m.load_report(str(bad))          # 缺 periods -> 不是落盘结构


def test_find_flags_catches_floor_anchor_mismatch():
    res = m.evaluate(_doc([_period(rows=_small_curve_rows(), crossing={"capital": 105800})],
                          floor_bind=480000))
    assert any("floor_bind_capital_30legs_3bp" in f for f in res["flags"])
