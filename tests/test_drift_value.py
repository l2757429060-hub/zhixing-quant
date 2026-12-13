"""tests/test_drift_value.py — 漂移因子成本折算的口径守卫（q-251）。

守五件事：① Σ|Δw| → bp 的乘子与折年换算（单位、轮、年、pp 四列自洽）；
② 三条守门：换手同源、贡献可加（含 4 位小数舍入余量）、打平点同乘子；
③ 独立窗只做同份额外推，不外插成「实测」；④ 噪声尺度按 |alpha|/|t| 反推 se，
不能把 pp 与分数混着除；⑤ 报告必须带 promotion_allowed=false。
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("drift_value_under_test",
                                               ROOT / "research" / "drift_value.py")
dv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dv)


def test_convert_units_is_self_consistent():
    c = dv.convert_units(5.0, 18, 1.426, 13.615)
    assert c["bp_window"] == pytest.approx(68.075)
    assert c["bp_per_rebalance"] == pytest.approx(68.075 / 18)
    assert c["bp_per_year"] == pytest.approx(68.075 / 1.426)
    assert c["pp_per_year"] == pytest.approx(c["bp_per_year"] / 10000.0)
    # 单位成本翻倍 = bp 翻倍（乘子是线性的）
    assert dv.convert_units(5.0, 18, 1.426, 27.23)["bp_per_year"] == pytest.approx(
        c["bp_per_year"] * 2, rel=1e-12)
    with pytest.raises(ValueError):
        dv.convert_units(5.0, 0, 1.0, 13.615)


def _load() -> tuple[dict, dict, dict, dict]:
    return (json.loads(dv.DRIFT_JSON.read_text(encoding="utf-8")),
            json.loads(dv.ALPHA_JSON.read_text(encoding="utf-8")),
            json.loads(dv.TURNOVER_JSON.read_text(encoding="utf-8")),
            json.loads(dv.INDEP_JSON.read_text(encoding="utf-8")))


def test_gates_pass_on_real_inputs():
    drift, alpha, _turnover, indep = _load()
    g = dv.gates(drift, alpha, indep)
    assert g["ok"] is True, g
    assert g["breakeven_recomputed_bp"] == pytest.approx(25.8, abs=0.2)


def test_gates_block_on_any_mismatch():
    drift, alpha, _turnover, indep = _load()
    bad_turn = json.loads(json.dumps(drift))
    bad_turn["reconcile"]["turn_sum"] = 34.5
    assert dv.gates(bad_turn, alpha, indep)["checks"]["turnover_same_source"] is False
    bad_contrib = json.loads(json.dumps(drift))
    bad_contrib["score_drift_total"] = 99.0
    assert dv.gates(bad_contrib, alpha, indep)["checks"]["contributions_add_up"] is False
    bad_alpha = json.loads(json.dumps(alpha))
    bad_alpha["cost"]["turnover_sum"] = 40.0
    assert dv.gates(drift, bad_alpha, indep)["checks"]["turnover_same_source"] is False


def test_build_uses_top_factor_and_scales_share():
    drift, alpha, turnover, indep = _load()
    v = dv.build(drift, alpha, turnover, indep)
    top = max(drift["factors"], key=lambda f: float(f["contribution"]))
    assert v["top_factor"] == top["factor"]
    assert v["top_units"] == pytest.approx(float(top["contribution"]))
    assert v["share_of_turnover"] == pytest.approx(v["top_units"] / 33.4192, rel=1e-4)
    assert v["periods"] == 18
    # 独立窗只按同份额外推：units = share × 21.1192，不是把 5.52 原样搬过去
    assert v["independent_scaled"]["units"] == pytest.approx(
        v["top_units"] / 33.4192 * 21.1192, rel=1e-4)
    assert v["spread"]["bp_per_year_min"] <= v["spread"]["bp_per_year_max"]


def test_noise_ratio_is_scale_free():
    drift, alpha, turnover, indep = _load()
    v = dv.build(drift, alpha, turnover, indep)
    n = v["noise"]
    # 0.53pp/年 对 10.6pp 的 se ≈ 0.05 个标准误；不能出现 0.00（pp 与分数混除）
    assert 0.02 < n["ref_saving_in_se"] < 0.15
    assert 0.02 < n["indep_saving_in_se"] < 0.20
    # t 加这点钱几乎不动
    assert abs(n["ref_t_if_added"] - n["ref_t_now"]) < 0.1
    assert abs(n["indep_t_if_added"] - n["indep_t_now"]) < 0.2


def test_joint_relation_adds_up():
    """单压因子的 pp/年 必须等于「Σ|Δw|×乘子/年」，两条路径不能各算一份。"""
    drift, alpha, turnover, indep = _load()
    v = dv.build(drift, alpha, turnover, indep)
    assert v["reference"]["13.615"]["pp_per_year"] == pytest.approx(
        v["reference_from_per_year"]["pp_per_year"], abs=1e-9)


def test_run_and_render():
    payload = dv.run()
    assert payload["gates_ok"] is True
    md = dv.render(payload)
    assert "promotion_allowed=false" in md
    assert "折算表" in md and "守门" in md
    assert "27.2bp/轮买卖" in md
    assert "算术上限" in md
    assert payload["meta"]["promotion_allowed"] is False
    assert math.isfinite(payload["value"]["reference"]["13.615"]["bp_per_year"])
