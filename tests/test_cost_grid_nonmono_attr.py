"""q-861 top-N 打平点非单调归因：形状判定、对称分解、主导判词。

覆盖验收要求：单测用**合成数组**覆盖单调升 / 单调降 / 单峰三种形状；
分解为代数恒等（三项之和 = ΔBE，残差 1e-9）；三种主导判词各能命中；
成本口径平移不改变排序；端到端 rc（真 dump=0、坏 dump=2）。
"""
from __future__ import annotations

import importlib.util
import json

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "cost_grid_nonmono_attr.py"
REAL_DUMP = ROOT / "reports" / "topn_cost_grid_2026.json"


def _load():
    spec = importlib.util.spec_from_file_location("cost_grid_nonmono_attr_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


cg = _load()


# ---------------------------------------------------------------- 形状判定

@pytest.mark.parametrize("values,expect", [
    ([20.0, 30.0, 40.0, 50.0], "单调升"),
    ([50.0, 40.0, 30.0, 20.0], "单调降"),
    ([20.0, 45.0, 30.0, 25.0], "单峰"),
    ([50.0, 20.0, 32.0, 41.0], "单谷"),
    ([10.0, 30.0, 10.0, 40.0], "多段"),
    ([30.0, 30.0, 30.0], "持平"),
])
def test_classify_shape(values, expect):
    assert cg.classify_shape(values) == expect


def test_classify_shape_flat_then_rise():
    # 持平段不产生方向，也不该被算成掉头
    assert cg.classify_shape([10.0, 10.0, 20.0, 30.0]) == "单调升"
    assert cg.classify_shape([10.0, 20.0, 20.0, 10.0]) == "单峰"


def test_classify_shape_tolerance_and_errors():
    # 1e-12 的差在 tol=1e-9 下视为持平，序列 10 → 10 → 9 是单调降
    assert cg.classify_shape([10.0, 10.0 + 1e-12, 9.0], tol=1e-9) == "单调降"
    assert cg.classify_shape([10.0, 11.0, 10.0 + 1e-12], tol=1e-9) == "单峰"
    with pytest.raises(cg.InputError):
        cg.classify_shape([10.0])


# ---------------------------------------------------------------- 打平点与还原

def _row(n, period, turnover, net16, gross0=None, be=None, be0=None):
    """合成一行 dump：net16 与 turnover 决定 be；be 默认按定义算。"""
    gross = net16 + turnover * cg.REF_COST_BP * 1e-4
    if be is None:
        be = gross * 1e4 / turnover
    if gross0 is None:
        gross0 = gross
    if be0 is None:
        be0 = gross0 * 1e4 / turnover
    return {
        "top_n": n, "period_months": period, "turnover_sum": turnover,
        "alpha_annual_16bp": net16, "alpha_gross_0bp": gross0,
        "breakeven_bp": be, "breakeven_zero_cost_bp": be0,
        "t_stat_16bp": 0.5, "negative_cells": 0, "n_cells": 30,
    }


def test_breakeven_identity():
    row = _row(20, 1, 34.4663, 0.12122)
    assert cg.breakeven_ap(row) == pytest.approx(51.17, abs=0.01)
    assert cg.gross_from_net16(row) == pytest.approx(0.176366, abs=1e-6)
    assert cg.turnover_cost_bp(16.0, 34.4663) == pytest.approx(551.4608, abs=1e-3)


def test_breakeven_rejects_nonpositive_turnover():
    with pytest.raises(cg.InputError):
        cg.breakeven_bp(0.1, 0.0)
    with pytest.raises(cg.InputError):
        cg.breakeven_bp(0.1, -3.0)


def test_standard_error_from_t():
    row = _row(20, 1, 34.4663, 0.12122)
    # SE = |alpha / t| / T * 1e4
    assert cg.be_standard_error(row) == pytest.approx(0.12122 / 0.5 * 1e4 / 34.4663, rel=1e-9)
    row_zero = dict(row, t_stat_16bp=0.0)
    assert cg.be_standard_error(row_zero) is None
    row_missing = {k: v for k, v in row.items() if k != "t_stat_16bp"}
    assert cg.be_standard_error(row_missing) is None


# ---------------------------------------------------------------- 对称分解

@pytest.mark.parametrize("gi,ti,gj,tj", [
    (0.17, 34.0, 0.08, 33.0),
    (0.08, 33.0, 0.13, 32.0),
    (0.01, 10.5, 0.07, 10.4),
    (0.12, 9.8, 0.09, 9.8),      # 换手不变
    (0.10, 30.0, 0.10, 25.0),    # 毛超额不变
])
def test_decompose_is_exact(gi, ti, gj, tj):
    out = cg.decompose_pair(gi, ti, gj, tj)
    assert out["residual"] == pytest.approx(0.0, abs=cg.DECOMP_TOL)
    assert out["gross_part"] + out["turnover_part"] + out["cost_part"] == pytest.approx(
        out["d_be"], abs=cg.DECOMP_TOL)
    assert out["d_be"] == pytest.approx(cg.breakeven_bp(gj, tj) - cg.breakeven_bp(gi, ti), abs=1e-9)


def test_decompose_single_factor_cases():
    same_turn = cg.decompose_pair(0.17, 30.0, 0.08, 30.0)
    assert same_turn["turnover_part"] == pytest.approx(0.0, abs=1e-9)
    assert same_turn["gross_part"] == pytest.approx(same_turn["d_be"], abs=1e-9)

    same_gross = cg.decompose_pair(0.10, 34.0, 0.10, 25.0)
    assert same_gross["gross_part"] == pytest.approx(0.0, abs=1e-9)
    assert same_gross["turnover_part"] == pytest.approx(same_gross["d_be"], abs=1e-9)
    assert same_gross["turnover_part"] > 0  # 换手降 → 打平点推远


def test_decompose_rejects_nonuniform_cost():
    # 成本项在 BE=G/T 里恒为 0，混口径只会得到互相抵消的假数，直接判不可归因
    with pytest.raises(cg.InputError):
        cg.decompose_pair(0.10, 30.0, 0.10, 30.0, c_i=16.0, c_j=30.0)


def test_decompose_rejects_bad_turnover():
    with pytest.raises(cg.InputError):
        cg.decompose_pair(0.1, 0.0, 0.1, 30.0)


# ---------------------------------------------------------------- 主导判词

def _step(d_be, gross, turn, cost=0.0):
    return {"d_be": d_be, "gross_part": gross, "turnover_part": turn, "cost_part": cost}


def test_dominance_gross():
    steps = [_step(-26.1, -26.0, 0.7), _step(5.9, 5.6, 0.4), _step(9.4, 9.0, 0.4)]
    out = cg.decide_dominance(steps)
    assert out["verdict"] == "毛超额波动主导"
    assert out["key"] == "gross"
    assert out["share"]["gross"] > 0.9


def test_dominance_turnover():
    steps = [_step(6.0, 0.2, 5.8), _step(7.5, 0.3, 7.2), _step(4.0, 0.1, 3.9)]
    out = cg.decide_dominance(steps)
    assert out["verdict"] == "换手主导"
    assert out["key"] == "turnover"


def test_dominance_cost():
    steps = [_step(14.0, 0.0, 0.0, 14.0), _step(16.0, 0.1, 0.2, 15.7)]
    out = cg.decide_dominance(steps)
    assert out["verdict"] == "成本主导"
    assert out["key"] == "cost"


def test_dominance_rejects_empty_or_zero():
    with pytest.raises(cg.InputError):
        cg.decide_dominance([])
    with pytest.raises(cg.InputError):
        cg.decide_dominance([_step(0.0, 0.0, 0.0)])


def test_dominance_shares_sum_to_one():
    out = cg.decide_dominance([_step(-26.1, -26.0, 0.7)])
    assert sum(out["share"].values()) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------- 成本口径

def test_cost_level_shift_is_zero_and_order_invariant():
    rows = [_row(20, 1, 34.4663, 0.12122), _row(30, 1, 33.4192, 0.03270),
            _row(40, 1, 32.3795, 0.05100), _row(50, 1, 31.7495, 0.07980)]
    out = cg.cost_level_shift(rows)
    assert out["max_abs_shift_bp"] == pytest.approx(0.0, abs=1e-6)
    assert out["order_invariant"] is True


def test_cost_level_shift_detects_ordering_dependence():
    # 造一对「成本一变就换序」的输入：换手差异大、毛超额很薄
    rows = [_row(20, 1, 60.0, 0.002), _row(30, 1, 12.0, 0.001)]
    out = cg.cost_level_shift(rows)
    # 线性成本下 BE = G/T 与成本无关，所以仍然是 0 偏移；这条钉住解析结论
    assert out["max_abs_shift_bp"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- 路径摆动

def test_half_swing_and_seg_breakdown():
    row = _row(20, 1, 34.4663, 0.12122)
    row["seg_front"] = {"months": 8, "alpha_annual": -0.088067, "turnover": 16.911,
                        "max_dd": -0.0764}
    row["seg_back"] = {"months": 9, "alpha_annual": 0.307252, "turnover": 17.555,
                       "max_dd": -0.2997}
    assert cg.half_swing_bp(row) == pytest.approx(
        (0.307252 + 0.088067) * 1e4 / 34.4663, rel=1e-6)
    seg = cg.seg_breakdown(row)
    assert seg["front_bp"] == pytest.approx(16 + -0.088067 * 1e4 / (16.911 * 12 / 8), abs=0.02)
    assert seg["range_bp"] == pytest.approx(abs(seg["back_bp"] - seg["front_bp"]), abs=0.02)


def test_half_swing_missing_segment():
    assert cg.half_swing_bp(_row(20, 1, 34.0, 0.1)) is None
    assert cg.seg_breakdown(_row(20, 1, 34.0, 0.1)) is None


# ---------------------------------------------------------------- 端到端

def _write_dump(tmp_path, rows, run_at="2026-12-07T02:57:27+08:00"):
    data = {
        "meta": {"run_at": run_at, "command": "research/topn_cost_grid.py",
                 "window": ["2025-07-01", "2026-12-04"], "top_ns": [20, 30, 40, 50],
                 "periods": [1, 3], "n_codes": 300, "cost_cells": 30,
                 "cost_grid": {}, "reference_cost_bp": [16.0, 13.615, 27.2],
                 "promotion_allowed": False, "limitations": []},
        "anchors": {"checks": [], "ok": True},
        "rows": rows,
        "conclusion": [],
    }
    path = tmp_path / "dump.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_anchor_mismatch_raises(tmp_path):
    rows = [_row(20, 1, 34.4663, 0.12122, be=40.0), _row(30, 1, 33.4192, 0.0327, be=20.0)]
    dump = cg._load_dump(_write_dump(tmp_path, rows))
    with pytest.raises(cg.InputError):
        cg.build_analysis(dump)


def test_build_analysis_synthetic_verdict_and_shapes(tmp_path):
    # 合成四档：毛超额波动主导、打平点单谷、换手单调降
    rows = [
        _row(20, 1, 34.5, 0.160),   # 毛超额最高
        _row(30, 1, 33.4, 0.030),   # 掉下来
        _row(40, 1, 32.4, 0.055),   # 回升
        _row(50, 1, 31.8, 0.090),
    ]
    res = cg.build_analysis(cg._load_dump(_write_dump(tmp_path, rows)))
    assert res["verdict"] == "毛超额波动主导"
    assert res["shape"]["月度"] == "单谷"
    assert res["turnover_shape"]["月度"] == "单调降"
    assert res["anchor"]["ok"] is True
    assert all(abs(s["residual"]) < cg.DECOMP_TOL for s in res["steps"])
    assert res["cost_level"]["max_abs_shift_bp"] == pytest.approx(0.0, abs=1e-6)


def test_build_analysis_rejects_bad_rows(tmp_path):
    rows = [{"top_n": 20, "period_months": 1}]
    with pytest.raises(cg.InputError):
        cg.build_analysis(cg._load_dump(_write_dump(tmp_path, rows)))


def test_cli_rc_bad_dump(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert cg.main(["--dump", str(bad), "--no-report"]) == 2


def test_cli_rc_missing_dump(tmp_path):
    assert cg.main(["--dump", str(tmp_path / "nope.json"), "--no-report"]) == 2


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-150 落盘不存在")
def test_real_dump_end_to_end():
    res = cg.build_analysis(cg._load_dump(REAL_DUMP))
    assert res["anchor"]["ok"] is True
    assert res["verdict"] in cg.DOMINANCE.values()
    assert res["verdict"] == "毛超额波动主导"
    assert res["shape"]["月度"] == "单谷"
    assert res["shape"]["季度"] == "单峰"
    assert res["cost_level"]["max_abs_shift_bp"] == pytest.approx(0.0, abs=1e-6)
    assert len(res["steps"]) == 6
    # 月度 N=20→30 的分解与报告里写的数字一致（毛超额按 G=net+16bp·T 还原）
    assert res["steps"][0]["d_be"] == pytest.approx(-25.39, abs=0.01)
    assert res["steps"][0]["gross_part"] == pytest.approx(-26.58, abs=0.01)
    assert res["steps"][0]["turnover_part"] == pytest.approx(1.19, abs=0.01)
    assert res["steps"][0]["gross_part"] + res["steps"][0]["turnover_part"] == pytest.approx(
        res["steps"][0]["d_be"], abs=0.01)


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-150 落盘不存在")
def test_cli_self_check_real_dump():
    assert cg.main(["--dump", str(REAL_DUMP), "--self-check"]) == 0
