"""tests/test_cost_grid_breakeven_check.py — 打平点线性近似的边界（q-342）

钉住三件容易错的事：
1. 成本**恰等于**打平点不算负格（线性口径下净超额正好为 0）；
2. 打平点为负 / 落在网格外时，预测是「全负 / 0 格」这种边界值，不是 0/NaN；
3. cells 缺字段、net_excess 为 NaN 时只跳过该格，不许把整档判成 0。
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bg = _load("cost_grid_breakeven_check_under_test", "research/cost_grid_breakeven_check.py")


def _cells(*triples):
    """(cost_bp, net_excess) → cells 列表；net 传 None 表示缺失。"""
    return [{"turnover_cost_bp": c, "net_excess": n} for c, n in triples]


# ---------------------------------------------------------------- 线性预测边界


def test_cost_equal_to_breakeven_is_not_negative():
    """严格大于：成本恰等于打平点时净超额按定义是 0，不算负格。"""
    cells = _cells((10.0, -0.01), (20.0, 0.0), (30.0, 0.01))
    assert bg.predicted_negatives(cells, 20.0) == 1    # 只有 30 > 20
    assert bg.predicted_negatives(cells, 9.999) == 3   # 10/20/30 都进去了


def test_negative_breakeven_means_every_cell_predicted_negative():
    cells = _cells((0.0, -0.01), (3.0, -0.02), (8.0, -0.03))
    assert bg.predicted_negatives(cells, -5.0) == 3


def test_missing_breakeven_is_unknown_not_zero():
    assert bg.predicted_negatives(_cells((3.0, 0.0)), None) is None
    assert bg.predicted_negatives(_cells((3.0, 0.0)), float("nan")) is None


def test_missing_cells_and_bad_values_are_skipped():
    cells = [{"net_excess": 0.01}, {"turnover_cost_bp": None}, {"turnover_cost_bp": 30.0}]
    assert bg.predicted_negatives(cells, 10.0) == 1     # 只有一格的成本可判
    assert bg.negative_count(cells) == 0                 # 没有可判的负值
    cells = _cells((3.0, float("nan")), (8.0, -0.001), (13.0, None))
    assert bg.negative_count(cells) == 1


def test_zero_is_not_negative():
    assert bg.negative_count(_cells((3.0, 0.0), (8.0, -0.0))) == 0


# ---------------------------------------------------------------- 逐档判读


ROW_SYNTHETIC_OK = {"top_n": 20, "period_months": 3, "breakeven_bp": 15.9,
                    "cells": _cells((3.0, 1.0), (8.0, 0.5), (13.0, 0.1), (18.0, -0.1),
                                    (28.0, -0.5), (33.0, -0.9))}

ROW_SYNTHETIC_BAD = {"top_n": 40, "period_months": 1, "breakeven_bp": 20.0,
                     "cells": _cells((3.0, 1.0), (23.0, 0.2), (28.0, 0.1), (33.0, -0.1))}


def test_check_row_within_tolerance_is_usable():
    out = bg.check_row(ROW_SYNTHETIC_OK)
    assert (out["predicted"], out["actual"], out["diff"]) == (3, 3, 0)
    assert out["verdict"] == "线性近似可用"
    assert out["breakeven_inside_grid"] is True


def test_check_row_points_out_over_prediction():
    """差 2 格在默认容差内；容差收紧到 1 就必须点名——判据是可配置的。"""
    out = bg.check_row(ROW_SYNTHETIC_BAD)
    assert (out["predicted"], out["actual"], out["diff"]) == (3, 1, 2)
    assert out["verdict"] == "线性近似可用"
    out = bg.check_row(ROW_SYNTHETIC_BAD, tol=1)
    assert out["verdict"] == "线性近似不可用（点名）"


def test_check_row_marks_breakeven_outside_grid_as_trivial():
    row = {"top_n": 30, "period_months": 3, "breakeven_bp": 70.9,
           "cells": _cells((3.0, 1.0), (8.0, 0.5))}
    out = bg.check_row(row)
    assert out["breakeven_inside_grid"] is False
    assert out["trivial_zero"] is True and out["actual"] == 0


def test_check_row_without_breakeven_does_not_judge():
    row = {"top_n": 30, "period_months": 1, "breakeven_bp": None, "cells": _cells((3.0, -0.1))}
    out = bg.check_row(row)
    assert out["predicted"] is None and out["diff"] is None
    assert out["verdict"] == "判不了（打平点缺失）"


def test_check_row_without_cells_is_zero_denominator_safe():
    out = bg.check_row({"top_n": 30, "period_months": 1, "breakeven_bp": 10.0, "cells": []})
    assert out["n_cells"] == 0 and out["actual"] == 0
    assert out["cost_range"] is None and out["breakeven_inside_grid"] is None


# ---------------------------------------------------------------- 斜率


def test_effective_slope_is_exact_on_linear_points():
    assert bg.effective_slope([(3.0, 0.06), (13.0, 0.04), (23.0, 0.02)]) == pytest.approx(-0.002)


def test_effective_slope_needs_two_points():
    assert bg.effective_slope([]) is None
    assert bg.effective_slope([(3.0, 0.06)]) is None


def test_unique_cost_points_dedups_labels():
    row = {"cells": _cells((3.0, 0.1), (3.0, 0.1), (8.0, 0.05), (None, 0.9))}
    assert bg.unique_cost_points(row) == [(3.0, 0.1), (8.0, 0.05)]


def test_mechanism_ratio_is_positive_and_uses_abs():
    row = {"turnover_sum": 10.0, "alpha_gross_0bp": 0.05}
    mech = bg.mechanism(row, [(0.0, 0.05), (10.0, 0.03)], -0.002)
    assert mech["theory_slope"] == pytest.approx(-0.001)
    assert mech["ratio"] == pytest.approx(2.0)
    assert mech["eff_turnover"] == pytest.approx(20.0)


# ---------------------------------------------------------------- 真实数据回归


def test_real_grid_n30_monthly_matches_documented_digits():
    """12-07 落盘的真实数字：N=30 月度 9 负格、线性预测 12（差 +3 → 点名）。"""
    data = bg.load_grid()
    rows = {(r["top_n"], r["period_months"]): r for r in data["rows"]}
    out = bg.check_row(rows[(30, 1)])
    assert (out["actual"], out["predicted"], out["diff"]) == (9, 12, 3)
    assert out["verdict"] == "线性近似不可用（点名）"
    out20 = bg.check_row(rows[(20, 3)])
    assert (out20["actual"], out20["predicted"], out20["diff"]) == (21, 21, 0)


def test_main_returns_1_when_any_row_is_pointed_out(capsys):
    assert bg.main([]) == 1
    assert "点名" in capsys.readouterr().out


def test_real_grid_untouched_by_reading():
    """只读：读一遍不许改 json 的 mtime / 内容摘要。"""
    before = bg.GRID_JSON.stat().st_mtime_ns
    data = bg.load_grid()
    assert data["meta"]["promotion_allowed"] is False
    assert bg.GRID_JSON.stat().st_mtime_ns == before
