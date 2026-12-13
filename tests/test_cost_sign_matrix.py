"""q-731 tests：成本符号总表的单位换算、缺键、符号判定、口径标记。

全部离线：用最小 JSON 夹具，不读真实报告、不跑回测。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cost_sign_matrix as m


# ---------- 单位换算 / 基本算术 ----------

def test_round_trip_doubles_per_side():
    assert m.to_round_trip(16.0) == 32.0
    assert m.to_round_trip(13.615) == pytest.approx(27.23)


def test_alpha_at_is_linear_in_cost():
    assert m.alpha_at(16.0, 0.10, 0.001) == pytest.approx(0.084)
    assert m.alpha_at(0.0, 0.10, 0.001) == pytest.approx(0.10)


def test_breakeven_and_degenerate_slope():
    assert m.breakeven_bp(0.067612, 0.002182) == pytest.approx(30.9863, abs=1e-3)
    assert m.breakeven_bp(0.05, 0.0) is None
    assert m.breakeven_bp(0.05, -0.001) is None


def test_classify_zero_tolerance_boundary():
    assert m.classify(1e-6) == "+"
    assert m.classify(-1e-6) == "-"
    assert m.classify(1e-12) == "0"          # 默认容差 1e-9 内判零
    assert m.classify(6e-10, tol=1e-9) == "0"
    assert m.classify(2e-9, tol=1e-9) == "+"


# ---------- 三种来源的解析 + 缺键 ----------

def test_topn_skips_cell_and_row_with_missing_keys():
    doc = {"rows": [
        {"top_n": 30, "period_months": 1, "alpha_gross_0bp": 0.07, "alpha_annual_16bp": 0.03,
         "cells": [{"turnover_cost_bp": 3.0, "net_excess": 0.064},
                   {"turnover_cost_bp": 8.0}]},           # 缺 net_excess 的格被跳过
        {"top_n": 50, "period_months": 1, "alpha_gross_0bp": 0.05,            # 缺锚点 -> 整行跳过
         "cells": [{"turnover_cost_bp": 3.0, "net_excess": 0.044}]},
    ]}
    cells = m.iter_topn(doc)
    assert len(cells) == 1
    assert cells[0].config == "N30/月"
    assert cells[0].k == pytest.approx((0.07 - 0.064) / 3.0)


def test_quarterly_carries_declared_breakeven_and_skips_missing_anchor():
    doc = {"meta": {"top_n": 30}, "periods": [
        {"period": 1, "alpha_gross_0bp": 0.06, "alpha_16bp": 0.03, "breakeven_bp": 20.2,
         "rows": [{"turnover_cost_bp": 8.0, "alpha_net": 0.044, "turnover_sum": 33.42}]},
        {"period": 3, "alpha_gross_0bp": 0.06,                                  # 缺 alpha_16bp
         "rows": [{"turnover_cost_bp": 8.0, "alpha_net": 0.05}]},
    ]}
    cells = m.iter_quarterly(doc)
    assert len(cells) == 1
    assert cells[0].config == "N30/p1"
    assert cells[0].declared_breakeven_bp == 20.2
    assert cells[0].extra["turnover_sum"] == 33.42


def test_cost_grid_falls_back_to_cheapest_cell_for_gross_and_skips_missing():
    doc = {"meta": {"top_n": 30}, "reference": {"excess_annual": 0.074},
          "rows": [
              {"turnover_cost_bp": 8.0, "excess_annual": 0.05, "turnover_annualized": 12.0},
              {"turnover_cost_bp": 13.0, "excess_annual": 0.04},
              {"turnover_cost_bp": 3.0},                       # 缺 excess_annual 被跳过
          ]}
    cells = m.iter_cost_grid(doc)
    assert len(cells) == 1                 # 最便宜格当 gross 后退出矩阵
    assert cells[0].gross == 0.05          # 没有 0 成本格 -> 用最小成本格当 gross
    assert cells[0].declared_alpha16 == 0.074
    assert cells[0].k == pytest.approx((0.05 - 0.04) / 13.0)


# ---------- 汇总与口径标记 ----------

def _mk(cost, net, gross=0.06, declared=0.03, be=None):
    return m.Cell("unit", "N30/月", cost, gross, net, declared, be)


def test_summarize_fits_intercept_and_slope():
    a, b, resid = m.fit_line([_mk(3.0, 0.054), _mk(16.0, 0.030)])
    assert b == pytest.approx(-0.001846, abs=1e-5)          # 每 bp 扣 1.846e-6 的超额
    assert a == pytest.approx(0.054 - 3 * b, abs=1e-9)      # 截距 = 0 成本毛超额
    assert resid == pytest.approx(0.0, abs=1e-9)
    g = m.summarize([_mk(3.0, 0.054), _mk(16.0, 0.030)], "N30/月", "unit")
    assert g.k == pytest.approx(-b)
    assert g.alpha16 == pytest.approx(a + 16 * b, abs=1e-12)
    assert g.sign == "+" and g.sign_counts["+"] == 2


def test_flags_anchor_diff_and_nonlinearity():
    gs = [
        m.summarize([_mk(3.0, 0.054, declared=0.02)], "N30/月", "a"),      # 重算 5.4% vs 自报 2%
        # 三点弯曲：3bp/16bp 线性、33bp 掉得更多 -> 残差大，判 NONLINEAR
        m.summarize([_mk(3.0, 0.054, gross=0.06), _mk(16.0, 0.030, gross=0.06),
                     _mk(33.0, -0.05, gross=0.06)], "N30/月", "c"),
    ]
    flags = m.find_flags(gs)
    assert any(f.startswith("ANCHOR_DIFF a/N30/月") for f in flags)
    assert any(f.startswith("NONLINEAR c/N30/月") for f in flags)


def test_flags_breakeven_diff_against_file_field():
    g = m.summarize([_mk(3.0, 0.054, be=20.2), _mk(8.0, 0.044, be=20.2)], "N30/月", "q")
    flags = m.find_flags([g])
    assert any(f.startswith("BREAKEVEN_DIFF q/N30/月") for f in flags)


# ---------- 真实三份结果的端到端（只读） ----------

def test_real_three_sources_signs_stable_at_16bp():
    root = Path(__file__).resolve().parent.parent
    groups = m.build([str(root / p) for p in m.DEFAULT_PATHS])
    assert len(groups) == 11                      # 8 (N×频率) + cost_grid 1 + quarterly 2
    n30 = [g for g in groups if g.source == "topn" and g.config == "N30/月"][0]
    assert n30.alpha16 == pytest.approx(0.032696, abs=1e-6)
    assert n30.declared16 == pytest.approx(0.032696, abs=1e-9)
    # 每档 30 格在 16bp 后符号一致（同档位内没有正负混排）
    assert all(g.sign_counts["+"] == 0 or g.sign_counts["-"] == 0 for g in groups)
    # 至少发现一处文件自报打平点与逐格重算不一致（quarterly 的 20.2 vs ~31）
    assert any(f.startswith("BREAKEVEN_DIFF quarterly") for f in m.find_flags(groups))
