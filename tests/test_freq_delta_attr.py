"""q-739 tests：月度→季度 16bp 差拆项的恒等式、缺档/缺斜率、口径换算与真实 JSON 端到端。"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import freq_delta_attr as m


def mkrow(n, period, turnover, gross, k, declared_be=None):
    """造一行：net(cost) = gross - k*cost 的精确线性格（3/16/33/48bp）。"""
    cells = [{"turnover_cost_bp": c, "net_excess": gross - k * c} for c in (3.0, 16.0, 33.0, 48.0)]
    return {
        "top_n": n, "period_months": period, "turnover_sum": turnover,
        "turnover_per_year": turnover / 1.42,
        "alpha_gross_0bp": gross, "alpha_annual_16bp": gross - 16 * k,
        "breakeven_bp": declared_be, "cells": cells,
    }


def doc_with(*rows):
    return {"meta": {"window": ["2025-07-01", "2026-12-04"]}, "rows": list(rows)}


# ---------- 1. 斜率/截距复用 q-731 口径 ----------

def test_fit_recovers_slope_and_intercept():
    fits, issues = m.fit_rows(doc_with(mkrow(30, 1, 33.4, 0.0676, 0.002182)))
    assert not issues
    g = fits[(30, 1)]
    assert g.k == pytest.approx(0.002182, rel=1e-6)
    assert g.intercept == pytest.approx(0.0676, rel=1e-6)
    assert g.gross_declared == pytest.approx(g.intercept, abs=1e-9)
    assert g.n_cells == 4
    assert g.breakeven_bp == pytest.approx(g.intercept / g.k, rel=1e-6)


# ---------- 2. 拆项恒等式 ----------

def test_decompose_identity_is_exact():
    f_m = m.fit_rows(doc_with(mkrow(30, 1, 33.4, 0.0676, 0.002182)))[0][(30, 1)]
    f_q = m.fit_rows(doc_with(mkrow(30, 3, 10.4, 0.0659, 0.000540)))[0][(30, 3)]
    p = m.decompose(f_m, f_q)
    assert p.residual_pp == pytest.approx(0.0, abs=1e-12)
    assert p.delta_net_pp == pytest.approx(p.delta_gross_pp + p.cost_term_pp, abs=1e-12)
    # 单位：pp 与 bp 差 100 倍
    assert p.delta_net_bp == pytest.approx(p.delta_net_pp * 100)


# ---------- 3. 成本项符号：季度斜率更低 -> 成本增益 ----------

def test_cost_term_positive_when_quarter_turnover_lower():
    f_m = m.fit_rows(doc_with(mkrow(30, 1, 33.4, 0.0676, 0.002182)))[0][(30, 1)]
    f_q = m.fit_rows(doc_with(mkrow(30, 3, 10.4, 0.0676, 0.000540)))[0][(30, 3)]
    p = m.decompose(f_m, f_q)
    assert p.cost_term_pp > 0
    assert p.cost_term_bp == pytest.approx((0.002182 - 0.000540) * 16 * 10000)


# ---------- 4. 缺档：只有单边不在 pairs 里，但记 issue ----------

def test_missing_pair_is_recorded_not_invented():
    fits, issues = m.fit_rows(doc_with(mkrow(30, 1, 33.4, 0.0676, 0.002182)))
    pairs = m.build_pairs(fits, issues)
    assert pairs == []
    assert any(x.startswith("MISSING_PAIR N30") for x in issues)


# ---------- 5. 斜率缺键：没有可用成本格 -> 记 MISSING_SLOPE，不猜值 ----------

def test_missing_slope_key_recorded():
    row = mkrow(30, 1, 33.4, 0.0676, 0.002182)
    row["cells"] = [{"net_excess": 0.05}, {"slippage_bp": 5}]   # 全缺 turnover_cost_bp
    fits, issues = m.fit_rows(doc_with(row))
    assert (30, 1) not in fits
    assert any(x.startswith("MISSING_SLOPE N30/p1") for x in issues)


def test_missing_anchor_row_recorded():
    row = mkrow(30, 1, 33.4, 0.0676, 0.002182)
    del row["alpha_annual_16bp"]
    fits, issues = m.fit_rows(doc_with(row))
    assert fits == {}
    assert any(x.startswith("MISSING_ANCHOR N30/p1") for x in issues)


# ---------- 6. 换手降的三种口径换算 ----------

def test_transition_cost_value_in_bp_space():
    fits, _ = m.fit_rows(doc_with(
        mkrow(30, 1, 33.0, 0.060, 0.002000),
        mkrow(50, 1, 31.5, 0.065, 0.001800),
    ))
    t = m.transition(fits, 1, 30, 50)
    assert t.delta_turn_pct == pytest.approx((31.5 / 33.0 - 1) * 100)
    # 净超额口径：16bp * Δk，fraction -> bp 乘 1e4
    assert t.cost_value_net_bp == pytest.approx(16 * 0.0002 * 10000)
    # 打平点口径：固定毛超额 0.060，只让 k 变
    assert t.be_cost_bp == pytest.approx(0.060 * (1 / 0.0018 - 1 / 0.0020))
    # 三项相加 = 打平点总变化
    assert t.be_total_bp == pytest.approx(t.be_gross_bp + t.be_cost_bp + t.be_cross_bp, abs=1e-9)


def test_zero_slope_is_recorded_as_invalid():
    fits, issues = m.fit_rows(doc_with(mkrow(30, 1, 33.0, 0.06, 0.0), mkrow(50, 1, 31.0, 0.06, 0.0)))
    assert fits == {}
    assert sum(x.startswith("INVALID_SLOPE") for x in issues) == 2
    assert m.transition(fits, 1, 30, 50) is None


# ---------- 7. 真实 JSON 端到端（只读，不写报告） ----------

def test_real_topn_grid_end_to_end():
    doc = json.loads((ROOT / "reports" / "topn_cost_grid_2026.json").read_text(encoding="utf-8"))
    payload = m.build(doc)
    assert payload["issues"] == []
    assert [p["top_n"] for p in payload["pairs"]] == [20, 30, 40, 50]
    # 成本项四档都在 250~280bp，毛项在 -1490~+280bp 摆动
    cost_terms = [p["cost_term_bp"] for p in payload["pairs"]]
    assert all(250 <= c <= 280 for c in cost_terms), cost_terms
    assert all(abs(p["residual_bp"]) <= 0.01 for p in payload["pairs"])
    n30 = next(p for p in payload["pairs"] if p["top_n"] == 30)
    assert n30["delta_net_bp"] == pytest.approx(245.8, abs=0.5)
    assert n30["cost_term_bp"] == pytest.approx(262.8, abs=0.5)
    # N=50 净差≈0：成本项与毛项几乎抵消
    n50 = next(p for p in payload["pairs"] if p["top_n"] == 50)
    assert abs(n50["delta_net_bp"]) < 5

    claim = payload["claim"]
    assert claim["verdict"] == "monthly_only"
    assert claim["checks"]["monthly"]["be_cost_bp"] == pytest.approx(1.67, abs=0.05)
    assert claim["checks"]["monthly"]["be_ok"] is True
    assert claim["checks"]["quarterly"]["be_ok"] is False

    trans = {(t["period_months"], t["n_lo"]): t for t in payload["transitions"]}
    assert trans[(1, 20)]["delta_turn_pct"] == pytest.approx(-7.9, abs=0.1)
    assert trans[(3, 20)]["delta_turn_pct"] == pytest.approx(-6.9, abs=0.1)
    assert trans[(1, 30)]["delta_turn_pct"] == pytest.approx(-5.0, abs=0.1)


# ---------- 8. CLI：缺档返回 3，不写报告 ----------

def test_cli_returns_3_on_missing_pair(tmp_path):
    p = tmp_path / "one.json"
    p.write_text(json.dumps(doc_with(mkrow(30, 1, 33.4, 0.0676, 0.002182))), encoding="utf-8")
    rc = m.main(["--json", str(p), "--md-out", ""])
    assert rc == 3
