"""q-765 双账口径对齐脚本的单测（纯标准库 + pytest）。

覆盖验收要求的六类：
1. 缺档位跳过（cost_grid 无季度）
2. 单文件退化（只有一边可读）
3. 差异归因三分支（成本计提基数 / 净值口径 / UNRESOLVED）
4. 真实文件端到端（3.56pp、13.91%、打平点 0.3bp）
5. 退出码 0/1/2
6. 缺文件 / 坏 JSON / meta 不可比
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "cost_book_caliber.py"


def _load():
    spec = importlib.util.spec_from_file_location("cost_book_caliber", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cost_book_caliber"] = mod
    spec.loader.exec_module(mod)
    return mod


cal = _load()


def grid_doc(excess0=0.0968, slope=0.002486, buyhold0=0.0613, turnover=12.01,
             be=26.1, window=("2025-07-01", "2026-12-04"), n_codes=300, top_n=30):
    """造一份 cost_grid 形状的 doc：3bp 基线 + 10 个成本档，excess 严格线性。"""
    costs = [3.0, 8.0, 13.0, 18.0, 23.0, 28.0, 33.0, 38.0, 43.0, 48.0]
    rows = []
    for c in costs:
        y = excess0 - slope * (c - 3.0) if c > 3 else excess0
        bh = buyhold0 - slope * (c - 3.0) if c > 3 else buyhold0
        rows.append({"slippage_bp": 0, "stamp_duty_bp": 0, "impact_bp": 0,
                     "turnover_cost_bp": c, "annual_net": y, "annual_gross": y,
                     "turnover_annualized": turnover, "cost_drag": 0.0,
                     "bench_annual": 0.0533, "excess_annual": y, "buyhold_excess": bh})
    return {"meta": {"run_at": "2026-12-06T17:58:06+08:00", "window": list(window),
                     "top_n": top_n, "n_codes": n_codes}, "rows": rows,
            "boundaries": [{"stamp_duty_bp": 0, "impact_bp": 0,
                            "buyhold_excess_zero_cost_bp": be}]}


def topn_doc(gross=0.0676, slope=0.002182, turnover=23.429, be=25.8, be0=20.2,
             window=("2025-07-01", "2026-12-04"), n_codes=300, periods=(1, 3),
             cell_costs=(3.0, 8.0, 13.0, 48.0)):
    rows = []
    for pm, g, k, t, b in ((1, gross, slope, turnover, be), (3, gross, slope, turnover, be)):
        if pm not in periods:
            continue
        cells = [{"turnover_cost_bp": c, "net_excess": g - k * c} for c in cell_costs]
        rows.append({"top_n": 30, "period_months": pm, "rebalances_per_year": 12.0,
                     "turnover_sum": 33.4, "turnover_per_year": t,
                     "alpha_gross_0bp": g, "cells": cells,
                     "breakeven_bp": b, "breakeven_zero_cost_bp": be0})
    return {"meta": {"run_at": "2026-12-07T02:57:27+08:00", "window": list(window),
                     "top_ns": [20, 30, 40, 50], "n_codes": n_codes}, "rows": rows}


def run(tmp_path, grid=None, topn=None, extra=(), name="t"):
    g = tmp_path / f"{name}_grid.json"
    t = tmp_path / f"{name}_topn.json"
    if grid is not None:
        g.write_text(json.dumps(grid, ensure_ascii=False), encoding="utf-8")
    if topn is not None:
        t.write_text(json.dumps(topn, ensure_ascii=False), encoding="utf-8")
    argv = ["prog", "--grid", str(g), "--topn", str(t), *extra]
    return cal.main(argv)


def test_missing_quarter_slot_is_skipped(tmp_path, capsys):
    """cost_grid 只有月度 → 季度档必须 SKIP 而不是补零或报错。"""
    rc = run(tmp_path, grid_doc(), topn_doc())
    out = capsys.readouterr().out
    assert rc == 0
    assert "SKIP cost_grid N30/3月" in out
    assert "N30/3月" in out and "70.9" not in out.split("SKIP")[0]  # topn 季档仍在表里
    assert out.count("cost_grid       N30/1月") == 1


def test_single_file_degrades_without_attribution(tmp_path, capsys):
    rc = run(tmp_path, grid=grid_doc(), topn=None)
    out = capsys.readouterr().out
    assert rc == 0
    assert "DEGRADED 单文件模式" in out
    assert "差异归因" not in out
    assert "SKIP topn_cost_grid" in out


def test_cost_base_branch_explains_gap(tmp_path, capsys):
    """topn 有真 0 成本格而 cost_grid 最低只有 3bp：差必须归到成本计提基数。"""
    g = grid_doc(excess0=0.0960, slope=0.002486, buyhold0=0.0960)  # buyhold==oos → nav=0
    t = topn_doc(gross=0.0600, slope=0.002182,
                 cell_costs=(0.0, 3.0, 8.0, 13.0, 48.0))
    rc = run(tmp_path, g, t)
    out = capsys.readouterr().out
    assert rc == 0
    assert "[COST_BASE｜EXPLAINS] +0.746pp" in out
    assert "[NAV_CALIBER｜REJECT]" in out
    assert "[TURNOVER_BOOK/gross｜NOT_APPLICABLE]" in out


def test_nav_caliber_branch_explains_gap(tmp_path, capsys):
    """同 0 成本超额（gap=0），但 buyhold 低 → 归因必须是净值口径，残差要显式 UNRESOLVED。"""
    g = grid_doc(excess0=0.0676, slope=0.002486, buyhold0=0.0476)
    t = topn_doc(gross=0.0676)
    rc = run(tmp_path, g, t)
    out = capsys.readouterr().out
    assert rc == 0
    assert "[NAV_CALIBER｜EXPLAINS]" in out
    assert "UNRESOLVED_COUNT 1" in out


def test_unresolved_written_with_value(tmp_path, capsys):
    """gap 3.75pp、nav 只解释 2.75pp → 剩下的 1pp 必须写 UNRESOLVED 并带数字。"""
    g = grid_doc(excess0=0.0900, slope=0.002486, buyhold0=0.06254)
    t = topn_doc(gross=0.0600)
    rc = run(tmp_path, g, t)
    out = capsys.readouterr().out
    assert rc == 0
    assert "[UNRESOLVED/gross｜UNRESOLVED] +1.000pp" in out
    assert "UNRESOLVED_COUNT 1" in out


def test_meta_mismatch_returns_1(tmp_path, capsys):
    rc = run(tmp_path, grid_doc(window=("2025-07-01", "2026-12-04")),
             topn_doc(window=("2025-01-01", "2025-12-04")))
    out = capsys.readouterr().out
    assert rc == 1
    assert "ALIGN_FAIL" in out and "WINDOW_MISMATCH" in out


def test_missing_file_and_bad_json_return_2(tmp_path, capsys):
    rc = run(tmp_path, grid=None, topn=None)
    assert rc == 2
    assert "ERROR" in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rc2 = cal.main(["prog", "--grid", str(bad), "--topn", str(bad)])
    assert rc2 == 2


def test_expect_mismatch_returns_1(tmp_path, capsys):
    rc = run(tmp_path, grid_doc(), topn_doc(), extra=("--expect-gap", "9.99"))
    out = capsys.readouterr().out
    assert rc == 1
    assert "GAP_MISMATCH" in out


def test_real_files_end_to_end(capsys):
    """真文件端到端：3.556pp / 13.91% / 打平点 0.3bp，且 gross 与 q-746 的 10.317% 逐位一致。"""
    rc = cal.main(["prog", "--expect-gap", "3.556", "--expect-kdiff", "13.91", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert len(doc["slots"]) == 3                       # cg 月 + topn 月 + topn 季
    assert doc["degraded"] is False
    attr = doc["attr"]
    assert abs(attr["gap_pp"] * 100 - 3.556) < 0.01
    assert abs(attr["k_rel_pct"] - 13.91) < 0.01
    assert abs(attr["be_delta_bp"] - 0.3) < 0.05
    cg = [s for s in doc["slots"] if s["file"] == "cost_grid"][0]
    assert abs(cg["gross_0"] * 100 - 10.317) < 0.005     # q-746 的截距
    assert abs(cg["k_fit"] * 100 - 0.2486) < 0.0005
    assert abs(cg["buyhold_0"] * 100 - 6.135) < 0.005
    tn = [s for s in doc["slots"] if s["file"] == "topn_cost_grid" and s["period_months"] == 1][0]
    assert abs(tn["k_fit"] * 100 - 0.2182) < 0.0005
