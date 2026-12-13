"""降频相位平均净超额（q-483）的分布统计、相位对齐与落盘对账单测。

真实回测不在这里跑；这里钉住五件事，任何一条坏了报告里的「84 条净超额」就不能读：

1. **分布统计**：均值、分位单调、正占比、空分布不编数、按格 t 只作描述；
2. **相位对齐**：同一月份先在起点间取均值再算统计，缺月不补 0；
3. **判正口径**：正负只看年化符号，显著性只做标注（|t| ≥ 1.96）；
4. **起点日历**：`start < N` 必须与 `holding_period_ab.nav_with_hold(phase=start)` 逐位相同，
   `start ≥ N` 也要真的换手且与 p−N 不同（不是空转）；
5. **落盘对账**：N=20/p=0 的净超额与打平点必须能对上 q-408 / q-569 存下来的数字。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "strategy_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combo_cohort as cc  # noqa: E402
import hold_band as hb  # noqa: E402
from research import phase_month_net as pmn  # noqa: E402
from strategy_lab import holding_period_ab as hpa  # noqa: E402


def _rotating_panel(days: int = 60, codes: tuple[str, ...] = ("A", "B", "C", "D"),
                    price: float = 10.0) -> pd.DataFrame:
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


# ── 1. 分布统计 ─────────────────────────────────────────────────────────────
def test_dist_stats_shape_and_quantiles():
    xs = [-0.10, -0.05, 0.0, 0.05, 0.10]
    d = pmn.dist_stats(xs)
    assert d["n"] == 5
    assert d["mean"] == pytest.approx(0.0, abs=1e-12)
    assert d["p5"] <= d["p25"] <= d["p50"] <= d["p75"] <= d["p95"]
    assert d["p5"] == pytest.approx(-0.09)
    assert d["p95"] == pytest.approx(0.09)
    assert d["frac_positive"] == pytest.approx(0.4)
    assert d["span"] == pytest.approx(0.20)


def test_dist_stats_empty_is_not_zero():
    d = pmn.dist_stats([])
    assert d["n"] == 0
    assert "mean" not in d          # 不填 0：没数据就是没数据


def test_dist_stats_ignores_none():
    d = pmn.dist_stats([0.1, None, 0.2])
    assert d["n"] == 2 and d["mean"] == pytest.approx(0.15)


# ── 2. 相位平均对齐 ─────────────────────────────────────────────────────────
def test_phase_avg_averages_across_starts_per_month():
    pairs = [[("2025-01", 0.10), ("2025-02", -0.02)],
             [("2025-01", 0.30), ("2025-02", 0.00)]]
    s = pmn.phase_avg_stats(pairs)
    assert s["n_months"] == 2
    assert s["mean_monthly"] == pytest.approx(0.095)     # (0.2 + (-0.01)) / 2
    assert s["alpha_annual"] == pytest.approx(1.14)
    assert s["months_with_multiple_phases"] == 2


def test_phase_avg_keeps_single_phase_months():
    """只有部分起点有某个月时，该月按「现有起点均值」计入，不补 0。"""
    pairs = [[("2025-01", 0.10)], [("2025-01", 0.30), ("2025-02", -0.10)]]
    s = pmn.phase_avg_stats(pairs)
    assert s["n_months"] == 2
    assert s["mean_monthly"] == pytest.approx((0.20 - 0.10) / 2)


def test_phase_avg_empty():
    assert pmn.phase_avg_stats([])["n_months"] == 0


# ── 3. 判正口径 ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("annual,t,gt0,sig,label", [
    (0.05, 2.50, True, True, "正（显著）"),
    (0.05, 1.20, True, False, "正（不显著）"),
    (-0.02, -2.10, False, True, "非正（显著）"),
    (-0.02, -0.30, False, False, "非正（不显著）"),
])
def test_judge_positive(annual, t, gt0, sig, label):
    j = pmn.judge_positive({"alpha_annual": annual, "t_stat": t})
    assert j["gt_zero"] is gt0 and j["significant"] is sig and j["label"] == label


def test_judge_positive_without_data():
    j = pmn.judge_positive({})
    assert j["gt_zero"] is None and j["label"] == "无数据"


# ── 4. 起点日历 ─────────────────────────────────────────────────────────────
def test_start_schedule_comes_from_q569_engine():
    """本文件不自写日历：start 语义与 q-569 的 `start_schedule` 完全同一份。"""
    from research import breakeven_phase_robust as bpr
    for n, start, expect in ((10, 7, [0, 7, 17]), (5, 5, [0, 5, 10, 15, 20])):
        assert bpr.start_schedule(21, n, start) == expect


def test_cell_parity_with_holding_period_ab():
    panel = _rotating_panel()
    mkt = hb.Market.from_panel(panel)
    for every in (5, 10):
        for start in range(every):
            ta, tb = [], []
            ca = pmn.bpr.nav_with_start(mkt, top_n=2, every_days=every, start=start,
                                        unit_cost=0.0, turns_out=ta)
            cb = hpa.nav_with_hold(mkt, top_n=2, every_days=every, phase=start,
                                   unit_cost=0.0, turns_out=tb)
            assert len(ca) == len(cb) == len(mkt.dates)
            assert np.max(np.abs(np.asarray(ca) - np.asarray(cb))) < 1e-12
            assert np.max(np.abs(np.asarray(ta) - np.asarray(tb))) < 1e-12


def test_start_beyond_n_is_not_idle():
    panel = _rotating_panel()
    mkt = hb.Market.from_panel(panel)
    ta, tb = [], []
    ca = pmn.bpr.nav_with_start(mkt, top_n=2, every_days=5, start=7,
                                unit_cost=0.0, turns_out=ta)
    cb = pmn.bpr.nav_with_start(mkt, top_n=2, every_days=5, start=2,
                                unit_cost=0.0, turns_out=tb)
    assert len(ca) == len(mkt.dates)
    assert sum(ta) > 0
    assert sum(ta) < sum(tb)      # 首期更长 → 少一次早期调仓


def test_net_cell_costs_are_ordered():
    """同一格：毛 ≥ 13.615bp 后 ≥ 16bp 后（成本越高净超额越差）。"""
    panel = _rotating_panel()
    mkt = hb.Market.from_panel(panel)
    benches = {c: cc.buyhold_nav(panel, top_n=2, mode="buyhold", unit_cost=c)
               for c in (0.0, pmn.BASELINE_COST, pmn.RT_COST)}
    cell = pmn.net_cell(mkt, benches, 2, 5, 2)
    assert cell["gross"] is not None and cell["net16"] is not None and cell["net_rt"] is not None
    assert cell["net16"] <= cell["net_rt"] <= cell["gross"]
    assert cell["turnover_sum"] > 0


def test_net_cell_has_all_three_cost_pairs():
    panel = _rotating_panel()
    mkt = hb.Market.from_panel(panel)
    benches = {c: cc.buyhold_nav(panel, top_n=2, mode="buyhold", unit_cost=c)
               for c in (0.0, pmn.BASELINE_COST, pmn.RT_COST)}
    cell = pmn.net_cell(mkt, benches, 2, 10, 0)
    assert set(cell["_pairs"]) == {0, 16, "rt"}
    for pairs in cell["_pairs"].values():
        assert all(isinstance(k, str) and len(k) == 7 for k, _ in pairs)


# ── 5. 落盘对账 ─────────────────────────────────────────────────────────────
def test_gate_reference_books_accepts_anchored_cell():
    """把锚点值当格子塞进对账器，三项都必须判通过（钉住读盘路径）。"""
    if not pmn.HPA_JSON.exists() or not pmn.BPR_JSON.exists():
        pytest.skip("缺 q-408 / q-569 落盘")
    h = json.loads(pmn.HPA_JSON.read_text(encoding="utf-8"))
    row = next(r for r in h["grid"]["reference"] if int(r["every_days"]) == 20)
    b = json.loads(pmn.BPR_JSON.read_text(encoding="utf-8"))
    tier = next(t for t in b["matrices"]["reference"]["by_tier"]
                if int(t["every_days"]) == 20)
    fake = {"_cells_all": [{"start": 0, "net16": row["alpha_16bp"],
                            "net_rt": row["alpha_rt"], "be_bp": tier["be_bp"]["0"]}]}
    out = pmn.gate_reference_books("reference", fake)
    assert [g["ok"] for g in out] == [True, True, True]


def test_gate_reference_books_rejects_off_by_bp():
    if not pmn.HPA_JSON.exists() or not pmn.BPR_JSON.exists():
        pytest.skip("缺 q-408 / q-569 落盘")
    fake = {"_cells_all": [{"start": 0, "net16": 0.0, "net_rt": 0.0, "be_bp": -34.0}]}
    out = pmn.gate_reference_books("reference", fake)
    assert all(g["ok"] is False for g in out)


def test_reconcile_rows_match_delta():
    if not pmn.HPA_JSON.exists():
        pytest.skip("缺 holding_period_ab_2026.json")
    h = json.loads(pmn.HPA_JSON.read_text(encoding="utf-8"))
    blocks = [{"every_days": int(r["every_days"]),
               "phase_avg_16bp": {"alpha_annual": r["phase_avg_alpha16"],
                                  "t_stat": r["phase_avg_t16"]}}
              for r in h["sweep"]["reference"]]
    rows = pmn.reconcile_with_q408({"reference": {"blocks": blocks}, "under_test": {"blocks": []}})
    assert rows and all(r["window_key"] == "reference" for r in rows)
    for r in rows:
        assert r["delta"] == pytest.approx(r["pa16_mine"] - r["pa16_q408"], abs=1e-9)
        assert r["delta"] == pytest.approx(0.0, abs=1e-9)


def test_json_windows_matrix_keeps_all_84_cells():
    """落盘矩阵仍是 4 档 × 21 起点、值不变；同一格不会在 JSON 里重复存两份。"""
    cells = []
    for n in pmn.TIERS:
        for p in range(pmn.STARTS):
            cells.append({"every_days": n, "start": p, "net16": 0.01 * p,
                          "net_rt": 0.02 * p, "gross": 0.03 * p, "turnover_sum": 1.0,
                          "be_bp": 2.0, "t16": 0.1, "t_rt": 0.2})
    win = {"blocks": [{"every_days": n} for n in pmn.TIERS],
           "pooled": {"net16": {"n": 84}}, "cells": cells}
    out = pmn.json_windows({"reference": win})
    w = out["reference"]
    assert w["tiers"] == list(pmn.TIERS)
    assert len(w["matrix_net16"]) == 4 and all(len(row) == 21 for row in w["matrix_net16"])
    assert sum(len(row) for row in w["matrix_net16"]) == 84
    assert w["matrix_net16"][0][3] == 0.03
    assert w["matrix_net16"][0][0] == 0.0
    assert "cells" not in w                      # 84 格不重复存第二份


def test_matrix_has_21_columns():
    win = {"cells": [{"every_days": 5, "start": p, "net16": 0.01 * p} for p in range(21)],
           "blocks": [{"every_days": 5, "net16": {"span": 0.2}}]}
    out = pmn._matrix(win, "net16")
    assert out[0].count("|") == 24          # 23 列（1 档位 + 21 起点 + 1 极差）
    assert len(out[0].split("|")) == 25
    assert len(out[2].split("|")) == 25
