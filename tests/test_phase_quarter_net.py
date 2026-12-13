"""季度相位平均（q-648）的日历、同相减、落盘对账与缺数据口径单测。

真实回测不在这里跑；这里钉住六件事，任何一条坏了报告里的「21 格 + 同相差」就不能读：

1. **网格完整性**：21 个起点、每个日历含首日、间隔 60、不越界；
2. **相位平移**：p+1 的日历必须是 p 的日历整体右移一天（不是另一张网格）；
3. **去重交易日**：窗口恰为 N 整数倍且起点跨过 N 时，p 与 p+N 同构，有效路径数要打折；
4. **参照窗口径**：两窗与 q-483 同源（`quarterly_window_2024` 常量），月度对照 N=20；
5. **同相减**：缺月丢弃不补 0，Δ 逐月为差，相位平均 Δ = 先按月平均再年化；
6. **缺数据 rc**：没有通过因子时 `main` 返回 2，不许静默出空报告。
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

from research import phase_quarter_net as pqn  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402


def _rotating_panel(days: int = 200, codes: tuple[str, ...] = ("A", "B", "C", "D"),
                    price: float = 10.0) -> pd.DataFrame:
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


def _cell(start: int, net16: float, pairs: list[tuple[str, float]], turn: float = 1.0) -> dict:
    return {"start": start, "net16": net16, "net_rt": net16 - 0.01,
            "turnover_sum": turn, "_pairs": {16: pairs, "rt": pairs}}


# ── 1. 网格完整性 ───────────────────────────────────────────────────────────
def test_schedules_cover_21_starts_with_quarter_spacing():
    s = pqn.schedules(349, pqn.QUARTER_DAYS, pqn.STARTS)
    assert len(s) == pqn.STARTS
    for p, days in enumerate(s):
        assert days[0] == 0
        assert all(0 <= d < 349 for d in days)
        assert days == sorted(set(days))
        tail = days[1:]
        assert all(b - a == pqn.QUARTER_DAYS for a, b in zip(tail, tail[1:]))
        # 首期长度 = p（p=0 时退化为等距网格）
        if p:
            assert tail[0] == p


def test_rebalance_counts_shrink_as_start_moves_forward():
    counts = pqn.rebalance_counts(349, pqn.QUARTER_DAYS, 6)
    # p=0 → 0/60/120/180/240/300（6 次）；p=5 → 0/5/65/125/…（同样 6 次但首期更长）
    assert counts[0] == 6
    assert all(c >= 5 for c in counts)


# ── 2. 相位平移 ─────────────────────────────────────────────────────────────
def test_phase_shift_is_right_shifted_calendar():
    a = pqn.bpr.start_schedule(349, pqn.QUARTER_DAYS, 0)
    b = pqn.bpr.start_schedule(349, pqn.QUARTER_DAYS, 1)
    assert b[0] == a[0] == 0                  # 首日建仓两边都在
    assert list(np.asarray(b[1:]) - 1) == [0] + a[1:]   # 之后整体右移一天


# ── 3. 去重交易日 ───────────────────────────────────────────────────────────
def test_distinct_paths_dedupes_when_start_exceeds_holding():
    d = pqn.distinct_paths(360, pqn.QUARTER_DAYS, 61)
    assert d["distinct"] < 61
    assert any(len(g) > 1 for g in d["duplicate_groups"])


def test_distinct_paths_keeps_all_when_starts_below_holding():
    d = pqn.distinct_paths(349, pqn.QUARTER_DAYS, pqn.STARTS)
    assert d["distinct"] == pqn.STARTS
    assert d["duplicate_groups"] == []


# ── 4. 参照窗口径 ───────────────────────────────────────────────────────────
def test_windows_are_shared_with_q483():
    assert qw.WINDOW_REFERENCE == ("2025-07-01", "2026-12-04")
    assert qw.WINDOW_UNDER_TEST == ("2024-07-01", "2025-06-30")
    assert pqn.MONTH_DAYS == 20          # 月度对照 = q-483 的 N=20
    assert pqn.QUARTER_DAYS == 60


# ── 5. 同相减 ───────────────────────────────────────────────────────────────
def test_delta_pairs_drops_months_absent_in_either_side():
    q = {"_pairs": {16: [("2025-01", 0.10), ("2025-02", -0.02)]}}
    m = {"_pairs": {16: [("2025-01", 0.04), ("2025-02", 0.01), ("2025-03", 0.50)]}}
    dp = pqn.delta_pairs(q, m)
    assert [k for k, _ in dp] == ["2025-01", "2025-02"]
    assert dp[0][1] == pytest.approx(0.06)
    assert dp[1][1] == pytest.approx(-0.03)


def test_quarter_minus_month_phase_average_equals_monthly_mean_delta():
    q_cells = [_cell(0, 0.50, [("2025-01", 0.20), ("2025-02", 0.30)]),
               _cell(1, 0.50, [("2025-01", 0.20), ("2025-02", 0.30)])]
    m_cells = [_cell(0, 0.40, [("2025-01", 0.10), ("2025-02", 0.20)]),
               _cell(1, 0.40, [("2025-01", 0.10), ("2025-02", 0.20)])]
    block = pqn.quarter_minus_month({"cells": q_cells}, {"cells": m_cells}, 16)
    assert block["n_phases_compared"] == 2
    assert block["n_quarter_better"] == 2
    assert block["delta_dist"]["mean"] == pytest.approx(0.10)
    # 每月 Δ 都是 +0.10，两起点同值 → 相位平均月度 = 0.10，年化 = 12 × 0.10
    assert block["delta_phase_avg"]["alpha_annual"] == pytest.approx(1.2, abs=1e-9)


# ── 6. 落盘对账 ─────────────────────────────────────────────────────────────
def _book(tmp_path: Path, ref: float, rt: float) -> Path:
    payload = {"windows": {"reference": {"tiers": [5, 10, 20, 40],
                                        "matrix_net16": [[0.0] * 21, [0.0] * 21,
                                                         [ref] * 21, [0.0] * 21],
                                        "matrix_net_rt": [[0.0] * 21, [0.0] * 21,
                                                          [rt] * 21, [0.0] * 21]}}}
    p = tmp_path / "month.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_month_book_gate_accepts_matching_matrix(tmp_path):
    block = {"block": {"every_days": 20},
             "cells": [_cell(p, -0.1498, [("2025-01", 0.0)]) for p in range(21)]}
    for c in block["cells"]:
        c["net_rt"] = -0.1450
    rows = pqn.gate_month_book(block, "reference", _book(tmp_path, -0.1498, -0.1450))
    assert all(r["ok"] for r in rows)


def test_month_book_gate_rejects_drift(tmp_path):
    block = {"block": {"every_days": 20},
             "cells": [_cell(p, -0.1400, [("2025-01", 0.0)]) for p in range(21)]}
    rows = pqn.gate_month_book(block, "reference", _book(tmp_path, -0.1498, -0.1400))
    assert any(r["ok"] is False for r in rows)


# ── 7. 缺数据 rc ────────────────────────────────────────────────────────────
def test_main_returns_2_when_no_passing_factors(monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"results": []}), encoding="utf-8")
    monkeypatch.setattr(qw, "RESULTS_JSON", ledger)
    rc = pqn.main(["--md-out", str(tmp_path / "out.md"),
                   "--json-out", str(tmp_path / "out.json")])
    assert rc == 2
    assert not (tmp_path / "out.md").exists()


def test_main_returns_2_when_ledger_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(qw, "RESULTS_JSON", tmp_path / "nope.json")
    rc = pqn.main(["--md-out", str(tmp_path / "out.md"),
                   "--json-out", str(tmp_path / "out.json")])
    assert rc == 2
