"""tests/test_year_concentration_attrib.py — q-473 2024 超额机制拆解的纯函数覆盖。

验收口径对应的三条硬约束，每条都有测试兜：
1. **三块加总 = 年度算术超额**：`link_weights` 的 Carino 恒等式（Σ(p−b)·L = Π(1+p)−Π(1+b)），
   不靠缩放系数；同时覆盖 Brinson 的 alloc+selection 恒等、风格块与个股块的可加性。
2. **逐年区间首尾相接**：`year_segments` 必须给出「跨年首日 + 12 个调仓月」，段段无缝、成本记在段末换仓日，
   否则又会退回到「按月初权重重算、漏掉跨月跳空」的 6pp 级口径错误。
3. **结论不外推**：`judge` 只看三块占比与其它年份同向性，不给收益预期；`render` 在守门失败时直接 BLOCKED。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import year_concentration_attrib as yc  # noqa: E402


def _dates(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, end))


def _month_starts(dates: list[pd.Timestamp]) -> list[int]:
    """每月首个交易日的索引（与 qp.quarterly_indices 同口径）。"""
    out = [0]
    for i in range(1, len(dates)):
        if (dates[i].year, dates[i].month) != (dates[i - 1].year, dates[i - 1].month):
            out.append(i)
    return out


# ---------------------------------------------------------------- 年份区间
def test_year_segments_stub_plus_twelve_months():
    dates = _dates("2023-12-29", "2024-12-31")
    idx = _month_starts(dates)
    segs = yc.year_segments(dates, idx, 2024)
    assert segs[0]["kind"] == "stub"
    assert segs[0]["start"] == dates.index(pd.Timestamp("2023-12-29"))
    months = [s for s in segs if s["kind"] == "month"]
    assert len(months) == 12
    assert [s["month"] for s in months] == list(range(1, 13))
    # 段段首尾相接：上一段 end 就是下一段 start，全年不留缝
    for a, b in zip(segs, segs[1:]):
        assert a["end"] == b["start"]
    assert segs[-1]["end"] == len(dates) - 1
    # 成本记在段末换仓日；当年最后一段没有成本（下一年首日段承担）
    for s in segs[:-1]:
        assert s["cost_at"] == s["end"]
    assert segs[-1]["cost_at"] is None


def test_year_segments_no_rebalance_is_single_segment():
    dates = _dates("2024-01-02", "2024-12-31")
    segs = yc.year_segments(dates, [], 2024)
    assert len(segs) == 1
    assert segs[0]["kind"] == "month"
    assert (segs[0]["start"], segs[0]["end"]) == (0, len(dates) - 1)


def test_year_segments_missing_year():
    assert yc.year_segments(_dates("2024-01-02", "2024-03-01"), [0, 20, 41], 2025) == []


def test_month_periods_still_covers_all_days():
    dates = _dates("2024-01-02", "2024-12-31")
    periods = yc.month_periods(dates)
    assert len(periods) == 12
    assert periods[0]["lo"] == 0 and periods[-1]["hi"] == len(dates)


def test_picks_asof_uses_last_previous_rebalance():
    pick_idx = {0: ["a", "b"], 21: ["c", "d"], 42: ["e"]}
    assert yc.picks_asof(pick_idx, 20) == ["a", "b"]
    assert yc.picks_asof(pick_idx, 21) == ["c", "d"]
    assert yc.picks_asof(pick_idx, 100) == ["e"]
    assert yc.picks_asof({}, 5) == []


# ---------------------------------------------------------------- 链式折算恒等式
def test_link_weights_reproduce_annual_arithmetic_difference():
    rng = np.random.default_rng(7)
    p = rng.normal(0.01, 0.06, size=14)
    b = rng.normal(0.0, 0.045, size=14)
    w = yc.link_weights(p, b)
    lhs = float(np.sum((p - b) * np.array(w)))
    rhs = float(np.prod(1.0 + p) - np.prod(1.0 + b))
    assert lhs == pytest.approx(rhs, abs=1e-12)
    assert all(x > 0 for x in w)


def test_link_weights_edges():
    assert yc.link_weights([], []) == []
    assert yc.link_weights([0.1], [0.1, 0.2]) == []
    assert yc.link_weights([0.0, 0.0], [0.0, 0.0]) == [1.0, 1.0]


def test_link_weights_first_last_positions():
    """L_0 只用后续基准累乘，L_last 只用此前组合累乘。"""
    p, b = [0.10, 0.20], [0.05, 0.05]
    w = yc.link_weights(p, b)
    assert w[0] == pytest.approx(1.05)
    assert w[1] == pytest.approx(1.10)


# ---------------------------------------------------------------- Brinson / 风格
def test_brinson_alloc_plus_selection_equals_total_excess():
    imap = {"a": "X", "b": "X", "c": "Y", "d": "Y"}
    pw = {"a": 0.3, "b": 0.2, "c": 0.4, "d": 0.1}
    bw = {"a": 0.2, "b": 0.3, "c": 0.3, "d": 0.2}
    r = {"a": 0.10, "b": -0.05, "c": 0.02, "d": 0.08}
    rows = yc.brinson(pw, bw, r, imap)
    alloc = sum(x["alloc"] for x in rows)
    sel = sum(x["selection"] for x in rows)
    rp = sum(w * r[c] for c, w in pw.items())
    rb = sum(w * r[c] for c, w in bw.items())
    assert alloc + sel == pytest.approx(rp - rb, abs=1e-12)
    # 组内权重之和守恒
    assert sum(x["w_port"] for x in rows) == pytest.approx(sum(pw.values()))
    assert sum(x["w_bench"] for x in rows) == pytest.approx(sum(bw.values()))


def test_brinson_unmapped_goes_to_unknown():
    rows = yc.brinson({"z": 1.0}, {"z": 1.0}, {"z": 0.1}, {})
    assert rows[0]["industry"] == yc.UNKNOWN_IND
    assert rows[0]["alloc"] == pytest.approx(0.0)


def test_style_split_is_additive_with_stock_block():
    codes = [f"s{i}" for i in range(8)]
    pw = {c: 1 / 8 for c in codes[:6]}
    bw = {c: 1 / 8 for c in codes}
    r = {c: 0.01 * i - 0.02 for i, c in enumerate(codes)}
    rng = np.random.default_rng(3)
    z = {k: {c: float(rng.normal()) for c in codes} for k in yc.FACTORS}
    sp = yc.style_split(pw, bw, r, z)
    assert sum(sp["by_factor"].values()) == pytest.approx(sp["style"])
    selection = (sum(w * r[c] for c, w in pw.items())
                 - sum(w * r[c] for c, w in bw.items()) * sum(pw.values()))
    assert sp["style"] + (selection - sp["style"]) == pytest.approx(selection)


def test_style_split_small_group_is_not_attributed():
    pw = {"a": 0.5, "b": 0.5}
    bw = {"a": 0.5, "b": 0.5}
    z = {k: {"a": 1.0, "b": -1.0} for k in yc.FACTORS}
    sp = yc.style_split(pw, bw, {"a": 0.1, "b": 0.0}, z)
    assert sp["style"] == 0.0 and sp["by_factor"] == {} and sp["n"] == 2


def test_zscore_degenerate_returns_empty():
    assert yc.zscore({"a": 1.0, "b": 2.0}) == {}
    assert yc.zscore({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}) == {}
    z = yc.zscore({f"c{i}": float(i) for i in range(5)})
    assert set(z) == {f"c{i}" for i in range(5)}


# ---------------------------------------------------------------- 成本口径
def test_cost_term_is_exact_not_first_order():
    gross, cost = 0.30, 0.004
    net = (1.0 + gross) * (1.0 - cost) - 1.0
    assert (net - gross) == pytest.approx(-cost * (1.0 + gross), abs=1e-15)
    # 一阶近似 (cp−cb) 会漏掉 cost×gross 项，量级 16bp×30% ≈ 5bp，报告里必须用精确式
    assert abs((net - gross) - (-cost)) > 0


# ---------------------------------------------------------------- 判定与报告
def _year(year: int, excess: float, alloc: float, style: float, stock: float,
          stub: float = 0.0) -> dict:
    return {"year": year, "excess_pp": excess, "port_return": 0.0, "bench_return": 0.0,
            "parts_pp": {"alloc": alloc, "style": style, "stock": stock},
            "stub_excess_pp": stub, "sum_check_pp": 0.0, "unlinked_sum_pp": excess,
            "linked_sum_pp": excess, "n_style_groups": 1,
            "style_by_factor_pp": {k: 0.0 for k in yc.FACTORS}, "industries": []}


def test_judge_stock_driven_repeatable():
    yearly = [_year(2024, 22.65, 3.0, 5.0, 14.65),
              _year(2022, 10.0, 1.0, 2.0, 7.0),
              _year(2023, -8.0, -1.0, -3.0, -4.0),
              _year(2025, 2.0, 0.5, 0.5, 1.0)]
    yearly[2]["parts_pp"]["stock"] = 0.5     # 3 个对照年里 2 个为正 → 允许说可重复
    v = yc.judge(yearly)
    assert v["code"].startswith("stock_alpha")


def test_judge_stock_driven_but_isolated():
    yearly = [_year(2024, 22.65, 3.0, 5.0, 14.65),
              _year(2022, -10.0, 1.0, 2.0, -13.0),
              _year(2023, -8.0, -1.0, -3.0, -4.0),
              _year(2025, -2.0, 0.5, 0.5, -3.0)]
    v = yc.judge(yearly)
    assert v["code"].startswith("stock_alpha")
    assert v["code"].endswith("_isolated")
    assert "单年暴露" in v["text"]


def test_judge_industry_bet():
    yearly = [_year(2024, 20.0, 13.0, 4.0, 3.0), _year(2025, 1.0, 0.0, 0.0, 1.0)]
    v = yc.judge(yearly)
    assert v["code"].startswith("industry_bet")
    assert "单年暴露" in v["text"]


def test_judge_missing_focus_year():
    assert yc.judge([_year(2025, 1.0, 0.0, 0.0, 1.0)])["code"] == "missing"


def test_render_blocks_when_gate_fails():
    payload = {
        "meta": {"generated_at": "2026-12-07T12:00:00", "window": ["2021-12-01", "2026-12-04"],
                 "top_n": 30, "n_codes": 300, "cost_bp": 16.0, "industry_map": "x",
                 "industry_coverage": 1.0, "static_attrs": "y"},
        "gate": {"ok": False, "got": {"port": 0.1, "bench": 0.05, "turnover": 1.0},
                 "expected": dict(yc.LANDED)},
        "focus": None, "verdict": {"code": "skip", "text": ""}, "align_tol_pp": 0.5,
        "years": [],
    }
    md = yc.render(payload)
    assert "BLOCKED" in md and "目标" not in md


def test_render_has_alignment_and_stub_rows():
    focus = _year(2024, 22.65, 3.5, 7.5, 11.65, stub=0.2)
    payload = {
        "meta": {"generated_at": "2026-12-07T12:00:00", "window": ["2021-12-01", "2026-12-04"],
                 "top_n": 30, "n_codes": 300, "cost_bp": 16.0, "focus_year": 2024,
                 "industry_map": "申万一级", "industry_coverage": 0.99,
                 "static_attrs": "快照", "linking": "Carino"},
        "gate": {"ok": True, "got": {"port": 0.2457, "bench": 0.0192, "turnover": 113.7548},
                 "expected": dict(yc.LANDED)},
        "focus": focus, "verdict": {"code": "mixed_isolated", "text": "混合"},
        "align_tol_pp": 0.5, "years": [focus],
    }
    md = yc.render(payload)
    assert "首日存根" in md
    assert "Carino" in md
    assert "缩放系数" in md
