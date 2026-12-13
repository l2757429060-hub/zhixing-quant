"""q-230 单测：买入端可得性、两端引擎自证、scale/cash 预算处置。

全部用合成面板，不读真实行情：
1. 涨停开盘/一字涨停/停牌/缺价 → 买不到；正常开盘 → 买得到；
2. 两端引擎关掉买入过滤后，必须与 `exec_sellability` 的 carry 逐位相同；两端都不设约束时
   与 base 逐位相同（自证的逻辑本身要可测，否则报告里的「引擎 OK」没有意义）；
3. scale 把买不到的份额摊给能买到的票、cash 留成现金，两条路径的总资产恒等式成立；
4. 被挡买入的计数与金额占比口径；
5. 守门不过时报告拒绝出结论。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import exec_both_sides as eb  # noqa: E402
from research import exec_sellability as xs  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

PRE = 10.0


def _mats(rows: list[dict]) -> dict[str, np.ndarray]:
    """把 1 只票 / 1 个交易日的横截面摊成引擎要的五张矩阵。"""
    cols = {c: np.asarray([[r.get(c, np.nan)] for r in rows], dtype=float)
            for c in ("open", "high", "low", "close", "volume")}
    return cols


def test_buy_flags_normal_and_limit_up():
    mats = _mats([
        {"open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 1000},
        {"open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0, "volume": 1000},
        {"open": 11.0, "high": 11.0, "low": 10.5, "close": 10.9, "volume": 1000},
    ])
    assert eb.buy_flags(mats, 0, 0, "600000", PRE)["ok"] is True
    f = eb.buy_flags(mats, 1, 0, "600000", PRE)
    assert f["ok"] is False and f["one_word_up"] is True and f["open_limit_up"] is True
    # 开盘涨停但盘中打开（最低价不在涨停位）→ 仍然买不到（按开盘成交口径）
    g = eb.buy_flags(mats, 2, 0, "600000", PRE)
    assert g["ok"] is False and g["one_word_up"] is False


def test_buy_flags_suspended_and_missing():
    mats = _mats([
        {"open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 0},
        {"open": np.nan, "high": np.nan, "low": np.nan, "close": np.nan, "volume": 0},
    ])
    assert eb.buy_flags(mats, 0, 0, "600000", PRE)["suspended"] is True
    assert eb.buy_flags(mats, 1, 0, "600000", PRE)["ok"] is False


def test_limit_pct_by_board():
    assert xs.limit_pct("300001") == 0.20
    assert xs.limit_pct("688001") == 0.20
    assert xs.limit_pct("600000") == 0.10
    assert eb.buy_category({"suspended": True, "open_limit_up": False,
                            "one_word_up": False, "ok": False}) == "停牌"


def _panel(days: int = 40) -> pd.DataFrame:
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        for c, base in (("A", 10.0), ("B", 10.0), ("C", 10.0)):
            o = base
            if c == "B" and i >= 1:          # 每天开盘都顶在涨停位：一直买不到
                o = base * (1.10 ** i)
            rows.append({"date": d, "code": c, "factor": 1.0, "close": o,
                         "open": o, "high": o, "low": o, "volume": 1000.0})
    return pd.DataFrame(rows)


def _market(panel: pd.DataFrame) -> "hb.Market":
    return hb.Market.from_panel(panel)


def _run(mode: str, days: int = 5, **kw):
    panel = _panel(days=days)
    mkt = _market(panel)
    mats = xs.price_matrices(panel, mkt)
    picks = {0: ["A", "B"]}
    return mkt, picks, mats, eb.nav_both(mkt, picks, mats, 0.0, buy_mode=mode, **kw)


def test_both_engine_reproduces_base_and_carry_bitwise():
    panel = _panel()
    mkt = _market(panel)
    mats = xs.price_matrices(panel, mkt)
    picks = {0: ["A", "B"], 21: ["A", "C"]}
    base = xs.nav_with_sell_constraints(mkt, picks, mats, 0.0, mode="base")
    carry = xs.nav_with_sell_constraints(mkt, picks, mats, 0.0, mode="carry")
    off = eb.nav_both(mkt, picks, mats, 0.0, buy_mode="scale",
                      buy_filter=False, sell_filter=False)
    sell_only = eb.nav_both(mkt, picks, mats, 0.0, buy_mode="scale", buy_filter=False)
    assert np.max(np.abs(np.asarray(base["curve"]) - np.asarray(off["curve"]))) < 1e-12
    assert np.max(np.abs(np.asarray(carry["curve"]) - np.asarray(sell_only["curve"]))) < 1e-12


def test_scale_redistributes_and_cash_leaves_budget_idle():
    _, _, _, scale = _run("scale")
    _, _, _, cash = _run("cash")
    # B 一字涨停买不到：scale 把份额全压在 A 上，B 始终不在仓；cash 把那份预算留成现金
    assert scale["held_end"] == ["A"]
    assert cash["held_end"] == ["A"]
    assert scale["cash_end"] < 1e-12
    assert cash["cash_end"] > 0.45                 # 一半预算没花出去
    assert scale["unfilled"] == [] or "B" in scale["unfilled"]
    records = scale["records"][0]
    assert records["n_buys"] == 2 and records["blocked_buys"] == 1
    assert records["categories"]["一字涨停"] == 1


def test_total_asset_identity_after_cost():
    panel = _panel()
    mkt = _market(panel)
    mats = xs.price_matrices(panel, mkt)
    vals = np.zeros(len(mkt.codes))
    vals[mkt.cidx["A"]] = 0.5
    vals[mkt.cidx["B"]] = 0.5
    cash = [0.0]
    held = ["A", "B"]
    turn, cost = eb._rebalance(vals, held, cash, ["A", "C"], np.full(len(mkt.codes), 10.0),
                               lambda c: True, lambda c: c != "C", mkt.cidx, 0.001, "cash")
    assert turn > 0 and cost > 0
    # 总资产 = 卖出/买入后的持仓 + 现金 + 成本（成本从资产里扣）
    assert abs(float(vals.sum()) + cash[0] + cost - 1.0) < 1e-9


def test_buy_summary_counts_and_share():
    recs = [
        {"n_buys": 5, "blocked_buys": 1, "buy_value_share": 0.02,
         "categories": {"停牌": 0, "一字涨停": 1, "涨停开盘": 0, "可买": 4}},
        {"n_buys": 4, "blocked_buys": 0, "buy_value_share": 0.0,
         "categories": {"停牌": 0, "一字涨停": 0, "涨停开盘": 0, "可买": 4}},
    ]
    s = eb.buy_summary(recs)
    assert s["buys"] == 9 and s["blocked"] == 1 and s["periods_with_block"] == 1
    assert abs(s["name_rate"] - 1 / 9) < 1e-6
    assert abs(s["value_share"] - 0.02) < 1e-12


def test_verdict_negligible_vs_degraded():
    base = {"buys": {"blocked": 0, "buys": 100, "value_share": 0.0},
            "diff_vs_carry": {"scale": {"alpha_16bp": -0.005},
                              "cash": {"alpha_16bp": -0.005}}}
    assert eb.verdict(base)["code"] == "negligible"
    bad = {"buys": {"blocked": 3, "buys": 100, "value_share": 0.05},
           "diff_vs_carry": {"scale": {"alpha_16bp": -0.03},
                             "cash": {"alpha_16bp": -0.01}}}
    assert eb.verdict(bad)["code"] == "degraded"


def test_conclusion_refuses_when_gate_fails():
    out = eb._conclude({"reference": {}, "under_test": {}}, gates_ok=False)
    assert len(out) == 1 and "作废" in out[0]
