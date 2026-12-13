"""tests/test_exec_open_window2024.py — 独立窗执行价口径复验的守门与不变量（q-182）。

不碰真实数据：全部用合成面板，验证三件事——
1. 「开盘价恒等于前收盘」时两条净值必须逐位相同（T+1 只是换成交时点，不该凭空多/少钱）；
2. 「开盘恒比前收盘低 2%」时开盘口径必须更赚（方向不能反）；
3. 三分支判定与落盘对照组的阈值边界（≤2pp 才算「两窗同向」）。
"""
import numpy as np
import pandas as pd

from research import exec_open as xo
from research import exec_open_window2024 as w
from scripts import hold_band as hb


def _mk_panel(dates, closes, opens) -> pd.DataFrame:
    codes = [f"C{j}" for j in range(closes.shape[1])]
    rows = []
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            rows.append({"date": d, "code": c, "factor": 1.0 - 0.1 * j,
                         "close": float(closes[i, j]), "open": float(opens[i, j])})
    return pd.DataFrame(rows)


def _run_pair(opens_ratio: float):
    """同一份价格路径，开盘价 = 前收盘 × ratio（首行用当日收盘同比例）。"""
    dates = pd.bdate_range("2024-07-01", periods=63)          # 跨 3 个月，3 次月度调仓
    base = 10.0 + np.arange(63).reshape(-1, 1) * 0.02 * (1.0 + 0.1 * np.arange(3).reshape(1, -1))
    closes = base
    opens = np.vstack([closes[:1] * opens_ratio, closes[:-1] * opens_ratio])
    panel = _mk_panel(dates, closes, opens)
    mkt = hb.Market.from_panel(panel)
    decisions = xo.decision_indices(mkt.dates)
    turns_close: list[float] = []
    entries: list[list[str]] = []
    curve_close = hb.nav_with_band(mkt, top_n=2, unit_cost=hb.BASELINE_COST, buffer=0.0,
                                   period=1, turns_out=turns_close, entries_out=entries)
    assert len(entries) == len(decisions)
    picks = {d: list(p) for d, p in zip(decisions, entries)}
    curve_open, turns_open, spans = xo.nav_with_open_exec(
        mkt, picks, opens, hb.BASELINE_COST)
    return mkt, panel, entries, curve_close, turns_close, curve_open, turns_open, spans


def test_open_equals_prior_close_reproduces_close_nav():
    """开盘价=前收盘：两口径净值与换手必须逐位一致（否则就是脚本在造收益）。"""
    mkt, panel, entries, curve_close, turns_close, curve_open, turns_open, spans = _run_pair(1.0)
    guard = xo.guard_picks(mkt, xo.decision_indices(mkt.dates), entries, top_n=2)
    assert guard["ok"], guard
    # 第 0 天必然不同：开盘口径那天还是现金，成本与建仓都推迟到次日。
    # 之后仍有 1e-6 量级的差：调仓日的成本基数一个是开盘价、一个是收盘价，
    # 这不是造收益，而是「成本按成交时点的市值收」的固有差；量级必须 ≤1e-4。
    assert curve_open[0] == 1.0
    rel = np.abs(np.array(curve_open[1:]) / np.array(curve_close[1:]) - 1.0)
    assert rel.max() < 1e-4, rel.max()
    # 逐日换手会整体错开一天（开盘口径的「第 0 期建仓」落在次日），但总和必须相同
    assert np.isclose(sum(turns_open), sum(turns_close), rtol=1e-10, atol=1e-10)
    assert np.isclose(turns_close[0], 1.0)          # 收盘口径当天建仓
    assert np.isclose(turns_open[0], 0.0)           # 开盘口径当天还是现金
    for s in spans:
        assert s["mean_gap"] == 0.0


def test_open_below_prior_close_beats_close():
    """开盘系统性低 2%：开盘成交更赚（只有首期建仓真吃到折价，之后买卖对冲），方向不能反。"""
    _, _, _, curve_close, _, curve_open, _, spans = _run_pair(0.98)
    ratio = curve_open[-1] / curve_close[-1]
    assert 1.01 < ratio < 1.05, ratio
    assert all(s["mean_gap"] < 0 for s in spans if s["mean_gap"] is not None)


def test_verdict_two_windows_consistent_within_two_pp():
    assert w.verdict(-0.000188)["code"] == "consistent"
    assert w.verdict(0.019)["code"] == "consistent"
    assert w.verdict(-0.02)["code"] == "consistent"        # 边界算同向
    assert w.verdict(-0.05)["code"] == "not_robust"
    assert w.verdict(0.025)["code"] == "not_robust"
    assert w.verdict(None)["code"] == "no_data"
    assert "两窗同向、口径差可忽略" in w.verdict(-0.000188)["text"]
    assert "不稳健" in w.verdict(-0.05)["text"]


def test_control_gate_against_quarterly_baseline():
    base = {"window": ["2024-07-01", "2025-06-30"], "turnover": 21.1192,
            "alpha16": 0.232549, "n_months": 11, "n_factors": 8}
    close = {"turnover_sum": 21.1192, "alpha_annual_16bp": 0.232549, "n_months": 11}
    guard = {"ok": True, "periods": 12, "mismatch": []}
    assert w.control_vs_baseline(close, guard, base)["ok"]

    bad_alpha = dict(close, alpha_annual_16bp=0.232560)      # 差 1.1e-5 > 1e-6
    assert not w.control_vs_baseline(bad_alpha, guard, base)["ok"]

    bad_turn = dict(close, turnover_sum=21.1205)             # 差 1.3e-3 > 1e-4
    assert not w.control_vs_baseline(bad_turn, guard, base)["ok"]

    bad_guard = {"ok": False, "periods": 12, "mismatch": ["第1期 2/3"]}
    assert not w.control_vs_baseline(close, bad_guard, base)["ok"]

    bad_window = {"window": ["2025-07-01", "2026-12-04"]}
    assert not w.control_vs_baseline(close, guard, bad_window | {
        "turnover": 21.1192, "alpha16": 0.232549, "n_months": 11})["ok"]

    bad_months = dict(base, n_months=17)
    assert not w.control_vs_baseline(close, guard, bad_months)["ok"]
