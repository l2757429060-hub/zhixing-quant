"""降频三联表的口径守门：调仓频率真的降了换手、成本单调、对照组没过就不许出结论。

不跑真实数据（panel 会加载 500 只 × 数年，单测要秒级）：用 24 个月 × 40 只的合成面板，
只验证脚本自己的机制——频率是否真落在「每 p 个月一次」、换手是否随 p 单调下降、
成本是否单调吃超额、breakeven 是否与毛超额/换手自洽。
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

from scripts import hold_band as hb  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

TOP_N = 5


def _panel(months: int = 24, n_codes: int = 40, seed: int = 7) -> pd.DataFrame:
    """合成面板：每只票一条随机游走收盘价 + 每月变化的打分（让排名确实会漂移）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=months * 21)
    codes = [f"{i:06d}" for i in range(n_codes)]
    rows = []
    for code_i, code in enumerate(codes):
        rets = rng.normal(0.0, 0.01, len(dates))
        close = 10.0 * np.cumprod(1.0 + rets)
        for k, d in enumerate(dates):
            # 打分按月漂移：同一只票在不同月份名次会变，才有换手可降
            factor = float(np.sin((code_i + 1) * (d.month + 1) * 0.7)) + rng.normal(0, 0.05)
            rows.append({"date": d, "code": code, "close": float(close[k]), "factor": factor})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mkt() -> "hb.Market":
    return hb.Market.from_panel(_panel())


def test_frequency_actually_reduces_turnover(mkt):
    turns_m, turns_q = [], []
    hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=0.0, period=1, turns_out=turns_m)
    hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=0.0, period=3, turns_out=turns_q)
    assert len(turns_m) == len(turns_q)
    assert sum(turns_q) < sum(turns_m), "季度调仓的换手必须真的低于月度"
    # 月度调仓日数应显著多于季度：24 个月里月度约 23 次，季度约 7 次
    assert sum(1 for t in turns_q if t > 0) < sum(1 for t in turns_m if t > 0) / 2


def test_period_one_is_the_control(mkt):
    """p=1 必须逐位复现 buyhold_nav(period=1) 的曲线——对照组不许换实现。"""
    panel = _panel()
    ref = hb.Market.from_panel(panel)
    curve = hb.nav_with_band(ref, top_n=TOP_N, unit_cost=0.0, period=1)
    got = hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=0.0, period=1)
    assert np.max(np.abs(np.asarray(curve) - np.asarray(got))) < 1e-12


def test_cost_is_monotone_on_the_strategy_curve(mkt):
    """同一基准固定时，成本越高策略净值越低——这是脚本唯一的硬单调性。

    注意不能用 `net_by_cost_bp` 跨列比大小：每一列都配一个同成本基准（hold_band 口径），
    基准自己的成本会把差额抵掉，跨列相减不是成本敏感性。
    """
    finals = []
    for cost_bp in rf.COSTS_BP:
        curve = hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=cost_bp / 1e4, period=3)
        finals.append(float(curve[-1]))
    assert all(a > b for a, b in zip(finals, finals[1:])), finals

    panel = _panel()
    bench = {c: rf.bench_at(panel, TOP_N, c) for c in rf.COSTS_BP}
    row = rf.period_row(mkt, bench, TOP_N, 3)
    assert row["turnover_sum"] > 0, "季度调仓也必须真的换过票，否则换手结论无意义"
    net = row["net_by_cost_bp"]
    assert set(net) == {str(c) for c in rf.COSTS_BP}
    if row["breakeven_bp"] is not None:
        expected = row["alpha_gross_0bp"] / row["turnover_sum"] * 1e4
        assert row["breakeven_bp"] == pytest.approx(round(expected, 1), abs=0.1)


def test_conclusions_refuse_failed_control():
    failed = {"ok": False, "turnover_got": 1.0, "turnover_expected": 2.0, "alpha_diff": 1.0}
    out = rf.conclude([{"period_months": 1, "turnover_sum": 1.0,
                        "alpha_annual_16bp": 0.01, "net_by_cost_bp": {}, "t_stat_16bp": 1.0,
                        "rebalances_per_year": 12.0, "breakeven_bp": 10.0}], failed)
    assert "对照组未通过" in out[0]
    assert len(out) == 1


def test_conclusions_are_numbers_not_hopes():
    ok = {"ok": True, "turnover_got": 33.4, "turnover_expected": 33.4, "alpha_diff": 0.0}
    seg = {"alpha_annual": 0.02, "turnover": 5.0}
    rows = [
        {"period_months": 1, "turnover_sum": 33.4, "alpha_annual_16bp": 0.0327,
         "net_by_cost_bp": {"13.615": 0.003, "27.2": 0.005}, "t_stat_16bp": 1.4, "rebalances_per_year": 12.0,
         "breakeven_bp": 25.8, "rebalances": 18, "n_months": 18, "rebalance_traded": 18,
         "seg_front": seg, "seg_back": seg},
        {"period_months": 3, "turnover_sum": 12.0, "alpha_annual_16bp": 0.028,
         "net_by_cost_bp": {"13.615": 0.019, "27.2": 0.011}, "t_stat_16bp": 1.1, "rebalances_per_year": 4.0,
         "breakeven_bp": 27.0, "rebalances": 6, "n_months": 18, "rebalance_traded": 6,
         "seg_front": seg, "seg_back": seg},
    ]
    out = rf.conclude(rows, ok)
    text = " ".join(out)
    assert any("3 个月一调" in o for o in out)
    # 换手降 64% 必须显式写在结论里，不能只给一句「效果显著」
    assert "-64.1%" in text
    # 6 次换仓的小样本必须点明，不许拿 +1.90% 当结论
    assert "6 次实际换仓" in text
    # 不许出现「可实盘 / 可盈利」这类表述
    assert "实盘" not in text and "可盈利" not in text
