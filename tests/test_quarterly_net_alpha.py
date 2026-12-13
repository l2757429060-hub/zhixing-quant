"""季度净超额复验的口径守门（q-114）。

不跑真实数据：24 个月 × 40 只合成面板，只验证脚本自己的机制——
季度换手必须低于月度、三档成本都有数、打平点与毛超额/换手自洽，
以及结论里不许把 17 个月的小样本写成「降频更好」。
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

from research import quarterly_net_alpha as qna  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

TOP_N = 5


def _panel(months: int = 24, n_codes: int = 40, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=months * 21)
    rows = []
    for code_i in range(n_codes):
        code = f"{code_i:06d}"
        rets = rng.normal(0.0, 0.01, len(dates))
        close = 10.0 * np.cumprod(1.0 + rets)
        for k, d in enumerate(dates):
            factor = float(np.sin((code_i + 1) * (d.month + 1) * 0.7)) + rng.normal(0, 0.05)
            rows.append({"date": d, "code": code, "close": float(close[k]), "factor": factor})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mkt() -> "hb.Market":
    return hb.Market.from_panel(_panel())


def test_quarterly_cuts_turnover_and_breakeven_is_self_consistent(mkt):
    panel = _panel()
    bench = {c: rf.bench_at(panel, TOP_N, c) for c in qna.COSTS_BP}
    bench[0.0] = rf.bench_at(panel, TOP_N, 0.0)

    monthly = qna.run_period(mkt, bench, TOP_N, 1)
    quarterly = qna.run_period(mkt, bench, TOP_N, 3)
    assert quarterly["turnover_sum"] < monthly["turnover_sum"]
    assert set(quarterly["net_by_cost_bp"]) == {"16", "26.1", "27.2", "13.615"}
    assert all(v is not None for v in quarterly["net_by_cost_bp"].values())
    if quarterly["breakeven_bp"] is not None:
        expected = quarterly["alpha_gross_0bp"] / quarterly["turnover_sum"] * 1e4
        assert quarterly["breakeven_bp"] == pytest.approx(round(expected, 1), abs=0.1)


def test_conclusions_refuse_failed_control():
    failed = {"ok": False, "turnover_got": 1.0, "turnover_expected": 2.0, "alpha_diff": 1.0}
    out = qna.conclude([], failed)
    assert "对照组未通过" in out[0]
    assert len(out) == 1


def test_conclusions_are_numbers_not_hopes():
    ok = {"ok": True, "turnover_got": 33.42, "turnover_expected": 33.42, "alpha_diff": 0.0}
    rows = [
        {"period_months": 1, "turnover_sum": 33.42, "rebalances_per_year": 12.0,
         "net_by_cost_bp": {"16": 0.0327, "26.1": 0.0107, "27.2": 0.0083, "13.615": 0.0379},
         "t_by_cost_bp": {"16": 0.31, "26.1": 0.10, "27.2": 0.08, "13.615": 0.36},
         "breakeven_bp": 20.2, "rebalance_traded": 18, "rebalance_scheduled": 18, "n_months": 17},
        {"period_months": 3, "turnover_sum": 10.43, "rebalances_per_year": 4.0,
         "net_by_cost_bp": {"16": 0.0573, "26.1": 0.0518, "27.2": 0.0512, "13.615": 0.0586},
         "t_by_cost_bp": {"16": 0.66, "26.1": 0.60, "27.2": 0.59, "13.615": 0.68},
         "breakeven_bp": 63.2, "rebalance_traded": 6, "rebalance_scheduled": 6, "n_months": 17},
    ]
    out = qna.conclude(rows, ok)
    text = " ".join(out)
    assert "26.1bp" in text
    # 换手降幅与三档净超额都要给出具体数字
    assert "68.8%" in text
    assert "+5.18%" in text
    # 必须点明小样本，不许把「降频更好」当结论
    assert "不能把「降频更好」当结论" in text
    assert "6/6 次实际换仓" in text
    # 不许出现实盘/盈利口径
    assert "实盘" not in text and "可盈利" not in text
