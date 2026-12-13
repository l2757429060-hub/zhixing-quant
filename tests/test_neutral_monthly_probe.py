"""research/neutral_monthly_probe.py 的单测：分半/剔极值/判决/区间切片/行业贡献。"""
from __future__ import annotations

import pandas as pd
import pytest

from research import neutral_monthly_probe as np_

MANDATED = np_.UNSTABLE_TEXT


def _pairs(vals, start_month=8):
    return [(f"2025-{m:02d}", v) for m, v in zip(range(start_month, start_month + len(vals)), vals)]


# 1) 分半按时间顺序切，长度对
def test_split_halves_order_and_length():
    pairs = _pairs([0.01] * 17)
    a, b = np_.split_halves(pairs, 8)
    assert len(a) == 8 and len(b) == 9
    assert a[-1][0] == pairs[7][0] and b[0][0] == pairs[8][0]
    with pytest.raises(ValueError):
        np_.split_halves(pairs, 0)
    with pytest.raises(ValueError):
        np_.split_halves(pairs, 17)
    with pytest.raises(ValueError):
        np_.split_halves(pairs[:1], 1)


# 2) 年化 = 月均 ×12；剔极值两侧各去 drop 期
def test_annualized_and_trimmed():
    pairs = _pairs([0.01, 0.02, -0.01])
    assert np_.annualized(pairs) == pytest.approx((0.01 + 0.02 - 0.01) / 3 * 12)
    out = np_.trimmed_annual(_pairs([0.10, 0.01, 0.01, 0.01, -0.10]), drop=1)
    assert out["drop_each_side"] == 1 and out["n_kept"] == 3
    assert out["annual"] == pytest.approx(0.01 * 12)
    # drop 超界时自动收缩，不会把序列清空
    small = np_.trimmed_annual(_pairs([0.05, -0.02, 0.01]), drop=5)
    assert small["n_kept"] >= 1


# 3) 判决三分支：异号 / 剔极值贴近 0 / 同号站住
def test_judge_branches():
    opposite = np_.judge(0.077, -0.066, 0.205,
                         {"annual": 0.064}, 0.112, {"annual": 0.099})
    assert opposite["code"] == "unstable"
    assert MANDATED in opposite["text"] and "两半异号" in opposite["text"]

    near_zero = np_.judge(0.077, 0.06, 0.09, {"annual": 0.008}, 0.112, {"annual": 0.01})
    assert near_zero["code"] == "unstable"
    assert MANDATED in near_zero["text"] and "剔极值后" in near_zero["text"]

    stable = np_.judge(0.077, 0.05, 0.10, {"annual": 0.06}, 0.112, {"annual": 0.09})
    assert stable["code"] == "stable"
    assert MANDATED not in stable["text"]


# 4) 区间切片：label 取建仓日年月，i0/i1 连续传递
def test_interval_bounds():
    dates = [pd.Timestamp(x) for x in
             ["2025-08-01", "2025-08-04", "2025-08-29", "2025-09-01", "2025-09-30"]]
    bounds = np_.interval_bounds([0, 3, 4], dates)
    assert [b[0] for b in bounds] == ["2025-08", "2025-09"]
    assert bounds[0][1:] == (0, 3) and bounds[1][1:] == (3, 4)
    with pytest.raises(ValueError):
        np_.interval_bounds([0], dates)


# 5) 行业贡献：Σ 行业贡献 = 持仓等权 − 池内等权；NAV 一致时 checksum 为 0
def test_industry_contributions_checksum():
    intervals = [("2025-08", 0, 1)]
    holdings = {"2025-08": ["A", "B"]}
    rets = {("2025-08", "A"): 0.10, ("2025-08", "B"): 0.00,
            ("2025-08", "C"): 0.02, ("2025-08", "D"): 0.04}
    industry_of = {"A": "X", "B": "X", "C": "Y", "D": "Y"}
    out = np_.industry_contributions(intervals, holdings, rets, industry_of,
                                     ["A", "B", "C", "D"], [1.0, 1.05])
    # 组合等权 5%，池内等权 4% → 贡献合计 +1pp（年化 +12pp）
    assert out["sum_annual_pp"] == pytest.approx(1.0 * 12.0, abs=1e-6)
    assert out["nav_excess_annual_pp"] == pytest.approx(1.0 * 12.0, abs=1e-6)
    assert out["checksum"]["mean_abs_pp_per_month"] == pytest.approx(0.0, abs=1e-9)
    assert out["by_industry"]["X"] == pytest.approx(1.0 * 12.0, abs=1e-6)
    assert "Y" not in out["by_industry"]  # 无持仓的行业不产生贡献，不占位


# 6) 近似误差要被计入 checksum，不许悄悄吞掉
def test_industry_contributions_reports_gap():
    intervals = [("2025-08", 0, 1)]
    holdings = {"2025-08": ["A", "B"]}
    rets = {("2025-08", "A"): 0.10, ("2025-08", "B"): 0.00,
            ("2025-08", "C"): 0.02, ("2025-08", "D"): 0.04}
    out = np_.industry_contributions(intervals, holdings, rets,
                                     {"A": "X", "B": "X", "C": "Y", "D": "Y"},
                                     ["A", "B", "C", "D"], [1.0, 1.08])
    # NAV 8% vs 等权 5% → 差 3pp 必须出现在 checksum 里
    assert out["checksum"]["max_abs_pp_per_month"] == pytest.approx(3.0, abs=1e-6)
    assert out["checksum"]["n_intervals"] == 1
