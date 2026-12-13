"""research/rebalance_split.py 的单测（q-181）：分批执行的语义、成本模型与口径守门。

不跑真实数据，只钉六件事：
1. ``slices=1`` 与 ``scripts.hold_band.nav_with_band(period=3)`` 逐位相同（净值与逐日换手）；
2. 分批只在调仓日之后的连续交易日推进，``N`` 日切片把当季换手摊到 N 个成交日、
   总换手与一次性基本相同（差异只来自切片间的价格漂移）；
3. 线性口径每单位换手成本恒定，``16/26/36bp`` 三档由同一个 rate 函数给出；
4. 平方根口径：k 由 27.2bp 反解，基线的等效单价恰好回到 27.2bp，且成本率随换手递减；
5. 峰值单日换手随切片数下降（参与率被摊平），这正是「分批省冲击」的唯一来源；
6. 守门没通过时结论必须自曝作废，且不许出现盈利口径。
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

from research import rebalance_split as rs  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

CODES = ("A", "B", "C")
# 按季度给因子排序：每个季度换一批「谁在前」，制造真实换手（季度调仓落在 1/4/7/10 月首日）
FACTOR_BY_QUARTER = {0: {"A": 1.0, "B": 0.9, "C": 0.8},
                     1: {"A": 0.8, "B": 1.0, "C": 0.9},
                     2: {"A": 0.9, "B": 0.8, "C": 1.0},
                     3: {"A": 1.0, "B": 0.9, "C": 0.8}}


def _mkt(top_n: int = 2) -> "hb.Market":
    dates = pd.bdate_range("2026-01-05", "2026-10-09")
    rows = []
    for k, d in enumerate(dates):
        fac = FACTOR_BY_QUARTER[(d.month - 1) // 3]
        for n, c in enumerate(CODES):
            # 价格给每只票不同的日涨幅，让分批的买入价与一次性不同（路径差可测）
            rows.append((d, c, 10.0 + 0.002 * k * (n + 1), fac[c]))
    panel = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    return hb.Market.from_panel(panel)


def _run(slices: int, rate_fn=None, top_n: int = 2):
    turns: list[float] = []
    curve = rs.nav_with_split(_mkt(top_n), top_n=top_n, slices=slices,
                              rate_fn=rate_fn, turns_out=turns)
    return curve, turns


def test_slices_one_bitwise_identical_to_hold_band():
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(_mkt(), top_n=2, unit_cost=0.0016, period=3,
                                 turns_out=turns_ref)
    curve_new, turns_new = _run(1, rs.linear_rate(0.0))
    assert len(curve_ref) == len(curve_new)
    assert max(abs(a - b) for a, b in zip(curve_ref, curve_new)) == 0.0
    assert max(abs(a - b) for a, b in zip(turns_ref, turns_new)) == 0.0


def test_slices_must_be_positive():
    with pytest.raises(ValueError):
        _run(0)


def test_three_slices_spread_turnover_over_three_days():
    _, turns1 = _run(1, rs.linear_rate(0.0))
    _, turns3 = _run(3, rs.linear_rate(0.0))
    peak1, peak3 = max(turns1[1:]), max(turns3[1:])   # 不含建仓日
    # 峰值参与率按 1/3 摊平（容差给价格漂移）
    assert peak3 == pytest.approx(peak1 / 3.0, rel=0.15)
    # 成交日数：一次性 4 个调仓日；3 日切片 = 首日建仓 1 天 + 之后 3 个换仓 ×3 = 10
    assert sum(1 for t in turns1 if t > 0) == 4
    assert sum(1 for t in turns3 if t > 0) == 10
    # 总换手基本不变（只差切片间价格漂移）
    assert sum(turns3) == pytest.approx(sum(turns1), rel=0.05)


def test_inception_build_is_not_split():
    """窗口首日没有旧仓可卖，切片只会变成拿现金干等——首日必须一次性建仓。"""
    _, turns1 = _run(1, rs.linear_rate(0.0))
    _, turns5 = _run(5, rs.linear_rate(0.0))
    assert turns1[0] == pytest.approx(1.0)          # 建仓双边换手 100%
    assert turns5[0] == pytest.approx(turns1[0])    # 5 日切片下首日仍是满仓建仓


def test_five_slices_peak_is_lower_than_three():
    _, turns3 = _run(3, rs.linear_rate(0.0))
    _, turns5 = _run(5, rs.linear_rate(0.0))
    assert max(turns5[1:]) < max(turns3[1:])


def test_partial_slices_still_pay_linear_cost():
    """分批的每一片都要真扣成本：现金通常为 0，只从现金里扣等于把成本吞掉。"""
    curve16, turns = _run(3, rs.linear_rate(0.0))
    curve36, _ = _run(3, rs.linear_rate(10.0))
    extra = 20.0 / 1e4 * sum(turns)
    assert curve16[-1] / curve36[-1] - 1.0 == pytest.approx(extra, rel=0.35)


def test_linear_rate_is_flat_and_matches_cost_grid():
    for imp, bp in ((0.0, 16.0), (5.0, 26.0), (10.0, 36.0)):
        fn = rs.linear_rate(imp)
        assert fn(0.01) == pytest.approx(bp / 1e4)
        assert fn(1.90) == pytest.approx(bp / 1e4)      # 与成交量无关


def test_sqrt_k_returns_baseline_to_27_2bp():
    _, turns1 = _run(1, rs.linear_rate(0.0))
    k = rs.solve_sqrt_k(turns1)
    assert k > 0
    assert rs.effective_bp(turns1, rs.sqrt_rate(k)) == pytest.approx(rs.CURRENT_BP, abs=1e-6)
    # 成本率随参与率严格下降，且下限是不含冲击的 16bp
    fn = rs.sqrt_rate(k)
    assert fn(1.90) > fn(0.63) > fn(0.38) > fn(0.0)
    assert fn(0.0) == pytest.approx(rs.BASE_BP / 1e4)


def test_splitting_reduces_effective_bp_only_under_sqrt():
    _, turns1 = _run(1, rs.linear_rate(0.0))
    k = rs.solve_sqrt_k(turns1)
    eff1 = rs.effective_bp(turns1, rs.sqrt_rate(k))
    _, turns5 = _run(5, rs.linear_rate(0.0))
    eff5 = rs.effective_bp(turns5, rs.sqrt_rate(k))
    assert eff5 < eff1 - 1.0                       # 摊平至少省 1bp
    # 线性口径下等效单价不随切片变化
    assert rs.effective_bp(turns5, rs.linear_rate(10.0)) == pytest.approx(36.0)


def test_zero_turns_gives_nan_not_crash():
    assert np.isnan(rs.effective_bp([], rs.linear_rate(0.0)))
    with pytest.raises(ValueError):
        rs.solve_sqrt_k([])


def _rows():
    def lin(slices, a16, a26, a36, eff):
        r = {"slices": slices, "turnover_sum": 10.4, "turnover_per_year": 7.2,
             "peak_day_turnover": 1.9 / slices, "trade_days": 6 * slices,
             "effective_bp": eff, "n_months": 17, "max_dd": -0.1, "sharpe": 0.4,
             "alpha_annual": a16, "t_stat": 0.6,
             "net_16": a16, "t_16": 0.6, "net_26": a26, "net_36": a36}
        return r
    linear = {"reference": {"1": {"0": lin(1, 0.057, 0.04, 0.02, 16.0),
                                  "5": lin(1, 0.057, 0.04, 0.02, 26.0),
                                  "10": lin(1, 0.057, 0.04, 0.02, 36.0)},
                            "3": {"0": lin(3, 0.058, 0.041, 0.021, 16.0),
                                  "5": lin(3, 0.058, 0.041, 0.021, 26.0),
                                  "10": lin(3, 0.058, 0.041, 0.021, 36.0)},
                            "5": {"0": lin(5, 0.056, 0.039, 0.019, 16.0),
                                  "5": lin(5, 0.056, 0.039, 0.019, 26.0),
                                  "10": lin(5, 0.056, 0.039, 0.019, 36.0)}}}
    def sq(slices, alpha, eff):
        return {"slices": slices, "turnover_sum": 10.4, "peak_day_turnover": 1.9 / slices,
                "trade_days": 6 * slices, "effective_bp": eff, "alpha_annual": alpha,
                "t_stat": 0.6}
    sqrt = {"reference": {"1": sq(1, 0.051, 27.2), "3": sq(3, 0.055, 22.9), "5": sq(5, 0.056, 21.6)}}
    return {"rows": {"linear": linear, "sqrt": sqrt},
            "checks": {"bitwise": {"ok": True, "curve_max_abs_diff": 0.0, "turn_max_abs_diff": 0.0},
                       "anchors": [{"window": "reference", "ok": True}]},
            "meta": {"linear_tol_pp": 0.5}}


def test_conclude_flags_linear_no_benefit_and_sqrt_saving():
    out = " ".join(rs.conclude(_rows()))
    assert "线性口径" in out and "成本没变" in out
    assert "分批不可能改变成本" in out
    assert "平方根口径" in out and "摊平确实省成本" in out
    assert "可盈利" not in out and "实盘" not in out


def test_conclude_refuses_when_guard_fails():
    payload = _rows()
    payload["checks"]["bitwise"]["ok"] = False
    assert "逐位守门未通过" in rs.conclude(payload)[0]
    payload = _rows()
    payload["checks"]["anchors"][0]["ok"] = False
    assert "锚点未通过" in rs.conclude(payload)[0]


def test_row_render_column_counts():
    r = {"slices": 3, "turnover_sum": 10.4, "peak_day_turnover": 0.63, "trade_days": 18,
         "net_16": 0.058, "t_16": 0.6, "net_26": 0.041, "net_36": 0.021, "effective_bp": 16.0,
         "alpha_annual": 0.052, "t_stat": 0.6}
    assert rs._lin_row(r).count("|") == 10
    assert rs._sqrt_row(r, {"alpha_annual": 0.051}).count("|") == 9
