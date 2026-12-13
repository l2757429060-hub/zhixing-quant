"""research/quarterly_bootstrap 的单测（纯序列，不加载行情）。

这批数字的用途是「给样本内净超额配一个误差带」，所以单测只钉死区间算法的性质：
1. 全零 / 常数序列的区间必须塌到确定值，不能凭空给出宽度；
2. 单期序列没有「重采样」可言，区间必须退化成一个点；
3. 同一种子可复现、块长等于序列长度时区间必须退化（此时每条重采样都是原序列的轮转）；
4. 块长超过序列长度要按 n 截断，不许越界；
5. 季度聚合按「连续 3 期」切，末尾不足 3 期保留而不是丢弃；
6. 逐月超额必须与 alpha_power 的 excess 路径逐位一致（口径不许另造）。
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

from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from research import quarterly_bootstrap as qb  # noqa: E402


def _series(n: int = 17, seed: int = 3) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(x) for x in rng.normal(0.003, 0.03, n)]


def test_all_zero_series_collapses_to_zero():
    r = qb.block_bootstrap([0.0] * 17, n_boot=200, block=3, seed=7)
    assert r["mean_annual"] == 0.0
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0
    assert r["p_positive"] == 0.0
    assert r["n_obs"] == 17 and r["block"] == 3


def test_constant_series_has_no_width():
    r = qb.block_bootstrap([0.01] * 12, n_boot=200, block=3, seed=7, annualize=12.0)
    assert r["mean_annual"] == pytest.approx(0.12, abs=1e-12)
    assert r["ci_low"] == pytest.approx(0.12, abs=1e-12)
    assert r["ci_high"] == pytest.approx(0.12, abs=1e-12)
    assert r["p_positive"] == 1.0


def test_single_observation_degenerates():
    r = qb.block_bootstrap([0.02], n_boot=100, block=3, seed=7)
    assert r["n_obs"] == 1 and r["block"] == 1          # block 被截断到 n
    assert r["mean_annual"] == pytest.approx(0.24, abs=1e-12)
    assert r["ci_low"] == r["ci_high"] == pytest.approx(0.24, abs=1e-12)


def test_same_seed_is_reproducible():
    a = qb.block_bootstrap(_series(), n_boot=300, block=3, seed=123)
    b = qb.block_bootstrap(_series(), n_boot=300, block=3, seed=123)
    assert a == b
    c = qb.block_bootstrap(_series(), n_boot=300, block=3, seed=321)
    assert (a["ci_low"], a["ci_high"]) != (c["ci_low"], c["ci_high"])


def test_block_equal_to_n_returns_original_mean():
    vals = _series(n=9)
    r = qb.block_bootstrap(vals, n_boot=100, block=9, seed=5)
    point = float(np.mean(vals) * 12.0)
    assert r["ci_low"] == pytest.approx(point, abs=1e-12)
    assert r["ci_high"] == pytest.approx(point, abs=1e-12)


def test_block_longer_than_series_is_clamped():
    r = qb.block_bootstrap(_series(n=6), n_boot=100, block=99, seed=5)
    assert r["block"] == 6
    assert r["ci_low"] == r["ci_high"]


def test_interval_ordering_and_probability_bounds():
    r = qb.block_bootstrap(_series(), n_boot=500, block=3, seed=11)
    assert r["ci_low"] <= r["median_annual"] <= r["ci_high"]
    assert 0.0 <= r["p_positive"] <= 1.0
    assert r["boot_std_annual"] > 0


def test_quarterly_sums_groups_consecutive_three():
    months = [f"2025-{m:02d}" for m in range(7, 13)] + ["2026-01"]
    vals = [0.01, -0.02, 0.03, 0.04, 0.05, -0.06, 0.07]
    groups = qb.quarter_sums(months, vals)
    assert len(groups) == 3
    assert groups[0] == ("2025-07~2025-09", pytest.approx(0.02))
    assert groups[1][0] == "2025-10~2025-12"
    assert groups[1][1] == pytest.approx(0.03)
    # 末尾只有 1 期：按「月均 ×3」归一成季度等价，不是原始求和
    assert groups[2] == ("2026-01", pytest.approx(0.21))


def test_quarter_sums_partial_group_is_normalized_to_three_months():
    groups = qb.quarter_sums(["m1", "m2", "m3", "m4", "m5"], [0.01, 0.02, 0.03, 0.04, 0.06])
    assert groups[0][1] == pytest.approx(0.06)
    assert groups[1][1] == pytest.approx((0.04 + 0.06) / 2 * 3)   # 两期按均值 ×3


def test_quarter_sums_can_drop_partial_group():
    months = [f"m{i}" for i in range(8)]
    vals = [0.01] * 8
    kept = qb.quarter_sums(months, vals, keep_partial=False)
    assert len(kept) == 2 and kept[-1] == ("m3~m5", pytest.approx(0.03))


def test_quarter_sums_length_mismatch_raises():
    with pytest.raises(ValueError):
        qb.quarter_sums(["2025-07", "2025-08"], [0.01])


def test_empty_or_nan_series_raises():
    with pytest.raises(ValueError):
        qb.block_bootstrap([], n_boot=100, block=3, seed=1)
    with pytest.raises(ValueError):
        qb.block_bootstrap([0.01, float("nan")], n_boot=100, block=3, seed=1)


def test_excess_series_matches_alpha_power_path():
    """组合/基准逐月超额必须与 alpha_power.excess 同一路径（不许另造口径）。"""
    days = 120
    dates = list(pd.bdate_range("2025-07-01", periods=days))
    rng = np.random.default_rng(2)
    curve = list(np.cumprod(1.0 + rng.normal(0.0005, 0.01, days)))
    bench = list(np.cumprod(1.0 + rng.normal(0.0002, 0.008, days)))
    got = qb.excess_series(curve, bench, dates)
    expected = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    assert got == expected
    assert len(got) >= 3   # 120 个工作日跨 5 个月，逐月差分的期数随月末对齐浮动


def test_cost_ladder_has_current_and_legacy():
    """q-239：13.615bp 是现状单位口径（= 27.2bp/轮买卖），27.2 只作旧乘子对照，16bp 仍是基线。"""
    assert qb.BASELINE_BP == 16.0
    assert qb.CURRENT_BP == 13.615
    assert qb.LEGACY_BP == 27.2
    assert set(qb.COSTS_BP) == {16.0, 13.615, 27.2}
    # 现状档 ≈ 旧乘子/2（13.615×2=27.23，旧乘子 27.2 是三位小数舍入），防止把 27.2 又当成单位成本
    assert qb.CURRENT_BP * 2 == pytest.approx(qb.LEGACY_BP, abs=0.05)


def test_quarterly_curve_rebalances_less_often_than_monthly():
    """季度路径必须真的「少换」：同一合成面板上，period=3 的实际换仓次数少于 period=1，
    且净值长度与交易日数一致（用来证明跑的是同一支 nav_with_band，不是另造的路径）。"""
    rng = np.random.default_rng(4)
    dates = list(pd.bdate_range("2025-07-01", periods=200))
    cs = [f"c{i:02d}" for i in range(40)]
    price = np.ones((len(dates), len(cs)))
    for i in range(1, len(dates)):
        price[i] = price[i - 1] * np.exp(rng.normal(0.0003, 0.01, len(cs)))
    rankings = {d: list(np.array(cs)[np.argsort(rng.normal(size=len(cs)))[::-1]]) for d in dates}
    mkt = hb.Market(dates=dates, codes=cs, price=price, rankings=rankings,
                    cidx={c: i for i, c in enumerate(cs)})

    counts = {}
    curves = {}
    for period in (1, 3):
        c: dict[str, int] = {}
        turns: list[float] = []
        curves[period] = hb.nav_with_band(mkt, top_n=30, unit_cost=0.00272, period=period,
                                          turns_out=turns, stats_out=c)
        counts[period] = c
    assert len(curves[3]) == len(dates) == len(curves[1])
    assert counts[3]["traded"] < counts[1]["traded"]
    assert counts[3]["scheduled"] < counts[1]["scheduled"]
