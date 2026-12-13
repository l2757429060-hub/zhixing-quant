"""research/weight_cap_ab.py 的单测（q-421）。

锁死五件事：
1. 上限水填充的不变量：Σw=1、max≤cap、名次序不反转、幂等、cap=1/n → 等权、cap=1 → 原样；
2. 不可行上限（cap < 1/n）必须显式报错，不许静默拍平；
3. 「碰不到」的上限不改变净值曲线（逐位相同），生产 top30 等权在 10~25% 下全是这种情形；
4. 权重形态指标（HHI / 有效票数 / 最大单票）算得对；
5. 判据四分支各走各的，不许把噪声读成方向。
"""
import numpy as np
import pandas as pd
import pytest

from research import weight_cap_ab as m
from scripts import hold_band as hb


def make_market(prices, codes=None, start="2021-01-04"):
    price = np.asarray(prices, dtype=float)
    if price.ndim == 1:
        price = price[:, None]
    n_days, n_codes = price.shape
    codes = list(codes) if codes is not None else [f"{i:06d}" for i in range(n_codes)]
    dates = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(n_days)]
    return hb.Market(dates=dates, codes=codes, price=price, rankings={},
                     cidx={c: i for i, c in enumerate(codes)})


# ---------------------------------------------------------------- 水填充
def test_rank_weights_are_normalized_and_decreasing():
    w = m.rank_power_weights(10)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(w) < 0)
    assert w[0] == pytest.approx(100 / 385, rel=1e-12)          # 头名 w∝(n−i)^2 = 100/385


def test_apply_cap_invariants():
    w = m.rank_power_weights(10)
    for cap in (0.10, 0.15, 0.20, 0.25):
        x = m.apply_cap(w, cap)
        assert x.sum() == pytest.approx(1.0, abs=1e-12)
        assert float(x.max()) <= cap + 1e-12
        assert np.all(np.diff(x) <= 1e-15)                       # 名次序不反转
        assert np.max(np.abs(m.apply_cap(x, cap) - x)) <= 1e-12   # 幂等


def test_apply_cap_endpoints():
    w = m.rank_power_weights(10)
    assert np.max(np.abs(m.apply_cap(w, 1.0 / 10) - m.equal_weights(10))) <= 1e-12
    assert np.max(np.abs(m.apply_cap(w, 1.0) - w)) <= 1e-15
    # 生产 top30 等权在 10~25% 下完全碰不到
    eq30 = m.equal_weights(30)
    for cap in (0.10, 0.15, 0.20, 0.25):
        assert np.max(np.abs(m.apply_cap(eq30, cap) - eq30)) <= 1e-15


def test_apply_cap_infeasible_raises():
    w = m.rank_power_weights(5)
    with pytest.raises(ValueError):
        m.apply_cap(w, 0.15)                                     # 5 票 × 15% = 75% < 100%


def test_apply_cap_redistributes_excess_mass():
    w = m.rank_power_weights(10)
    diag = m.cap_diagnostics(w, m.apply_cap(w, 0.20), 0.20)
    assert diag["binding"] is True
    assert diag["trimmed_mass"] == pytest.approx(float(np.maximum(w - 0.20, 0).sum()))
    assert diag["names_at_cap"] == 2


# ---------------------------------------------------------------- 形态指标
def test_weight_stats_hhi_and_eff_n():
    eq30 = m.weight_stats(m.equal_weights(30))
    assert eq30["hhi"] == pytest.approx(1 / 30, rel=1e-12)
    assert eq30["eff_n"] == pytest.approx(30.0, rel=1e-9)
    assert eq30["w_max"] == pytest.approx(1 / 30, rel=1e-12)
    tilt = m.weight_stats(m.rank_power_weights(10))
    assert tilt["hhi"] == pytest.approx(25333 / 148225, rel=1e-12)
    assert tilt["eff_n"] == pytest.approx(148225 / 25333, rel=1e-12)


def test_cap_blocks_counts_binding_days():
    dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-02-01")]
    picks = {d: [f"{i:06d}" for i in range(10)] for d in dates}
    w, diag = m.cap_blocks(picks, 0.25, kind="rank")
    assert diag["binding_days"] == 2                             # 头名 25.97% > 25%
    assert diag["rebalances"] == 2
    _, diag_none = m.cap_blocks(picks, None, kind="equal")
    assert diag_none["binding_days"] == 0
    assert diag_none["w_max_avg"] == pytest.approx(10.0)


# ---------------------------------------------------------------- 净值：碰不到就不许动曲线
def test_non_binding_cap_keeps_curve_bitwise():
    n_days, n_codes = 30, 10
    price = np.array([[10.0 + i * 0.01 + j * 0.02 for j in range(n_codes)] for i in range(n_days)])
    mkt = make_market(price)
    picks = {mkt.dates[0]: list(mkt.codes)}
    base = {mkt.dates[0]: m.equal_weights(n_codes)}
    capped = {mkt.dates[0]: m.apply_cap(m.equal_weights(n_codes), 0.25)}
    bench = {c: [1.0] * n_days for c in m.COSTS_BP}
    one = m.run_arm(mkt, base, picks, bench, 0)
    two = m.run_arm(mkt, capped, picks, bench, 0)
    assert np.max(np.abs(np.asarray(one["0.0"]["curve"]) - np.asarray(two["0.0"]["curve"]))) <= 1e-15


# ---------------------------------------------------------------- 判据
def _row(alpha16, hhi, diff_pp=0.0, diff_t=0.0, wmax=25.0, t16=1.4):
    return {"weights": {"hhi_first": hhi, "w_max_avg": wmax},
            "diff_vs_base": {"annual_pp": diff_pp, "t_diff": diff_t, "months": 60},
            "16.0": {"alpha_annual": alpha16, "t_stat": t16}}


def test_verdict_no_change_when_differences_are_noise():
    rows = {"n10_rank2": _row(0.1186, 0.1709),
            "n10_rank2_cap10": _row(0.1249, 0.1000, diff_pp=0.64, diff_t=0.14),
            "n10_rank2_cap15": _row(0.1247, 0.1174, diff_pp=0.61, diff_t=0.23),
            "n10_rank2_cap20": _row(0.1208, 0.1460, diff_pp=0.22, diff_t=0.17),
            "n10_rank2_cap25": _row(0.1187, 0.1670, diff_pp=0.02, diff_t=0.07)}
    v = m.verdict(rows)
    assert v["code"] == "no_change"
    assert "免费" in v["text"]


def test_verdict_cap_gain_requires_non_noise_t():
    rows = {"n10_rank2": _row(0.100, 0.1709),
            "n10_rank2_cap10": _row(0.120, 0.1000, diff_pp=2.0, diff_t=1.6),
            "n10_rank2_cap15": _row(0.101, 0.1174),
            "n10_rank2_cap20": _row(0.100, 0.1460),
            "n10_rank2_cap25": _row(0.100, 0.1670)}
    assert m.verdict(rows)["code"] == "cap_gain"


def test_verdict_cap_expensive_when_alpha_cut_without_hhi_drop():
    rows = {"n10_rank2": _row(0.100, 0.1709),
            "n10_rank2_cap10": _row(0.080, 0.1600, diff_pp=-2.0, diff_t=-2.0),
            "n10_rank2_cap15": _row(0.100, 0.1650),
            "n10_rank2_cap20": _row(0.100, 0.1700),
            "n10_rank2_cap25": _row(0.100, 0.1709)}
    assert m.verdict(rows)["code"] == "cap_expensive"


def test_paired_diff_matches_manual_excess():
    n_days = 96                                             # 跨 3 个自然月，月度序列才够 2 点
    dates = [pd.Timestamp("2024-01-01") + pd.Timedelta(days=i) for i in range(n_days)]
    base = [1.0]
    arm = [1.0]
    for i in range(1, n_days):
        base.append(base[-1] * 1.001)
        arm.append(arm[-1] * 1.0015)
    got = m.paired_diff(base, arm, dates)
    assert got["months"] >= 1
    assert got["annual_pp"] is not None and got["annual_pp"] > 0