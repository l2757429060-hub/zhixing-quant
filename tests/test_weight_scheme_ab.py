"""strategy_lab/weight_scheme_ab.py 的单测（q-402）。

锁死四件事：
1. 波动率只用调仓日及之前 VOL_WINDOW 个交易日，扩窗/未来数据不得回传；
2. 退化情形（全零方差、单票停牌/观测不足、协方差奇异）一律有限权重、和为 1，不出 NaN/inf；
3. 逆波动率与风险平价的方向性（低波动多配、对角阵时两者等价、有相关时等风险贡献）；
4. 「只换权重」没有污染净值：等权档与官方 nav_from_picks 逐位相同，换手拆解可加回总换手。
"""
import math

import numpy as np
import pandas as pd
import pytest

from research import quarterly_permutation_test as qp
from scripts import hold_band as hb
from strategy_lab import weight_scheme_ab as w


def make_market(prices, codes=None, start="2021-01-04"):
    price = np.asarray(prices, dtype=float)
    if price.ndim == 1:
        price = price[:, None]
    n_days, n_codes = price.shape
    codes = list(codes) if codes is not None else [f"{i:06d}" for i in range(n_codes)]
    dates = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(n_days)]
    return hb.Market(dates=dates, codes=codes, price=price, rankings={},
                     cidx={c: i for i, c in enumerate(codes)})


# ---------------------------------------------------------------- 收益 / 波动率
def test_log_returns_skip_suspension():
    r = w.log_returns([10.0, np.nan, 12.0, 13.0])
    assert r.shape == (3,)
    assert math.isnan(r[0]) and math.isnan(r[1])       # 缺价两端都不产生收益
    assert r[2] == pytest.approx(math.log(13.0 / 12.0))


def test_vol_window_uses_exactly_window_returns():
    mkt = make_market(np.linspace(10, 12, 40))
    frame = w.returns_window(mkt, 20, ["000000"], window=5)
    assert len(frame) == 5
    vols = w.estimate_vol(frame, min_obs=5)
    assert vols["000000"] == pytest.approx(float(frame["000000"].std(ddof=1)))


def test_vol_is_causal_no_lookahead():
    prefix = np.linspace(10, 14, 80)
    future = np.array([20.0, 8.0, 30.0])
    a = make_market(prefix)
    b = make_market(np.concatenate([prefix, future]))
    va = w.estimate_vol(w.returns_window(a, 79, ["000000"]))
    vb = w.estimate_vol(w.returns_window(b, 79, ["000000"]))
    assert va["000000"] == pytest.approx(vb["000000"], rel=1e-12)


def test_vol_window_drops_old_shock():
    prices = np.concatenate([np.full(90, 10.0), [12.0], np.full(30, 12.0)])
    mkt = make_market(prices)
    inside = w.estimate_vol(w.returns_window(mkt, 105, ["000000"], window=20))
    assert "000000" in inside                     # 冲击仍在 20 日窗内
    outside = w.estimate_vol(w.returns_window(mkt, 115, ["000000"], window=20))
    assert "000000" not in outside                # 冲击已滑出窗口 → 无方差


# ---------------------------------------------------------------- 退化情形
def test_all_zero_variance_falls_back_to_equal():
    mkt = make_market(np.full((60, 3), 10.0))
    frame = w.returns_window(mkt, 59, ["000000", "000001", "000002"])
    vols = w.estimate_vol(frame)
    assert vols == {}
    for scheme in ("inv_vol", "risk_parity"):
        weights = w.target_weights(scheme, list(frame.columns), frame, vols)
        assert np.allclose(weights, 1.0 / 3.0)


def test_suspended_code_gets_finite_fallback_weight():
    rng = np.random.default_rng(7)
    good = 10 * np.exp(np.cumsum(rng.normal(0, 0.01, 60)))
    susp = np.full(60, 10.0)
    susp[:45] = np.nan                            # 只剩 15 个有效收益 < MIN_OBS
    mkt = make_market(np.column_stack([good, susp]), codes=["000000", "000001"])
    frame = w.returns_window(mkt, 59, ["000000", "000001"])
    vols = w.estimate_vol(frame)
    assert list(vols) == ["000000"]
    for scheme in ("inv_vol", "risk_parity"):
        weights = w.target_weights(scheme, list(frame.columns), frame, vols)
        assert np.isfinite(weights).all()
        assert weights.sum() == pytest.approx(1.0)
        assert (weights >= 0).all()
        assert weights[1] > 0                     # 停牌票不是 0 权重/NaN


def test_risk_parity_singular_covariance_is_stable():
    rng = np.random.default_rng(11)
    r = rng.normal(0, 0.01, 60)
    frame = pd.DataFrame({"a": r, "b": r})        # 完全共线 → 协方差奇异
    vols = w.estimate_vol(frame)
    weights = w.risk_parity_weights(["a", "b"], frame, vols)
    assert np.isfinite(weights).all()
    assert weights.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- 方向性
def test_inv_vol_prefers_low_vol():
    weights = w.inv_vol_weights(["a", "b"], {"a": 0.01, "b": 0.02})
    assert weights[0] == pytest.approx(2.0 / 3.0)
    assert weights[1] == pytest.approx(1.0 / 3.0)


def test_risk_parity_on_diagonal_equals_inv_vol():
    r1 = 0.01 * np.array([1, -1, 1, -1] * 15)
    r2 = 0.02 * np.array([1, 1, -1, -1] * 15)     # 与 r1 的样本相关恰为 0
    frame = pd.DataFrame({"a": r1, "b": r2})
    vols = w.estimate_vol(frame)
    cov = w.covariance_matrix(frame, vols, shrink=0.0)
    rp = w.erc_weights(cov)
    iv = w.inv_vol_weights(["a", "b"], vols)
    assert rp == pytest.approx(iv, abs=1e-6)


def test_risk_parity_equalizes_risk_contributions():
    rng = np.random.default_rng(5)
    e = rng.normal(0, 0.01, 250)
    f = rng.normal(0, 0.02, 250)
    r1 = e
    r2 = 0.8 * e + 0.6 * f                        # 高波动 + 高相关
    frame = pd.DataFrame({"a": r1, "b": r2})
    vols = w.estimate_vol(frame)
    cov = w.covariance_matrix(frame, vols, shrink=0.0)
    weights = w.erc_weights(cov)
    rc = w.risk_contributions(weights, cov)
    assert np.allclose(rc, 1.0 / 2.0, atol=1e-6)
    assert weights.sum() == pytest.approx(1.0)


def test_weights_are_long_only_and_normalized():
    rng = np.random.default_rng(13)
    prices = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, (80, 5)), axis=0))
    codes = [f"{i:06d}" for i in range(5)]
    mkt = make_market(prices, codes=codes)
    frame = w.returns_window(mkt, 79, codes)
    vols = w.estimate_vol(frame)
    for scheme in w.SCHEMES:
        weights = w.target_weights(scheme, codes, frame, vols)
        assert np.isfinite(weights).all()
        assert weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert (weights >= 0).all()


# ---------------------------------------------------------------- 净值 / 换手
def test_nav_parity_with_reference_engine():
    rng = np.random.default_rng(21)
    prices = 10 * np.exp(np.cumsum(rng.normal(0, 0.01, (130, 4)), axis=0))
    codes = [f"{i:06d}" for i in range(4)]
    mkt = make_market(prices, codes=codes)
    dates = mkt.dates
    picks_by_date = {dates[0]: codes, dates[60]: codes[:3], dates[100]: codes}
    weights = {d: w.equal_weights(p) for d, p in picks_by_date.items()}
    cost = 0.0016
    mine = w.nav_with_weights(mkt, weights, picks_by_date, cost, 0)
    ref_curve, ref_turns = qp.nav_from_picks(mkt, picks_by_date, cost)
    assert np.allclose(mine["curve"], ref_curve, rtol=0, atol=1e-12)
    assert np.allclose(mine["turns"], ref_turns, rtol=0, atol=1e-12)


def test_turnover_decomposition_adds_up():
    prices = np.column_stack([np.linspace(10, 20, 40), np.linspace(20, 10, 40)])
    mkt = make_market(prices, codes=["000000", "000001"])
    d0, d1 = mkt.dates[0], mkt.dates[30]
    picks = {d0: ["000000", "000001"], d1: ["000000", "000001"]}
    # 同一名单、只把权重从 1/2,1/2 改成 1/3,2/3 → 换票段应为 0
    weights = {d0: np.array([0.5, 0.5]), d1: np.array([1.0 / 3.0, 2.0 / 3.0])}
    run = w.nav_with_weights(mkt, weights, picks, 0.0, 0)
    for turn, name, rew in zip(run["turns"], run["name_turns"], run["reweight_turns"]):
        assert name + rew == pytest.approx(turn, abs=1e-12)
    traded = [k for k, t in enumerate(run["turns"]) if t > 0]
    assert len(traded) == 2                      # 只有 d0 与 d1 两个调仓日
    assert run["name_turns"][traded[1]] == pytest.approx(0.0, abs=1e-12)
    assert run["reweight_turns"][traded[1]] > 0.1
