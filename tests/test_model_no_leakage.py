# -*- coding: utf-8 -*-
"""无未来数据穿越证明（硬规矩 4）。

- 特征：截断到 t 日的数据复算 t 日及之前特征，与全量数据逐元素一致；
- 预测：同一预测日 t0，全量 vs 截断数据集 walk-forward 给出的分数逐元素一致。

若特征/预测在 t 日之后用到了未来信息，截断复算结果就会与全量不一致。
"""
import numpy as np
import pandas as pd

from model import config, data as data_mod, features as fm
from model.cli import walk_forward, Dataset


COLS = [f"x{i}" for i in range(30)]


def _make_dataset(n_days: int = 1000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")
    rets = rng.normal(0.0003, 0.015, size=(n_days, len(COLS)))
    close = pd.DataFrame(10.0 * np.exp(np.cumsum(rets, axis=0)),
                         index=dates, columns=COLS)
    high = close * 1.01
    low = close * 0.99
    volume = pd.DataFrame(rng.integers(1e7, 5e7, size=(n_days, len(COLS))),
                          index=dates, columns=COLS)
    amount = volume.to_numpy() * close.to_numpy()
    amount = pd.DataFrame(amount, index=dates, columns=COLS)
    turnover = pd.DataFrame(rng.uniform(0.1, 2.0, size=(n_days, len(COLS))),
                            index=dates, columns=COLS)
    market_cap = close * 1.0e9

    feat, amv_chg = fm.compute_raw_features(
        close, high, low, amount, turnover, market_cap,
        pd.Series(100.0, index=dates))
    fwd, mkt_ew, excess = fm.labels(close)
    amt20 = amount.rolling(20, min_periods=20).mean()
    prior = data_mod.prior_bar_count(close)
    eligible = fm.eligible_mask(close, volume, amount, amt20, prior)

    return Dataset(
        amv=pd.DataFrame(), calendar=pd.DatetimeIndex(dates),
        close=close, high=high, low=low, volume=volume, amount=amount,
        turnover=turnover, market_cap=market_cap, feat=feat,
        amv_chg20=amv_chg, fwd=fwd, mkt_ew=mkt_ew, excess=excess,
        eligible=eligible,
    )


def _slice_dataset(ds: Dataset, t: pd.Timestamp) -> Dataset:
    mask = ds.close.index <= t

    def sl(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[mask]

    close, high, low = sl(ds.close), sl(ds.high), sl(ds.low)
    amount, turnover, market_cap = sl(ds.amount), sl(ds.turnover), sl(ds.market_cap)
    feat, amv_chg = fm.compute_raw_features(
        close, high, low, amount, turnover, market_cap,
        pd.Series(100.0, index=close.index))
    fwd, mkt_ew, excess = fm.labels(close)
    amt20 = amount.rolling(20, min_periods=20).mean()
    prior = data_mod.prior_bar_count(close)
    eligible = fm.eligible_mask(close, sl(ds.volume), amount, amt20, prior)
    return Dataset(
        amv=pd.DataFrame(), calendar=close.index,
        close=close, high=high, low=low, volume=sl(ds.volume), amount=amount,
        turnover=turnover, market_cap=market_cap, feat=feat,
        amv_chg20=amv_chg, fwd=fwd, mkt_ew=mkt_ew, excess=excess,
        eligible=eligible,
    )


def test_features_match_after_truncation():
    full = _make_dataset()
    t0 = full.calendar[600]
    trunc = _slice_dataset(full, t0)
    for fname in config.RANK_FEATURES:
        fa = full.feat[fname].loc[:t0]
        fb = trunc.feat[fname]
        pd.testing.assert_frame_equal(fa, fb, atol=1e-10, check_dtype=False)


def test_predictions_match_after_truncation():
    full = _make_dataset()
    scores_full, _ = walk_forward(full)
    assert len(scores_full) > 0, "合成数据应能产生样本外预测月份"

    t0 = scores_full.index[len(scores_full) // 2]
    trunc = _slice_dataset(full, t0)
    scores_trunc, _ = walk_forward(trunc)

    common = scores_full.index.intersection(scores_trunc.index)
    assert len(common) > 0
    for d in common:
        a = scores_full.loc[d].dropna()
        b = scores_trunc.loc[d].dropna()
        idx = a.index.intersection(b.index)
        np.testing.assert_allclose(
            a.loc[idx].to_numpy(), b.loc[idx].to_numpy(), atol=1e-10)
