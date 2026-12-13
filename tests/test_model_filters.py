# -*- coding: utf-8 -*-
"""可投池过滤与横截面 rank-z 测试。"""
import numpy as np
import pandas as pd

from model import features, config


def _wide(value: float, n: int = 300) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(value, index=idx, columns=["c1", "c2", "c3", "c4", "c5"])


def test_eligible_mask_filters_each_rule():
    n = 300
    close = _wide(10.0)
    volume = _wide(1.0e6)
    amount = _wide(1.0e8)
    amt20 = _wide(1.0e8)
    prior = _wide(300.0)

    # c2 收盘价 < 2；c3 无成交；c4 20 日均额不足；c5 上市不足 250 日
    close["c2"] = 1.5
    volume["c3"] = 0.0
    amt20["c4"] = 1.0e7
    prior["c5"] = 100.0

    mask = features.eligible_mask(close, volume, amount, amt20, prior)
    last = mask.iloc[-1]
    assert last["c1"]
    assert not last["c2"]
    assert not last["c3"]
    assert not last["c4"]
    assert not last["c5"]


def test_rank_z_basic_properties():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, np.nan])
    z = features.rank_z(s)
    valid = z.dropna()
    assert len(valid) == 4
    assert abs(valid.mean()) < 1e-12
    # 高分股票 z 为正，低分 z 为负
    assert z.iloc[3] > 0
    assert z.iloc[0] < 0


def test_min_thresholds_match_config():
    assert config.MIN_BARS == 250
    assert config.MIN_CLOSE == 2.0
    assert config.MIN_AMT20 == 5.0e7
