"""4/3/3 桶策略袖套的单测（不依赖真实行情）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strategy.bucket_portfolio import (
    LowVolTrendStrategy, PolicyLeaderStrategy, add_features, lowvol_pass, policy_pass,
)
from strategy.strategy_registry import StrategyRegistry


def make_df(n=300, drift=0.001, vol=0.008, cap=2e10):
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    rng = np.random.default_rng(7)
    close = 10 * np.cumprod(1 + drift + rng.normal(0, vol, n))
    return pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.02, "low": close * 0.98,
        "close": close, "volume": 1e7, "amount": 1e9, "turnover": 1.0,
        "market_cap": cap,
    })


LP = {"max_vol": 0.30, "min_amount": 3e7, "min_price": 2.0}
PP_PROXY = {"mode": "proxy", "min_vol": 0.30, "max_vol": 0.70, "min_cap": 1e10,
            "min_amount": 5e7, "min_price": 2.0, "industries": ["电子"]}
PP_POLICY = {**PP_PROXY, "mode": "policy"}


def test_add_features_no_lookahead():
    df = make_df()
    full = add_features(df).sort_values("date").reset_index(drop=True)
    cut = add_features(df[df["date"] <= df["date"].iloc[-30]]).sort_values("date").reset_index(drop=True)
    for col in ("ma_long", "vol_long", "mom_long", "amt_avg"):
        assert np.isclose(full.iloc[-30][col], cut.iloc[-1][col], equal_nan=True)


def test_lowvol_pass_rejects_high_vol_and_weak_trend():
    row = pd.Series({"close": 12.0, "ma_long": 10.0, "vol_long": 0.20,
                     "mom_long": 0.10, "amt_avg": 1e8})
    assert lowvol_pass(row, LP)
    assert not lowvol_pass(pd.Series({**row.to_dict(), "vol_long": 0.45}), LP)
    assert not lowvol_pass(pd.Series({**row.to_dict(), "ma_long": 13.0}), LP)
    assert not lowvol_pass(pd.Series({**row.to_dict(), "mom_long": -0.02}), LP)


def test_policy_pass_proxy_vs_policy_fail_closed():
    row = pd.Series({"close": 12.0, "ma_long": 10.0, "vol_long": 0.40,
                     "mom_long": 0.10, "amt_avg": 1e8, "cap": 2e10})
    assert policy_pass(row, PP_PROXY)
    assert not policy_pass(row, {**PP_PROXY, "min_cap": 3e10})
    assert not policy_pass(row, PP_POLICY, industry=None)
    assert not policy_pass(row, PP_POLICY, industry="沪市主板")
    assert policy_pass(row, PP_POLICY, industry="电子")


def test_select_stocks_emits_score_and_category():
    df_low = add_features(make_df(vol=0.008)).reset_index(drop=True)
    sig = LowVolTrendStrategy().select_stocks(df_low, "测试")
    assert sig and sig[0]["category"] == "lowvol_trend" and sig[0]["score"] < 0
    df_pol = add_features(make_df(vol=0.02, drift=0.01, cap=3e10)).reset_index(drop=True)
    pol = PolicyLeaderStrategy().select_stocks(df_pol, "测试")
    assert pol and pol[0]["category"] == "policy_leader"


def test_registry_registers_bucket_sleeves():
    reg = StrategyRegistry(params_file="config/strategy_params.yaml")
    reg.auto_register_from_directory("strategy")
    assert reg.get_strategy("LowVolTrendStrategy") is not None
    assert reg.get_strategy("PolicyLeaderStrategy") is not None
