# -*- coding: utf-8 -*-
"""复权结论复现测试：名义价格序列，无除权跳空；读入后日期升序。

跑法：.venv\\Scripts\\python.exe -m pytest tests/test_model_adjustment.py -q
"""
from pathlib import Path

import numpy as np
import pandas as pd

from model import config


ROOT = config.PROJECT_ROOT


def _load(code: str, board: str) -> pd.DataFrame:
    p = ROOT / "data" / board / f"{code}.csv"
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def test_market_cap_over_close_is_constant_shares():
    """601398：market_cap/close 为固定股本，变异系数 ≈ 0，close 未做复权调整。"""
    df = _load("601398", "60")
    shares = df["market_cap"] / df["close"]
    cv = shares.std() / shares.mean()
    assert cv < 1e-3, f"股本比例变异系数 {cv} 过大，疑似复权处理"


def test_no_ex_dividend_gap_in_jun_jul():
    """高股息股 6-7 月隔夜跳空不应出现 5% 以上除权缺口。"""
    for code, board in [("601398", "60"), ("600028", "60"),
                        ("601288", "60"), ("600519", "60")]:
        df = _load(code, board)
        prev_close = df["close"].shift(1)
        overnight = df["open"] / prev_close - 1.0
        jj = df["date"].dt.month.isin([6, 7])
        worst = overnight[jj].min()
        assert worst > -0.05, f"{code} 出现 {worst:.2%} 隔夜缺口，疑似除权事件"


def test_panel_loaded_ascending_by_date():
    """读入后按 date 升序（原始 CSV 为倒序），日期单调不减。"""
    df = _load("600000", "60")
    assert df["date"].is_monotonic_increasing
    assert df["date"].iloc[0] < df["date"].iloc[-1]


def test_amv_calendar_covers_data_window():
    amv = pd.read_csv(ROOT / "data" / "compass" / "0AMV_daily.csv")
    amv["date"] = pd.to_datetime(amv["date"])
    assert amv["date"].min() <= pd.Timestamp(config.DATA_START)
    assert amv["date"].max() >= pd.Timestamp("2026-12-01")
