# -*- coding: utf-8 -*-
"""数据加载与统一交易日历。

口径要点（已前置核验，见 reports/model_v1_2026.md）：
- CSV 为“最新日期在前”的倒序，读入后按 date 升序排列；
- 个股停牌缺行，必须按 date reindex 到统一日历，禁止按行号/位置对齐；
- 价格为名义价格序列（未做复权处理），收益为价格收益、不含分红。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config

USECOLS = ["date", "open", "high", "low", "close", "volume",
           "amount", "turnover", "market_cap"]


def list_stock_files(data_root: Path | str | None = None,
                     boards: Tuple[str, ...] = config.BOARDS
                     ) -> List[Tuple[str, str, Path]]:
    """返回 [(code, board, path), ...]。"""
    root = Path(data_root) if data_root else config.DATA_ROOT
    out: List[Tuple[str, str, Path]] = []
    for board in boards:
        d = root / "data" / board
        if not d.exists():
            continue
        for p in sorted(d.glob("*.csv")):
            out.append((p.stem, board, p))
    return out


def load_amv(data_root: Path | str | None = None) -> pd.DataFrame:
    """0AMV 全市场等权指数（择时基准）。"""
    root = Path(data_root) if data_root else config.DATA_ROOT
    df = pd.read_csv(root / "data" / "compass" / "0AMV_daily.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_panel(data_root: Path | str | None = None,
               boards: Tuple[str, ...] = config.BOARDS,
               ) -> pd.DataFrame:
    """读入全部个股 K 线，返回长表（code, date, OHLCV...），按 code/date 升序。"""
    root = Path(data_root) if data_root else config.DATA_ROOT
    frames: List[pd.DataFrame] = []
    for code, board, p in list_stock_files(root, boards):
        try:
            df = pd.read_csv(p, usecols=USECOLS)
        except (ValueError, OSError):
            continue
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df["code"] = code
        df["board"] = board
        frames.append(df[["code", "board"] + USECOLS])
    if not frames:
        raise RuntimeError("未读到任何个股 CSV，请检查 data 目录")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)
    return panel


def build_calendar(amv: pd.DataFrame, start: str = config.DATA_START) -> pd.DatetimeIndex:
    """以 0AMV 交易日作为全市场统一日历。"""
    cal = amv.loc[amv["date"] >= pd.Timestamp(start), "date"].drop_duplicates()
    return pd.DatetimeIndex(cal.sort_values().reset_index(drop=True))


def to_wide(panel: pd.DataFrame, col: str,
            calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """长表 -> date × code 宽表，reindex 到统一日历（停牌日为 NaN）。"""
    wide = panel.pivot_table(index="date", columns="code", values=col)
    wide = wide.reindex(calendar)
    wide.index.name = "date"
    return wide


def prior_bar_count(close_wide: pd.DataFrame) -> pd.DataFrame:
    """每个交易日之前（不含当日）该股已有 K 线数，用于上市时长过滤。"""
    # cumsum 含当日；shift(1) 后即“之前”的计数
    return close_wide.notna().cumsum().shift(1).fillna(0).astype(float)
