# -*- coding: utf-8 -*-
"""特征工程与标签。

特征口径（横截面 rank -> z-score 后入模；排序特征 10 个）：
- mom_20 / mom_60 : 20 / 60 日价格动量
- rev_5           : 5 日反转（取负：过去 5 日跌得多的得分高）
- vol_20          : 20 日收益波动率（取负）
- turn_5          : 5 日均换手
- turn_ratio      : 5 日均换手 / 60 日均换手
- amt_log         : 20 日均成交额取对数
- cap_log         : 总市值取对数
- dist_high       : close / 250 日最高价
- atr_pct         : 14 日 ATR / close
- amv_chg20       : 0AMV 20 日变化（仅择时，不进排序）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# ── 原始特征（时间序列，逐股滚动）─────────────────────────────

def compute_raw_features(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
                         amount: pd.DataFrame, turnover: pd.DataFrame,
                         market_cap: pd.DataFrame,
                         amv_close: pd.Series) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    ret1 = close.pct_change()

    feat: dict[str, pd.DataFrame] = {}
    feat["mom_20"] = close / close.shift(20) - 1.0
    feat["mom_60"] = close / close.shift(60) - 1.0
    feat["rev_5"] = -(close / close.shift(5) - 1.0)
    feat["vol_20"] = -ret1.rolling(20, min_periods=20).std()

    turn_5 = turnover.rolling(5, min_periods=5).mean()
    turn_60 = turnover.rolling(60, min_periods=60).mean()
    feat["turn_5"] = turn_5
    feat["turn_ratio"] = turn_5 / turn_60

    amt20 = amount.rolling(20, min_periods=20).mean()
    feat["amt_log"] = np.log(amt20.where(amt20 > 0))
    feat["cap_log"] = np.log(market_cap.where(market_cap > 0))

    feat["dist_high"] = close / high.rolling(250, min_periods=250).max()

    prev_close = close.shift(1)
    tr = np.maximum.reduce([
        (high - low).to_numpy(),
        (high - prev_close).abs().to_numpy(),
        (low - prev_close).abs().to_numpy(),
    ])
    tr_df = pd.DataFrame(tr, index=close.index, columns=close.columns)
    atr14 = tr_df.rolling(14, min_periods=14).mean()
    feat["atr_pct"] = atr14 / close

    amv_chg20 = amv_close / amv_close.shift(20) - 1.0
    return feat, amv_chg20


def labels(close: pd.DataFrame, hold_days: int = config.HOLD_DAYS
           ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """返回 (个股 h 日前向收益, 全市场等权 h 日前向收益, 超额收益)。"""
    fwd = close.shift(-hold_days) / close - 1.0
    mkt_ew = fwd.mean(axis=1)
    excess = fwd.sub(mkt_ew, axis=0)
    return fwd, mkt_ew, excess


# ── 横截面变换 ────────────────────────────────────────────────

def rank_z(row: pd.Series) -> pd.Series:
    """单期横截面：平均秩 -> 分位 -> 减均值除标准差（ddof=0）。NaN 保持 NaN。"""
    s = row.dropna()
    out = pd.Series(np.nan, index=row.index, dtype=float)
    if len(s) < 3:
        return out
    rank = s.rank(method="average")
    pct = rank / len(s)
    z = (pct - pct.mean()) / pct.std(ddof=0)
    out.loc[z.index] = z
    return out


def eligible_mask(close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame,
                  amt20: pd.DataFrame, prior_bars: pd.DataFrame,
                  ) -> pd.DataFrame:
    """逐日逐股可投池掩码（True = 通过过滤）。"""
    mask = (
        close.notna()
        & (close >= config.MIN_CLOSE)
        & volume.notna() & (volume > 0)
        & amount.notna() & (amount > 0)
        & (amt20 >= config.MIN_AMT20)
        & (prior_bars >= config.MIN_BARS)
    )
    return mask


def month_end_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """日历中每个月最后一个交易日。"""
    s = pd.Series(calendar, index=calendar)
    me = s.groupby([calendar.year, calendar.month]).last()
    return pd.DatetimeIndex(me.values)


def assemble_cross_section(feat: dict[str, pd.DataFrame], excess: pd.DataFrame,
                          date: pd.Timestamp, eligible: pd.Index
                          ) -> tuple[pd.DataFrame, pd.Series]:
    """取某日合格股票的特征矩阵（rank-z 后）与标签超额收益。"""
    raw = pd.DataFrame({f: feat[f].loc[date, eligible] for f in config.RANK_FEATURES})
    X = raw.apply(rank_z, axis=0)
    y = excess.loc[date, eligible]
    return X, y
