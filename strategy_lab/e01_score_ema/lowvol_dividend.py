"""
低波红利策略 — 周线级别，Z哥战法「中后场」压舱石配置

核心逻辑：
  低波红利股不看日线看周线。
  J值到周线大负值（<-10）= 买点。
  周线MA多头 + 周线DIF>0 = 趋势确认。

选股条件（择时铁律）:
  1. 周线J < -10  → 极度超卖，弹簧压到最紧
  2. 周线MA20 > MA60 → 长期多头排列
  3. 周线DIF > 0 → 不是下跌趋势中的超卖陷阱
  4. 日线波动率 < 35% → 低波特征确认

出场条件:
  - 周线J > 80 → 超买，减仓
  - 周线DIF < 0 → 趋势走坏，清仓
  - 周线MA20 < MA60 → 破位，清仓
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.base_strategy import BaseStrategy


def resample_weekly(df):
    """日线→周线，取每周最后交易日"""
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df['week'] = df['date'].dt.isocalendar().year.astype(str) + '-' + \
                 df['date'].dt.isocalendar().week.astype(str).str.zfill(2)
    weekly = df.groupby('week').agg({
        'date': 'last', 'open': 'first', 'high': 'max',
        'low': 'min', 'close': 'last', 'volume': 'sum'
    }).reset_index(drop=True)
    weekly = weekly.sort_values('date').reset_index(drop=True)
    return weekly


def calculate_weekly_kdj(weekly_df, n=9, m1=3, m2=3):
    """周线KDJ"""
    high = weekly_df['high'].values
    low = weekly_df['low'].values
    close = weekly_df['close'].values
    length = len(close)
    k = np.zeros(length); d = np.zeros(length); j = np.zeros(length)
    for i in range(length):
        if i < n - 1:
            k[i] = 50; d[i] = 50; j[i] = 50
            continue
        hh = np.max(high[i - n + 1:i + 1])
        ll = np.min(low[i - n + 1:i + 1])
        rsv = (close[i] - ll) / (hh - ll + 1e-10) * 100
        k[i] = 2/3 * k[i-1] + 1/3 * rsv if i > 0 else rsv
        d[i] = 2/3 * d[i-1] + 1/3 * k[i] if i > 0 else k[i]
        j[i] = 3 * k[i] - 2 * d[i]
    return k, d, j


class LowVolDividendStrategy(BaseStrategy):
    """低波红利策略 — 周线择时"""

    def __init__(self, params=None):
        default_params = {
            'j_buy_threshold': -10,    # 周线J买入阈值（大负值，可通过params覆盖）
            'j_sell_threshold': 80,    # 周线J卖出阈值
            'max_volatility': 35,      # 日线最大波动率（%）
            'min_weekly_bars': 50,     # 最少周线数量
        }
        merged = {**default_params, **(params or {})}
        super().__init__("LowVolDividendStrategy", merged)

    def calculate_indicators(self, df, realtime_caps: dict = None):
        df = df.sort_values('date')

        # 周线
        weekly = resample_weekly(df)
        wk, dk, wj = calculate_weekly_kdj(weekly)
        weekly['w_k'] = wk; weekly['w_d'] = dk; weekly['w_j'] = wj
        weekly['w_ma20'] = weekly['close'].rolling(20).mean()
        weekly['w_ma60'] = weekly['close'].rolling(60).mean()
        # 周线DIF
        w_ema12 = weekly['close'].ewm(span=12, adjust=False).mean()
        w_ema26 = weekly['close'].ewm(span=26, adjust=False).mean()
        weekly['w_dif'] = w_ema12 - w_ema26
        weekly['w_dea'] = weekly['w_dif'].ewm(span=9, adjust=False).mean()

        # 日线波动率
        rets = df['close'].pct_change().dropna()
        df['daily_vol_60'] = rets.rolling(60).std() * np.sqrt(252) * 100

        # 合并周线指标回日线（前向填充）
        # 本周未完成时不能把周末完整指标回填到周中最后一根日线。
        # 周五休市时保守地从下一交易日使用该周指标。
        weekly['available_date'] = weekly['date'].dt.to_period('W-FRI').dt.end_time.dt.normalize()
        weekly_idx = weekly.set_index('available_date')
        df_idx = df.set_index('date')
        for col in ['w_k', 'w_d', 'w_j', 'w_ma20', 'w_ma60', 'w_dif', 'w_dea']:
            w_series = weekly_idx[col].reindex(df_idx.index, method='ffill')
            df[col] = w_series.values

        df = df.sort_values('date', ascending=False)
        return df

    def select_stocks(self, df, stock_name='') -> list:
        if df.empty or len(df) < 120:
            return []

        latest = df.iloc[0]
        close = float(latest.get('close', 0))
        if close <= 0:
            return []

        # 前置条件：知行趋势线 > 知行多空线（趋势向上确认）
        if latest.get('short_term_trend', 0) <= latest.get('bull_bear_line', 0):
            return []

        w_j = latest.get('w_j', None)
        w_ma20 = latest.get('w_ma20', None)
        w_ma60 = latest.get('w_ma60', None)
        w_dif = latest.get('w_dif', None)
        vol = latest.get('daily_vol_60', 100)

        if w_j is None or pd.isna(w_j):
            return []

        # === 择时铁律 ===
        # 1. 周线J < 买入阈值（大负值 = 弹簧压到最紧）
        j_buy = self.params['j_buy_threshold']
        if w_j >= j_buy:
            return []

        # 2. 周线MA多头排列
        if w_ma20 is None or w_ma60 is None or w_ma20 <= w_ma60:
            return []

        # 3. 周线DIF > 0（不是下跌趋势中的超卖陷阱）
        if w_dif is None or w_dif <= 0:
            return []

        # 4. 日线低波确认
        max_vol = self.params['max_volatility']
        if vol is None or pd.isna(vol) or vol > max_vol:
            return []

        # === 判断信号类型 ===
        reasons = [f'低波红利周线J={w_j:.1f}(≤{j_buy}超卖)']

        if w_j < -10:
            reasons.append('周线J<-10深度超卖')
        elif w_j < 0:
            reasons.append('周线J负值区，弹簧压缩中')

        # 周线金叉检查
        w_k = latest.get('w_k', 0)
        w_d = latest.get('w_d', 0)
        if w_k > w_d:
            reasons.append('★ 周线KD金叉确认')

        ma_diff = (w_ma20 - w_ma60) / w_ma60 * 100
        reasons.append(f'周线多头排列(MA20>MA60 {ma_diff:+.1f}%)')

        return [{
            'date': str(latest.get('date', ''))[:10],
            'close': round(close, 2),
            'J': round(float(w_j), 1),
            'category': 'lowvol_dividend',
            'reasons': reasons,
            'w_j': round(float(w_j), 1),
            'w_dif': round(float(w_dif), 3),
            'vol_60': round(float(vol), 1) if not pd.isna(vol) else 0,
        }]
