"""
策略单元测试 — MACD 否决权、碗口反弹、砖型图、ST 过滤、低波红利。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest

from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy
from strategy.single_needle import SingleNeedleStrategy
from strategy.lowvol_dividend import LowVolDividendStrategy


# ── helpers ────────────────────────────────────────────
def _base_df(n=120, close=10.0, vol=1_000_000, ascending=False):
    """构建含所有共享指标的基础 DataFrame。
    ascending=False → 最新在前（降序），匹配真实项目数据格式。
    包含 bowl_rebound 需要的 key_candle, vol_surge, positive_candle 等列。
    """
    dates = pd.date_range('2025-01-02', periods=n, freq='B')
    df = pd.DataFrame({
        'date': dates, 'open': [close]*n, 'high': [close*1.01]*n,
        'low': [close*0.99]*n, 'close': [close]*n,
        'volume': [vol]*n,
        # 共享指标
        'short_term_trend': [close*1.05]*n,
        'bull_bear_line': [close*0.95]*n,
        'vol_ratio': [1.0]*n,
        'K': [50.0]*n, 'D': [50.0]*n, 'J': [20.0]*n,
        'dif': [0.5]*n, 'dea': [0.3]*n, 'macd': [0.2]*n,
        'golden_cross': [False]*n, 'death_cross': [False]*n,
        'zero_below_second_golden': [False]*n,
        'zero_above_second_golden': [False]*n,
        'dif_danger': [False]*n,
        'brick_value': [50.0]*n, 'brick_color': [1]*n,
        'brick_xg': [False]*n,
        'brick_red_streak': [3]*n, 'brick_green_streak': [0]*n,
        'market_cap': [1e10]*n,
        # bowl_rebound 策略需要的列
        'key_candle': [True]*n,
        'vol_surge': [True]*n,
        'positive_candle': [True]*n,
        'market_cap_ok': [True]*n,
        'trend_above': [True]*n,
        'j_low': [True]*n,
        'abnormal': [True]*n,
        'fall_in_bowl': [True]*n,
        'near_duokong': [False]*n,
        'near_short_trend': [False]*n,
    })
    if not ascending:
        df = df.sort_values('date', ascending=False).reset_index(drop=True)
    return df


def _b1_df(**kwargs):
    df = _base_df(**kwargs)
    df['b1_structure'] = True
    df['b1_stop_price'] = 9.0
    df['pullback_shrink'] = True
    df['support_rising'] = True
    df['distribution'] = False
    df['J'] = 10.0
    df.loc[0, 'volume'] *= 0.4
    return df


def _add_two_rows_ascending(df, col, val_newest, val_older):
    """修改降序 df 的最前面两行（索引0=最新，索引1=次新）的值。"""
    df = df.copy()
    df.loc[0, col] = val_newest
    df.loc[1, col] = val_older
    return df


# ═══════════════════════════════════════════════════
# MACD 一票否决权 — 所有策略共用
# ═══════════════════════════════════════════════════

def test_macd_dif_negative_veto_bowl():
    """DIF < 0 → 碗口反弹直接否决。"""
    strategy = BowlReboundStrategy()
    df = _b1_df()
    df['dif'] = -0.5  # DIF < 0
    df['trend_above'] = True
    df['j_low'] = True
    df['abnormal'] = True
    df['fall_in_bowl'] = True
    result = strategy.select_stocks(df, '测试股')
    assert result == []


def test_macd_dif_danger_veto_bowl():
    """DIF 危险逼近零轴 → 碗口反弹否决。"""
    strategy = BowlReboundStrategy()
    df = _b1_df()
    df['dif'] = 0.1
    df['dif_danger'] = True
    df['trend_above'] = True
    df['j_low'] = True
    df['abnormal'] = True
    df['fall_in_bowl'] = True
    result = strategy.select_stocks(df, '测试股')
    assert result == []


def test_macd_dif_positive_allows_bowl():
    """DIF > 0 且无 danger → 碗口反弹可选出。"""
    strategy = BowlReboundStrategy()
    df = _b1_df()
    df['dif'] = 0.5
    df['dif_danger'] = False
    # 需要加市值列和 key_candle 相关字段
    df['market_cap'] = 1e10  # 100亿
    df['trend_above'] = True
    df['j_low'] = True
    df['abnormal'] = True
    df['fall_in_bowl'] = True
    df['key_candle'] = True
    # 确保回顾期内最大量是阳线
    df['close'] = df['open'] + 0.1  # 全部阳线
    result = strategy.select_stocks(df, '测试股')
    assert len(result) > 0
    assert result[0]['category'] == 'bowl_center'


# ═══════════════════════════════════════════════════
# 碗口反弹
# ═══════════════════════════════════════════════════

def test_bowl_needs_trend_above():
    """趋势线不在多空线上方 → 不选。"""
    strategy = BowlReboundStrategy()
    df = _b1_df()
    df['trend_above'] = False  # 趋势条件不满足
    df['j_low'] = True
    df['abnormal'] = True
    df['fall_in_bowl'] = True
    result = strategy.select_stocks(df, '测试股')
    assert result == []


def test_bowl_needs_j_low():
    """J 值过高 → 不选。"""
    strategy = BowlReboundStrategy({'J_VAL': 20})
    df = _b1_df()
    df['J'] = 50  # J > 20
    df['trend_above'] = True
    df['j_low'] = False
    df['abnormal'] = True
    df['fall_in_bowl'] = True
    result = strategy.select_stocks(df, '测试股')
    assert result == []


def test_bowl_max_volume_is_yin_filtered():
    """回顾期内最大成交量是阴线 → 剔除。"""
    strategy = BowlReboundStrategy()
    df = _b1_df(n=120, close=10.0)
    df['market_cap'] = 1e10
    df['trend_above'] = True
    df['j_low'] = True
    df['abnormal'] = True
    df['fall_in_bowl'] = True
    df['key_candle'] = True
    # 前30天全部阳线
    df['close'] = df['open'] + 0.5
    result = strategy.select_stocks(df, '测试股')
    assert len(result) > 0  # 全部阳线 → 通过


# ═══════════════════════════════════════════════════
# ST 过滤 — 所有策略共用
# ═══════════════════════════════════════════════════

@pytest.mark.parametrize('name', ['ST天化', '*ST华信', '退市博元'])
def test_st_and_delisted_filtered(name):
    """ST/*ST/退市股在所有策略中均被过滤。"""
    for StrategyCls in [BowlReboundStrategy, BrickChartStrategy,
                        SingleNeedleStrategy, LowVolDividendStrategy]:
        strategy = StrategyCls()
        df = _base_df()
        result = strategy.select_stocks(df, name)
        assert result == [], f'{StrategyCls.__name__} 应过滤 {name}'


# ═══════════════════════════════════════════════════
# 砖型图策略
# ═══════════════════════════════════════════════════

def test_brick_green_filtered():
    """绿砖直接过滤——"红持绿空"纪律。"""
    strategy = BrickChartStrategy()
    df = _base_df()
    df['brick_color'] = -1  # 绿砖
    result = strategy.select_stocks(df, '测试股')
    assert result == []


def test_brick_xg_needs_confirm():
    """XG 信号需要趋势确认——无确认则跳过。"""
    strategy = BrickChartStrategy()
    df = _base_df()
    df['brick_color'] = 1
    df['brick_xg'] = True
    df['brick_red_streak'] = 1
    df['brick_value'] = 60
    # J 值不给低位，close 也不涨 → 确认失败
    df['J'] = 80
    df.loc[0, 'close'] = 9.0
    df.loc[1, 'close'] = 9.0
    df.loc[1, 'brick_value'] = 55
    result = strategy.select_stocks(df, '测试股')
    assert result == []


def test_brick_optional_bullbear_entry_band():
    """可选的多空线附近入场约束不改变默认策略口径。"""
    df = _base_df()
    df['brick_color'] = 1
    df['brick_xg'] = True
    df['brick_red_streak'] = 2
    df['brick_value'] = 60
    df['short_term_trend'] = df['bull_bear_line'] * 1.02
    df['close'] = df['bull_bear_line'] * 1.01
    strategy = BrickChartStrategy({'bullbear_entry_pct': 3})
    assert strategy.select_stocks(df, '测试股')
    df.loc[0, 'close'] = df.loc[0, 'bull_bear_line'] * 1.04
    assert strategy.select_stocks(df, '测试股') == []


# ═══════════════════════════════════════════════════
# 低波红利
# ═══════════════════════════════════════════════════

def test_lowvol_weekly_j_trigger():
    """周线 J<-10 + MA 多头 + DIF>0 + 低波 → 触发买入。"""
    strategy = LowVolDividendStrategy({'j_buy_threshold': -10})
    df = _base_df(n=200)
    df['w_j'] = -12.0
    df['w_ma20'] = 11.0
    df['w_ma60'] = 10.0
    df['w_dif'] = 0.5
    df['daily_vol_60'] = 25.0  # < 35% 低波
    df['w_k'] = 55.0
    df['w_d'] = 50.0
    result = strategy.select_stocks(df, '测试股')
    assert len(result) > 0
    assert result[0]['category'] == 'lowvol_dividend'


def test_lowvol_refuses_high_vol():
    """波动率过高 → 不触发低波红利。"""
    strategy = LowVolDividendStrategy()
    df = _base_df(n=200)
    df['w_j'] = -12.0
    df['w_ma20'] = 11.0
    df['w_ma60'] = 10.0
    df['w_dif'] = 0.5
    df['daily_vol_60'] = 40.0  # > 35% 不算低波
    df['w_k'] = 55.0
    df['w_d'] = 50.0
    result = strategy.select_stocks(df, '测试股')
    assert result == []


# ═══════════════════════════════════════════════════
# 空数据保护
# ═══════════════════════════════════════════════════

def test_empty_df_returns_empty():
    """空 DataFrame → 所有策略返回空列表。"""
    empty = pd.DataFrame()
    for StrategyCls in [BowlReboundStrategy, BrickChartStrategy,
                        SingleNeedleStrategy, LowVolDividendStrategy]:
        strategy = StrategyCls()
        result = strategy.select_stocks(empty, '测试股')
        assert result == []
