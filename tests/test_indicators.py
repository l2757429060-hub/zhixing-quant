"""
Regression tests for technical indicators.

Key design assumption in this project: data is stored newest-first (descending).
All MA/EMA/LLV/HHV functions internally reverse, compute, then reverse back.
Tests use descending data to match real project usage.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest

from utils.technical import (
    MA, EMA, SMA, LLV, HHV, REF, EXIST,
    KDJ, calculate_macd, calculate_brick_chart, calculate_zhixing_trend,
)


# ── helpers ────────────────────────────────────────────
def _make_ohlcv(prices, dates=None, volume=None, ascending=True):
    """Build OHLCV DataFrame. ascending=True = oldest first."""
    n = len(prices)
    if dates is None:
        dates = pd.date_range('2026-01-01', periods=n, freq='B')
    df = pd.DataFrame({
        'date': dates,
        'open':  prices,
        'high':  prices,   # caller should set these if they want spread
        'low':   prices,
        'close': prices,
        'volume': volume or [1000000] * n,
    })
    if not ascending:
        df = df.sort_values('date', ascending=False).reset_index(drop=True)
    return df


def _make_ohlcv_candles(closes, highs, lows, dates=None, ascending=True):
    """Build OHLCV with explicit high/low per bar."""
    n = len(closes)
    if dates is None:
        dates = pd.date_range('2026-01-01', periods=n, freq='B')
    df = pd.DataFrame({
        'date': dates,
        'open':  closes,
        'high':  highs,
        'low':   lows,
        'close': closes,
        'volume': [1000000] * n,
    })
    if not ascending:
        df = df.sort_values('date', ascending=False).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════
# MA / EMA / SMA  (all assume descending input)
# ═══════════════════════════════════════════════════

def test_ma_descending():
    """MA(3) on descending [5,4,3,2,1] → window looks forward in time."""
    # newest=5, oldest=1. MA(3) at index 0: [5,4,3] avg=4
    # index 1: [4,3,2] avg=3, index 2: [3,2,1] avg=2
    # index 3: [2,1] avg=1.5, index 4: [1] avg=1
    s = pd.Series([5., 4., 3., 2., 1.])
    result = MA(s, 3)
    expected = [4., 3., 2., 1.5, 1.]
    for r, e in zip(result, expected):
        assert abs(r - e) < 0.01


def test_ema_value_matches_hand_calc():
    """EMA on descending — spot-check against manual computation."""
    s = pd.Series([10., 9., 8.])  # newest=10, older=9, oldest=8
    result = EMA(s, 3)
    # Internal: reverses to [8,9,10], ewm(span=3):
    # i=0: 8
    # i=1: 9*0.5 + 8*0.5 = 8.5
    # i=2: 10*0.5 + 8.5*0.5 = 9.25
    # Reverse back: [9.25, 8.5, 8.0]
    assert abs(result.iloc[0] - 9.25) < 0.01
    assert abs(result.iloc[2] - 8.0) < 0.01


def test_sma_basic():
    """SMA(X, 3, 1): Y[i] = (X[i]*1 + Y[i-1]*2) / 3"""
    X = pd.Series([50., 60., 70., 80.])
    result = SMA(X, 3, 1)
    # i=0: 50
    # i=1: (60 + 50*2)/3 = 53.33
    # i=2: (70 + 53.33*2)/3 = 58.89
    # i=3: (80 + 58.89*2)/3 = 65.93
    assert abs(result.iloc[0] - 50.0) < 0.5
    assert abs(result.iloc[1] - 53.33) < 0.5
    assert abs(result.iloc[2] - 58.89) < 0.5
    assert abs(result.iloc[3] - 65.93) < 0.5


# ═══════════════════════════════════════════════════
# LLV / HHV  (descending input)
# ═══════════════════════════════════════════════════

def test_llv_descending():
    """LLV on descending — window looks forward (to older bars)."""
    # new → old: [3, 1, 4, 2, 5]
    # llv(3): i0=[3,1,4]min=1, i1=[1,4,2]min=1, i2=[4,2,5]min=2
    #         i3=[2,5]min=2, i4=[5]min=5
    s = pd.Series([3., 1., 4., 2., 5.])
    result = LLV(s, 3)
    expected = [1., 1., 2., 2., 5.]
    for r, e in zip(result, expected):
        assert abs(r - e) < 0.01


def test_hhv_descending():
    """HHV on descending — window looks forward."""
    # new → old: [3, 1, 4, 2, 5]
    # hhv(3): i0=[3,1,4]max=4, i1=[1,4,2]max=4, i2=[4,2,5]max=5
    #         i3=[2,5]max=5, i4=[5]max=5
    s = pd.Series([3., 1., 4., 2., 5.])
    result = HHV(s, 3)
    expected = [4., 4., 5., 5., 5.]
    for r, e in zip(result, expected):
        assert abs(r - e) < 0.01


# ═══════════════════════════════════════════════════
# REF / EXIST
# ═══════════════════════════════════════════════════

def test_ref_descending():
    """REF(series, 1) on descending → shifts to older bar."""
    s = pd.Series([10., 20., 30.])  # newest=10, middle=20, oldest=30
    result = REF(s, 1)
    # Internal: reverse [30,20,10] → shift(1) [NaN,30,20] → reverse [20,30,NaN]
    assert abs(result.iloc[0] - 20.) < 0.01
    assert abs(result.iloc[1] - 30.) < 0.01
    assert pd.isna(result.iloc[2])


def test_exist_descending():
    """EXIST looks forward in time on descending data."""
    cond = pd.Series([False, True, False, False, False])
    # descending: i0(newest)=F, i1=T, i2=F, i3=F, i4(oldest)=F
    # rolling(3): i0:[F,T,F]=T, i1:[T,F,F]=T, i2:[F,F,F]=F, i3:[F,F]=F, i4:[F]=F
    result = EXIST(cond, 3)
    assert result.iloc[0] == True
    assert result.iloc[1] == True
    assert result.iloc[2] == False


# ═══════════════════════════════════════════════════
# KDJ
# ═══════════════════════════════════════════════════

def test_kdj_constant_price():
    """All bars identical → RSV=50, K→50, D→50, J→50."""
    closes = [20.] * 30
    highs  = [20.] * 30
    lows   = [20.] * 30
    df = _make_ohlcv_candles(closes, highs, lows)
    result = KDJ(df, n=9, m1=3, m2=3)
    last = result.iloc[0]
    assert 49 < last['K'] < 51
    assert 49 < last['D'] < 51
    assert abs(last['J'] - 50) < 2


def test_kdj_oscillation_high_j():
    """Sharp up move → J should spike high at the newest bar."""
    closes = [30.] * 20 + [32, 35, 38, 42, 46, 50, 55, 60, 66, 72]
    highs  = [c * 1.15 for c in closes]
    lows   = [c * 0.85 for c in closes]
    df = _make_ohlcv_candles(closes, highs, lows)
    result = KDJ(df, n=9, m1=3, m2=3)
    newest = result.iloc[-1]  # ascending data: last row = newest
    assert newest['J'] > 70, f"Expected J>70 at rally peak, got {newest['J']:.1f}"


def test_kdj_oscillation_low_j():
    """Sharp drop → J should be very low at the newest bar."""
    closes = [70.] * 20 + [66, 60, 55, 50, 46, 42, 38, 35, 32, 28]
    highs  = [c * 1.15 for c in closes]
    lows   = [c * 0.85 for c in closes]
    df = _make_ohlcv_candles(closes, highs, lows)
    result = KDJ(df, n=9, m1=3, m2=3)
    newest = result.iloc[-1]
    assert newest['J'] < 30, f"Expected J<30 at drop trough, got {newest['J']:.1f}"


def test_kdj_ascending_vs_descending():
    """KDJ newest-bar value identical regardless of input ordering."""
    closes = [22., 24., 23., 25., 26., 24., 28., 30., 29., 31.,
              30., 33., 35., 32., 34., 36., 38., 37., 40., 39.]
    highs  = [c + 2.5 for c in closes]
    lows   = [c - 2.5 for c in closes]
    df_asc  = _make_ohlcv_candles(closes, highs, lows, ascending=True)
    df_desc = _make_ohlcv_candles(closes, highs, lows, ascending=False)
    r_asc  = KDJ(df_asc, n=9, m1=3, m2=3)
    r_desc = KDJ(df_desc, n=9, m1=3, m2=3)
    # newest bar: r_asc.iloc[-1] (last row in ascending) = r_desc.iloc[0] (first row in descending)
    assert abs(r_asc.iloc[-1]['J'] - r_desc.iloc[0]['J']) < 0.01


# ═══════════════════════════════════════════════════
# MACD
# ═══════════════════════════════════════════════════

def test_macd_dif_positive_in_uptrend():
    """Steady uptrend → DIF positive at the newest bar."""
    closes = [20. + i * 2 for i in range(60)]  # 60 bars, 20 → 138
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_macd(df, fast=12, slow=26, signal=9, trend_smooth=1)
    # ascending data: newest is iloc[-1]
    newest = result.iloc[-1]
    assert newest['dif'] > 0, f"DIF={newest['dif']:.4f} should be positive"
    assert newest['dif_raw'] > 0


def test_macd_dif_negative_in_downtrend():
    """Steady downtrend → DIF negative at the newest bar."""
    closes = [100. - i * 2 for i in range(60)]  # 60 bars, 100 → -18 (but min 2)
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_macd(df, fast=12, slow=26, signal=9, trend_smooth=1)
    newest = result.iloc[-1]
    assert newest['dif'] < 0, f"DIF={newest['dif']:.4f} should be negative"


def test_macd_golden_cross_detection():
    """Price dips then rebounds → golden cross appears."""
    closes = [30.] * 20 + [30, 29, 28, 27, 26, 25, 24, 23, 24, 26, 28, 30, 32, 34, 36]
    highs  = [c + 1.5 for c in closes]
    lows   = [c - 1.5 for c in closes]
    df = _make_ohlcv_candles(closes, highs, lows)
    result = calculate_macd(df, fast=12, slow=26, signal=9, trend_smooth=1)
    assert result['golden_cross'].any(), "Expected at least one golden cross"


def test_macd_death_cross_detection():
    """Price peaks then drops → death cross appears."""
    closes = [20, 22, 25, 28, 31, 34, 36, 38, 39, 40,
              39, 37, 34, 31, 28, 25, 23, 22, 21, 20] + [18.] * 15
    highs  = [c + 1.5 for c in closes]
    lows   = [c - 1.5 for c in closes]
    df = _make_ohlcv_candles(closes, highs, lows)
    result = calculate_macd(df, fast=12, slow=26, signal=9, trend_smooth=1)
    assert result['death_cross'].any(), "Expected at least one death cross"


def test_macd_returns_all_columns():
    """All expected columns present."""
    closes = [25.] * 50
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_macd(df)
    expected = {'dif', 'dif_raw', 'dea', 'macd',
                'golden_cross', 'death_cross',
                'zero_below_second_golden', 'zero_above_second_golden', 'dif_danger'}
    assert expected.issubset(set(result.columns))


def test_macd_ascending_vs_descending():
    """MACD newest-bar values identical regardless of input ordering."""
    closes = [30.]*10 + [28, 26, 24, 22, 20, 22, 25, 28, 32, 35, 38, 40, 38, 36, 34]
    highs  = [c + 1.5 for c in closes]
    lows   = [c - 1.5 for c in closes]
    df_asc  = _make_ohlcv_candles(closes, highs, lows, ascending=True)
    df_desc = _make_ohlcv_candles(closes, highs, lows, ascending=False)
    r_asc  = calculate_macd(df_asc)
    r_desc = calculate_macd(df_desc)
    # newest = last row in asc, first row in desc
    assert abs(r_asc.iloc[-1]['dif'] - r_desc.iloc[0]['dif']) < 0.02
    assert abs(r_asc.iloc[-1]['dea'] - r_desc.iloc[0]['dea']) < 0.02


# ═══════════════════════════════════════════════════
# Brick Chart
# ═══════════════════════════════════════════════════

def test_brick_chart_returns_expected_columns():
    df = _make_ohlcv_candles([25.] * 40, [25.] * 40, [25.] * 40)
    result = calculate_brick_chart(df)
    for c in ['brick_value', 'brick_color', 'brick_xg']:
        assert c in result.columns
    assert result['brick_color'].isin([-1, 0, 1]).all()


def test_brick_chart_xg_never_on_first_chronological_bar():
    """XG requires a prior bar to compare → oldest chronological bar never has XG."""
    closes = [25.] * 30
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_brick_chart(df)
    # Internally sorts by date ascending, so oldest bar is first in sorted order
    sorted_by_date = result.sort_index()
    assert not sorted_by_date.iloc[0]['brick_xg']


def test_brick_chart_same_length():
    closes = [25.] * 50
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_brick_chart(df)
    assert len(result) == len(df)


# ═══════════════════════════════════════════════════
# Zhixing Trend Lines
# ═══════════════════════════════════════════════════

def test_zhixing_trend_returns_both_lines():
    closes = [30.] * 40
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_zhixing_trend(df)
    assert 'short_term_trend' in result.columns
    assert 'bull_bear_line' in result.columns
    assert len(result) == len(df)


def test_zhixing_constant_price():
    """All prices equal → both lines = price."""
    closes = [50.] * 40
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_zhixing_trend(df)
    last = result.iloc[0]
    assert abs(last['short_term_trend'] - 50.) < 0.01
    assert abs(last['bull_bear_line'] - 50.) < 0.01


def test_zhixing_uptrend_responsiveness():
    """Rising trend → newest bar: both trend lines track the uptrend, above the initial price."""
    closes = [20. + i * 1.5 for i in range(60)]  # 60 bars, accelerating
    df = _make_ohlcv_candles(closes, closes, closes)
    result = calculate_zhixing_trend(df)
    newest = result.iloc[-1]
    oldest = result.iloc[0]
    # In an uptrend, the newest values should exceed the oldest
    assert newest['short_term_trend'] > oldest['short_term_trend']
    assert newest['bull_bear_line'] > oldest['bull_bear_line']
    # Both should be well above the starting price
    assert newest['short_term_trend'] > 40
    assert newest['bull_bear_line'] > 30
