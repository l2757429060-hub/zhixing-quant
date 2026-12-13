"""
技术指标单元测试 — MACD / KDJ / 基础函数 正确性验证
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest
from utils.technical import (
    MA, EMA, REF, LLV, HHV, EXIST,
    KDJ, calculate_macd, calculate_atr,
)


# ── 共用测试数据 ──
def _make_ohlc_df(prices, base_date="2025-01-02"):
    """从收盘价列表构建降序 OHLC DataFrame（模拟CSV存储格式：最新在前）"""
    n = len(prices)
    dates = pd.date_range(base_date, periods=n, freq="B")
    low_adj = [p * 0.97 for p in prices]
    high_adj = [p * 1.03 for p in prices]
    vol = [1000000 + i * 10000 for i in range(n)]
    data = {
        "date": list(dates)[::-1],      # 降序
        "open": [p * 0.99 for p in prices][::-1],
        "high": high_adj[::-1],
        "low": low_adj[::-1],
        "close": prices[::-1],
        "volume": vol[::-1],
    }
    return pd.DataFrame(data)


FIXTURE_PRICES = [
    10.0, 10.5, 11.0, 10.8, 11.2, 11.5, 12.0, 11.8, 12.3, 12.5,
    12.8, 13.0, 12.7, 13.3, 13.5, 14.0, 13.8, 14.2, 14.5, 15.0,
    14.8, 15.3, 15.5, 16.0, 15.7, 16.2, 16.5, 17.0, 16.8, 17.2,
]


# ═══════════════════════════════════════════
# MA / EMA / REF 基础测试
# ═══════════════════════════════════════════

class TestMA:
    def test_ma5_simple(self):
        """MA(5) 对降序序列的正确值"""
        # MA 假设降序输入（最新在前）
        s = pd.Series([20, 18, 16, 14, 12, 10], index=range(6))
        result = MA(s, 5)
        # 反转→正序 [10,12,14,16,18,20] → rolling(5).mean() →
        # [10, 11, 12, 13, 14, 16] → 反回降序 [16, 14, 13, 12, 11, 10]
        np.testing.assert_almost_equal(result.iloc[0], 16.0)  # 最新
        np.testing.assert_almost_equal(result.iloc[-1], 10.0)  # 最旧

    def test_ma_identity(self):
        """MA(1) = 原序列"""
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = MA(s, 1)
        np.testing.assert_array_almost_equal(result.values, s.values)


class TestEMA:
    def test_ema3(self):
        """EMA(3) 手动验算"""
        s = pd.Series([10, 12, 15, 14, 13])
        result = EMA(s, 3)
        # EMA(3): alpha=2/(3+1)=0.5, EMA[0]=s[0], EMA[i]=alpha*s[i]+(1-alpha)*EMA[i-1]
        # 由于降序反转→正序→反回，以 s.iloc[::-1] 即 [13,14,15,12,10] 为正序计算
        alpha = 0.5
        expected = [13]
        for v in [14, 15, 12, 10]:
            expected.append(alpha * v + (1 - alpha) * expected[-1])
        # 反回降序
        expected = expected[::-1]
        np.testing.assert_almost_equal(result.values[0], expected[0], decimal=6)


class TestREF:
    def test_ref1(self):
        """REF(series, 1) 前一个值"""
        s = pd.Series([5, 4, 3, 2, 1])
        result = REF(s, 1)
        # 降序 [5,4,3,2,1], REF1 是 "前一天" 即索引更大的，所以 [4,3,2,1,NaN]
        assert result.iloc[0] == 4
        assert result.iloc[1] == 3
        assert pd.isna(result.iloc[-1])


# ═══════════════════════════════════════════
# MACD 测试
# ═══════════════════════════════════════════

class TestMACD:
    def test_basic_shape(self):
        """MACD 输出列完整且行数匹配"""
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = calculate_macd(df)
        expected_cols = {"dif", "dif_raw", "dea", "macd",
                         "golden_cross", "death_cross",
                         "zero_below_second_golden", "zero_above_second_golden",
                         "dif_danger"}
        assert expected_cols.issubset(result.columns)
        assert len(result) == len(df)

    def test_dif_sign(self):
        """上升趋势中 DIF 最终应为正"""
        # 构建一个持续上涨的趋势，确保 DIF > 0
        up_prices = list(range(100, 150))
        df = _make_ohlc_df(up_prices)
        result = calculate_macd(df)
        # 最新值 (iloc[0] 因为降序) 的 DIF 应为正
        assert result["dif"].iloc[0] > 0, f"DIF={result['dif'].iloc[0]} should be positive"

    def test_golden_cross_exists(self):
        """金叉信号存在且逻辑正确"""
        # 用有涨有跌的数据确保出现金叉
        mix_prices = [10, 9, 8, 9, 10, 11, 12, 11, 10, 12,
                      14, 13, 15, 16, 18, 17, 19, 20, 22, 24]
        df = _make_ohlc_df(mix_prices)
        result = calculate_macd(df)
        # 存在金叉
        assert result["golden_cross"].any()

    def test_macd_short_data(self):
        """数据不足时不崩溃"""
        df = _make_ohlc_df([10, 11, 12])
        result = calculate_macd(df)
        assert len(result) == 3

    def test_macd_self_consistency(self):
        """MACD 柱 = (DIF - DEA) * 2 自洽性"""
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = calculate_macd(df)
        computed = (result["dif"] - result["dea"]) * 2
        np.testing.assert_array_almost_equal(result["macd"].values, computed.values, decimal=8)

    def test_dif_raw_vs_trend_dif(self):
        """trend_smooth=1 时趋势DIF应等于原始DIF"""
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = calculate_macd(df, trend_smooth=1)
        np.testing.assert_array_almost_equal(
            result["dif"].values, result["dif_raw"].values, decimal=8
        )


# ═══════════════════════════════════════════
# KDJ 测试
# ═══════════════════════════════════════════

class TestKDJ:
    def test_basic_shape(self):
        """KDJ 输出 K/D/J 三列"""
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = KDJ(df)
        assert list(result.columns) == ["K", "D", "J"]
        assert len(result) == len(df)

    def test_j_range(self):
        """J 值可能在 0-100 范围外（3K-2D 可超界），但不应该是极端异常值"""
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = KDJ(df)
        # J 值通常在 -20 到 120 之间
        assert result["J"].min() > -100
        assert result["J"].max() < 200

    def test_k_values_in_0_100(self):
        """K 和 D 值应在 0-100 范围内"""
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = KDJ(df)
        assert (result["K"] >= 0).all() and (result["K"] <= 100).all()
        assert (result["D"] >= 0).all() and (result["D"] <= 100).all()

    def test_kdj_ascending_vs_descending(self):
        """升序和降序输入应产生一致的 KDJ 值"""
        prices = [10, 11, 12, 11.5, 13, 14, 13.5, 15, 16, 16.5,
                  15, 17, 18, 17.5, 19, 20, 19.5, 21, 22, 23]
        n = len(prices)
        dates = pd.date_range("2025-01-02", periods=n, freq="B")
        vol = [1e6] * n

        # 降序版（CSV 存储格式）
        df_desc = pd.DataFrame({
            "date": list(dates)[::-1],
            "open": [p * 0.99 for p in prices][::-1],
            "high": [p * 1.03 for p in prices][::-1],
            "low": [p * 0.97 for p in prices][::-1],
            "close": prices[::-1],
            "volume": vol[::-1],
        })

        # 升序版
        df_asc = pd.DataFrame({
            "date": list(dates),
            "open": [p * 0.99 for p in prices],
            "high": [p * 1.03 for p in prices],
            "low": [p * 0.97 for p in prices],
            "close": prices,
            "volume": vol,
        })

        kdj_desc = KDJ(df_desc)
        kdj_asc = KDJ(df_asc)

        # 降序 iloc[0] = 最新日 = 升序 iloc[-1]
        np.testing.assert_almost_equal(kdj_desc["K"].iloc[0], kdj_asc["K"].iloc[-1], decimal=6)
        np.testing.assert_almost_equal(kdj_desc["D"].iloc[0], kdj_asc["D"].iloc[-1], decimal=6)
        np.testing.assert_almost_equal(kdj_desc["J"].iloc[0], kdj_asc["J"].iloc[-1], decimal=6)

    def test_kdj_short_data(self):
        """数据不足时不崩溃"""
        df = _make_ohlc_df([10, 11, 12])
        result = KDJ(df)
        assert len(result) == 3


# ═══════════════════════════════════════════
# LLV / HHV 测试
# ═══════════════════════════════════════════

class TestLLVHHV:
    def test_llv3(self):
        """LLV(3) 对降序序列的正确值"""
        # 降序 [5,3,7,2,4] → 反转为升序 [4,2,7,3,5]
        # rolling(3).min(): [4, 2, 2, 2, 3] → 反回降序 [3, 2, 2, 2, 4]
        s = pd.Series([5, 3, 7, 2, 4])
        result = LLV(s, 3)
        assert result.iloc[0] == 3  # 最新日：最近3天最低=3

    def test_hhv3(self):
        s = pd.Series([1, 2, 3, 2, 1])
        result = HHV(s, 3)
        # 降序反转后正序 [1,2,3,2,1], rolling(3).max(): [1,2,3,3,3]
        # 反回 [3,3,3,2,1]
        assert result.iloc[0] == 3


# ═══════════════════════════════════════════
# ATR 测试
# ═══════════════════════════════════════════

class TestATR:
    def test_atr_basic(self):
        df = _make_ohlc_df(FIXTURE_PRICES)
        result = calculate_atr(df, period=14)
        assert len(result) == len(df)
        assert result.min() >= 0
