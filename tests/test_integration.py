"""
集成测试 — 选股 / 回测 / 数据更新冒烟
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta

from utils.csv_manager import CSVManager
from utils.technical import KDJ, calculate_macd, calculate_brick_chart, calculate_zhixing_trend
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy


def _make_test_csvs(data_dir, n_stocks=20, n_days=200):
    codes = []
    mgr = CSVManager(data_dir)
    rng = np.random.RandomState(42)
    for i in range(n_stocks):
        code = f"{600000 + i:06d}"
        codes.append(code)
        base = 10 + rng.randn() * 2
        trend = rng.choice([0.0001, 0, -0.0002], p=[0.5, 0.3, 0.2])
        prices = [base]
        # 交易日序列（引擎会拒绝周末等非交易日行情，此处对齐真实日历）
        dates = list(pd.bdate_range("2025-01-02", periods=n_days))
        for _ in range(1, n_days):
            prices.append(prices[-1] * (1 + rng.randn() * 0.03 + trend))
        high = [p * (1 + abs(rng.randn() * 0.02)) for p in prices]
        low = [p * (1 - abs(rng.randn() * 0.02)) for p in prices]
        vol = [int(1e7 + rng.rand() * 1e7) for _ in range(n_days)]
        df = pd.DataFrame({
            "date": dates[::-1],
            "open": [p * (1 + (rng.rand() - 0.5) * 0.01) for p in prices[::-1]],
            "high": high[::-1],
            "low": low[::-1],
            "close": prices[::-1],
            "volume": vol[::-1],
            "market_cap": [0] * n_days,
        })
        mgr.write_stock(code, df)
    return codes


class TestSelectionSmoke:
    def test_bowl_rebound_runs(self, tmp_path):
        data_dir = str(tmp_path / "data")
        codes = _make_test_csvs(data_dir, n_stocks=20, n_days=200)
        mgr = CSVManager(data_dir)
        strategy = BowlReboundStrategy()
        for code in codes:
            df = mgr.read_stock(code)
            if df.empty or len(df) < 60:
                continue
            # 从原始 df 出发追加指标列（不要覆盖原 df）
            df_ind = df.copy()
            trending = calculate_zhixing_trend(df)
            for col in trending.columns:
                df_ind[col] = trending[col].values
            kdj = KDJ(df)
            for col in kdj.columns:
                df_ind[col] = kdj[col].values
            macd = calculate_macd(df)
            for col in macd.columns:
                df_ind[col] = macd[col].values
            from utils.technical import REF
            prev_vol = REF(df['volume'], 1)
            prev_vol[prev_vol == 0] = 1
            df_ind['vol_ratio'] = df['volume'] / prev_vol
            sig = strategy.analyze_stock(code, f"test{code}", df_ind)
            assert sig is None or isinstance(sig, dict)

    def test_brick_chart_runs(self, tmp_path):
        data_dir = str(tmp_path / "data")
        codes = _make_test_csvs(data_dir, n_stocks=10, n_days=200)
        mgr = CSVManager(data_dir)
        strategy = BrickChartStrategy()
        for code in codes:
            df = mgr.read_stock(code)
            if df.empty or len(df) < 60:
                continue
            df_ind = df.copy()
            for col in calculate_zhixing_trend(df).columns:
                df_ind[col] = calculate_zhixing_trend(df)[col].values
            for col in KDJ(df).columns:
                df_ind[col] = KDJ(df)[col].values
            for col in calculate_macd(df).columns:
                df_ind[col] = calculate_macd(df)[col].values
            for col in calculate_brick_chart(df).columns:
                df_ind[col] = calculate_brick_chart(df)[col].values
            sig = strategy.analyze_stock(code, f"test{code}", df_ind)
            assert sig is None or isinstance(sig, dict)


class TestCSVUpdate:
    def test_write_read_dedup(self, tmp_path):
        data_dir = str(tmp_path / "data")
        mgr = CSVManager(data_dir)
        dates = pd.date_range("2025-01-05", periods=10, freq="B")
        df = pd.DataFrame({
            "date": list(dates)[::-1],
            "open": [10.0] * 10, "high": [10.5] * 10,
            "low": [9.5] * 10, "close": [10.2] * 10,
            "volume": [1e6] * 10, "market_cap": [0] * 10,
        })
        mgr.write_stock("600001", df)
        loaded = mgr.read_stock("600001")
        assert len(loaded) == 10
        assert loaded["date"].is_monotonic_decreasing

    def test_update_merges(self, tmp_path):
        data_dir = str(tmp_path / "data")
        mgr = CSVManager(data_dir)
        old_dates = pd.date_range("2025-01-05", periods=5, freq="B")
        old_df = pd.DataFrame({
            "date": list(old_dates)[::-1],
            "open": [10.0] * 5, "high": [10.5] * 5,
            "low": [9.5] * 5, "close": [10.2] * 5,
            "volume": [1e6] * 5, "market_cap": [0] * 5,
        })
        mgr.write_stock("600001", old_df)
        # 新数据从旧数据末日之后开始（无缝衔接），合并后不重不漏
        new_dates = pd.date_range("2025-01-13", periods=5, freq="B")
        new_df = pd.DataFrame({
            "date": list(new_dates)[::-1],
            "open": [11.0] * 5, "high": [11.5] * 5,
            "low": [10.5] * 5, "close": [11.2] * 5,
            "volume": [1e6] * 5, "market_cap": [0] * 5,
        })
        mgr.update_stock("600001", new_df)
        loaded = mgr.read_stock("600001")
        assert len(loaded) == 10

    def test_update_rejects_conflicting_same_day(self, tmp_path):
        """同日 OHLCV 冲突的增量必须被拒绝，且旧文件保持原样。"""
        import pytest as _pytest

        from utils.kline_schema import DailyBarConflictError

        data_dir = str(tmp_path / "data")
        mgr = CSVManager(data_dir)
        old_dates = pd.date_range("2025-01-05", periods=5, freq="B")
        old_df = pd.DataFrame({
            "date": list(old_dates)[::-1],
            "open": [10.0] * 5, "high": [10.5] * 5,
            "low": [9.5] * 5, "close": [10.2] * 5,
            "volume": [1e6] * 5, "market_cap": [0] * 5,
        })
        mgr.write_stock("600001", old_df)
        # 新数据与旧数据在 2025-01-10 重叠且 OHLCV 不同
        new_dates = pd.date_range("2025-01-10", periods=5, freq="B")
        new_df = pd.DataFrame({
            "date": list(new_dates)[::-1],
            "open": [11.0] * 5, "high": [11.5] * 5,
            "low": [10.5] * 5, "close": [11.2] * 5,
            "volume": [1e6] * 5, "market_cap": [0] * 5,
        })
        with _pytest.raises(DailyBarConflictError):
            mgr.update_stock("600001", new_df)
        # 旧文件保持原样
        loaded = mgr.read_stock("600001")
        assert len(loaded) == 5
        assert float(loaded.iloc[0]["close"]) == 10.2


class TestBacktestSmoke:
    def test_engine_runs(self, tmp_path):
        data_dir = str(tmp_path / "data")
        codes = _make_test_csvs(data_dir, n_stocks=5, n_days=150)
        mgr = CSVManager(data_dir)
        from backtest.engine import BacktestEngine
        engine = BacktestEngine(
            initial_cash=1_000_000, hold_days=10,
            take_profit=0.15, stop_loss=-0.05,
            max_positions=5, position_size=0.1,
        )
        strategy = BowlReboundStrategy()
        engine.load_data(mgr, codes, "2025-02-01", "2025-06-01", [strategy])
        engine.precompute_indicators([strategy])
        engine.run([strategy])
        summary = engine.summary()
        assert "error" not in summary
        assert summary["initial_cash"] == 1_000_000
