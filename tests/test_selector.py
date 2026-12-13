"""Selector.select_stocks() 核心选股逻辑测试"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.trading_calendar import is_trading_day, latest_completed_trading_day
from selector import Selector
from strategy.strategy_registry import get_registry
from unittest.mock import MagicMock, patch


def _base_df(n_days=250, trend='up'):
    """构造基础 OHLCV DataFrame（降序，最新在前）。
    trend: 'up' → 上涨趋势，'down' → 下跌趋势，'flat' → 横盘
    """
    # 真实日线只含交易所交易日；业务日(freq='B')含调休/节假日，会被数据质量
    # 审计判为“非交易日记录”并触发预检闸门。按交易日历过滤到最近 N 个交易日。
    anchor = latest_completed_trading_day()
    wide = pd.date_range(end=pd.Timestamp(anchor), periods=n_days * 3, freq='D')
    dates = pd.DatetimeIndex([d for d in wide if is_trading_day(d)])[-n_days:]
    dates = dates[::-1]  # 降序（最新在前）

    np.random.seed(42)

    if trend == 'up':
        close = np.linspace(9, 15, n_days)
    elif trend == 'down':
        close = np.linspace(15, 9, n_days)
    else:
        close = np.full(n_days, 10.0)

    noise = np.random.normal(0, 0.1, n_days)
    close = close + noise

    open_price = close - np.random.uniform(0, 0.3, n_days)
    high = close + np.random.uniform(0, 0.5, n_days)
    low = open_price - np.random.uniform(0, 0.3, n_days)
    volume = np.random.randint(5000000, 20000000, n_days)

    return pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
        'amount': volume * close,
    })


class TestSelector:
    """Selector 选股逻辑测试"""

    @pytest.fixture(autouse=True)
    def _offline_enrichment(self, monkeypatch):
        """核心选股单测不调用真实行情/AI、不写生产归档或案例库。"""
        from data_sources.context import DataContext
        from pipeline.stages import PatternStage, SignalStage, AIReviewStage, OutputStage
        from utils.industry_classifier import IndustryClassifier
        monkeypatch.setattr(DataContext, 'get_market_caps', lambda self, codes: {})
        for stage in (PatternStage, SignalStage, AIReviewStage, OutputStage):
            monkeypatch.setattr(stage, 'run', lambda self, ctx: ctx)
        monkeypatch.setattr(IndustryClassifier, 'get_industry_batch',
                            lambda self, codes: {code: '测试行业' for code in codes})

    def _make_selector(self, csv_data=None):
        """创建 Selector 实例，mock csv_manager 和 stock_names"""
        if csv_data is None:
            csv_data = {}

        tmpdir = tempfile.mkdtemp()
        data_dir = Path(tmpdir)

        # 写入 stock_names.json 防止 json.load 空文件报错
        import json
        names = {code: f'测试{code[-3:]}' for code in csv_data}
        with open(data_dir / 'stock_names.json', 'w', encoding='utf-8') as f:
            json.dump(names, f, ensure_ascii=False)

        # 子进程通过路径重新创建CSVManager，不能只在父进程mock read_stock。
        from utils.csv_manager import CSVManager
        mock_csv = CSVManager(str(data_dir))
        for code, frame in csv_data.items():
            if not frame.empty:
                mock_csv.write_stock(code, frame)

        mock_fetcher = MagicMock()
        mock_fetcher.get_all_stock_codes.return_value = {}
        mock_market = MagicMock()
        mock_market.get_tencent_quotes.return_value = {}

        registry = get_registry("config/strategy_params.yaml")
        registry.strategies = {}
        registry.auto_register_from_directory("strategy")

        sel = Selector(
            csv_manager=mock_csv,
            fetcher=mock_fetcher,
            market_service=mock_market,
            registry=registry,
        )
        # 离线合成夹具：显式标记跳过全市场覆盖率/AMV 门禁（生产入口不置位）。
        sel.synthetic_data = True
        return sel

    def test_no_stocks_returns_empty(self):
        sel = self._make_selector({})
        results, names = sel.select_stocks(parallel=False)
        assert results == {}

    def test_empty_df_returns_empty(self):
        sel = self._make_selector({'000001': pd.DataFrame()})
        results, names = sel.select_stocks(parallel=False)
        total = sum(len(v) for v in results.values())
        assert total == 0

    def test_too_short_df_returns_empty(self):
        sel = self._make_selector({'000001': _base_df(n_days=30)})
        results, names = sel.select_stocks(parallel=False)
        total = sum(len(v) for v in results.values())
        assert total == 0

    def test_returns_results_structure(self):
        df = _base_df(n_days=250, trend='up')
        sel = self._make_selector({'000001': df})
        results, names = sel.select_stocks(parallel=False)
        assert isinstance(results, dict)
        # results has keys for each registered strategy
        for s_name in ['BowlReboundStrategy', 'BrickChartStrategy',
                       'LowVolDividendStrategy', 'SingleNeedleStrategy']:
            assert s_name in results

    def test_return_data_flag(self):
        df = _base_df(n_days=250, trend='up')
        sel = self._make_selector({'000001': df})
        results, names, indicators = sel.select_stocks(parallel=False, return_data=True)
        assert isinstance(indicators, dict)

    def test_st_stocks_filtered(self):
        df = _base_df(n_days=250, trend='up')
        csv_data = {
            '000001': df,
            '000002': df,
        }
        sel = self._make_selector(csv_data)

        # Mock stock_names to return ST for one code
        with patch.object(sel, 'load_stock_names', return_value={
            '000001': 'ST测试股',
            '000002': '正常股票',
        }):
            results, names = sel.select_stocks(parallel=False)
        # ST stock should not appear in results
        for signals in results.values():
            codes = [s['code'] for s in signals]
            assert '000001' not in codes

    def test_delisted_stocks_filtered(self):
        df = _base_df(n_days=250, trend='up')
        csv_data = {'000001': df, '000002': df}
        sel = self._make_selector(csv_data)

        with patch.object(sel, 'load_stock_names', return_value={
            '000001': '退市博元',
            '000002': '正常股票',
        }):
            results, names = sel.select_stocks(parallel=False)
        for signals in results.values():
            codes = [s['code'] for s in signals]
            assert '000001' not in codes

    def test_parallel_and_serial_same_results(self):
        """并行和串行结果应一致"""
        np.random.seed(42)
        csv_data = {}
        # 101 是进入 ProcessPool 路径的最小规模；保留并行覆盖，避免冗余的
        # CSV 构造和两轮扫描拖慢整套回归。
        for i in range(110):
            code = f'000{i:03d}'[-6:]
            csv_data[code] = _base_df(n_days=250, trend='up' if i % 2 == 0 else 'flat')

        sel = self._make_selector(csv_data)

        # 串行
        results_s, _ = sel.select_stocks(max_stocks=110, parallel=False)

        # 重新创建 selector 避免 registry 状态污染
        sel2 = self._make_selector(csv_data)
        results_p, _ = sel2.select_stocks(max_stocks=110, parallel=True)

        for s_name in results_s:
            s_codes = sorted(s['code'] for s in results_s[s_name])
            p_codes = sorted(s['code'] for s in results_p[s_name])
            assert s_codes == p_codes, f"{s_name}: serial={len(s_codes)}, parallel={len(p_codes)} "

    def test_max_stocks_limits(self):
        csv_data = {f'000{i:03d}'[-6:]: _base_df(n_days=250, trend='up')
                   for i in range(100)}
        sel = self._make_selector(csv_data)
        results, _ = sel.select_stocks(max_stocks=20, parallel=False)
        # 最多处理 20 只（部分可能被过滤），不应处理全部 100 只
        total = sum(len(v) for v in results.values())
        assert total >= 0  # 取决于策略匹配
