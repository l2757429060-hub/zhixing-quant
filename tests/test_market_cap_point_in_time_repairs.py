"""Regression coverage for market-cap units and backtest point-in-time data."""
import json
from datetime import datetime

import pandas as pd

from backtest.engine import BacktestEngine
from data_sources.context import DataContext


class _TencentQuotes:
    def __init__(self, mcap_yi=50):
        self.mcap_yi = mcap_yi
        self.calls = []

    def get_tencent_quotes(self, codes, wait_time=None):
        self.calls.append((list(codes), wait_time))
        return {code: {'mcap_yi': self.mcap_yi} for code in codes}


def test_tencent_market_caps_are_exposed_and_cached_in_yuan(tmp_path):
    """Tencent 50亿元 must become the yuan-denominated B1 input, 5,000,000,000."""
    context = DataContext(str(tmp_path), enable_signals=False)
    quotes = _TencentQuotes(mcap_yi=50)
    context._market = quotes

    caps = context.get_market_caps(['000001'])

    assert caps == {'000001': 5_000_000_000}
    cache = json.loads((tmp_path / '.mcap_cache.json').read_text(encoding='utf-8'))
    assert cache['unit'] == 'yuan'
    assert cache['caps']['000001'] == 5_000_000_000

    assert context.get_market_caps(['000001']) == {'000001': 5_000_000_000}
    assert len(quotes.calls) == 1


def test_legacy_yi_cache_is_migrated_to_yuan_without_refetching(tmp_path):
    """The pre-unit cache format is known to contain Tencent mcap_yi values."""
    today = datetime.now().strftime('%Y-%m-%d')
    cache_file = tmp_path / '.mcap_cache.json'
    cache_file.write_text(
        json.dumps({'date': today, 'caps': {'000001': 50}}), encoding='utf-8')
    context = DataContext(str(tmp_path), enable_signals=False)
    quotes = _TencentQuotes(mcap_yi=999)
    context._market = quotes

    assert context.get_market_caps(['000001']) == {'000001': 5_000_000_000}

    migrated = json.loads(cache_file.read_text(encoding='utf-8'))
    assert migrated['version'] == 2
    assert migrated['unit'] == 'yuan'
    assert migrated['caps']['000001'] == 5_000_000_000
    assert quotes.calls == []


class _RecordingStrategy:
    def __init__(self):
        self.realtime_caps_calls = []

    def calculate_indicators(self, df, realtime_caps=None):
        self.realtime_caps_calls.append(realtime_caps)
        result = df.copy()
        result['recording_indicator'] = 1
        return result


def test_backtest_precomputation_never_passes_current_market_caps_to_strategy():
    """A historical run must not inject a current real-time market-cap snapshot."""
    engine = BacktestEngine(market_caps={'000001': 5_000_000_000})
    engine.data = {
        '000001': pd.DataFrame({
            'date': pd.date_range('2025-01-02', periods=3, freq='B'),
            'open': [10.0, 10.1, 10.2],
            'high': [10.2, 10.3, 10.4],
            'low': [9.9, 10.0, 10.1],
            'close': [10.1, 10.2, 10.3],
            'volume': [1000, 1100, 1200],
        })
    }
    # Mark this fixture as archived so the test exercises only strategy handoff,
    # rather than unrelated shared-indicator implementation details.
    engine._from_archive = {'000001'}
    strategy = _RecordingStrategy()

    engine.precompute_indicators([strategy])

    assert strategy.realtime_caps_calls == [None]
    assert engine.market_caps == {'000001': 5_000_000_000}
