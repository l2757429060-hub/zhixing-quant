"""模拟盘成交时点与账务回归测试。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest

from simulation import SimAccount, SimBroker


class _DataContext:
    def __init__(self, df):
        self.df = df

    def get_stock_data(self, code):
        return self.df.copy()


def _market_data():
    return pd.DataFrame({
        'date': pd.to_datetime(['2025-01-02', '2025-01-03']),
        'open': [10.0, 10.5],
        'high': [10.2, 10.7],
        'low': [9.8, 10.3],
        'close': [10.0, 10.6],
        'volume': [1_000_000, 1_000_000],
    })


def test_signal_is_queued_then_filled_next_trading_day(tmp_path):
    account = SimAccount(str(tmp_path), initial_cash=100_000)
    broker = SimBroker(account)
    signal = {
        'code': '000001', 'name': '测试股', 'composite_score': 60,
        'strategies': ['BowlReboundStrategy'], 'reasons': ['test'],
    }
    ctx = _DataContext(_market_data())

    assert broker.execute_signals([signal], '2025-01-02') == 1
    broker.daily_settle(ctx, '2025-01-02')
    assert account.positions == {}
    assert len(account.pending_orders) == 1

    broker.daily_settle(ctx, '2025-01-03')
    assert account.pending_orders == []
    assert account.positions['000001']['entry_price'] == pytest.approx(10.5 * 1.002)


def test_partial_exit_reduces_shares_and_does_not_double_count_cash(tmp_path):
    account = SimAccount(str(tmp_path), initial_cash=100_000)
    assert account.open_position('000001', '测试股', '2025-01-02', 10.0, 1000, 'B1')
    assert account.reduce_position('000001', '2025-01-03', 11.0, 500)
    assert account.positions['000001']['shares'] == 500

    assert account.close_position('000001', '2025-01-06', 12.0, 'take_profit')
    expected_cash = (
        100_000 - 10_005
        + (500 * 11.0 - 5 - 500 * 11.0 * 0.0005)
        + (500 * 12.0 - 5 - 500 * 12.0 * 0.0005)
    )
    assert account.cash == pytest.approx(expected_cash)
    assert account.closed_trades[-1]['shares'] == 1000
