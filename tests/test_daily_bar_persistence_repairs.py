"""Regression coverage for safe daily-bar CSV persistence."""

import pandas as pd
import pytest

from utils.csv_manager import CSVManager
from utils.kline_schema import DailyBarConflictError, normalize_kline


def _bars(dates, *, close=10.0):
    return pd.DataFrame({
        'date': dates,
        'open': 10.0,
        'high': 10.5,
        'low': 9.5,
        'close': close,
        'volume': 1_000_000,
        'amount': 10_000_000,
        'turnover': 1.5,
        'market_cap': 5_000_000_000,
    })


def test_normalize_kline_canonicalizes_intraday_daily_timestamps():
    raw = _bars(['2026-05-25 00:00:00', '2026-05-25 15:00:00'])

    normalized = normalize_kline(raw, 'tdx', volume_factor=1.0)

    assert normalized['date'].tolist() == [
        pd.Timestamp('2026-05-25'), pd.Timestamp('2026-05-25')
    ]


def test_exact_0000_and_1500_same_day_bars_collapse_to_one_daily_row(tmp_path):
    manager = CSVManager(tmp_path)
    manager.write_stock(
        '000001', _bars(['2026-05-25 00:00:00', '2026-05-25 15:00:00'])
    )

    saved = manager.read_stock('000001')
    assert len(saved) == 1
    assert saved.loc[0, 'date'] == pd.Timestamp('2026-05-25')


@pytest.mark.parametrize('column', ['open', 'high', 'low', 'close', 'volume'])
def test_update_conflicting_same_day_ohlcv_preserves_existing_csv(tmp_path, column):
    manager = CSVManager(tmp_path)
    manager.write_stock('000001', _bars(['2026-05-25']))
    path = manager.get_stock_path('000001')
    before = path.read_bytes()

    incoming = _bars(['2026-05-25 15:00:00'])
    incoming.loc[0, column] += 1

    with pytest.raises(DailyBarConflictError, match='OHLCV 冲突'):
        manager.update_stock('000001', incoming)

    assert path.read_bytes() == before


def test_conflicting_input_does_not_overwrite_existing_csv(tmp_path):
    manager = CSVManager(tmp_path)
    manager.write_stock('000001', _bars(['2026-05-26']))
    path = manager.get_stock_path('000001')
    before = path.read_bytes()

    conflicting = _bars(['2026-05-25 00:00:00', '2026-05-25 15:00:00'])
    conflicting.loc[1, 'close'] = 10.2

    with pytest.raises(DailyBarConflictError, match='OHLCV 冲突'):
        manager.write_stock('000001', conflicting)

    assert path.read_bytes() == before
