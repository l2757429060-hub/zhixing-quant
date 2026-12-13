"""Regression tests for CSV data management."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest
import tempfile
import shutil

from utils.csv_manager import CSVManager


@pytest.fixture
def temp_data_dir():
    d = tempfile.mkdtemp(prefix='csv_test_')
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def mgr(temp_data_dir):
    return CSVManager(temp_data_dir)


def _stock_df(n_rows=10, prices=None):
    """Minimal valid stock DataFrame (n_rows rows)."""
    dates = pd.date_range('2026-01-01', periods=n_rows, freq='B')
    if prices is None:
        prices = [20. + i for i in range(n_rows)]
    df = pd.DataFrame({
        'date': dates,
        'open':  prices,
        'high':  [p * 1.02 for p in prices],
        'low':   [p * 0.98 for p in prices],
        'close': prices,
        'volume':   [1000000] * n_rows,
        'amount':   [50000000] * n_rows,
        'turnover': [2.0] * n_rows,
        'market_cap': [5e9] * n_rows,
    })
    return df


# ═══════════════════════════════════════════════════
# Write / Read
# ═══════════════════════════════════════════════════

def test_write_and_read(mgr):
    df = _stock_df(10)
    mgr.write_stock('000001', df)
    read = mgr.read_stock('000001')
    assert len(read) == len(df)
    # newest row first after write
    assert read.iloc[0]['close'] == df.iloc[-1]['close']


def test_read_nonexistent_returns_empty(mgr):
    assert mgr.read_stock('999999').empty


def test_stock_exists(mgr):
    assert not mgr.stock_exists('000001')
    mgr.write_stock('000001', _stock_df(10))
    assert mgr.stock_exists('000001')


# ═══════════════════════════════════════════════════
# Dedup / Sort
# ═══════════════════════════════════════════════════

def test_write_sorts_newest_first(mgr):
    df = _stock_df(5)
    mgr.write_stock('000001', df)
    read = mgr.read_stock('000001')
    assert len(read) == 5
    dates = pd.to_datetime(read['date'])
    # newest first: date[0] > date[1]
    assert dates.iloc[0] > dates.iloc[1]


def test_write_deduplicates_on_date(mgr):
    dates = pd.date_range('2026-01-01', periods=5, freq='B')
    df1 = _stock_df(5, prices=[10.]*5)
    df1['date'] = dates
    mgr.write_stock('000001', df1)

    df2 = _stock_df(5, prices=[20.]*5)
    df2['date'] = dates
    mgr.write_stock('000001', df2)

    read = mgr.read_stock('000001')
    assert len(read) == 5, f"Expected 5 rows after dedup, got {len(read)}"
    assert (read['close'] == 20).all()


# ═══════════════════════════════════════════════════
# Update (merge)
# ═══════════════════════════════════════════════════

def test_update_merges_old_and_new(mgr):
    old_dates = pd.date_range('2026-01-01', periods=5, freq='B')
    new_dates = pd.date_range('2026-01-08', periods=5, freq='B')

    df_old = _stock_df(5, prices=[10.]*5)
    df_old['date'] = old_dates
    df_new = _stock_df(5, prices=[20.]*5)
    df_new['date'] = new_dates

    mgr.write_stock('000001', df_old)
    mgr.update_stock('000001', df_new)

    read = mgr.read_stock('000001')
    assert len(read) == 10, f"Expected 10 rows, got {len(read)}"


def test_update_new_stock_equals_write(mgr):
    mgr.update_stock('600519', _stock_df(10))
    assert mgr.stock_exists('600519')


# ═══════════════════════════════════════════════════
# list_all_stocks filtering
# ═══════════════════════════════════════════════════

def test_excludes_881xxx(mgr):
    mgr.write_stock('000001', _stock_df(5))
    mgr.write_stock('881001', _stock_df(5))
    mgr.write_stock('688001', _stock_df(5))
    stocks = mgr.list_all_stocks()
    assert '000001' in stocks
    assert '688001' in stocks
    assert '881001' not in stocks


def test_excludes_non_digit_codes(mgr):
    mgr.write_stock('000001', _stock_df(5))
    stocks = mgr.list_all_stocks()
    for s in stocks:
        assert len(s) == 6
        assert s.isdigit()


def test_get_stock_count(mgr):
    for code in ['000001', '600519', '300750']:
        mgr.write_stock(code, _stock_df(5))
    assert mgr.get_stock_count() == 3


# ═══════════════════════════════════════════════════
# Path routing
# ═══════════════════════════════════════════════════

def test_prefix_routing(mgr):
    assert '00' in str(mgr.get_stock_path('000001'))
    assert '30' in str(mgr.get_stock_path('300750'))
    assert '60' in str(mgr.get_stock_path('600519'))
    assert '68' in str(mgr.get_stock_path('688001'))
    assert '92' in str(mgr.get_stock_path('920002'))
