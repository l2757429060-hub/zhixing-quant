import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import pytest
from backtest.engine import BacktestEngine
from backtest.amv_engine import OriginalAmvEngine
from strategy.bowl_rebound import BowlReboundStrategy
from utils import research_journal as journal


@pytest.fixture
def directory(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCH_JOURNAL_DIR', str(tmp_path / 'journal'))
    return tmp_path / 'journal'


def engine(cls=BacktestEngine):
    e = cls()
    e.trading_days = list(pd.bdate_range('2025-01-01', periods=65))
    return e


def record(e):
    return json.loads(open(e.research_journal_path, encoding='utf-8').read())


def test_completion_is_automatic_and_summary_has_no_extra_record(directory):
    e = engine()
    assert e.run([]) is None
    r = record(e)
    assert r['status'] == 'completed'
    assert r['result']['total_trades'] == 0
    assert r['result']['total_return'] == '0.00%'
    assert 'backtest/engine.py' in r['context']['source_sha256']
    e.summary()
    assert len(list(directory.glob('*.json'))) == 1


def test_skip_does_not_copy_previous_summary(directory):
    e = engine()
    e.run([])
    e.trading_days = []
    e.run([])
    r = record(e)
    assert r['status'] == 'skipped' and 'result' not in r
    assert len(list(directory.glob('*.json'))) == 2


def test_failure_preserves_original_exception_and_hides_message(directory, monkeypatch):
    e = engine()
    def fail():
        raise ValueError('api_key=private-value')
    monkeypatch.setattr(e, '_build_daily_index', fail)
    with pytest.raises(ValueError, match='private-value'):
        e.run([])
    r = record(e)
    assert r['status'] == 'failed'
    assert 'private-value' not in json.dumps(r)


def test_parallel_writes_and_amv_subclass(directory):
    def run(_):
        e = engine(OriginalAmvEngine)
        e.run([])
        return record(e)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(run, range(8)))
    assert len({r['run_id'] for r in records}) == 8
    assert len(list(directory.glob('*.json'))) == 8
    assert all(r['status'] == 'completed' for r in records)
    assert not list(directory.glob('*.tmp'))


def test_journal_io_failure_does_not_change_result(directory, monkeypatch):
    e = engine()
    def fail(*args):
        raise PermissionError('locked')
    monkeypatch.setattr(journal, 'atomic_write', fail)
    e.run([])
    assert e.summary()['total_return'] == '0.00%'
    assert e.research_journal_error == 'PermissionError'


def test_data_fingerprint_and_redacted_parameters(directory):
    e = engine()
    e.data = {'000001': pd.DataFrame(dict(date=e.trading_days, close=10.))}
    s = BowlReboundStrategy({'api_key': 'private-value'})
    before = journal.snapshot(e, [s])
    e.data['000001'].loc[0, 'close'] = 11
    after = journal.snapshot(e, [s])
    assert before['sample']['ohlcv_sha256'] != after['sample']['ohlcv_sha256']
    assert before['strategies'][0]['params']['api_key'] == '[redacted]'


def test_recording_does_not_change_nav_or_cash(directory):
    logged, plain = engine(), engine()
    logged.run([])
    BacktestEngine.run.__wrapped__(plain, [])
    assert logged.daily_nav == plain.daily_nav
    assert logged.cash == plain.cash
    assert logged.summary() == plain.summary()
