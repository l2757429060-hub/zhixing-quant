from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import sys

import pandas as pd

from data_sources.context import DataContext
from utils.data_freshness import summarize_freshness


def test_one_current_file_cannot_mask_stale_majority():
    dates = {f'{i:06d}': date(2026, 9, 3) for i in range(10)}
    dates['000000'] = date(2026, 9, 4)
    result = summarize_freshness(dates, date(2026, 9, 4), 10)
    assert result['ok'] is False
    assert result['fresh_ratio'] == 0.1
    assert result['mode_date'] == '2026-09-03'
    assert result['latest_date'] == '2026-09-04'


def test_unreadable_files_remain_in_denominator():
    result = summarize_freshness({'000001': date(2026, 9, 4)}, date(2026, 9, 4), 10)
    assert result['read_error_count'] == 9
    assert result['ok'] is False


def test_future_and_holiday_dates_are_invalid():
    result = summarize_freshness({'000001': '2026-10-09', '000002': '2026-10-01'}, date(2026, 10, 8), 2)
    assert result['status'] == 'invalid'
    assert len(result['invalid_samples']) == 2


def _context(tmp_path, frames):
    context = DataContext(str(tmp_path), csv_manager=SimpleNamespace(read_stock=lambda code: frames[code]))
    context.list_stocks = lambda: list(frames)
    return context


def test_context_holiday_and_unsorted_csv(tmp_path):
    context = _context(tmp_path, {'000001': pd.DataFrame({'date': ['2026-04-29', '2026-04-30']})})
    report = context.check_freshness(as_of=datetime(2026, 5, 5, 16), probe_external=False)
    assert report['status'] == 'ok'
    assert report['expected_trading_day'] == '2026-04-30'
    assert report['csv_stale_days'] == 0


def test_source_failures_are_visible_even_when_csv_is_fresh(tmp_path, monkeypatch):
    context = _context(tmp_path, {'000001': pd.DataFrame({'date': ['2026-09-04']})})
    context._market = MagicMock()
    context._market.get_tencent_quotes.side_effect = RuntimeError('quote unavailable')
    ak = SimpleNamespace(stock_zh_index_daily=MagicMock(side_effect=RuntimeError('index unavailable')))
    monkeypatch.setitem(sys.modules, 'akshare', ak)
    report = context.check_freshness(as_of=datetime(2026, 9, 4, 16))
    assert report['csv_fresh'] is True
    assert report['degraded'] is True
    assert report['sources']['tencent']['status'] == 'failed'
    assert report['sources']['akshare']['status'] == 'failed'
    assert len(report['source_errors']) == 2


def test_empty_csv_with_live_index_does_not_crash(tmp_path, monkeypatch):
    context = _context(tmp_path, {'000001': pd.DataFrame()})
    context._market = MagicMock()
    monkeypatch.setitem(sys.modules, 'akshare', SimpleNamespace(
        stock_zh_index_daily=lambda **kwargs: pd.DataFrame({'date': ['2026-09-04']})
    ))
    report = context.check_freshness(as_of=datetime(2026, 9, 4, 16))
    assert report['csv_fresh'] is False
    assert report['csv_latest'] is None


def test_archive_refuses_failed_freshness(tmp_path):
    context = _context(tmp_path, {})
    context.check_freshness = lambda **kwargs: {'status': 'stale', 'advice': '过期'}
    with patch('data_sources.validator.DataValidator') as validator, patch('utils.shared_indicators.SharedIndicators') as shared:
        validator.return_value.ok_to_archive.return_value = (True, '')
        result = context.archive_daily()
    assert result['error'] == '过期'
    shared.assert_not_called()


def test_daily_pipeline_stops_before_selection_when_quality_fails(tmp_path, monkeypatch):
    import daily_pipeline
    monkeypatch.setattr('utils.trading_calendar.shanghai_now', lambda: datetime(2026, 9, 4, 16))

    quant = MagicMock()
    quant.data_dir = str(tmp_path)
    quant.config = {}
    quant.notifier = None
    report = {'healthy': False, 'trade_ready': False, 'trade_blockers': ['日线过期']}
    with patch('main.QuantSystem', return_value=quant), \
         patch('utils.process_guard.ProcessGuard'), \
         patch('utils.anomaly_alerts.AlertManager') as alerts, \
         patch('utils.data_archive.DataArchive'), \
         patch('data_sources.context.DataContext'), \
         patch('utils.data_quality.DataQualityChecker') as checker:
        checker.return_value.run_full_check.return_value = report
        daily_pipeline.main()
    quant.select_stocks.assert_not_called()
    alerts.return_value.send_health_check.assert_called_once_with(report)


def test_daily_pipeline_archives_with_exchange_date_not_machine_date(tmp_path, monkeypatch):
    import daily_pipeline
    exchange_close = datetime(2026, 9, 4, 16)
    monkeypatch.setattr('utils.trading_calendar.shanghai_now', lambda: exchange_close)

    quant = MagicMock()
    quant.data_dir = str(tmp_path)
    quant.config = {}
    quant.notifier = None
    quant.csv_manager.get_stock_count.return_value = 1
    report = {'healthy': False, 'trade_ready': False, 'trade_blockers': ['日线过期']}
    with patch('main.QuantSystem', return_value=quant), \
         patch('utils.process_guard.ProcessGuard'), \
         patch('utils.anomaly_alerts.AlertManager'), \
         patch('utils.data_archive.DataArchive') as archive, \
         patch('data_sources.context.DataContext') as context, \
         patch('utils.data_quality.DataQualityChecker') as checker:
        context.return_value.daily_ready.return_value = True
        checker.return_value.run_full_check.return_value = report
        daily_pipeline.main()

    assert archive.return_value.snapshot.call_args.kwargs['reference_date'] == '2026-09-04'


def test_daily_pipeline_does_not_generate_holiday_orders(monkeypatch):
    import daily_pipeline
    monkeypatch.setattr('utils.trading_calendar.shanghai_now', lambda: datetime(2026, 5, 5, 16))
    with patch('main.QuantSystem') as quant:
        daily_pipeline.main()
    quant.assert_not_called()


def test_ai_archive_uses_same_exchange_calendar(monkeypatch):
    from ai_selector import selection_archive
    monkeypatch.setattr(selection_archive, 'shanghai_now', lambda: datetime(2026, 5, 5, 10))
    assert selection_archive.is_market_open() is False
    assert selection_archive.is_market_closed_today() is False
    assert selection_archive.get_reference_date() == '2026-04-30'


def test_ai_archive_future_dates_do_not_pass_freshness(tmp_path, monkeypatch):
    from ai_selector import selection_archive
    monkeypatch.setattr(selection_archive, 'project_root', tmp_path)
    monkeypatch.setattr(selection_archive, 'shanghai_now', lambda: datetime(2026, 9, 4, 16))
    for prefix in ('00', '30'):
        folder = tmp_path / 'data' / prefix
        folder.mkdir(parents=True)
        for suffix in range(3):
            pd.DataFrame({'date': ['2026-09-07']}).to_csv(folder / f'{prefix}{suffix:04d}.csv', index=False)
    assert selection_archive.sample_check_data_freshness() is False
