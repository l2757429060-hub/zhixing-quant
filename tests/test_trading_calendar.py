from datetime import date, datetime, timezone

import pytest

from utils.trading_calendar import (
    CalendarCoverageError, is_trading_day, latest_trading_day,
    latest_completed_trading_day, trading_days_between,
)


@pytest.mark.parametrize('day,expected', [
    ('2024-02-18', '2024-02-08'),
    ('2025-02-04', '2025-01-27'),
    ('2026-02-23', '2026-02-13'),
    ('2026-05-05', '2026-04-30'),
    ('2026-10-07', '2026-09-30'),
    ('2026-05-09', '2026-05-08'),  # 调休周六仍休市
    ('2026-01-01', '2025-12-31'),
])
def test_exchange_holidays(day, expected):
    assert str(latest_trading_day(day)) == expected


def test_freshness_counts_sessions_not_calendar_days():
    assert trading_days_between('2026-02-13', '2026-02-24') == 1
    assert trading_days_between('2026-09-04', '2026-09-07') == 1
    assert trading_days_between('2026-02-24', '2026-02-13') == -1


def test_complete_daily_bar_cutoff_and_timezone():
    assert latest_completed_trading_day(datetime(2026, 9, 7, 9)) == date(2026, 9, 4)
    assert latest_completed_trading_day(datetime(2026, 9, 7, 16)) == date(2026, 9, 7)
    assert latest_completed_trading_day(datetime(2026, 9, 7, 7, tzinfo=timezone.utc)) == date(2026, 9, 4)
    assert latest_completed_trading_day(datetime(2026, 9, 7, 8, tzinfo=timezone.utc)) == date(2026, 9, 7)


def test_unverified_year_is_not_a_weekday_fallback():
    # 2027 已有 provisional 表（q-405），所以这里换成完全没登记的 2028：
    # 「没登记 ≠ 按工作日近似」
    with pytest.raises(CalendarCoverageError, match='2028'):
        is_trading_day('2028-01-04')


def test_provisional_year_is_usable_but_labelled():
    from utils.trading_calendar import calendar_info, year_provenance
    assert is_trading_day('2027-01-04') is True          # 元旦只休 01-01，01-04 周一开市
    assert is_trading_day('2027-02-08') is False         # 春节连休（provisional）
    assert year_provenance('2027-01-04') == 'provisional'
    assert year_provenance('2026-12-04') == 'verified'
    assert year_provenance('2028-01-04') is None
    info = calendar_info()
    assert 2027 in info['provisional_years'] and 2026 not in info['provisional_years']
    assert str(info['sources']['2027']).startswith('provisional://')
