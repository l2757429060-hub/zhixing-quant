"""Original 0AMV close-to-close timing. No synthetic fallback or broker orders."""
import logging
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from bisect import bisect_left

from scripts.collect_compass_amv import collect, rows_from_export, DEFAULT_SOURCE
from scripts.sync_compass_0amv import STABLE_DIR, load_stable, sync
from utils.logger import get_logger
from utils.trading_calendar import (
    CalendarCoverageError, latest_trading_day, latest_completed_trading_day,
)

logger = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[1]


class OriginalAmvTiming:
    def __init__(self, rows):
        self.states = {}
        active, previous, last = False, None, None
        for row in rows:
            day = date.fromisoformat(str(row[0])[:4]+'-'+str(row[0])[4:6]+'-'+str(row[0])[6:8])
            close = Decimal(str(row[4]))
            if not close.is_finite() or close <= 0 or (last is not None and day <= last):
                raise ValueError('invalid_amv_series')
            change = (close/previous-1) if previous is not None else Decimal(0)
            event = 'hold'
            if previous is not None and close >= previous*Decimal('1.04'):
                active, event = True, 'entry_threshold'
            elif previous is not None and close < previous*Decimal('0.977'):
                active, event = False, 'exit_threshold'
            self.states[day] = {'active': active, 'change_pct': float(change*100),
                                'event': event, 'signal_date': day.isoformat(),
                                'close': float(close), 'source': 'original_compass_0AMV'}
            previous, last = close, day
        if not self.states:
            raise ValueError('empty_amv_series')
        self._dates = sorted(self.states)

    @classmethod
    def from_export(cls, directory, as_of=None):
        # 校验与取行都交给 rows_from_export：清单里写的是哪种解析器，就用哪种读，
        # 不再假定导出一定是页式（data/compass 是 vdat 直解，没页链）。
        return cls(rows_from_export(Path(directory), as_of))

    def at_close(self, day):
        day = date.fromisoformat(str(day)[:10])
        return dict(self.states.get(day, {'active': False, 'event': 'missing_amv',
                                         'signal_date': day.isoformat()}))

    def at_open(self, day):
        day = date.fromisoformat(str(day)[:10])
        # Use the preceding verified AMV date. This keeps historical backtests
        # independent of the local calendar coverage and never carries through
        # a missing AMV date.
        try:
            previous = latest_trading_day(day - timedelta(days=1))
        except CalendarCoverageError:
            # Older historical windows may predate the bundled calendar.
            # Fall back only for ordinary weekday/weekend gaps.
            index = bisect_left(self._dates, day) - 1
            if index < 0:
                return self.at_close(day)
            candidate = self._dates[index]
            if (day - candidate).days not in (1, 3):
                return self.at_close(day)
            previous = candidate
        return self.at_close(previous)


def current_timing(as_of=None):
    """优先用 day.vdat 直接解析，失败再退回旧的页式缓存；全程 fail closed。"""
    try:
        expected = latest_completed_trading_day(as_of)
    except (OSError, ValueError, CalendarCoverageError) as exc:
        logger.event("amv.calendar_blocked", level=logging.ERROR, error=str(exc))
        return {'status': 'blocked', 'reason': f'calendar: {exc}', 'active': False,
                'allow_new_entries': False, 'exit_required': True,
                'execution': 'next_executable_open', 'trading_enabled': False}

    errors = []

    # 1) 指南针关着时，直接从 day.vdat 拉一份新的
    try:
        sync(as_of=as_of)
        logger.event("amv.sync", status="ok", as_of=str(expected))
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        logger.event("amv.sync", level=logging.WARNING, status="failed",
                     error=f"{type(exc).__name__}: {exc}")

    # 2) 读稳定快照（收盘后同步过一次即可，不依赖指南针是否在运行）
    try:
        rows, meta = load_stable(as_of=as_of)
        timing = OriginalAmvTiming(rows)
        result = timing.at_close(expected)
        result.update(status='validated', source='compass_vdat',
                      export_directory=str(STABLE_DIR),
                      allow_new_entries=result['active'], exit_required=not result['active'],
                      execution='next_executable_open', trading_enabled=False)
        logger.event("amv.source", source="compass_vdat", rows=len(rows),
                     signal_date=result.get('signal_date'), event=result.get('event'),
                     active=result.get('active'))
        return result
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        logger.event("amv.vdat_failed", level=logging.WARNING,
                     error=f"{type(exc).__name__}: {exc}")

    # 3) 旧页式缓存兜底
    try:
        directory, _ = collect(DEFAULT_SOURCE, ROOT/'reports/compass_amv_auto', as_of)
        timing = OriginalAmvTiming.from_export(directory, as_of)
        result = timing.at_close(expected)
        result.update(export_directory=str(directory), status='validated',
                      allow_new_entries=result['active'], exit_required=not result['active'],
                      execution='next_executable_open', trading_enabled=False)
        logger.event("amv.source", source="page_cache", rows=len(timing.states),
                     signal_date=result.get('signal_date'), event=result.get('event'),
                     active=result.get('active'))
        return result
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        logger.event("amv.page_cache_failed", level=logging.WARNING,
                     error=f"{type(exc).__name__}: {exc}")

    logger.event("amv.blocked", level=logging.ERROR, reason=' | '.join(errors[-2:]),
                 errors=errors[-4:])
    return {'status': 'blocked', 'reason': ' | '.join(errors[-2:]), 'active': False,
            'allow_new_entries': False, 'exit_required': True,
            'execution': 'next_executable_open', 'trading_enabled': False}
