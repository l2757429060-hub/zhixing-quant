"""离线 A 股交易日历。周末（包括调休工作日）一律休市。

年度覆盖和来源见 config/trading_calendar.json；超出覆盖范围必须更新配置，
不会悄悄回退为工作日日历。日线默认在北京时间 16:00 后视为应已更新。

「覆盖」与「已核实」分开：`provisional` 里的年份（2027 起，官方休市表未发布时的
推算值）可以参与计数，但 `year_provenance()` 会把它标成 ``provisional``，调用方
必须把标记透传出去（预检 ⑤b、结算日历的 level 都靠它）。
"""
import json
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path

SHANGHAI = timezone(timedelta(hours=8))
CALENDAR_FILE = Path(__file__).resolve().parent.parent / "config" / "trading_calendar.json"


class CalendarCoverageError(ValueError):
    """所需年份缺少已核实的交易所休市安排。"""


@lru_cache(maxsize=1)
def _calendar():
    data = json.loads(CALENDAR_FILE.read_text(encoding="utf-8"))
    holidays = {}
    for year, ranges in data["closed_ranges"].items():
        closed = set()
        for start, end in ranges:
            current = date.fromisoformat(f"{year}-{start}")
            last = date.fromisoformat(f"{year}-{end}")
            if last < current:
                raise ValueError(f"交易日历区间逆序: {year} {start} ~ {end}")
            while current <= last:
                closed.add(current)
                current += timedelta(days=1)
        holidays[int(year)] = closed
    sources = {str(y): str(v) for y, v in data["sources"].items()}
    declared = {int(y) for y in (data.get("provisional") or {})}
    provisional = {y for y in holidays
                   if y in declared or sources.get(str(y), "").startswith("provisional://")}
    return holidays, sources, provisional


def shanghai_now():
    return datetime.now(SHANGHAI)


def _as_date(value):
    if isinstance(value, datetime):
        return value.astimezone(SHANGHAI).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def calendar_info():
    holidays, sources, provisional = _calendar()
    return {"covered_years": sorted(holidays), "sources": sources,
            "provisional_years": sorted(provisional)}


def year_provenance(value):
    """该年的休市表来源：``verified``（官方）/ ``provisional``（推算）/ ``None``（没登记）。"""
    year = int(str(value)[:4])
    holidays, _, provisional = _calendar()
    if year not in holidays:
        return None
    return "provisional" if year in provisional else "verified"


def is_trading_day(value):
    day = _as_date(value)
    holidays, _, _ = _calendar()
    if day.year not in holidays:
        raise CalendarCoverageError(f"交易日历未覆盖 {day.year} 年，请更新 {CALENDAR_FILE.name}")
    return day.weekday() < 5 and day not in holidays[day.year]


def latest_trading_day(ref_date=None):
    day = _as_date(ref_date if ref_date is not None else shanghai_now())
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def latest_completed_trading_day(as_of=None, ready_at=time(16, 0)):
    now = as_of if as_of is not None else shanghai_now()
    now = now.replace(tzinfo=SHANGHAI) if now.tzinfo is None else now.astimezone(SHANGHAI)
    candidate = now.date()
    if now.time() < ready_at:
        candidate -= timedelta(days=1)
    return latest_trading_day(candidate)


def trading_days_between(start, end):
    """统计 (start, end] 的交易日数；倒序返回负数。"""
    first, last = _as_date(start), _as_date(end)
    if first > last:
        return -trading_days_between(last, first)
    # 即使 start == end 也验证覆盖，避免未知年份误判为有效。
    is_trading_day(first)
    total = 0
    while first < last:
        first += timedelta(days=1)
        total += int(is_trading_day(first))
    return total
