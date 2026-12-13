"""tests/test_forward_span_calendar.py — q-663 半年跨度（183 日历日）换算表。

守住五类边界：

* 183 日历日的算术（2026-12-07 → 2027-06-08，落进 provisional 的端午休市）；
* 目标日非交易日 → 顺延到首个交易日（2027-06-08 → 2027-06-09）；
* 间隔交易日数必须与 ``utils.trading_calendar.trading_days_between`` 一致，
  且与逐日枚举一致（两条独立路径，任何一条漂移都要报出来）；
* 越出日历覆盖年份（2028）不兜底，直接抛 ``CalendarCoverageError``；
* 只读：生成前后 ``config/trading_calendar.json`` 的 sha256 不变。
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "forward_span_calendar_under_test", ROOT / "scripts" / "forward_span_calendar.py")
fsc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fsc)

from utils.trading_calendar import (  # noqa: E402
    CalendarCoverageError,
    is_trading_day,
    trading_days_between,
)


def test_183_calendar_days_arithmetic():
    target = date(2026, 12, 7) + timedelta(days=183)
    assert target == date(2027, 6, 8)
    # 2027 端午按 provisional 区间休市，目标日不是交易日
    assert is_trading_day(target) is False


def test_first_trading_day_skips_provisional_holiday():
    first, wait, level = fsc.first_trading_day_on_or_after(date(2027, 6, 8))
    assert first == date(2027, 6, 9)
    assert wait == 1
    assert level == "provisional"


def test_span_row_matches_both_counters():
    row = fsc.span_row(date(2026, 12, 7))
    assert row["target_date"] == "2027-06-08"
    assert row["first_trading_day"] == "2027-06-09"
    assert row["span_trading_days"] == trading_days_between(date(2026, 12, 7), date(2027, 6, 9)) == 120
    assert row["span_trading_days"] == fsc.count_trading_days_exclusive(
        date(2026, 12, 7), date(2027, 6, 9))
    assert row["span_inclusive"] == row["span_trading_days"] + 1 == 121
    assert row["first_day_provenance"] == "provisional"


def test_start_must_be_trading_day():
    with pytest.raises(ValueError):
        fsc.span_row(date(2026, 12, 12))  # 周六
    with pytest.raises(ValueError):
        fsc.candidate_starts(date(2026, 12, 13), days=183)  # 周日


def test_uncovered_year_raises_not_falls_back():
    with pytest.raises(CalendarCoverageError):
        fsc.first_trading_day_on_or_after(date(2028, 1, 4))
    with pytest.raises(CalendarCoverageError):
        fsc.span_row(date(2028, 1, 4))


def test_build_table_window_counts_every_trading_day():
    result = fsc.build_table(date(2026, 12, 7), date(2026, 12, 18), days=183)
    starts = [row["start_date"] for row in result["rows"]]
    assert starts[0] == "2026-12-07" and starts[-1] == "2026-12-18"
    assert len(starts) == 10  # 两周整十个交易日
    for row in result["rows"]:
        assert row["span_trading_days"] == trading_days_between(
            date.fromisoformat(row["start_date"]), date.fromisoformat(row["first_trading_day"]))


def test_full_table_stops_at_coverage_boundary():
    result = fsc.build_table()
    assert result["coverage_boundary"]["blocked_start"] == "2027-07-02"
    starts = [row["start_date"] for row in result["rows"]]
    assert starts[0] == "2026-12-07"
    assert starts[-1] == "2027-07-01"
    # 每一行目标日均在覆盖年份内，没有一行靠兜底
    for row in result["rows"]:
        assert int(row["target_date"][:4]) in result["coverage"]["covered_years"]
        assert row["first_day_provenance"] in ("verified", "provisional")


def test_all_spans_tied_out_against_enumeration():
    result = fsc.build_table(date(2026, 12, 7), date(2027, 1, 29), days=183)
    for row in result["rows"]:
        assert row["span_trading_days"] == fsc.count_trading_days_exclusive(
            date.fromisoformat(row["start_date"]), date.fromisoformat(row["first_trading_day"]))


def test_csv_and_report_generated_and_calendar_untouched(tmp_path):
    digest_before = fsc.calendar_digest()
    csv_path = tmp_path / "span.csv"
    md_path = tmp_path / "span.md"
    rc = fsc.main(["--out", str(csv_path), "--md", str(md_path)])
    assert rc == 0
    assert fsc.calendar_digest() == digest_before

    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    expected = fsc.build_table()
    assert len(rows) == expected["summary"]["n_rows"]
    assert list(rows[0]) == ["start_date", "target_date", "target_is_trading_day",
                             "wait_calendar_days", "first_trading_day", "span_trading_days",
                             "span_inclusive", "start_provenance", "target_provenance",
                             "first_day_provenance"]
    assert rows[0]["start_date"] == "2026-12-07"
    assert rows[0]["first_trading_day"] == "2027-06-09"

    report = md_path.read_text(encoding="utf-8")
    assert "provisional" in report
    assert str(expected["summary"]["n_rows"]) in report
    assert "2026-12-07" in report and "2027-06-09" in report
    assert "sha256" in report


def test_rejects_non_positive_days(tmp_path):
    assert fsc.main(["--days", "0", "--out", str(tmp_path / "a.csv"),
                     "--md", str(tmp_path / "a.md")]) == 2
