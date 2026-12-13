"""历史日线不允许被最新一条正常日期掩盖；审计不得改动行情。"""
from datetime import datetime

import pandas as pd
import pytest

from utils.daily_bar_audit import audit_daily_bars
from utils.data_quality import DataQualityChecker


def bars(dates):
    return pd.DataFrame({"date": dates, "open": 10., "high": 11.,
                         "low": 9., "close": 10., "volume": 1000000})


@pytest.mark.parametrize("conflicting", [False, True])
def test_normalized_duplicates_are_distinct_from_price_conflicts(conflicting):
    frame = bars(["2026-09-04", "2026-05-25 00:00:00", "2026-05-25 15:00:00"])
    if conflicting:
        frame.loc[2, "close"] = 10.3
    before = frame.copy(deep=True)
    result = audit_daily_bars(frame)
    assert result["duplicate_day_count"] == 1
    assert result["conflicting_ohlc_day_count"] == int(conflicting)
    assert result["duplicate_examples"] == ["2026-05-25"]
    pd.testing.assert_frame_equal(frame, before)


def test_mixed_formats_are_not_invalid_dates():
    result = audit_daily_bars(bars(["2026-09-04", "2026-09-03 15:00:00"]))
    assert result["errors"] == []


@pytest.mark.parametrize("bad_date,key", [
    ("bad", "invalid_date_count"), ("2026-02-17", "nontrading_day_count"),
    ("2026-05-23", "nontrading_day_count"),
])
def test_entire_history_checked(bad_date, key):
    result = audit_daily_bars(bars(["2026-09-04", bad_date]))
    assert result[key] == 1
    assert result["errors"]


def test_unknown_historical_calendar_not_claimed_verified():
    result = audit_daily_bars(bars(["2023-05-02", "2023-05-06"]))
    assert result["unknown_calendar_years"] == [2023]
    assert result["nontrading_day_count"] == 1  # 未知年份仅可确定周末


@pytest.mark.parametrize("frame", [pd.DataFrame(), pd.DataFrame({"close": [10]}),
                                   pd.DataFrame({"date": ["2026-09-04"]})])
def test_missing_schema_fails_closed(frame):
    assert audit_daily_bars(frame)["errors"]


def test_fresh_data_with_old_conflict_blocks_gate(tmp_path, monkeypatch):
    monkeypatch.setattr("utils.data_quality.EXPECTED_STOCK_COUNT_MIN", 1)
    path = tmp_path / "00" / "000001.csv"
    path.parent.mkdir()
    frame = bars(["2026-09-04", "2026-09-03", "2026-09-02", "2026-09-01",
                  "2026-05-25 00:00:00", "2026-05-25 15:00:00"])
    frame.loc[5, "open"] = 10.2  # 即使收盘价一致，开盘价冲突也要识别
    frame.to_csv(path, index=False)
    original = path.read_bytes()
    result = DataQualityChecker(str(tmp_path), as_of=datetime(2026, 9, 4, 16)).run_full_check()
    assert result["checks"]["freshness"]["ok"]
    assert result["checks"]["coverage"]["ok"]
    assert not result["trade_ready"]
    anomalies = result["checks"]["anomalies"]
    assert anomalies["history_issue_count"] == 1
    assert anomalies["sample_ratio"] == 1
    assert anomalies["history_issues"][0]["conflicting_ohlc_day_count"] == 1
    assert path.read_bytes() == original


def test_sample_read_failure_is_not_silently_skipped(tmp_path, monkeypatch):
    path = tmp_path / "00" / "000001.csv"
    path.parent.mkdir()
    bars(["2026-09-04"] * 10).to_csv(path, index=False)
    checker = DataQualityChecker(str(tmp_path))
    monkeypatch.setattr(checker, "_read_safe", lambda code: pd.DataFrame())
    result = checker._scan_anomalies(["000001", "000002"])
    assert result["sampled_stocks"] == 2
    assert result["history_issue_count"] == 1
    assert result["file_issue_count"] == 1
    assert len(checker._errors) == 2


@pytest.mark.parametrize("column", ["open", "high", "low", "close"])
@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf"),
                                   -float("inf"), "bad", None, True])
def test_invalid_price_rejected_without_mutation(column, value):
    frame = bars(["2026-09-04", "2026-05-25"])
    frame[column] = frame[column].astype(object)
    frame.loc[1, column] = value
    before = frame.copy(deep=True)
    result = audit_daily_bars(frame)
    assert result["invalid_price_row_count"] == 1
    assert result["invalid_price_examples"] == [{"row_number": 2, "date": "2026-05-25"}]
    assert result["errors"]
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("changes", [dict(low=12), dict(high=8), dict(open=12),
                                     dict(open=8), dict(close=12), dict(close=8)])
def test_price_range_inconsistency_rejected(changes):
    frame = bars(["2026-09-04"])
    for column, value in changes.items():
        frame[column] = value
    result = audit_daily_bars(frame)
    assert result["invalid_price_row_count"] == 0
    assert result["invalid_ohlc_range_count"] == 1
    assert result["errors"]


def test_equal_ohlc_and_numeric_strings_valid():
    frame = bars(["2026-09-04"])
    for column in ("open", "high", "low", "close"):
        frame[column] = "10.00"
    frame["volume"] = 0  # 零量由独立检查处理，不将平价日线误判为价格错误。
    assert audit_daily_bars(frame)["errors"] == []


def test_nullable_price_missing_value_rejected():
    frame = bars(["2026-09-04"])
    frame["close"] = pd.Series([pd.NA], dtype="Float64")
    assert audit_daily_bars(frame)["invalid_price_row_count"] == 1


@pytest.mark.parametrize("changes", [dict(close=-1), dict(close=float("nan")),
                                     dict(high=5, low=20)])
def test_bad_price_blocks_otherwise_ready_daily_gate(tmp_path, monkeypatch, changes):
    monkeypatch.setattr("utils.data_quality.EXPECTED_STOCK_COUNT_MIN", 1)
    path = tmp_path / "00" / "000001.csv"
    path.parent.mkdir()
    frame = bars(["2026-09-04", "2026-09-03", "2026-09-02", "2026-09-01",
                  "2026-08-31", "2026-08-28"])
    checker = DataQualityChecker(str(tmp_path), as_of=datetime(2026, 9, 4, 16))
    frame.to_csv(path, index=False)
    assert checker.run_full_check()["trade_ready"]
    for column, value in changes.items():
        frame.loc[5, column] = value  # 最新日线正常，旧行仍必须检查。
    frame.to_csv(path, index=False)
    before = path.read_bytes()
    result = checker.run_full_check()
    assert result["checks"]["freshness"]["ok"]
    assert not result["trade_ready"]
    assert result["checks"]["anomalies"]["history_issue_count"] == 1
    assert path.read_bytes() == before
