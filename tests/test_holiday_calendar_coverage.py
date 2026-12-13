"""tests/test_holiday_calendar_coverage.py — 休市表全年覆盖校验器（q-636）。

守七件事：

1. 真实表 2024–2027 全绿：无未覆盖日期，2027 只打 provisional 提示；
2. 缺 1 天（2027 元旦 01-01 从区间里删掉）必须判红并点名该日期；
3. 同一日期登记两次 → DUPLICATE_DATE 判红；
4. 两个区间重叠 → OVERLAP 判红；
5. 年份整年未登记 → 判红且报「整年无法判定」；
6. 到期核验：provisional 年跑 --require-official 判红；换成官方来源后转绿；
7. 校验器只读：跑完 config 字节不变。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "holiday_calendar_coverage_under_test",
    ROOT / "scripts" / "holiday_calendar_coverage.py")
cov = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cov)

REAL_CALENDAR = ROOT / "config" / "trading_calendar.json"


def _payload(year: int = 2027) -> dict:
    """取真实表里该年的区间与来源，供坏样本按需改写。"""
    raw = json.loads(REAL_CALENDAR.read_text(encoding="utf-8"))
    return {
        "exchange": "CN_A",
        "sources": {str(year): raw["sources"][str(year)]},
        "closed_ranges": {str(year): [list(span) for span in raw["closed_ranges"][str(year)]]},
    }


def _write(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "calendar.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def test_real_calendar_is_clean_and_flags_provisional(capsys):
    rc = cov.main(["--calendar", str(REAL_CALENDAR), "--years", "2024,2025,2026,2027",
                   "--require-years", "2027"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "2024–2027 结构检查通过" in out
    assert "2027：休市 24 天（工作日 18）/ 交易日 243 provisional" in out
    assert "未覆盖日期：无" in out


def test_missing_one_day_is_named(tmp_path, capsys):
    payload = _payload()
    payload["closed_ranges"]["2027"] = [
        span for span in payload["closed_ranges"]["2027"]
        if span != ["01-01", "01-01"]
    ]
    path = _write(tmp_path, payload)
    rc = cov.main(["--calendar", str(path), "--years", "2027", "--require-years", "2027"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "ANCHOR_NOT_CLOSED" in out and "元旦 2027-01-01" in out
    assert "未覆盖日期：2027-01-01" in out


def test_duplicate_date_goes_red(tmp_path, capsys):
    payload = _payload()
    payload["closed_ranges"]["2027"].append(["01-01", "01-01"])
    path = _write(tmp_path, payload)
    rc = cov.main(["--calendar", str(path), "--years", "2027", "--require-years", "2027"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "DUPLICATE_DATE" in out and "2027-01-01 在多个区间里重复登记" in out


def test_overlapping_ranges_go_red(tmp_path, capsys):
    payload = _payload()
    payload["closed_ranges"]["2027"] = [
        span for span in payload["closed_ranges"]["2027"]
        if span != ["10-01", "10-07"]
    ] + [["10-01", "10-05"], ["10-04", "10-07"]]
    path = _write(tmp_path, payload)
    rc = cov.main(["--calendar", str(path), "--years", "2027", "--require-years", "2027"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "OVERLAP" in out and "重叠" in out


def test_unregistered_year_means_whole_year_unknown(tmp_path, capsys):
    payload = _payload()
    del payload["sources"]["2027"]
    payload["closed_ranges"] = {}
    path = _write(tmp_path, payload)
    rc = cov.main(["--calendar", str(path), "--years", "2027", "--require-years", "2027"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "MISSING_SOURCE" in out and "MISSING_RANGES" in out
    assert "整年无法判定：2027" in out


def test_require_official_red_until_replaced_then_green(tmp_path, capsys):
    provisional = _write(tmp_path, _payload())
    rc = cov.main(["--calendar", str(provisional), "--years", "2027",
                   "--require-years", "2027", "--require-official", "2027"])
    out = capsys.readouterr().out
    assert rc == 1 and "STILL_PROVISIONAL" in out

    payload = _payload()
    payload["sources"]["2027"] = "https://www.sse.com.cn/example/2027"
    official = _write(tmp_path, payload)
    rc = cov.main(["--calendar", str(official), "--years", "2027",
                   "--require-years", "2027", "--require-official", "2027"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "未覆盖日期：无" in out and "provisional" not in out


def test_json_is_machine_readable(capsys):
    rc = cov.main(["--calendar", str(REAL_CALENDAR), "--years", "2027",
                   "--require-years", "2027", "--json"])
    payload = json.loads(capsys.readouterr().out.strip())
    assert rc == 0 and payload["ok"] is True
    assert payload["uncovered_days"] == []
    assert payload["provisional_years"] == [2027]
    row = payload["years"][0]
    assert row["covered"] is True and row["unclassified_days"] == 0
    assert row["trading_days"] == 243


def test_checker_is_read_only(tmp_path):
    before = hashlib.sha256(REAL_CALENDAR.read_bytes()).hexdigest()
    rc = cov.main(["--calendar", str(REAL_CALENDAR), "--years", "2027", "--require-years", "2027"])
    after = hashlib.sha256(REAL_CALENDAR.read_bytes()).hexdigest()
    assert rc == 0 and before == after
