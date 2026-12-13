"""tests/test_watchdog_postclose.py — q-265：盘后三处对账接进 watchdog 快照。

守四件事：

1. **三处全空 = warn**：gate/归档/选股都是 0 时不许装绿（这正是「17:30 链没跑到选股、
   图上却一片正常」的那种假象）；周末的空跑另标 `non_trading_day`，日志只提示不升级。
2. **有产物 = ok**：三处条数照实落进快照，findings 的 error/warning 只记录、不改 state
   （判严重程度是 audit_postclose 与 17:40 人工核对面的活，巡检器不越界）。
3. **脚本坏了 = unknown**：起不来、超时、输出不是 JSON、结构缺 gate_log 都不冒充健康。
4. **每小时最多真跑一次**：同小时的块复用（cached=true），checked_at 仍是真跑那次。

全部打桩 runner，不起子进程、不读真实 data/archive。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # q-289：日历相关用例要能 import utils.trading_calendar


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_postclose_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()


def _audit_json(day: str, *, gate: int, archive: int, selection: int, log_rows: int = 0,
                errors: int = 0, warnings: int = 0, codes: list[str] | None = None) -> str:
    """与 `scripts/audit_postclose.audit()` 的输出形状一致（--json 打一整块）。"""
    payload = {
        "date": day,
        "gate_log": {"path": "D:\\Tools\\logs\\pipeline_gate.log", "exists": True,
                     "lines": gate, "started": gate, "skipped": 0,
                     "csv_coverage": [], "exit_codes": [],
                     "first_ts": f"{day}T17:31" if gate else None,
                     "last_ts": f"{day}T17:35" if gate else None},
        "archive": {"dir": "data/archive", "exists": True, "count": archive, "items": [],
                    "unreadable": [], "index": {"exists": True, "current": None,
                                                "listed": 0, "linked": 0}},
        "selection": {"dir": "data/reports/selections", "exists": True, "dirs": selection,
                      "items": [], "log_path": "data/system_log.md", "log_exists": True,
                      "log_rows": log_rows, "naming_with_microseconds": 0,
                      "naming_without_microseconds": 0},
        "findings": [{"code": c, "severity": "error", "detail": "stub"} for c in (codes or [])],
        "errors": errors,
        "warnings": warnings,
    }
    return json.dumps(payload, ensure_ascii=False)


def _stub(monkeypatch, rc: int, out: str, calls: list | None = None):
    def fake(day, timeout=wd.POSTCLOSE_TIMEOUT):
        if calls is not None:
            calls.append(day)
        return rc, out

    monkeypatch.setattr(wd, "run_postclose", fake)


AT = datetime(2026, 12, 7, 8, 5)


def test_all_empty_on_weekday_is_warn(monkeypatch):
    _stub(monkeypatch, 0, _audit_json("2026-12-07", gate=0, archive=0, selection=0))
    block = wd.postclose_safe(at=AT, day="2026-12-07")
    assert block["state"] == "warn" and block["warn"] is True
    assert block["non_trading_day"] is False
    assert "交易日" in block["why"] and "17:30" in block["why"]
    assert (block["gate_lines"], block["archive_count"], block["selection_dirs"]) == (0, 0, 0)
    assert block["checked_at"] == "2026-12-07T08:05:00" and block["cached"] is False


def test_all_empty_on_sunday_is_warn_but_flagged_non_trading(monkeypatch):
    _stub(monkeypatch, 0, _audit_json("2026-12-06", gate=0, archive=0, selection=0))
    block = wd.postclose_safe(at=AT, day="2026-12-06")
    assert block["state"] == "warn"
    assert block["non_trading_day"] is True and "周末" in block["why"]


def test_products_present_is_ok_and_records_counts(monkeypatch):
    _stub(monkeypatch, 1, _audit_json("2026-12-04", gate=3, archive=3, selection=15,
                                      log_rows=15, errors=1, warnings=2,
                                      codes=["archive_older_than_selection"]))
    block = wd.postclose_safe(at=AT, day="2026-12-04")
    assert block["state"] == "ok" and block["warn"] is False
    assert block["gate_lines"] == 3 and block["archive_count"] == 3
    assert block["selection_dirs"] == 15 and block["selection_log_rows"] == 15
    # findings 只记录，不改 state（rc=1 也不许把有产物的一天判成 warn）
    assert block["errors"] == 1 and block["warnings"] == 2
    assert block["finding_codes"] == ["archive_older_than_selection"]


def test_script_failure_is_unknown(monkeypatch):
    _stub(monkeypatch, -1, "TimeoutExpired: 90s")
    block = wd.postclose_safe(at=AT, day="2026-12-07")
    assert block["state"] == "unknown" and block["warn"] is False
    assert block["why"].startswith("TimeoutExpired")


def test_jsons_without_gate_log_is_unknown(monkeypatch):
    _stub(monkeypatch, 0, json.dumps({"date": "2026-12-07", "archive": {}}, ensure_ascii=False))
    block = wd.postclose_safe(at=AT, day="2026-12-07")
    assert block["state"] == "unknown" and "why" in block


def test_same_hour_reuses_previous_block(monkeypatch):
    calls: list[str] = []
    _stub(monkeypatch, 0, _audit_json("2026-12-07", gate=0, archive=0, selection=0), calls)
    first = wd.postclose_safe(at=AT, day="2026-12-07")
    prev = {"postclose": first}
    again = wd.postclose_safe(prev=prev, at=datetime(2026, 12, 7, 8, 40), day="2026-12-07")
    assert calls == ["2026-12-07"]                 # 同小时不再真跑
    assert again["cached"] is True
    assert again["checked_at"] == "2026-12-07T08:05:00"  # 仍是真跑那次的时间

    next_hour = wd.postclose_safe(prev=prev, at=datetime(2026, 12, 7, 9, 2), day="2026-12-07")
    assert calls == ["2026-12-07", "2026-12-07"]
    assert next_hour["cached"] is False and next_hour["checked_at"].startswith("2026-12-07T09:02")


def test_default_date_is_yesterday(monkeypatch):
    calls: list[str] = []
    _stub(monkeypatch, 0, _audit_json("2026-12-06", gate=0, archive=0, selection=0), calls)
    monkeypatch.setattr(wd, "_yesterday_local", lambda at: "2026-12-06")
    block = wd.postclose_safe(at=AT)
    assert calls == ["2026-12-06"] and block["date"] == "2026-12-06"


def test_indented_json_block_is_parsed(monkeypatch):
    """`audit_postclose.py --json` 打的是 indent=2 多行块，前导还可能带提示行。

    第一次接链就栽在这里：按「一整行 {…}」解析，一块好好的 JSON 变成 unknown。
    """
    text = "diagnostic: fallback used\n" + json.dumps(
        json.loads(_audit_json("2026-12-07", gate=2, archive=2, selection=2)),
        ensure_ascii=False, indent=2)
    _stub(monkeypatch, 0, text)
    block = wd.postclose_safe(at=AT, day="2026-12-07")
    assert block["state"] == "ok" and block["gate_lines"] == 2


def test_log_line_separates_non_trading_from_workday():
    weekend = {"date": "2026-12-06", "gate_lines": 0, "archive_count": 0,
               "selection_dirs": 0, "non_trading_day": True, "errors": 0, "warnings": 0}
    line = wd.postclose_log_line(weekend, AT)
    assert line.startswith("[2026-12-07 08:05:00] WARNING postclose empty date=2026-12-06")
    assert "非交易日（周末/节假日）空跑属预期" in line

    workday = {**weekend, "date": "2026-12-07", "non_trading_day": False}
    line = wd.postclose_log_line(workday, AT)
    assert "17:30" in line and "需人工核对" in line


# ── q-289：non_trading_day 取真实交易日历（含节假日），不再只看星期几 ──────

def test_all_empty_on_weekday_holiday_is_non_trading_not_alarm(monkeypatch):
    """2026-10-01 是周四但休市：三处全空属预期，不许喊「17:30 链未触发」。"""
    _stub(monkeypatch, 0, _audit_json("2026-10-01", gate=0, archive=0, selection=0))
    block = wd.postclose_safe(at=AT, day="2026-10-01")
    assert block["state"] == "warn"
    assert block["non_trading_day"] is True
    assert "非交易日" in block["why"]
    assert "未触发" not in block["why"]


def test_calendar_exception_falls_back_to_weekday(monkeypatch):
    """日历模块抛错时退回星期几启发式（周五=交易日），快照照常生成。"""
    import utils.trading_calendar as tc

    def boom(day):
        raise RuntimeError("calendar missing")

    monkeypatch.setattr(tc, "is_trading_day", boom)
    _stub(monkeypatch, 0, _audit_json("2026-12-04", gate=0, archive=0, selection=0))
    block = wd.postclose_safe(at=AT, day="2026-12-04")
    assert block["state"] == "warn"
    assert block["non_trading_day"] is False and "17:30" in block["why"]


def test_saturday_is_non_trading_via_calendar(monkeypatch):
    _stub(monkeypatch, 0, _audit_json("2026-12-05", gate=0, archive=0, selection=0))
    block = wd.postclose_safe(at=AT, day="2026-12-05")
    assert block["non_trading_day"] is True
