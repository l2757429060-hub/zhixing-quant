"""tests/test_forward_chronology_check.py — 首条快照时序证据（q-347）

覆盖验收要求的三个形态：**正序**（archive 早于 predicted_at）、**倒序**（archive 晚于）、
**缺文件**（archive 目录在、selection.json 不在）；另加补录 N/A、无该日记录、台账缺失、
无 source_archive 的归档回退与同日多归档歧义。

全部用 tmp 台账 / tmp 归档，不读真实数据（十二路并行 tick 正在改它）。
"""
from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_chronology_under_test",
                                               ROOT / "scripts" / "forward_chronology_check.py")
fcc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fcc)

TZ = datetime.now().astimezone().tzinfo
DAY = "2026-12-07"


def _ledger(tmp: Path, records: list[dict]) -> Path:
    p = tmp / "daily_snapshots.json"
    p.write_text(json.dumps({"records": records}, ensure_ascii=False), encoding="utf-8")
    return p


def _archive(tmp: Path, name: str, *, mtime: datetime, with_selection: bool = True) -> Path:
    d = tmp / "selections" / name
    d.mkdir(parents=True, exist_ok=True)
    if with_selection:
        sel = d / "selection.json"
        sel.write_text("{}", encoding="utf-8")
        ts = mtime.timestamp()
        os.utime(sel, (ts, ts))
    return d


def _rec(predicted_at: str, *, backfill: int = 0, archive: str | None = "2026-12-07_223000_000001",
         trade_date: str = DAY) -> dict:
    r = {"record_type": "daily_forecast_snapshot", "trade_date": trade_date, "backfill": backfill,
         "predicted_at": predicted_at}
    if archive is not None:
        r["source_archive"] = archive
    return r


def _run(tmp: Path, records: list[dict], day: str = DAY) -> dict:
    return fcc.check_date(records, fcc._parse_day(day), tmp / "selections")


def test_positive_order_passes_and_prints_seconds(tmp_path: Path):
    _archive(tmp_path, "2026-12-07_223000_000001",
             mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    out = _run(tmp_path, [_rec("2026-12-07T22:30:05+08:00")])
    assert out["rc"] == 0
    assert out["rows"][0]["status"] == "PASS"
    assert out["rows"][0]["delta_seconds"] == 5.0


def test_reverse_order_fails(tmp_path: Path):
    _archive(tmp_path, "2026-12-07_223000_000001",
             mtime=datetime(2026, 12, 7, 22, 30, 10, tzinfo=TZ))
    out = _run(tmp_path, [_rec("2026-12-07T22:30:05+08:00")])
    assert out["rc"] == 1
    assert out["rows"][0]["status"] == "FAIL"
    assert out["rows"][0]["delta_seconds"] == -5.0
    assert "先预测后补归档" in out["rows"][0]["reason"]


def test_missing_selection_json_fails(tmp_path: Path):
    _archive(tmp_path, "2026-12-07_223000_000001",
             mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ), with_selection=False)
    out = _run(tmp_path, [_rec("2026-12-07T22:30:05+08:00")])
    assert out["rc"] == 1
    assert out["rows"][0]["status"] == "FAIL"
    assert "selection.json 缺失" in out["rows"][0]["reason"]


def test_backfill_is_not_applicable(tmp_path: Path):
    out = _run(tmp_path, [_rec("2026-12-05T19:43:18+08:00", backfill=1)])
    assert out["rc"] == 0
    assert out["rows"][0]["status"] == "N/A"
    assert "历史补录" in out["rows"][0]["reason"]


def test_no_record_for_date_is_unknown(tmp_path: Path):
    out = _run(tmp_path, [_rec("2026-12-04T22:30:05+08:00", trade_date="2026-12-04")])
    assert out["rc"] == 2
    assert out["rows"] == []


def test_missing_ledger_is_unknown(tmp_path: Path):
    assert fcc.load_records(tmp_path / "nope.json") is None
    assert fcc.main(["--date", DAY, "--ledger", str(tmp_path / "nope.json")]) == 2


def test_archive_fallback_when_source_archive_absent(tmp_path: Path):
    _archive(tmp_path, "2026-12-07_223000_000001",
             mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    out = _run(tmp_path, [_rec("2026-12-07T22:30:05+08:00", archive=None)])
    assert out["rc"] == 0
    assert out["rows"][0]["status"] == "PASS"


def test_multiple_archives_without_source_is_ambiguous(tmp_path: Path):
    _archive(tmp_path, "2026-12-07_223000_000001",
             mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _archive(tmp_path, "2026-12-07_230000_000002",
             mtime=datetime(2026, 12, 7, 23, 0, 0, tzinfo=TZ))
    out = _run(tmp_path, [_rec("2026-12-07T22:31:00+08:00", archive=None)])
    assert out["rc"] == 1
    assert out["rows"][0]["status"] == "FAIL"
    assert "多于一个" in out["rows"][0]["reason"]


def test_cli_rc_follows_worst_row(tmp_path: Path):
    _archive(tmp_path, "2026-12-07_223000_000001",
             mtime=datetime(2026, 12, 7, 22, 30, 10, tzinfo=TZ))
    ledger = _ledger(tmp_path, [_rec("2026-12-07T22:30:05+08:00")])
    assert fcc.main(["--date", DAY, "--ledger", str(ledger),
                     "--selections", str(tmp_path / "selections")]) == 1
