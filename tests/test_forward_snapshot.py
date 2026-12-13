"""forward 快照前置自检的契约测试（q-084）。

守住三件事：
1. 回放只读当日及以前的数据——归档里出现未来日期必须被拦下；
2. 没有归档时必须返回 blocked，不能伪造成通过；
3. 台账里「后补被标成前瞻」的记录必须被 audit 报出来。
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.forward_ledger import _content_hash, _hash_body, ledger_path
from scripts.forward_snapshot import (
    audit_ledger,
    check_forward_record,
    collect_dates,
    replay_snapshot,
)


def _make_archive(tmp_path: Path, trade_date: str, extra: dict | None = None,
                  generated_at: str | None = None) -> Path:
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_120000_000000"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "generated_at": generated_at or f"{trade_date}T21:58:53+08:00",
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
            "ranking_frozen_on": "2026-09-04",
        },
        "stats": {"valid": 38},
        "consensus": [{"code": "000001", "name": "平安银行", "composite_score": 8.68}],
        "matched": [],
    }
    payload.update(extra or {})
    (arch / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return arch


def _record(trade_date: str, predicted_at: str, backfill: int,
            generated_at: str | None = None, signal_date: str | None = None) -> dict:
    record = {
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "fp-test", "ranking_version": "consensus-v2-tiebreak"},
        "run_id": "run-test",
        "backfill": backfill,
        "source_archive": f"{trade_date}_120000_000000",
        "predictions_status": "ok",
        "data_cutoff": {
            "signal_date": signal_date or trade_date,
            "archive_generated_at": generated_at or f"{trade_date}T21:58:53+08:00",
            "data_as_of": trade_date,
        },
        "input_summary": {"valid_candidates": 38},
        "predictions": {"consensus": [], "matched": [], "consensus_count": 0, "matched_count": 0},
        "amv_timing": None,
    }
    record["content_hash"] = _content_hash(_hash_body(record))
    return record


def _write_ledger(tmp_path: Path, records: list[dict]) -> None:
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def test_collect_dates_only_iso_dates():
    payload = {"a": "2026-12-04T21:58:53+08:00", "b": ["x", "2026-12-07"], "c": 1.5, "d": 20261204}
    assert collect_dates(payload) == ["2026-12-04", "2026-12-07"]


def test_check_forward_record_passes_for_same_day_record():
    assert check_forward_record(_record("2026-12-04", "2026-12-04T22:30:00+08:00", 0), "2026-12-04") == []


def test_check_forward_record_flags_next_day_archive_and_signal():
    problems = check_forward_record(
        _record("2026-12-04", "2026-12-04T22:30:00+08:00", 0,
                generated_at="2026-12-05T19:43:18+08:00", signal_date="2026-12-05"),
        "2026-12-04",
    )
    assert any("晚于 as_of" in p for p in problems)
    assert any("不等于 as_of" in p for p in problems)


def test_replay_blocked_without_archive(tmp_path: Path):
    result = replay_snapshot("2026-12-05", tmp_path)
    assert result["status"] == "blocked"
    assert result["record"] is None
    assert "无选股归档" in result["problems"][0]


def test_replay_passes_and_reproduces_forward_record(tmp_path: Path):
    _make_archive(tmp_path, "2026-12-04")
    result = replay_snapshot("2026-12-04", tmp_path)
    assert result["status"] == "pass", result["problems"]
    record = result["record"]
    assert record["backfill"] == 0
    assert record["data_cutoff"]["data_as_of"] == "2026-12-04"
    assert record["source_archive"].startswith("2026-12-04_")


def test_replay_fails_when_archive_contains_future_date(tmp_path: Path):
    _make_archive(tmp_path, "2026-12-04", extra={"next_session_hint": "2026-12-07"})
    result = replay_snapshot("2026-12-04", tmp_path)
    assert result["status"] == "fail"
    assert "2026-12-07" in result["problems"][-1]


def test_audit_flags_backfill_zero_written_on_later_day(tmp_path: Path):
    good = _record("2026-12-04", "2026-12-04T22:30:00+08:00", 0)
    fake = _record("2026-12-04", "2026-12-05T21:53:20+08:00", 0)
    _write_ledger(tmp_path, [good, fake])
    result = audit_ledger(tmp_path)
    assert result["status"] == "fail"
    assert result["forward_rows"] == 2 and result["clean_forward_rows"] == 1
    assert any("后补被标成前瞻" in v for v in result["violations"])


def test_audit_passes_for_clean_ledger(tmp_path: Path):
    _write_ledger(tmp_path, [_record("2026-12-04", "2026-12-04T22:30:00+08:00", 0),
                             _record("2026-12-04", "2026-12-05T19:43:18+08:00", 1)])
    result = audit_ledger(tmp_path)
    assert result["status"] == "pass"
    assert result["violations"] == []
