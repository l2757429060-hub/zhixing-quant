"""tests/test_ledger_restore_rehearsal.py — q-592 台账备份恢复演练单测。

覆盖：干净备份全链自证、链头只覆盖前缀、截断备份报行号、哈希漂移断在前缀、
BOM、空文件、缺 content_hash、最新备份坏了自动退到次新、链头超前、基线漂移、
生产台账字节不变、CLI 的 --json 结构与退出码。
"""
from __future__ import annotations

import codecs
import json
import os
from pathlib import Path

from scripts.ledger_restore_rehearsal import (
    BROKEN,
    LEDGER_DIR,
    SELF_VERIFIED_FULL,
    SELF_VERIFIED_PARTIAL,
    SELF_VERIFIED_RECORDS_ONLY,
    _ledger_snapshot,
    analyze_backup,
    chain_head,
    hash_tools,
    main,
    record_start_lines,
    run_rehearsal,
)


def make_record(trade_date: str = "2026-12-04", run_id: str = "run-1",
                code: str = "000001") -> dict:
    content_hash, hash_body, _ = hash_tools()
    record = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": trade_date,
        "predicted_at": f"{trade_date}T22:35:00+08:00",
        "backfill": 0,
        "factor_snapshot_version": "test-v1",
        "run_id": run_id,
        "model_fingerprint": {"fingerprint": f"test-{run_id}"},
        "predictions": {"consensus": [{"rank": 1, "code": code, "name": f"票{code}"}]},
        "input_summary": {"valid_candidates": 10, "signal_date": trade_date},
    }
    record["content_hash"] = content_hash(hash_body(record))
    return record


def ledger_bytes(records: list[dict]) -> bytes:
    payload = {"version": 1, "records": records}
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def head_for(records: list[dict]) -> dict:
    return {"count": len(records), "head": chain_head([r["content_hash"] for r in records])}


def write_backup(directory: Path, records: list[dict], name: str,
                 raw: bytes | None = None) -> Path:
    path = directory / name
    path.write_bytes(raw if raw is not None else ledger_bytes(records))
    return path


def test_clean_backup_self_verifies_whole_chain():
    records = [make_record("2026-12-0%d" % day, f"run-{day}") for day in (4, 5, 7)]
    result = analyze_backup(ledger_bytes(records), name="bak-clean",
                            head=head_for(records), baseline_entry=None)
    assert result.readable and result.records_total == 3
    assert result.prefix_ok == 3
    assert result.chain_status == "MATCH_FULL"
    assert result.verdict == SELF_VERIFIED_FULL
    assert result.verifiable_upto == 3
    assert result.gaps == []


def test_chain_head_covers_prefix_only():
    records = [make_record("2026-12-0%d" % day, f"run-{day}") for day in (4, 5, 7)]
    head = head_for(records[:2])
    result = analyze_backup(ledger_bytes(records), name="bak-older",
                            head=head, baseline_entry=None)
    assert result.chain_status == "MATCH_PREFIX"
    assert result.chain_attested == 2
    assert result.verdict == SELF_VERIFIED_PARTIAL
    assert result.verifiable_upto == 2
    assert [g["index"] for g in result.gaps] == [2]
    assert "链头只记到 2 条" in result.gaps[0]["detail"]


def test_truncated_backup_reports_line_and_rc(tmp_path):
    records = [make_record("2026-12-04", "run-1")]
    raw = ledger_bytes(records)[:-25]
    result = analyze_backup(raw, name="bak-trunc", head=None, baseline_entry=None)
    assert result.readable is False
    assert result.parse_error and "JSON" in result.parse_error
    assert isinstance(result.parse_error_line, int) and result.parse_error_line >= 1
    assert result.verdict == BROKEN

    write_backup(tmp_path, records, "daily_snapshots.json.bak-trunc", raw=raw)
    rc = main(["--ledger-dir", str(tmp_path), "--head", str(tmp_path / "no-head.json"),
               "--baseline", str(tmp_path / "no-base.json")])
    assert rc == 1


def test_hash_drift_breaks_prefix_at_record():
    records = [make_record("2026-12-04", "run-1"), make_record("2026-12-05", "run-2")]
    tampered = [dict(r) for r in records]
    tampered[1] = json.loads(json.dumps(records[1]))
    tampered[1]["predictions"]["consensus"][0]["name"] = "被改过的票"
    raw = ledger_bytes(tampered)
    lines = record_start_lines(raw.decode("utf-8"))
    result = analyze_backup(raw, name="bak-drift", head=None, baseline_entry=None)
    assert result.prefix_ok == 1
    assert result.checks[1].state == "hash_mismatch"
    assert result.verdict == BROKEN
    assert result.gaps[0]["index"] == 1
    assert result.gaps[0]["line"] == lines[1]


def test_bom_backup_still_verifies():
    records = [make_record("2026-12-04", "run-1")]
    raw = codecs.BOM_UTF8 + ledger_bytes(records)
    result = analyze_backup(raw, name="bak-bom", head=head_for(records), baseline_entry=None)
    assert result.bom is True
    assert result.readable is True
    assert result.verdict == SELF_VERIFIED_FULL


def test_empty_backup_is_unreadable():
    result = analyze_backup(b"", name="bak-empty", head=None, baseline_entry=None)
    assert result.readable is False
    assert "空文件" in (result.parse_error or "")
    assert result.verdict == BROKEN


def test_missing_content_hash_breaks_at_first_record():
    records = [make_record("2026-12-04", "run-1")]
    records[0].pop("content_hash")
    result = analyze_backup(ledger_bytes(records), name="bak-nohash",
                            head=None, baseline_entry=None)
    assert result.checks[0].state == "missing_hash"
    assert result.prefix_ok == 0
    assert result.verdict == BROKEN
    assert result.gaps[0]["reason"] == "content_hash 缺失"


def test_scan_falls_back_when_newest_backup_is_broken(tmp_path):
    good = write_backup(tmp_path, [make_record()], "daily_snapshots.json.bak-20261205_100000")
    broken = write_backup(tmp_path, [make_record()], "daily_snapshots.json.bak-20261207_100000",
                          raw=b"{  ")
    os.utime(broken, (broken.stat().st_atime, good.stat().st_mtime + 60))

    result = run_rehearsal(tmp_path, head_path=tmp_path / "no-head.json",
                           baseline_path=tmp_path / "no-base.json", tmp_dir=tmp_path / "tmp")
    assert result.candidate == good.name
    assert result.skipped and result.skipped[0]["name"] == broken.name
    assert result.readable is True
    assert result.chain_status == "NO_HEAD"
    assert result.verdict == SELF_VERIFIED_RECORDS_ONLY


def test_head_ahead_of_backup_cannot_attest():
    records = [make_record("2026-12-04", "run-1")]
    head = {"count": 5, "head": chain_head([r["content_hash"] for r in records])}
    result = analyze_backup(ledger_bytes(records), name="bak-old", head=head, baseline_entry=None)
    assert result.chain_status == "HEAD_AHEAD"
    assert result.chain_attested == 0
    assert result.verdict == SELF_VERIFIED_RECORDS_ONLY
    assert "备份早于最近一次审计" in result.gaps[0]["detail"]


def test_baseline_byte_drift_downgrades_verdict():
    records = [make_record("2026-12-04", "run-1")]
    result = analyze_backup(ledger_bytes(records), name="bak-x", head=head_for(records),
                            baseline_entry={"sha256": "0" * 64})
    assert result.baseline_state == "mismatch"
    assert result.verdict == BROKEN
    assert result.gaps[-1]["reason"] == "字节级基线漂移"


def test_production_ledger_untouched():
    before = _ledger_snapshot(LEDGER_DIR)
    result = run_rehearsal()
    after = _ledger_snapshot(LEDGER_DIR)
    assert result.prod_untouched is True
    assert before == after
    assert result.source_sha256 == result.restored_sha256


def test_record_start_lines_maps_each_object():
    records = [make_record("2026-12-0%d" % day, f"run-{day}") for day in (4, 5, 7)]
    lines = record_start_lines(ledger_bytes(records).decode("utf-8"))
    assert len(lines) == 3
    assert lines[0] == 4          # 1 `{` / 2 version / 3 "records": [ / 4 第一条
    assert lines[0] < lines[1] < lines[2]


def test_cli_json_shape(tmp_path, capsys):
    records = [make_record("2026-12-04", "run-1")]
    write_backup(tmp_path, records, "daily_snapshots.json.bak-20261205_100000")
    head_path = tmp_path / "head.json"
    head_path.write_text(json.dumps(head_for(records)), encoding="utf-8")
    rc = main(["--ledger-dir", str(tmp_path), "--head", str(head_path),
               "--baseline", str(tmp_path / "no-base.json"), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == SELF_VERIFIED_FULL
    assert payload["verifiable_upto"] == 1
    assert payload["restored_identical"] is True
    assert payload["prod_untouched"] is True
