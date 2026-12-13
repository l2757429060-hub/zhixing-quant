"""tests/test_claim_refusal_audit.py — claim 拒绝原因分布审计（scripts/claim_refusal_audit.py）。

钉住：协议族映射（rc 优先、旧文本回退）；plaintext EVT 回声去重与孤儿补录；
旧文本行归类；占比/可定位率/样本轮转；报告只写 --out 一个文件（journal 不动）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import claim_refusal_audit as audit


def _evt(ts: str, caller: str, target: str, rc: int, reason: str = "") -> dict:
    detail = f"EVT=claim_fail by={caller} id={target} rc={rc} at={ts}"
    if reason:
        detail += f" reason={reason}"
    detail += f"｜caller={caller}"
    return {"ts": ts, "actor": f"tick:{caller}" if caller.startswith("q-") else caller,
            "target": target, "action": "claim_refused", "detail": detail}


def _legacy(ts: str, caller: str, target: str, text: str) -> dict:
    return {"ts": ts, "actor": f"tick:{caller}", "target": target,
            "action": "claim_refused", "detail": text}


def _claim(ts: str, actor: str, target: str) -> dict:
    return {"ts": ts, "actor": actor, "target": target, "action": "claim",
            "detail": f"EVT=claim by={actor} id={target} rc=0 at={ts}"}


def _write(tmp: Path, rows: list[dict], extra_lines: list[str] | None = None) -> Path:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    lines += list(extra_lines or [])
    path = tmp / "journal.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_protocol_family_and_subtype_mapping():
    cases = [
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 7, "并发已满 8/8"), "REFUSE", "cap=8/8"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 5, "reserved_by_other pid=9"),
         "TAKEN_BY", "RESERVED_BY（派工器预占）"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 5, "already_in_progress claimed_by=tick:q-1"),
         "TAKEN_BY", "HELD（已被持有）"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 6,
              "file_conflict BUSY q-3｜NOT_CLAIMABLE:file_conflict"),
         "NOT_CLAIMABLE", "FILE_CONFLICT"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 6, "board_clash BUSY_BOARD"),
         "NOT_CLAIMABLE", "BOARD_CLASH"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 6, "closed:done"), "NOT_CLAIMABLE", "CLOSED:done"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 4, "NOT_FOUND"), "NOT_FOUND", "NOT_FOUND"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 3, "object_missing 2/2 files"),
         "STALE_OBJECT", "STALE_OBJECT"),
        (_evt("2026-12-07T15:00:00", "q-1", "q-2", 8, "not_owner status=done task=q-1"),
         "NOT_OWNER", "NOT_OWNER"),
    ]
    for row, family, subtype in cases:
        rec = audit.parse_refusal(row)
        assert audit.protocol_family(rec) == family, row["detail"]
        assert audit.refusal_subtype(rec, family) == subtype, row["detail"]


def test_plaintext_echo_deduped_and_success_not_counted():
    ts = "2026-12-07T16:00:00"
    rows = [_evt(ts, "q-1", "q-2", 7, "并发已满 8/8"),
            _claim(ts, "q-3", "q-4")]
    plain = [f"EVT=claim_fail by=q-1 id=q-2 rc=7 at={ts} reason=并发已满 8/8",
             f"EVT=claim by=q-3 id=q-4 rc=0 at={ts}"]
    events, meta = audit.build_events(rows, plain)
    assert len(events) == 1 and events[0]["family"] == "REFUSE"
    assert meta["dup_plaintext"] == 1 and meta["orphan_plaintext"] == 0


def test_orphan_plaintext_becomes_event(tmp_path):
    plain = ["EVT=claim_fail by=tick:q-9 id=q-8 rc=7 at=2026-12-07T17:00:00 reason=并发已满 4/4"]
    rows = [_claim("2026-12-07T17:00:01", "tick:q-9", "q-7")]
    journal = _write(tmp_path, rows, plain)
    data, plain_lines, _ = audit.load_journal(journal)
    events, meta = audit.build_events(data, plain_lines)
    assert meta["orphan_plaintext"] == 1
    assert len(events) == 1 and events[0]["source"] == "plaintext-orphan"
    assert events[0]["subtype"] == "cap=4/4"


def test_legacy_text_rows_classified():
    rows = [
        _legacy("2026-12-07T12:41:25", "q-469", "q-475", "并发已满 8/8｜caller=tick:q-469"),
        _legacy("2026-12-07T12:45:00", "q-470", "q-504", "文件冲突 BUSY q-504｜caller=tick:q-470"),
    ]
    events, _ = audit.build_events(rows, [])
    assert [e["family"] for e in events] == ["REFUSE", "NOT_CLAIMABLE"]
    assert events[0]["subtype"] == "cap=8/8" and events[1]["subtype"] == "FILE_CONFLICT"
    assert events[0]["source"] == "json-legacy"


def test_summary_ratios_locatable_and_sample_rotation():
    rows = [
        _evt("2026-12-07T10:00:00", "q-1", "q-2", 7, "并发已满 8/8"),
        _evt("2026-12-07T10:01:00", "q-1", "q-3", 7, "并发已满 4/4"),
        _evt("2026-12-07T10:02:00", "q-2", "q-4", 5, "reserved_by_other pid=7"),
        _evt("2026-12-07T10:03:00", "q-3", "q-5", 6, "file_conflict BUSY q-6"),
    ]
    events, _ = audit.build_events(rows, [])
    summary = audit.summarize(events, claims=6)
    assert summary["total_refusals"] == 4 and summary["claims"] == 6
    assert summary["by_family"] == {"REFUSE": 2, "TAKEN_BY": 1, "NOT_CLAIMABLE": 1,
                                   "NOT_FOUND": 0, "STALE_OBJECT": 0, "NOT_OWNER": 0,
                                   "MISSING_FILES": 0, "OTHER": 0}
    assert abs(sum(summary["ratios"].values()) - 1.0) < 1e-6
    assert summary["locatable"] == 4 and summary["locatable_ratio"] == 1.0
    assert summary["refusal_rate"] == pytest.approx(0.4)
    samples = audit.pick_samples(events, limit=10)
    assert len(samples) == 4
    assert {s["family"] for s in samples} == {"REFUSE", "TAKEN_BY", "NOT_CLAIMABLE"}


def test_samples_capped_at_ten():
    rows = [_evt(f"2026-12-07T11:{i:02d}:00", "q-1", f"q-{i}", 7, "并发已满 8/8")
            for i in range(12)]
    events, _ = audit.build_events(rows, [])
    assert len(audit.pick_samples(events, limit=10)) == 10


def test_cli_writes_only_out_and_leaves_journal_untouched(tmp_path):
    rows = [
        _evt("2026-12-07T09:00:00", "q-1", "q-2", 7, "并发已满 4/4"),
        _evt("2026-12-07T09:01:00", "q-2", "q-3", 5, "reserved_by_other pid=5"),
        _claim("2026-12-07T09:02:00", "q-4", "q-5"),
    ]
    journal = _write(tmp_path, rows)
    before = journal.read_bytes()
    out = tmp_path / "report.md"
    rc = audit.main(["--journal", str(journal), "--out", str(out), "--skip-logs"])
    assert rc == 0 and out.exists()
    assert journal.read_bytes() == before
    text = out.read_text(encoding="utf-8")
    assert "claim 拒绝原因分布审计" in text
    assert "不写队列" in text
    assert text.count("| 1 |") >= 1 and "REFUSE" in text and "TAKEN_BY" in text
    assert "| 1 | 2026-12-07T09:00:00" in text


def test_cli_missing_journal_returns_4(tmp_path):
    rc = audit.main(["--journal", str(tmp_path / "nope.jsonl"), "--skip-logs"])
    assert rc == 4


def test_selftest_noise_excluded_by_default():
    rows = [
        _evt("2026-12-07T14:19:11", "smoke", "q-selftest2", 4, "NOT_FOUND"),
        _evt("2026-12-07T14:20:00", "q-1", "q-2", 7, "并发已满 8/8"),
    ]
    events, _ = audit.build_events(rows, [])
    default = audit.summarize(events, claims=3)
    assert default["noise"] == 1 and default["total_refusals"] == 1
    assert default["by_family"]["NOT_FOUND"] == 0
    with_noise = audit.summarize(events, claims=3, include_noise=True)
    assert with_noise["total_refusals"] == 2 and with_noise["by_family"]["NOT_FOUND"] == 1


def test_since_filter_keeps_window(tmp_path):
    rows = [_evt("2026-12-07T09:00:00", "q-1", "q-2", 7, "并发已满 8/8"),
            _evt("2026-12-08T09:00:00", "q-1", "q-3", 7, "并发已满 4/4")]
    journal = _write(tmp_path, rows, ["{broken"])
    data, plain, stats = audit.load_journal(journal)
    assert stats["bad_json"] == 1
    events, _ = audit.build_events(data, plain)
    kept = audit._filter_events(events, since="2026-12-08")
    assert [e["subtype"] for e in kept] == ["cap=4/4"]
