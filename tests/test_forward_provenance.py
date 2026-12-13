"""tests/test_forward_provenance.py — forward 首条快照证据链自检（q-479）

覆盖验收要求的两个方向：**四根锚点齐全时 PASS 且链摘要可复算**，以及
**任一锚点缺失 / 哈希不符 / 时间倒挂时 rc=1**。全部用 tmp 台账、tmp 归档、tmp 封存目录，
不读真实数据（多路 tick 正在写台账）。

封存校验走真实口径 ``ops/holdout_guard.verify_sealed``（会 import pandas），不另写一套哈希规则。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("forward_provenance_under_test",
                                               ROOT / "scripts" / "forward_provenance.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

from pipeline.forward_ledger import _content_hash, _hash_body  # noqa: E402 — 台账哈希唯一口径

TZ = datetime.now().astimezone().tzinfo
DAY = "2026-12-07"
ARCHIVE = "2026-12-07_223000_000001"
PREDICTED = "2026-12-07T22:30:05+08:00"


def _record(*, trade_date: str = DAY, predicted: str = PREDICTED, backfill: int = 0,
            archive: str = ARCHIVE) -> dict:
    rec = {
        "record_type": "daily_forecast_snapshot",
        "trade_date": trade_date,
        "backfill": backfill,
        "source_archive": archive,
        "predicted_at": predicted,
        "input_summary": {"ranking_version": "v1"},
        "predictions": [{"code": "000001", "score": 1.0}],
        "amv_timing": {"mode": "close"},
        "factor_snapshot_version": "v1",
        "data_cutoff": {"archive_generated_at": predicted},
        "model_fingerprint": "m1",
    }
    rec["content_hash"] = _content_hash(_hash_body(rec))
    return rec


def _write_ledger(tmp: Path, records: list[dict]) -> Path:
    p = tmp / "daily_snapshots.json"
    p.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False), encoding="utf-8")
    # 台账文件 mtime 必须晚于记录的 predicted_at（真实落盘就是先写记录、后落文件）
    try:
        ts = fp._parse_dt(records[0].get("predicted_at")).timestamp() + 5
        os.utime(p, (ts, ts))
    except (AttributeError, TypeError):
        pass
    return p


def _write_archive(tmp: Path, *, mtime: datetime, name: str = ARCHIVE,
                   body: bytes = b'{"picks": []}') -> Path:
    d = tmp / "selections" / name
    d.mkdir(parents=True, exist_ok=True)
    sel = d / "selection.json"
    sel.write_bytes(body)
    ts = mtime.timestamp()
    os.utime(sel, (ts, ts))
    return d


def _write_sealed(tmp: Path, *, sealed_at: str = "2026-12-05T23:53:30+08:00",
                  body: bytes = b'{"result": "sealed"}') -> Path:
    sealed = tmp / "sealed"
    sealed.mkdir(parents=True, exist_ok=True)
    artifact = sealed / "result_2026-12.json"
    artifact.write_bytes(body)
    manifest = {
        "version": 1,
        "interval": {"start": "2020-01-01", "end": "2020-12-31"},
        "created_at": sealed_at,
        "updated_at": sealed_at,
        "entries": [{
            "artifact": "result_2026-12.json", "kind": "result",
            "sha256": fp._sha256_bytes(body), "size_bytes": len(body),
            "sealed_at": sealed_at, "source": "test", "revealed": False,
        }],
        "archived_entries": [],
    }
    (sealed / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    return sealed


def _write_journal(tmp: Path, rows: list[dict]) -> Path:
    p = tmp / "journal.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def _witness(ts: str = "2026-12-07T22:35:00+08:00", *, action: str = "done",
             detail: str | None = None) -> dict:
    return {"ts": ts, "actor": "tick:q-999", "task": "q-999", "action": action,
            "target": ARCHIVE, "detail": detail or f"快照落盘：归档 {ARCHIVE} 已在位",
            "pid": 1, "host": "test"}


def _check(tmp: Path, *, record: dict | None = None, index: int = 1) -> dict:
    ledger = _write_ledger(tmp, [record or _record()])
    return fp.check_all(ledger, tmp / "selections", tmp / "journal.jsonl", tmp / "sealed")


def _full_fixture(tmp: Path) -> None:
    _write_archive(tmp, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp)
    _write_journal(tmp, [_witness()])


def test_four_anchors_pass_and_digest_recomputes(tmp_path: Path):
    _full_fixture(tmp_path)
    out = _check(tmp_path)
    assert out["rc"] == 0
    row = out["results"][0]
    assert [l["status"] for l in row["links"]] == ["PASS"] * 4
    assert [l["step"] for l in row["links"]] == [
        "holdout_seal", "archive_selection", "ledger_record", "journal_witness"]
    # 链摘要必须能被任何拿到四个 (step, sha256, ts) 的人复算出来
    material, digest = fp.chain_digest(row["links"])
    assert material == row["chain_material"]
    assert digest == row["chain_digest"]
    assert len(digest) == 64
    assert row["forward_eligible"] is True


def test_digest_changes_when_any_anchor_changes(tmp_path: Path):
    _full_fixture(tmp_path)
    row = _check(tmp_path)["results"][0]
    links2 = [dict(l) for l in row["links"]]
    links2[0]["sha256"] = "0" * 64
    _, digest2 = fp.chain_digest(links2)
    assert digest2 != row["chain_digest"]


def test_missing_archive_fails(tmp_path: Path):
    _write_sealed(tmp_path)
    _write_journal(tmp_path, [_witness()])
    out = _check(tmp_path)  # 没有 selections 目录
    assert out["rc"] == 1
    link = out["results"][0]["links"][1]
    assert link["status"] == fp.FAIL and "缺失" in link["reason"]


def test_archive_after_prediction_inverts(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 10, tzinfo=TZ))
    _write_sealed(tmp_path)
    _write_journal(tmp_path, [_witness()])
    out = _check(tmp_path)
    assert out["rc"] == 1
    assert out["results"][0]["links"][1]["status"] == fp.FAIL
    assert any("归档" in s and "晚于预测" in s for s in out["results"][0]["timeline_inversions"])


def test_missing_witness_fails(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path)
    _write_journal(tmp_path, [])
    out = _check(tmp_path)
    assert out["rc"] == 1
    link = out["results"][0]["links"][3]
    assert link["status"] == fp.FAIL and "见证" in link["reason"]


def test_witness_before_prediction_inverts(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path)
    _write_journal(tmp_path, [_witness("2026-12-07T22:29:00+08:00")])
    out = _check(tmp_path)
    assert out["rc"] == 1
    assert any("见证" in s for s in out["results"][0]["timeline_inversions"])


def test_noise_events_do_not_count_as_witness(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path)
    _write_journal(tmp_path, [_witness("2026-12-07T22:35:00+08:00", action="warn")])
    out = _check(tmp_path)
    assert out["rc"] == 1
    assert out["results"][0]["links"][3]["status"] == fp.FAIL


def test_holdout_hash_mismatch_fails(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    sealed = _write_sealed(tmp_path)
    (sealed / "result_2026-12.json").write_bytes(b'{"result": "tampered"}')
    _write_journal(tmp_path, [_witness()])
    out = _check(tmp_path)
    assert out["rc"] == 1
    link = out["results"][0]["links"][0]
    assert link["status"] == fp.FAIL and "哈希不一致" in link["reason"]


def test_holdout_sealed_after_prediction_inverts(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path, sealed_at="2026-12-08T09:00:00+08:00")
    _write_journal(tmp_path, [_witness()])
    out = _check(tmp_path)
    assert out["rc"] == 1
    assert any("封存" in s and "晚于预测" in s for s in out["results"][0]["timeline_inversions"])


def test_record_hash_mismatch_fails(tmp_path: Path):
    rec = _record()
    rec["content_hash"] = "0" * 64
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path)
    _write_journal(tmp_path, [_witness()])
    out = _check(tmp_path, record=rec)
    assert out["rc"] == 1
    link = out["results"][0]["links"][2]
    assert link["status"] == fp.FAIL and "content_hash 不符" in link["reason"]


def test_notary_row_with_other_hash_fails(tmp_path: Path):
    """公证行记的是另一个 record_hash → 台账被封存后改写，必须抓出来。"""
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path)
    rec = _record()
    detail = (f"forward_provenance PASS｜trade_date={DAY}｜archive={ARCHIVE}"
              f"｜record_hash={'0' * 64}｜chain={'1' * 64}")
    _write_journal(tmp_path, [_witness(action="snapshot_provenance", detail=detail)])
    out = _check(tmp_path, record=rec)
    assert out["rc"] == 1
    assert "公证行哈希与当前值不符" in out["results"][0]["links"][3]["reason"]


def test_notary_row_matching_passes(tmp_path: Path):
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 30, 0, tzinfo=TZ))
    _write_sealed(tmp_path)
    rec = _record()
    detail = (f"forward_provenance PASS｜trade_date={DAY}｜archive={ARCHIVE}"
              f"｜record_hash={rec['content_hash']}｜chain={'1' * 64}")
    _write_journal(tmp_path, [_witness(action="snapshot_provenance", detail=detail)])
    out = _check(tmp_path, record=rec)
    assert out["rc"] == 0


def test_backfill_row_is_marked_not_eligible(tmp_path: Path):
    _full_fixture(tmp_path)
    out = _check(tmp_path, record=_record(backfill=1))
    assert out["results"][0]["forward_eligible"] is False
    assert out["first_eligible_index"] is None


def test_missing_ledger_is_unknown(tmp_path: Path):
    out = fp.check_all(tmp_path / "nope.json", tmp_path / "selections",
                       tmp_path / "journal.jsonl", tmp_path / "sealed")
    assert out["rc"] == 2 and out["results"] == []


def test_cli_writes_report_and_returns_rc(tmp_path: Path):
    _full_fixture(tmp_path)
    ledger = _write_ledger(tmp_path, [_record()])
    report = tmp_path / "report.md"
    rc = fp.main(["--ledger", str(ledger), "--selections", str(tmp_path / "selections"),
                  "--journal", str(tmp_path / "journal.jsonl"), "--sealed", str(tmp_path / "sealed"),
                  "--report", str(report)])
    assert rc == 0
    text = report.read_text(encoding="utf-8")
    assert "证据链自检" in text and "backfill=0" in text and "chain_digest" in text


def test_record_writes_notary_only_on_pass(tmp_path: Path):
    _full_fixture(tmp_path)
    ledger = _write_ledger(tmp_path, [_record()])
    journal = tmp_path / "journal.jsonl"
    args = ["--ledger", str(ledger), "--selections", str(tmp_path / "selections"),
            "--journal", str(journal), "--sealed", str(tmp_path / "sealed"), "--record"]
    assert fp.main(args) == 0
    rows = [json.loads(l) for l in journal.read_text(encoding="utf-8").splitlines() if l.strip()]
    notary = [r for r in rows if r["action"] == "snapshot_provenance"]
    assert len(notary) == 1 and f"record_hash={_record()['content_hash']}" in notary[0]["detail"]

    # 失败时不许写公证行：把归档 mtime 挪到预测之后
    _write_archive(tmp_path, mtime=datetime(2026, 12, 7, 22, 40, 0, tzinfo=TZ))
    before = journal.read_text(encoding="utf-8")
    assert fp.main(args) == 1
    assert journal.read_text(encoding="utf-8") == before
