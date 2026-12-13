"""A 级证据防回填审计器的口径守门（q-399）。

验收要求的三块：时间倒挂、hash 断链、空台账。这里再补三块更容易被做假的：
已标记补录不该算可疑、同一交易日两条前瞻要拦、链头比对能认出「改写/删行/正常追加」。
全部用临时台账，不碰真实 ``data/reports/forward_ledger``。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import forward_audit_chain as fac  # noqa: E402


def _hash(record: dict) -> str:
    from pipeline.forward_ledger import _content_hash, _hash_body
    return _content_hash(_hash_body(record))


def _record(trade_date: str, predicted_at: str, backfill: int = 0,
            run_id: str = "run-1", **extra) -> dict:
    """造一条能过 ``_record_problems`` 的合法记录，并盖好内容哈希。"""
    record = {
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": "v1",
        "model_fingerprint": {"fingerprint": "fp1"},
        "run_id": run_id,
        "backfill": backfill,
        "source_archive": f"arch-{trade_date}",
        "input_summary": {},
        "predictions": {"consensus_count": 1, "consensus": []},
        "amv_timing": None,
        "data_cutoff": {"signal_date": trade_date, "archive_generated_at": predicted_at},
    }
    record.update(extra)
    record["content_hash"] = _hash(record)
    return record


def _write_ledger(data_dir: Path, records: list[dict]) -> Path:
    path = data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                    encoding="utf-8")
    return path


# ── 时间倒挂 ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("predicted_at,kind,severity", [
    ("2026-12-03T21:30:00+08:00", "pre_open", fac.OK),          # 前一晚
    ("2026-12-04T08:00:00+08:00", "pre_open", fac.OK),          # 当日开盘前
    ("2026-12-04T08:00:00", "pre_open", fac.OK),                # 缺时区按 +8
    ("2026-12-04T15:00:00+08:00", "same_day_after_open", fac.HARD),   # 收盘后补写
    ("2026-12-05T21:53:00+08:00", "after_trade_date", fac.HARD),      # 隔天回填
    (None, "unparsable", fac.HARD),
    ("不是时间", "unparsable", fac.HARD),
])
def test_timing_kinds(predicted_at, kind, severity):
    result = fac.audit_timing({"trade_date": "2026-12-04", "predicted_at": predicted_at})
    assert result["kind"] == kind and result["severity"] == severity


def test_timing_reports_minutes_before_open():
    result = fac.audit_timing({"trade_date": "2026-12-04",
                               "predicted_at": "2026-12-04T07:30:00+08:00"})
    assert result["delta_minutes"] == pytest.approx(120.0)


# ── hash 断链 ───────────────────────────────────────────────────────────────


def test_hash_ok_on_untouched_record():
    record = _record("2026-12-04", "2026-12-03T21:30:00+08:00")
    assert fac.audit_hash(record)["kind"] == "hash_ok"


def test_hash_mismatch_after_tampering():
    record = _record("2026-12-04", "2026-12-03T21:30:00+08:00")
    record["trade_date"] = "2026-12-05"          # 改了正文却没重算哈希
    result = fac.audit_hash(record)
    assert result["kind"] == "hash_mismatch" and result["severity"] == fac.HARD
    assert result["recomputed"] != result["stored"]


def test_missing_hash_is_hard():
    record = _record("2026-12-04", "2026-12-03T21:30:00+08:00")
    del record["content_hash"]
    assert fac.audit_hash(record)["kind"] == "missing_hash"


# ── 链头比对：只许追加 ──────────────────────────────────────────────────────


def test_chain_baseline_then_unchanged():
    hashes = ["a" * 64, "b" * 64]
    first = fac.chain_compare(None, hashes)
    assert first["status"] == "BASELINE"
    second = fac.chain_compare({"count": 2, "head": first["head"]}, hashes)
    assert second["status"] == "UNCHANGED"


def test_chain_detects_rewrite_with_same_count():
    prev = {"count": 2, "head": fac.chain_digest(["a" * 64, "b" * 64])}
    result = fac.chain_compare(prev, ["a" * 64, "c" * 64])
    assert result["status"] == "REWRITTEN" and result["severity"] == fac.HARD


def test_chain_detects_deleted_rows():
    prev = {"count": 3, "head": fac.chain_digest(["a" * 64, "b" * 64, "c" * 64])}
    result = fac.chain_compare(prev, ["a" * 64, "b" * 64])
    assert result["status"] == "RECORDS_DELETED" and result["severity"] == fac.HARD


def test_chain_accepts_pure_append():
    prev = {"count": 1, "head": fac.chain_digest(["a" * 64])}
    result = fac.chain_compare(prev, ["a" * 64, "b" * 64])
    assert result["status"] == "APPENDED" and result["severity"] == fac.OK


def test_chain_detects_rewritten_prefix_on_append():
    prev = {"count": 1, "head": fac.chain_digest(["a" * 64])}
    result = fac.chain_compare(prev, ["z" * 64, "b" * 64])
    assert result["status"] == "REWRITTEN_PREFIX" and result["severity"] == fac.HARD


# ── 逐条审计的组合规则 ──────────────────────────────────────────────────────


def test_labelled_backfill_late_write_is_not_suspicious():
    """backfill=1 的行本来就晚于开盘，不能算可疑；它只是不计 A 级证据。"""
    rows = fac.audit_records([_record("2026-12-04", "2026-12-05T19:43:00+08:00", backfill=1)])
    assert rows["suspicious"] == []
    assert rows["a_level"] == 0 and rows["backfill"] == 1
    assert rows["rows"][0]["timing"]["kind"] == "na_backfill"


def test_two_forward_rows_same_day_is_hard():
    day = "2026-12-04"
    rows = fac.audit_records([_record(day, "2026-12-03T21:00:00+08:00", run_id="r1"),
                              _record(day, "2026-12-03T22:00:00+08:00", run_id="r2")])
    assert len(rows["suspicious"]) == 2
    assert "幂等键被绕过" in rows["suspicious"][0]["problems"][0]


def test_inversion_is_suspicious_and_blocks_a_level():
    rows = fac.audit_records([_record("2026-12-04", "2026-12-05T21:53:00+08:00")])
    assert rows["a_level"] == 0 and len(rows["suspicious"]) == 1


# ── 全台账审计：空台账 / 真实读写 / 改写检测 ───────────────────────────────


def test_empty_ledger_is_not_a_failure(tmp_path):
    result = fac.audit_ledger(tmp_path, tmp_path / "head.json")
    assert result["exists"] is False
    assert result["ok"] is True and result["rc"] == 0
    assert result["audit"]["count"] == 0
    text = fac.render(result, datetime(2026, 12, 7, 9, 0))
    assert "台账 0 条" in text and "无证据可判" in text
    assert "**0** 条" in text


def test_audit_ledger_flags_inversion_and_reports_it(tmp_path):
    _write_ledger(tmp_path, [_record("2026-12-04", "2026-12-05T21:53:00+08:00")])
    result = fac.audit_ledger(tmp_path, tmp_path / "head.json")
    assert result["ok"] is False and result["rc"] == 1
    assert len(result["hard"]) == 1
    text = fac.render(result, datetime(2026, 12, 7, 9, 0))
    assert "## 可疑条目清单" in text and "晚于" in text
    # 时序硬伤不该把链头基线钉死：哈希与链都无损，head_safe 仍为真
    assert result["head_safe"] is True


def test_head_round_trip_and_rewrite_detection(tmp_path):
    head = tmp_path / "head.json"
    first = _record("2026-12-04", "2026-12-03T21:30:00+08:00")
    _write_ledger(tmp_path, [first])
    result = fac.audit_ledger(tmp_path, head)
    fac.save_head(head, result["chain"]["count"], result["chain"]["head"],
                  fac.PASS, result["chain"], datetime(2026, 12, 7, 9, 0))
    assert fac.load_head(head)["count"] == 1

    # 原样复跑 → UNCHANGED
    again = fac.audit_ledger(tmp_path, head)
    assert again["chain"]["status"] == "UNCHANGED"

    # 改写历史并「聪明地」重算哈希 → 条数不变、链头变 → 必须抓出来
    tampered = _record("2026-12-04", "2026-12-04T09:00:00+08:00")
    _write_ledger(tmp_path, [tampered])
    after = fac.audit_ledger(tmp_path, head)
    assert after["chain"]["status"] == "REWRITTEN"
    assert after["ok"] is False and after["rc"] == 1
    assert after["head_safe"] is False          # 不许把被改写的历史写成新基线


def test_preflight_item_shape(tmp_path):
    _write_ledger(tmp_path, [_record("2026-12-04", "2026-12-05T21:53:00+08:00")])
    item = fac.check_ledger_chain(tmp_path, tmp_path / "head.json")
    assert item["id"] == "⑥" and item["title"] == "证据防回填审计"
    assert item["status"] == fac.FAIL and "可疑" in item["detail"]

    empty = fac.check_ledger_chain(tmp_path / "empty", tmp_path / "head2.json")
    assert empty["status"] == fac.PASS and "A 级 0" in empty["detail"]
