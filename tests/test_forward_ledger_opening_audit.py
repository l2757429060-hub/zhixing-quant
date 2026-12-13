# -*- coding: utf-8 -*-
"""tests/test_forward_ledger_opening_audit.py — q-684 开张校验的口径与退出码。

四个必须钉住的行为：
1. 该日 0 条 → NOT_OPENED（不是「check_ledger rc=0 就算过」）；
2. backfill=0 且 predicted_at 同日 22:30 → OPENED；
3. backfill=0 但 predicted_at 晚于 trade_date（隔天补跑）→ 不算开张，并计入标签异常；
4. backfill=1 → 不算开张。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_ledger_opening_audit as audit  # noqa: E402


def _record(trade_date="2026-12-07", predicted_at="2026-12-07T22:30:05+08:00",
            backfill=0, archive_at=None, consensus=3):
    return {
        "record_type": "daily_forecast_snapshot",
        "run_id": f"run-{trade_date}",
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "backfill": backfill,
        "predictions_status": "ok",
        "source_archive": f"{trade_date}_223005_1",
        "data_cutoff": {"signal_date": trade_date,
                        "archive_generated_at": archive_at or predicted_at},
        "predictions": {"consensus_count": consensus},
    }


def _write_ledger(tmp_path: Path, records) -> Path:
    path = tmp_path / "daily_snapshots.json"
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _stub_state(*_a, **_k):
    return {"status": "ok", "red": False, "forward_records": 0, "records": 2,
            "days_since": 1, "latest_trade_date": "2026-12-04", "predicted_after": True,
            "note": "stub"}


def _stub_settle(day, horizon):
    return {"horizon": horizon, "entry_date": "2026-12-08",
            "settle_date": "2026-12-14" if horizon == 5 else "2027-01-05", "level": "verified"}


def _audit(tmp_path, records, log_lines=()):
    ledger = _write_ledger(tmp_path, records)
    log = tmp_path / "daily.log"
    log.write_text("\n".join(log_lines), encoding="utf-8")
    return audit.audit_day("2026-12-07", ledger, log,
                           settle_fn=_stub_settle, ledger_state_fn=_stub_state)


def test_no_record_is_not_opened(tmp_path):
    result = _audit(tmp_path, [_record(trade_date="2026-12-04",
                                       predicted_at="2026-12-05T21:53:20+08:00")])
    assert result["verdict"] == "NOT_OPENED"
    assert result["records_on_date"] == 0
    assert result["forward_on_date"] == 0


def test_forward_record_opens(tmp_path):
    result = _audit(tmp_path, [_record()])
    assert result["verdict"] == "OPENED"
    assert result["forward_on_date"] == 1
    assert result["records"][0]["predicted_after_trade_date"] is False


def test_posthoc_record_does_not_open_and_counted_as_mislabelled(tmp_path):
    result = _audit(tmp_path, [_record(predicted_at="2026-12-08T09:10:00+08:00")])
    assert result["verdict"] == "NOT_OPENED"
    assert result["mislabelled_on_date"] == 1
    assert result["records"][0]["predicted_after_trade_date"] is True


def test_backfill_one_never_opens(tmp_path):
    result = _audit(tmp_path, [_record(backfill=1)])
    assert result["verdict"] == "NOT_OPENED"
    assert result["backfill0_on_date"] == 0


def test_archive_generated_late_blocks_forward(tmp_path):
    # 归档生成日跨越 trade_date 也按非前瞻处理（forward_eligible 的第三条）
    result = _audit(tmp_path, [_record(archive_at="2026-12-08T07:00:00+08:00")])
    assert result["verdict"] == "NOT_OPENED"


def test_unreadable_ledger_is_exit_2(tmp_path):
    missing = tmp_path / "nope.json"
    assert audit.main(["--date", "2026-12-07", "--ledger", str(missing),
                       "--log", str(tmp_path / "x.log")]) == 2


def test_log_evidence_picks_blockers_only(tmp_path):
    result = _audit(tmp_path, [], log_lines=[
        "[2026/12/07 22:30:01] START",
        "STILL_MISSING 2026-12-07 生成后仍会 archive_not_found",
        "forward ledger 落盘: BLOCKED（未写入）",
        "[2026/12/07 22:30:32] END record_rc=3",
    ])
    assert len(result["log_evidence"]) == 2
    assert any("BLOCKED" in line for line in result["log_evidence"])


def test_settle_plan_uses_the_right_trade_date(tmp_path):
    seen = []

    def echo(day, horizon):
        seen.append((day.isoformat(), horizon))
        return {"horizon": horizon, "entry_date": "-", "settle_date": f"settle-{day}-{horizon}"}

    ledger = _write_ledger(tmp_path, [_record(trade_date="2026-12-04",
                                             predicted_at="2026-12-05T21:53:20+08:00")])
    result = audit.audit_day("2026-12-07", ledger, tmp_path / "x.log",
                             settle_fn=echo, ledger_state_fn=_stub_state)
    assert result["settle"]["on_date"]["5日"]["settle_date"] == "settle-2026-12-07-5"
    assert result["settle"]["latest_record"]["5日"]["settle_date"] == "settle-2026-12-04-5"
    assert ("2026-12-04", 20) in seen
