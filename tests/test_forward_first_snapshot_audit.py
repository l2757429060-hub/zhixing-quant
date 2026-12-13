"""tests/test_forward_first_snapshot_audit.py — 首条 forward 快照落盘/入账审计（q-751）。

覆盖 accept 的四类情形：同源可入账 / predicted_at 早于数据可用时刻 / backfill=1 /
空目录 NOT_FOUND；另加「picks 数据日不同源」与「源指纹 sha256 与文件一致」。
口径不另写：数据可用时刻取 ``pipeline.forward_ledger.GATE_CLOSE_TIME``。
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


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


audit = _load("forward_first_snapshot_audit_under_test",
              "scripts/forward_first_snapshot_audit.py")

DAY = "2026-12-08"


def _record(*, trade_date: str = DAY, predicted_at: str | None = None,
            backfill: int = 0, signal_date: str | None = None,
            picks: int = 1, run_id: str = "run-ok") -> dict:
    signal = signal_date if signal_date is not None else trade_date
    return {
        "record_type": "daily_forecast_snapshot",
        "run_id": run_id,
        "trade_date": trade_date,
        "predicted_at": predicted_at if predicted_at is not None else f"{trade_date}T22:31:00+08:00",
        "backfill": backfill,
        "data_cutoff": {"signal_date": signal, "data_as_of": signal,
                        "archive_generated_at": f"{signal}T21:58:53+08:00"},
        "input_summary": {"signal_date": signal, "valid_candidates": 38},
        "amv_timing": {"signal_date": signal, "status": "validated"},
        "predictions": {
            "consensus": [
                {"rank": i, "code": f"00000{i}", "name": f"票{i}", "composite_score": 8.6 - i}
                for i in range(1, picks + 1)
            ],
            "matched": [], "consensus_count": picks, "matched_count": 0,
        },
    }


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def test_good_snapshot_is_bookable(tmp_path: Path):
    path = _write(tmp_path / "data" / "reports" / "forward_ledger" / "daily_snapshots.json",
                  [_record()])
    payload = audit.run([tmp_path])
    assert payload["rc"] == audit.RC_OK
    assert payload["state"] == "BOOKABLE"
    assert payload["bookable"] == 1
    item = payload["snapshots"][0]
    assert item["verdict"] == audit.VERDICT_OK
    assert item["reasons"] == []
    # 源指纹必须来自真实文件
    assert item["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert item["source"]["size"] == path.stat().st_size
    assert item["source"]["mtime"]


def test_predicted_at_before_data_available_is_unbookable(tmp_path: Path):
    _write(tmp_path / "data" / "forward" / "snap.json",
           [_record(predicted_at=f"{DAY}T09:10:00+08:00")])
    payload = audit.run([tmp_path])
    assert payload["rc"] == audit.RC_UNBOOKABLE
    kinds = [reason["kind"] for reason in payload["snapshots"][0]["reasons"]]
    assert "predicted_at_before_data_available" in kinds


def test_backfill_one_is_unbookable(tmp_path: Path):
    _write(tmp_path / "reports" / "snap.json", [_record(backfill=1)])
    payload = audit.run([tmp_path])
    assert payload["rc"] == audit.RC_UNBOOKABLE
    kinds = [reason["kind"] for reason in payload["snapshots"][0]["reasons"]]
    assert "backfill_nonzero" in kinds


def test_empty_dir_is_not_found(tmp_path: Path):
    (tmp_path / "data").mkdir()
    payload = audit.run([tmp_path])
    assert payload["rc"] == audit.RC_NOT_FOUND
    assert payload["state"] == "NOT_FOUND"
    assert payload["count"] == 0
    assert "NOT_FOUND" in audit.render_text(payload)


def test_picks_date_mismatch_is_unbookable(tmp_path: Path):
    _write(tmp_path / "reports" / "snap.json",
           [_record(signal_date="2026-12-04")])
    payload = audit.run([tmp_path])
    assert payload["state"] == "UNBOOKABLE"
    kinds = [reason["kind"] for reason in payload["snapshots"][0]["reasons"]]
    assert "picks_date_mismatch" in kinds


def test_one_good_among_bad_returns_ok(tmp_path: Path):
    _write(tmp_path / "reports" / "a.json", [_record(backfill=1, run_id="bad")])
    _write(tmp_path / "data" / "b.json", [_record(run_id="good")])
    payload = audit.run([tmp_path])
    assert payload["rc"] == audit.RC_OK
    assert payload["bookable"] == 1
    assert payload["count"] == 2
