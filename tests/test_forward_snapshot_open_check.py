"""q-869：首条 forward 快照开张体检（只读）单测。

守五条契约：

1. 12-07 这种「无当日归档」的坏样本 → rc=2 NOT_READY + reason=archive_not_found，
   且一个字节都不写（台账/归档目录前后不变）；
2. 构造的正样本（backfill=0、22:35 落盘、名单逐位一致）→ rc=0 READY，三项逐项 PASS；
3. backfill=1 → rc=1 BLOCKED，只挂 backfill 项；
4. predicted_at 落在收盘前 / 隔日 → rc=1 BLOCKED，只挂 timing 项；
5. 名单与归档不一致 → rc=1 BLOCKED，只挂 same_source 项。

另测：归档在位但台账无记录 → rc=2 snapshot_not_landed；台账读不出 → rc=2 不猜。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import forward_snapshot_open_check as check

TRADE_DATE = "2026-12-08"
ARCHIVE = f"{TRADE_DATE}_220000_000000"


def _record(**overrides) -> dict:
    base = {
        "trade_date": TRADE_DATE,
        "predicted_at": f"{TRADE_DATE}T22:35:00+08:00",
        "backfill": 0,
        "run_id": "test-run-848",
        "source_archive": ARCHIVE,
        "predictions_status": "ok",
        "predictions": {
            "consensus": [
                {"rank": 1, "code": "000001", "name": "平安银行", "composite_score": 8.68},
            ],
            "consensus_count": 1,
        },
        "model_fingerprint": {"fingerprint": "abcd1234"},
        "input_summary": {"valid_candidates": 4000, "archives_on_date": 1, "ranking_version": "v1"},
        "factor_snapshot_version": "v1",
        "content_hash": "deadbeef",
        "data_cutoff": {"archive_generated_at": f"{TRADE_DATE}T21:58:00+08:00"},
    }
    base.update(overrides)
    return base


def _archive_payload() -> dict:
    return {
        "timestamp": ARCHIVE,
        "stats": {"valid": 4000, "total": 5192},
        "consensus": [
            {"code": "000001", "name": "平安银行", "composite_score": 8.68},
        ],
    }


def _store(tmp_path: Path, records: list[dict], *, archive: bool = True) -> tuple[Path, Path]:
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                      encoding="utf-8")
    selections = tmp_path / "selections"
    selections.mkdir(exist_ok=True)
    if archive:
        archive_dir = selections / ARCHIVE
        archive_dir.mkdir(exist_ok=True)
        (archive_dir / "selection.json").write_text(
            json.dumps(_archive_payload(), ensure_ascii=False), encoding="utf-8")
    return ledger, selections


def _run(tmp_path: Path, records: list[dict], *, archive: bool = True) -> int:
    ledger, selections = _store(tmp_path, records, archive=archive)
    return check.main(["--date", TRADE_DATE, "--ledger", str(ledger),
                       "--selections", str(selections)])


def _eval(tmp_path: Path, records: list[dict], *, archive: bool = True) -> dict:
    ledger, selections = _store(tmp_path, records, archive=archive)
    return check.evaluate(TRADE_DATE, ledger, selections)


def test_bad_sample_12_07_archive_not_found_is_read_only(tmp_path, capsys):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text('{"version": 1, "records": []}', encoding="utf-8")
    selections = tmp_path / "selections"
    selections.mkdir()
    before = (ledger.read_bytes(), sorted(p.name for p in selections.iterdir()))

    rc = check.main(["--date", "2026-12-07", "--ledger", str(ledger),
                     "--selections", str(selections)])
    out = capsys.readouterr().out

    assert rc == 2
    assert "NOT_READY 2026-12-07" in out
    assert "reason=archive_not_found" in out
    assert "archive_not_found" in out and "不许写台账" in out
    after = (ledger.read_bytes(), sorted(p.name for p in selections.iterdir()))
    assert after == before, "体检不许写台账/归档"


def test_positive_sample_is_ready_with_three_items(tmp_path, capsys):
    rc = _run(tmp_path, [_record()])
    out = capsys.readouterr().out

    assert rc == 0
    assert "READY 2026-12-08" in out and "三项全过" in out
    assert "[PASS] backfill=0" in out
    assert "[PASS] predicted_at 早于次日开盘" in out
    assert "[PASS] 名单同源" in out
    result = _eval(tmp_path, [_record()])
    assert result["status"] == "READY" and [i["name"] for i in result["items"]] == list(check.ITEM_ORDER)


def test_backfill_1_blocks_only_backfill(tmp_path, capsys):
    rc = _run(tmp_path, [_record(backfill=1, predicted_at=f"{TRADE_DATE}T09:01:00+08:00")])
    out = capsys.readouterr().out

    assert rc == 1
    assert "BLOCKED" in out
    assert "[FAIL] backfill=0" in out
    # timing 此时也该挂（09:01 早于收盘），但 backfill 项必须单独点名
    assert "backfill=1" in out


def test_predicted_before_close_blocks_timing(tmp_path, capsys):
    rc = _run(tmp_path, [_record(predicted_at=f"{TRADE_DATE}T09:31:00+08:00")])
    out = capsys.readouterr().out

    assert rc == 1
    assert "[FAIL] predicted_at 早于次日开盘" in out
    assert "早于当日收盘" in out
    assert "[PASS] backfill=0" in out


def test_predicted_next_day_blocks_timing(tmp_path, capsys):
    nxt = "2026-12-09T08:00:00+08:00"   # 次日开盘前，但不是当日收盘后
    rc = _run(tmp_path, [_record(predicted_at=nxt)])
    out = capsys.readouterr().out

    assert rc == 1
    assert "!= trade_date" in out


def test_consensus_mismatch_blocks_same_source(tmp_path, capsys):
    bad = _record(predictions={"consensus": [
        {"rank": 1, "code": "600000", "name": "浦发银行", "composite_score": 1.0},
    ], "consensus_count": 1})
    rc = _run(tmp_path, [bad])
    out = capsys.readouterr().out

    assert rc == 1
    assert "[FAIL] 名单同源" in out
    assert "code 记录='600000' != 归档='000001'" in out


def test_archive_present_without_record_is_snapshot_not_landed(tmp_path, capsys):
    rc = _run(tmp_path, [], archive=True)
    out = capsys.readouterr().out

    assert rc == 2
    assert "reason=snapshot_not_landed" in out
    assert "快照还没落盘" in out


def test_unreadable_ledger_rc2(tmp_path, capsys):
    ledger = tmp_path / "bad.json"
    ledger.write_text("not json", encoding="utf-8")
    rc = check.main(["--date", TRADE_DATE, "--ledger", str(ledger),
                     "--selections", str(tmp_path)])
    err = capsys.readouterr().err

    assert rc == 2
    assert "台账读不出" in err


def test_friday_uses_next_trading_day_open(tmp_path, capsys):
    """2026-12-04（周五）22:35 的名单，次日开盘按下一个交易日（周一）09:30 算。"""
    ledger, selections = _store(tmp_path, [_record(
        trade_date="2026-12-04",
        predicted_at="2026-12-04T22:35:00+08:00",
        source_archive="2026-12-04_220000_000000",
        data_cutoff={"archive_generated_at": "2026-12-04T21:58:00+08:00"},
    )])
    archive_dir = selections / "2026-12-04_220000_000000"
    archive_dir.mkdir()
    (archive_dir / "selection.json").write_text(
        json.dumps(_archive_payload(), ensure_ascii=False), encoding="utf-8")
    result = check.evaluate("2026-12-04", ledger, selections)

    assert result["status"] == "READY", result
    assert "2026-12-07T09:30:00+08:00" in result["items"][1]["detail"]
