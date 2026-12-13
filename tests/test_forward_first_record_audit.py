"""tests/test_forward_first_record_audit.py — q-500 首条记录体检准备件

12-07 22:30 落第一条真实快照后，如果 backfill 标错、字段缺一块、票数和归档比归档少几只，
都会以「自洽的错」混进台账（哈希只保证记录自身没被改，不保证记录抄对了）。
这里用合成样本把三件事固化成断言：正常 / backfill=1 / 缺字段，再加票数、篮子、归档夹具等边界。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODES = ["000001", "000002", "000003", "000004", "000005"]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "forward_first_record_audit", ROOT / "scripts" / "forward_first_record_audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


def _archive_payload(codes=None, guards_skipped=False):
    return {
        "timestamp": "2026-12-07T22:30:00",
        "evaluation_metadata": {"schema_version": 1, "signal_date": "2026-12-07",
                                "point_in_time_complete": True,
                                "ranking_version": "consensus-v2-tiebreak",
                                "ranking_frozen_on": "2026-09-04"},
        "stats": {"valid": 4984, "guards_skipped": guards_skipped},
        "consensus": [{"rank": i + 1, "code": c, "name": f"票{c}"}
                      for i, c in enumerate(codes or CODES)],
        "matched": [],
    }


def _record(codes=None, **overrides):
    codes = list(codes or CODES)
    record = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": "0" * 32,
        "trade_date": "2026-12-07",
        "predicted_at": "2026-12-07T22:30:05+08:00",
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "abc123def456",
                              "ranking_version": "consensus-v2-tiebreak"},
        "backfill": 0,
        "source_archive": "2026-12-07_223005_123456",
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": 4984, "signal_date": "2026-12-07"},
        "predictions": {"consensus": [{"rank": i + 1, "code": c} for i, c in enumerate(codes)],
                        "matched": [], "consensus_count": len(codes), "matched_count": 0},
        "predicted_cost": {"basket": {"codes": codes[:mod.COST_BASKET_MAX],
                                      "consensus_count": len(codes),
                                      "source": "predictions.consensus"}},
        "content_hash": "f" * 64,
    }
    record.update(overrides)
    return record


def _write_ledger(path: Path, records) -> Path:
    path.write_text(json.dumps({"version": 1, "records": list(records)}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _write_archive(selections: Path, name: str, payload) -> Path:
    directory = selections / name
    directory.mkdir(parents=True)
    target = directory / "selection.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def _prepare(tmp_path, record=None, payload=None):
    record = _record() if record is None else record
    _write_archive(tmp_path / "selections", record["source_archive"],
                   _archive_payload() if payload is None else payload)
    return record, tmp_path / "selections"


# ── 三件事的正面与反面 ──────────────────────────────────────────────────────
def test_pass_on_clean_record(tmp_path):
    record, selections = _prepare(tmp_path)
    result = mod.audit_record(record, selections)
    assert result["findings"] == []
    assert result["verdict"] == mod.PASS
    assert result["consensus_count"] == result["archive_consensus_count"] == 5


def test_backfill_one_is_hard_fail(tmp_path):
    record, selections = _prepare(tmp_path, _record(backfill=1))
    result = mod.audit_record(record, selections)
    assert result["verdict"] == mod.FAIL
    assert [f["kind"] for f in result["findings"]] == ["BACKFILL"]


def test_backfill_bad_value_is_hard_fail(tmp_path):
    record, selections = _prepare(tmp_path, _record(backfill="yes"))
    result = mod.audit_record(record, selections)
    assert [f["kind"] for f in result["findings"]] == ["BAD_BACKFILL"]
    assert result["verdict"] == mod.FAIL


def test_missing_field_is_missing(tmp_path):
    record = _record()
    record.pop("content_hash")
    record, selections = _prepare(tmp_path, record)
    result = mod.audit_record(record, selections)
    assert result["verdict"] == mod.MISSING
    assert [(f["field"], f["kind"]) for f in result["findings"]] == [
        ("content_hash", "MISSING")]


def test_blank_field_is_hard(tmp_path):
    record, selections = _prepare(tmp_path, _record(predictions_status=""))
    result = mod.audit_record(record, selections)
    assert any(f["kind"] == "BLANK" and f["field"] == "predictions_status"
               for f in result["findings"])
    assert result["verdict"] == mod.FAIL


def test_consensus_count_self_consistency(tmp_path):
    record, selections = _prepare(tmp_path, _record(predictions={
        "consensus": [{"rank": 1, "code": "000001"}], "matched": [],
        "consensus_count": 3, "matched_count": 0}))
    result = mod.audit_record(record, selections)
    fields = {f["field"] for f in result["findings"]}
    assert {"predictions.consensus_count"} <= fields
    assert result["verdict"] == mod.FAIL


# ── 与归档对账 ───────────────────────────────────────────────────────────────
def test_basket_count_mismatch(tmp_path):
    record, selections = _prepare(tmp_path, _record(codes=["000001", "000002"]))
    result = mod.audit_record(record, selections)
    detail = next(f["detail"] for f in result["findings"]
                  if f["field"] == "predictions.consensus")
    assert "票数不一致" in detail and "2" in detail and "5" in detail
    assert result["verdict"] == mod.FAIL


def test_basket_order_mismatch_reports_rank(tmp_path):
    codes = ["000001", "000003", "000002", "000004", "000005"]
    record, selections = _prepare(tmp_path, _record(codes=codes))
    result = mod.audit_record(record, selections)
    detail = next(f["detail"] for f in result["findings"]
                  if f["field"] == "predictions.consensus")
    assert "第 2 位" in detail


def test_archive_missing_is_missing_rc1(tmp_path):
    record = _record()
    _write_ledger(tmp_path / "daily_snapshots.json", [record])
    rc = mod.main(["--ledger", str(tmp_path / "daily_snapshots.json"),
                   "--selections-dir", str(tmp_path / "nowhere")])
    assert rc == 1
    result = mod.audit_record(record, tmp_path / "nowhere")
    assert result["verdict"] == mod.MISSING
    assert result["findings"][0]["kind"] == "MISSING"


def test_fixture_archive_is_hard(tmp_path):
    record, selections = _prepare(tmp_path, payload=_archive_payload(guards_skipped=True))
    result = mod.audit_record(record, selections)
    assert any(f["kind"] == "FIXTURE" for f in result["findings"])
    assert result["verdict"] == mod.FAIL


def test_archive_name_date_mismatch(tmp_path):
    record = _record(source_archive="2026-12-06_223005_123456")
    record, selections = _prepare(tmp_path, record)
    result = mod.audit_record(record, selections)
    assert any(f["kind"] == "MISMATCH" and f["field"] == "source_archive"
               for f in result["findings"])


def test_cost_basket_must_be_top30_prefix(tmp_path):
    record, selections = _prepare(tmp_path, _record(predicted_cost={
        "basket": {"codes": ["000003"], "consensus_count": 5,
                   "source": "predictions.consensus"}}))
    result = mod.audit_record(record, selections)
    assert any(f["field"] == "predicted_cost.basket.codes" for f in result["findings"])
    assert result["verdict"] == mod.FAIL


def test_cost_basket_absent_is_warning_only(tmp_path):
    record = _record()
    record.pop("predicted_cost")
    record, selections = _prepare(tmp_path, record)
    result = mod.audit_record(record, selections)
    assert result["verdict"] == mod.PASS
    assert [f["kind"] for f in result["findings"]] == ["ABSENT"]


# ── 取条与台账读取 ───────────────────────────────────────────────────────────
def test_pick_record_defaults_to_first_and_index_checks_bounds(tmp_path):
    records = [_record(backfill=1), _record()]
    assert mod.pick_record(records)[0] is records[0]
    assert mod.pick_record(records, index=1)[0] is records[1]
    missing, why = mod.pick_record(records, index=9)
    assert missing is None and "越界" in why


def test_pick_record_by_date_skips_other_days():
    records = [_record(trade_date="2026-12-04", backfill=1), _record()]
    assert mod.pick_record(records, day="2026-12-07")[0] is records[1]


def test_load_records_from_directory_of_single_records(tmp_path):
    forward = tmp_path / "forward"
    forward.mkdir()
    (forward / "first.json").write_text(json.dumps(_record(), ensure_ascii=False),
                                        encoding="utf-8")
    loaded = mod.load_records(forward)
    assert len(loaded) == 1 and loaded[0]["trade_date"] == "2026-12-07"


def test_main_pass_end_to_end(tmp_path, capsys):
    record, selections = _prepare(tmp_path)
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    rc = mod.main(["--date", "2026-12-07", "--ledger", str(ledger),
                   "--selections-dir", str(selections)])
    assert rc == 0
    assert "PASS HARD=0 WARN=0" in capsys.readouterr().out


def test_main_no_ledger_and_no_record_are_rc1(tmp_path, capsys):
    assert mod.main(["--ledger", str(tmp_path / "nope.json")]) == 1
    assert "MISSING" in capsys.readouterr().out
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [_record()])
    assert mod.main(["--date", "2026-12-05", "--ledger", str(ledger)]) == 1


def test_main_corrupt_ledger_is_cannot_run(tmp_path):
    bad = tmp_path / "daily_snapshots.json"
    bad.write_text("{not json", encoding="utf-8")
    assert mod.main(["--ledger", str(bad)]) == 2


# ── 常量与生产口径同步（不靠口头约定） ──────────────────────────────────────
def test_constants_match_pipeline_source_of_truth():
    from pipeline.forward_ledger import COST_BASKET_MAX, COST_BASKET_SOURCE, REQUIRED_FIELDS

    assert set(REQUIRED_FIELDS) <= set(mod.FIELD_REQUIRED)
    assert mod.COST_BASKET_MAX == COST_BASKET_MAX
    assert mod.COST_BASKET_SOURCE == COST_BASKET_SOURCE
    assert "backfill" in mod.FIELD_REQUIRED
    assert "backfill" not in mod.FIELD_NON_EMPTY
