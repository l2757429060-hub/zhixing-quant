from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from pipeline.context import PipelineContext
from pipeline.forward_ledger import (
    LedgerFileCorruptError,
    LedgerHashMismatchError,
    LedgerWriteGateError,
    build_daily_snapshot,
    forward_eligible,
    ledger_path,
    list_corrupt_records,
    list_snapshots,
    migrate_legacy,
    migrate_ledger,
    record_b1_observation,
    record_daily_snapshot,
    split_records,
    verify_daily_snapshot,
    write_gate_reason,
)

SHANGHAI = timezone(timedelta(hours=8))


def _make_selection_archive(tmp_path: Path, trade_date: str, payload: dict) -> Path:
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_120000_000000"
    arch.mkdir(parents=True, exist_ok=True)
    (arch / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return arch


def _selection_payload(trade_date: str) -> dict:
    return {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
        },
        "stats": {
            "valid": 38,
            "amv_timing": {
                "status": "validated",
                "allow_new_entries": False,
                "signal_date": trade_date,
            },
        },
        "consensus": [{
            "code": "000001",
            "name": "平安银行",
            "composite_score": 8.68,
            "strategies": ["BrickChartStrategy"],
            "macd_status": "dif_positive",
            "strongest_signal": "brick_xg",
            "industry": "深市主板",
            "resonance": "single",
        }],
        "matched": [],
    }


def test_forward_ledger_marks_amv_suppressed_signal(tmp_path):
    ctx = SimpleNamespace(
        data=SimpleNamespace(data_dir=tmp_path),
        stats={'amv_timing': {'status': 'validated', 'allow_new_entries': False}},
    )
    output = record_b1_observation(ctx, {
        'BowlReboundStrategy': [{'code': '000001', 'name': '测试', 'signals': [{
            'close': 10.0, 'category': 'b1', 'reasons': ['signal'],
        }]}],
    })

    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['state'] == 'suppressed_by_amv'
    assert payload['b1_candidates'][0]['code'] == '000001'
    assert payload['observation_type'] == 'paper_signal_only'


def test_output_stage_records_raw_b1_before_amv_suppression(tmp_path):
    from pipeline.stages import OutputStage
    ctx = PipelineContext(
        data=SimpleNamespace(data_dir=tmp_path),
        strategies={'BowlReboundStrategy': object()},
        results={'BowlReboundStrategy': [{'code': '000001', 'name': '测试', 'signals': [{
            'close': 10.0, 'category': 'b1', 'reasons': ['signal'],
        }]}]},
        stats={'amv_timing': {'status': 'validated', 'allow_new_entries': False}},
    )
    OutputStage().run(ctx)

    output = ctx.stats['forward_observation']
    payload = json.loads(open(output, encoding='utf-8').read())
    assert ctx.results == {}
    assert payload['state'] == 'suppressed_by_amv'
    assert payload['b1_candidates'][0]['strategy'] == 'BowlReboundStrategy'


# ── 每日快照台账 ──────────────────────────────────────────────────────────────


def test_daily_snapshot_extracts_predictions_and_input_summary(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))

    record = build_daily_snapshot(trade_date, data_dir=tmp_path)

    assert record["trade_date"] == trade_date
    assert record["record_type"] == "daily_forecast_snapshot"
    assert record["input_summary"]["valid_candidates"] == 38
    assert record["input_summary"]["signal_date"] == trade_date
    assert record["predictions"]["consensus_count"] == 1
    first = record["predictions"]["consensus"][0]
    assert first["code"] == "000001"
    assert first["name"] == "平安银行"
    assert first["strategies"] == ["BrickChartStrategy"]
    assert record["amv_timing"]["allow_new_entries"] is False
    assert record["content_hash"]


def test_daily_snapshot_is_idempotent_and_appends_no_duplicate(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))

    path1, record1, created1 = record_daily_snapshot(trade_date, data_dir=tmp_path)
    path2, record2, created2 = record_daily_snapshot(trade_date, data_dir=tmp_path)

    assert created1 is True
    assert created2 is False
    assert path1 == path2 == ledger_path(tmp_path)

    ledger = json.loads(path2.read_text(encoding="utf-8"))
    day_rows = [r for r in ledger["records"] if r["trade_date"] == trade_date]
    assert len(day_rows) == 1
    assert record1["content_hash"] == record2["content_hash"]


def test_daily_snapshot_verify_recomputes_hash_ok(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    record_daily_snapshot(trade_date, data_dir=tmp_path)

    verified = verify_daily_snapshot(trade_date, data_dir=tmp_path)
    assert len(verified) == 1
    assert verified[0]["trade_date"] == trade_date


def test_daily_snapshot_verify_detects_tampered_content(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    path, _, _ = record_daily_snapshot(trade_date, data_dir=tmp_path)

    ledger = json.loads(path.read_text(encoding="utf-8"))
    ledger["records"][0]["predictions"]["consensus"][0]["name"] = "被篡改的名字"
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(LedgerHashMismatchError, match="哈希不一致"):
        verify_daily_snapshot(trade_date, data_dir=tmp_path)


def test_daily_snapshot_without_archive_still_records_empty_row(tmp_path):
    trade_date = "2026-12-04"
    path, record, created = record_daily_snapshot(trade_date, data_dir=tmp_path)

    assert created is True
    assert record["predictions_status"] == "archive_not_found"
    assert record["predictions"]["consensus_count"] == 0
    verify_daily_snapshot(trade_date, data_dir=tmp_path)


# ── 来源归档：夹具跑（SELECTION_SKIP_GUARDS=1）不许当日前瞻名单（q-279）────────


def _make_named_archive(tmp_path: Path, name: str, payload: dict) -> Path:
    arch = tmp_path / "reports" / "selections" / name
    arch.mkdir(parents=True, exist_ok=True)
    (arch / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return arch


def _production_payload(trade_date: str) -> dict:
    payload = _selection_payload(trade_date)
    payload["stats"]["valid"] = 4984
    payload["consensus"] = [
        {"code": c, "name": f"生产{c[-2:]}", "composite_score": 10.0}
        for c in ("600000", "000002", "000006")
    ]
    return payload


def _fixture_payload(trade_date: str) -> dict:
    payload = _selection_payload(trade_date)
    payload["stats"]["guards_skipped"] = True
    return payload


def test_fixture_archive_later_in_name_is_not_the_source(tmp_path):
    """12-04 实况：生产归档 20:40（132 票）之后又有一个 21:58 夹具跑（1 票）。

    只按目录名取最新会把整天名单缩成 1 只；生产归档必须优先。
    """
    trade_date = "2026-12-04"
    _make_named_archive(tmp_path, f"{trade_date}_204049_064526", _production_payload(trade_date))
    _make_named_archive(tmp_path, f"{trade_date}_215853_654238", _fixture_payload(trade_date))

    record = build_daily_snapshot(trade_date, data_dir=tmp_path)

    assert record["predictions_status"] == "ok"
    assert record["source_archive"] == f"{trade_date}_204049_064526"
    assert record["predictions"]["consensus_count"] == 3
    assert record["input_summary"]["source_archive_production"] is True
    assert record["input_summary"]["production_archives"] == 1
    assert record["input_summary"]["non_production_archives"] == [
        {"name": f"{trade_date}_215853_654238", "reason": "guards_skipped"}
    ]
    _path, stored, created = record_daily_snapshot(trade_date, data_dir=tmp_path)
    assert created is True
    assert stored["source_archive"] == record["source_archive"]
    verify_daily_snapshot(trade_date, data_dir=tmp_path)


def test_only_fixture_archives_yields_explicit_status_not_a_snapshot(tmp_path):
    trade_date = "2026-12-04"
    _make_named_archive(tmp_path, f"{trade_date}_215758_906487", _fixture_payload(trade_date))

    record = build_daily_snapshot(trade_date, data_dir=tmp_path)

    assert record["predictions_status"].startswith("no_production_archive")
    assert record["source_archive"] is None
    assert record["predictions"]["consensus_count"] == 0
    assert record["input_summary"]["production_archives"] == 0
    assert [a["name"] for a in record["input_summary"]["non_production_archives"]] == [
        f"{trade_date}_215758_906487"
    ]
    # 不是 ok：forward 门禁按 status!=ok 拦下，不会写成真实前瞻
    assert record["predictions_status"] != "ok"


def test_unreadable_archive_is_skipped_with_reason(tmp_path):
    trade_date = "2026-12-04"
    _make_named_archive(tmp_path, f"{trade_date}_204049_064526", _production_payload(trade_date))
    broken = tmp_path / "reports" / "selections" / f"{trade_date}_230000_000000"
    broken.mkdir(parents=True, exist_ok=True)
    (broken / "selection.json").write_text("{not json", encoding="utf-8")

    record = build_daily_snapshot(trade_date, data_dir=tmp_path)

    assert record["source_archive"] == f"{trade_date}_204049_064526"
    assert record["input_summary"]["non_production_archives"] == [
        {"name": f"{trade_date}_230000_000000", "reason": "unreadable: JSONDecodeError"}
    ]


def test_explicit_fixture_archive_path_is_flagged_not_ok(tmp_path):
    trade_date = "2026-12-04"
    fixture = _make_named_archive(
        tmp_path, f"{trade_date}_215853_654238", _fixture_payload(trade_date))
    _make_named_archive(tmp_path, f"{trade_date}_204049_064526", _production_payload(trade_date))

    record = build_daily_snapshot(trade_date, data_dir=tmp_path, archive_path=fixture)

    assert record["source_archive"] == f"{trade_date}_215853_654238"
    assert record["input_summary"]["source_archive_production"] is False
    assert record["predictions_status"].startswith("non_production_archive")


# ── 冻结接口：provenance / backfill 拆分 / 损坏行恢复 / 边界 ────────────────────


def test_snapshot_carries_required_provenance_fields(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))

    record = build_daily_snapshot(trade_date, data_dir=tmp_path)

    # 冻结接口必备字段
    for field in ("trade_date", "predicted_at", "factor_snapshot_version",
                  "model_fingerprint", "run_id", "backfill", "data_cutoff"):
        assert field in record, f"缺少必备字段: {field}"

    assert record["factor_snapshot_version"] == "consensus-v2-tiebreak"
    assert record["model_fingerprint"]["fingerprint"]
    assert record["run_id"] and len(record["run_id"]) == 32
    assert record["data_cutoff"]["signal_date"] == trade_date

    # 生成时间戳必须带时区（+08:00）
    parsed = datetime.fromisoformat(record["predicted_at"])
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == timedelta(hours=8)


def test_model_fingerprint_is_deterministic_for_same_input(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))

    first = build_daily_snapshot(trade_date, data_dir=tmp_path)
    second = build_daily_snapshot(trade_date, data_dir=tmp_path)
    assert first["model_fingerprint"]["fingerprint"] == second["model_fingerprint"]["fingerprint"]


def test_backfill_flag_marked_and_separable_in_stats(tmp_path, monkeypatch):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))

    # 让落盘时间停在 12-04 22:30：否则真实时钟下的记录会被判成「隔日补录」，
    # 这条用例测的是 backfill 标记本身，不能靠当前日期碰运气。
    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 4, 22, 30, tzinfo=tz)

    import pipeline.forward_ledger as fl
    monkeypatch.setattr(fl, "datetime", _FrozenDatetime)

    forward = build_daily_snapshot(trade_date, data_dir=tmp_path, backfill=False)
    backfill = build_daily_snapshot(trade_date, data_dir=tmp_path, backfill=True)

    assert forward["backfill"] == 0
    assert backfill["backfill"] == 1
    assert forward["predicted_at"].startswith("2026-12-04")

    groups = split_records([forward, backfill])
    assert [r["run_id"] for r in groups["forward"]] == [forward["run_id"]]
    assert [r["run_id"] for r in groups["backfill"]] == [backfill["run_id"]]
    assert groups["mislabelled"] == []


def _label_record(trade_date="2026-12-04", predicted_at="2026-12-04T22:30:00+08:00",
                  backfill=0, generated_at="2026-12-04T21:58:53+08:00") -> dict:
    return {
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "backfill": backfill,
        "data_cutoff": {"signal_date": trade_date, "archive_generated_at": generated_at,
                        "data_as_of": trade_date},
    }


def test_forward_eligible_same_day_is_true():
    assert forward_eligible(_label_record())


def test_forward_eligible_prediction_before_signal_day_is_true():
    assert forward_eligible(_label_record(predicted_at="2026-12-03T22:30:00+08:00",
                                          generated_at="2026-12-03T21:58:53+08:00"))


def test_forward_eligible_next_day_is_false():
    assert not forward_eligible(_label_record(predicted_at="2026-12-05T21:53:20+08:00"))


def test_forward_eligible_backfill_one_is_false():
    assert not forward_eligible(_label_record(backfill=1))


def test_forward_eligible_archive_from_next_day_is_false():
    assert not forward_eligible(_label_record(generated_at="2026-12-05T09:00:00+08:00"))


def test_forward_eligible_broken_timestamp_is_false():
    assert not forward_eligible({"trade_date": "2026-12-04", "predicted_at": "", "backfill": 0})


def test_split_records_puts_mislabelled_apart():
    same_day = _label_record()
    moved = _label_record(predicted_at="2026-12-05T21:53:20+08:00")
    posthoc = _label_record(backfill=1)

    groups = split_records([same_day, moved, posthoc])
    assert groups["forward"] == [same_day]
    assert groups["backfill"] == [posthoc]
    assert groups["mislabelled"] == [moved]


def test_backfill_auto_detects_past_date_as_backfill(tmp_path, monkeypatch):
    """当天收盘后为当天落盘 → 前瞻；隔天补跑 → 补录（b-013 新口径）。"""
    import utils.trading_calendar as cal

    td = "2026-12-04"
    monkeypatch.setattr(cal, "latest_completed_trading_day", lambda *a, **kw: date(2026, 12, 4))
    monkeypatch.setattr(cal, "shanghai_now",
                        lambda: datetime(2026, 12, 4, 22, 30, tzinfo=timezone(timedelta(hours=8))))
    assert build_daily_snapshot(td, data_dir=tmp_path)["backfill"] == 0

    # 周六 21:53 补跑周五：trade_date 仍等于 latest_completed，但预测晚了整整一天
    monkeypatch.setattr(cal, "shanghai_now",
                        lambda: datetime(2026, 12, 5, 21, 53, tzinfo=timezone(timedelta(hours=8))))
    assert build_daily_snapshot(td, data_dir=tmp_path)["backfill"] == 1

    # 周一开盘前补跑上周五：同样不能自证为前瞻
    monkeypatch.setattr(cal, "latest_completed_trading_day", lambda *a, **kw: date(2026, 12, 4))
    monkeypatch.setattr(cal, "shanghai_now",
                        lambda: datetime(2026, 12, 7, 9, 5, tzinfo=timezone(timedelta(hours=8))))
    assert build_daily_snapshot(td, data_dir=tmp_path)["backfill"] == 1


def test_explicit_backfill_overrides_auto_detect(tmp_path):
    old_date = "2026-01-01"
    forced_forward = build_daily_snapshot(old_date, data_dir=tmp_path, backfill=0)
    forced_backfill = build_daily_snapshot(old_date, data_dir=tmp_path, backfill=1)

    assert forced_forward["backfill"] == 0
    assert forced_backfill["backfill"] == 1


def test_idempotent_rerun_keeps_row_count_unchanged(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))

    _, _, created1 = record_daily_snapshot(trade_date, data_dir=tmp_path)
    count_after_first = len(list_snapshots(data_dir=tmp_path))
    _, _, created2 = record_daily_snapshot(trade_date, data_dir=tmp_path)
    count_after_second = len(list_snapshots(data_dir=tmp_path))

    assert created1 is True
    assert created2 is False
    assert count_after_first == count_after_second == 1


def test_corrupt_row_is_skipped_without_failing_batch(tmp_path):
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    path, _, _ = record_daily_snapshot(trade_date, data_dir=tmp_path)

    # 手工注入一条损坏行：缺 model_fingerprint 必备字段
    ledger = json.loads(path.read_text(encoding="utf-8"))
    ledger["records"].append({
        "trade_date": "2026-12-03",
        "predicted_at": "2026-12-03T20:00:00+08:00",
        # 故意缺 factor_snapshot_version / model_fingerprint / run_id / backfill
    })
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    # 读取时损坏行被跳过，有效行保留
    valid = list_snapshots(data_dir=tmp_path)
    corrupt = list_corrupt_records(data_dir=tmp_path)
    assert len(valid) == 1
    assert len(corrupt) == 1
    assert "factor_snapshot_version" in corrupt[0]["reason"]

    # 续跑另一天不应被损坏行拖垮，且有效行可正常追加、校验通过
    _, new_record, created = record_daily_snapshot("2026-12-03", data_dir=tmp_path)
    assert created is True
    assert len(list_snapshots(data_dir=tmp_path)) == 2
    verify_daily_snapshot(trade_date, data_dir=tmp_path)
    verify_daily_snapshot("2026-12-03", data_dir=tmp_path)


def test_record_without_timezone_is_flagged_corrupt(tmp_path):
    bare = {
        "trade_date": "2026-12-03",
        "predicted_at": "2026-12-03T20:00:00",  # 无时区
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "abc"},
        "run_id": "x" * 32,
        "backfill": 0,
    }
    from pipeline.forward_ledger import _record_problems
    problem = _record_problems(bare)
    assert problem is not None
    assert "时区" in problem


def test_invalid_trade_date_format_raises(tmp_path):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        build_daily_snapshot("2026/12/04", data_dir=tmp_path)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        record_daily_snapshot("12-04-2026", data_dir=tmp_path)


def test_ledger_file_unparseable_raises_specific_error(tmp_path):
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ this is not json ", encoding="utf-8")

    with pytest.raises(LedgerFileCorruptError):
        list_snapshots(data_dir=tmp_path)


# ── 22:30 下闸（q-257）───────────────────────────────────────────────────────

def _shanghai(y, mo, d, h, mi, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=SHANGHAI)


def _freeze_gate(monkeypatch, moment):
    import pipeline.forward_ledger as fl
    monkeypatch.setattr(fl, "_gate_now", lambda: moment)


def test_gate_blocks_same_day_at_16_05_without_touching_ledger(tmp_path, monkeypatch):
    """16:05 写当天行：拒写、非空原因、台账不建也不追加空记录。"""
    trade_date = "2026-12-07"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 7, 16, 5))

    with pytest.raises(LedgerWriteGateError, match="22:30"):
        record_daily_snapshot(trade_date, data_dir=tmp_path)

    assert list_snapshots(data_dir=tmp_path) == []
    assert not ledger_path(tmp_path).exists()


def test_gate_still_closed_one_second_before_22_30(tmp_path, monkeypatch):
    trade_date = "2026-12-07"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 7, 22, 29, 59))

    with pytest.raises(LedgerWriteGateError):
        record_daily_snapshot(trade_date, data_dir=tmp_path)
    assert list_snapshots(data_dir=tmp_path) == []


def test_gate_opens_at_22_30_00_and_writes_forward_row(tmp_path, monkeypatch):
    trade_date = "2026-12-07"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 7, 22, 30, 0))

    assert write_gate_reason(trade_date) is None
    path, record, created = record_daily_snapshot(trade_date, data_dir=tmp_path, backfill=0)
    assert created is True
    assert record["trade_date"] == trade_date
    assert record["backfill"] == 0
    assert [r["run_id"] for r in list_snapshots(data_dir=tmp_path)] == [record["run_id"]]


def test_gate_ignores_backfill_trade_date(tmp_path, monkeypatch):
    """补录历史日：即便在 16:00-22:30 内也必须放行。"""
    trade_date = "2026-12-04"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 7, 16, 5))

    assert write_gate_reason(trade_date) is None
    _, record, created = record_daily_snapshot(trade_date, data_dir=tmp_path, backfill=1)
    assert created is True
    assert record["backfill"] == 1


def test_gate_skips_non_trading_day(monkeypatch, tmp_path):
    """周末当天也不下闸：2026-12-05 是周六，补录路径行为不变。"""
    trade_date = "2026-12-05"
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 5, 16, 5))
    assert write_gate_reason(trade_date) is None

    _, record, created = record_daily_snapshot(trade_date, data_dir=tmp_path, backfill=1)
    assert created is True


def test_gate_allows_early_morning_on_trading_day(monkeypatch):
    """16:00 之前不属窗口（那时 latest_completed 还不是当天，只能补录）。"""
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 7, 9, 5))
    assert write_gate_reason("2026-12-07") is None


def test_record_cli_gate_returns_nonzero_and_writes_nothing(tmp_path, monkeypatch):
    from scripts.forward_ledger_daily import cmd_record

    trade_date = "2026-12-07"
    _make_selection_archive(tmp_path, trade_date, _selection_payload(trade_date))
    _freeze_gate(monkeypatch, _shanghai(2026, 12, 7, 16, 5))

    args = SimpleNamespace(
        date=trade_date, backfill="0", data_dir=str(tmp_path),
        horizons=None, include_backfill=False,
    )
    assert cmd_record(args) == 3
    assert not ledger_path(tmp_path).exists()

# ── 旧格式一次性迁移 ──────────────────────────────────────────────────────────


def _legacy_record() -> dict:
    """复刻真实台账里那条 2026-12-04 旧格式记录。"""
    return {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": "2026-12-04",
        "captured_at": "2026-12-05T19:43:18+08:00",
        "backfill": True,
        "source_archive": "2026-12-04_215853_654238",
        "predictions_status": "ok",
        "input_summary": {
            "valid_candidates": 38,
            "signal_date": "2026-12-04",
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
            "archives_on_date": 15,
        },
        "predictions": {
            "consensus": [{
                "rank": 1,
                "code": "000001",
                "name": "平安银行",
                "composite_score": 8.68,
                "strategies": ["BrickChartStrategy"],
                "macd_status": "dif_positive",
                "strongest_signal": "brick_xg",
                "industry": "深市主板",
                "resonance": "single",
            }],
            "matched": [],
            "consensus_count": 1,
            "matched_count": 0,
        },
        "amv_timing": {"status": "validated", "allow_new_entries": False, "signal_date": "2026-12-04"},
        "disclaimer": "Paper prediction snapshot only; no broker order, fill, holding, or realised return is recorded here.",
        "content_hash": "cb3641d0e2fec3b7888c6f213219420b6230ca4d5e1f6449786bb68b264dfd66",
    }


def test_migrate_legacy_maps_fields_and_keeps_backfill():
    legacy = _legacy_record()
    moved = migrate_legacy(legacy)

    # 字段映射
    assert moved["predicted_at"] == legacy["captured_at"]
    assert moved["run_id"] == legacy["source_archive"]
    assert moved["data_cutoff"]["signal_date"] == "2026-12-04"
    assert moved["data_cutoff"]["data_as_of"] == "2026-12-04"
    assert moved["data_cutoff"]["archive_generated_at"] == legacy["captured_at"]
    assert moved["factor_snapshot_version"] == "consensus-v2-tiebreak"
    assert moved["model_fingerprint"]["fingerprint"] == "legacy-2026-12-04_215853_654238"
    assert moved["model_fingerprint"]["legacy"] is True
    # backfill 保持补录语义，不得翻成 0
    assert moved["backfill"] == 1
    # 纯函数：入参未被改动
    assert "predicted_at" not in legacy
    assert "run_id" not in legacy


def test_migrated_row_counts_in_backfill_group():
    moved = migrate_legacy(_legacy_record())
    groups = split_records([moved])
    assert [r["run_id"] for r in groups["backfill"]] == [moved["run_id"]]
    assert groups["forward"] == []


def test_migrate_keeps_predictions_verbatim():
    legacy = _legacy_record()
    before = json.dumps(legacy["predictions"], ensure_ascii=False, sort_keys=True)
    moved = migrate_legacy(legacy)
    after = json.dumps(moved["predictions"], ensure_ascii=False, sort_keys=True)
    assert before == after


def test_migrate_ledger_is_idempotent(tmp_path):
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "records": [_legacy_record()]}, ensure_ascii=False),
        encoding="utf-8",
    )

    first = migrate_ledger(data_dir=tmp_path)
    assert first["migrated"] == 1
    assert first["already_ok"] == 0
    assert first["skipped"] == 0
    assert first["backup"]  # 首迁有备份

    rows_after_first = list_snapshots(data_dir=tmp_path)
    assert len(rows_after_first) == 1

    # 再跑一次：无迁移、无改动、无重复行
    second = migrate_ledger(data_dir=tmp_path)
    assert second["migrated"] == 0
    assert second["already_ok"] == 1
    assert second["skipped"] == 0
    rows_after_second = list_snapshots(data_dir=tmp_path)
    assert rows_after_first == rows_after_second
    assert len(rows_after_second) == 1


def test_migrate_skips_malformed_row_without_crash(tmp_path):
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = {"trade_date": "2026-12-03"}  # 极端缺字段，且无 legacy 痕迹
    path.write_text(
        json.dumps({"version": 1, "records": [bad]}, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = migrate_ledger(data_dir=tmp_path)
    assert summary["migrated"] == 0
    assert summary["skipped"] == 1
    # 坏行仍留在文件里但被校验跳过，不崩；有效行为 0
    assert len(list_snapshots(data_dir=tmp_path)) == 0
    assert len(list_corrupt_records(data_dir=tmp_path)) == 1


def test_migrate_fallback_factor_version_when_ranking_missing():
    legacy = _legacy_record()
    legacy["input_summary"] = {}
    moved = migrate_legacy(legacy)
    # 读不到 ranking_version 时用可追溯串，不编版本号
    assert moved["factor_snapshot_version"] == "legacy:2026-12-04_215853_654238"
    assert moved["model_fingerprint"]["fingerprint"] == "legacy-2026-12-04_215853_654238"
