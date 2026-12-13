"""q-568 selection.json 字段契约：signal_date / point_in_time_complete 不许缺成 None。

两侧各管一半，缺一不可：

* 写侧 ``pipeline.stages.ensure_selection_contract`` —— 归档落盘前保证两列在位、
  类型正确；只在缺失时按时间戳补，并把补过哪些键记进 ``evaluation_metadata.contract``。
  **不把 False 改成 True**：它不认证数据新鲜度。
* 读侧 ``pipeline.forward_ledger.resolve_archive_contract`` —— 归档原件缺字段时退回
  保守值（``trade_date`` / ``False``），出处与缺失原因写进 ``input_summary["contract"]``。

这里不碰策略打分，也不要求数据新鲜：坏数据照旧 ``point_in_time_complete=False``，
只是不许"字段没写"和"字段写着 False"混成同一个 None。
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from pipeline.forward_ledger import (
    ARCHIVE_CONTRACT,
    build_daily_snapshot,
    resolve_archive_contract,
)
from pipeline.stages import OutputStage, ensure_selection_contract

DAY = "2026-12-04"
TS = "2026-12-04_215853_654238"


def _archive(tmp_path, payload, name=TS):
    arch = tmp_path / "reports" / "selections" / name
    arch.mkdir(parents=True, exist_ok=True)
    (arch / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return arch


def _payload(meta, stats=None, consensus=None):
    return {
        "timestamp": TS,
        "evaluation_metadata": meta,
        "stats": stats if stats is not None else {"valid": 4984},
        "consensus": consensus if consensus is not None else [
            {"code": "000001", "name": "平安银行", "composite_score": 8.68}],
        "matched": [],
    }


# ── 读侧：resolve_archive_contract ────────────────────────────────────────────


def test_contract_copied_verbatim_when_archive_reports_fields():
    meta = {"signal_date": DAY, "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak"}
    resolved = resolve_archive_contract(meta, DAY)

    assert resolved["signal_date"] == DAY
    assert resolved["point_in_time_complete"] is True
    assert resolved["signal_date_source"] == "evaluation_metadata"
    assert resolved["point_in_time_complete_source"] == "evaluation_metadata"
    assert resolved["problems"] == []


def test_contract_falls_back_to_trade_date_and_false_never_none():
    resolved = resolve_archive_contract({}, DAY)

    assert resolved["signal_date"] == DAY                       # 目录日期即交易日
    assert resolved["signal_date_source"] == "archive_dir_name"
    assert resolved["point_in_time_complete"] is False           # 缺失不得认证为 True
    assert resolved["point_in_time_complete_source"] == "absent_default_false"
    assert resolved["problems"] == [
        "signal_date_missing_or_invalid=None",
        "point_in_time_complete_missing_or_non_bool=None",
    ]


def test_contract_rejects_bad_types_without_mutating_input():
    meta = {"signal_date": "2026/12/04", "point_in_time_complete": "yes"}
    resolved = resolve_archive_contract(meta, DAY)

    assert resolved["signal_date"] == DAY
    assert resolved["point_in_time_complete"] is False
    # 入参原样保留：读侧不许顺手改归档内存对象
    assert meta == {"signal_date": "2026/12/04", "point_in_time_complete": "yes"}


def test_contract_treats_non_dict_metadata_as_absent():
    resolved = resolve_archive_contract(None, DAY)

    assert resolved["signal_date"] == DAY
    assert resolved["point_in_time_complete"] is False
    assert "evaluation_metadata_absent" in resolved["problems"]


# ── 写侧：ensure_selection_contract ───────────────────────────────────────────


def test_writer_patches_missing_fields_and_leaves_trace():
    meta = ensure_selection_contract({"ranking_version": "v1"}, TS)

    assert meta["signal_date"] == DAY              # 从归档时间戳取日期
    assert meta["point_in_time_complete"] is False  # 补保守值，不假认证
    assert meta["contract"] == {"name": ARCHIVE_CONTRACT,
                                "patched": ["signal_date", "point_in_time_complete"]}


def test_writer_keeps_complete_false_and_records_no_patch():
    meta = ensure_selection_contract(
        {"signal_date": DAY, "point_in_time_complete": False}, TS)

    assert meta["point_in_time_complete"] is False
    assert meta["contract"]["patched"] == []


def test_output_stage_archive_carries_both_contract_fields(tmp_path):
    rows = [{"code": "000001", "score_version": "v1", "ranking_score": 1,
             "composite_score": 60}]
    ctx = SimpleNamespace(data=SimpleNamespace(data_dir=tmp_path), stock_data={},
                          consensus=rows, matched=[], stats={}, ai_suggestions={},
                          errors=[])
    OutputStage()._archive(ctx, "test")

    assert not ctx.errors
    payload = json.loads(
        next((tmp_path / "reports").rglob("selection.json")).read_text(encoding="utf-8"))
    meta = payload["evaluation_metadata"]
    assert isinstance(meta["signal_date"], str) and len(meta["signal_date"]) == 10
    assert isinstance(meta["point_in_time_complete"], bool)
    assert meta["contract"]["name"] == ARCHIVE_CONTRACT
    assert meta["contract"]["patched"] == []


# ── 端到端：台账记录不再只剩 None ─────────────────────────────────────────────


def test_forward_record_uses_archive_values_when_contract_present(tmp_path):
    _archive(tmp_path, _payload({"signal_date": DAY, "point_in_time_complete": True,
                                 "ranking_version": "consensus-v2-tiebreak"}))

    record = build_daily_snapshot(DAY, data_dir=tmp_path)
    summary = record["input_summary"]

    assert summary["signal_date"] == DAY
    assert summary["point_in_time_complete"] is True
    assert summary["contract"]["name"] == ARCHIVE_CONTRACT
    assert summary["contract"]["problems"] == []
    assert summary["contract"]["signal_date_source"] == "evaluation_metadata"


def test_forward_record_degrades_explicitly_when_metadata_lacks_fields(tmp_path):
    _archive(tmp_path, _payload({"ranking_version": "v0"}))

    record = build_daily_snapshot(DAY, data_dir=tmp_path)
    summary = record["input_summary"]

    assert summary["signal_date"] == DAY                    # 不是 None
    assert summary["point_in_time_complete"] is False       # 不是 None
    assert summary["contract"]["signal_date_source"] == "archive_dir_name"
    assert summary["contract"]["point_in_time_complete_source"] == "absent_default_false"
    assert len(summary["contract"]["problems"]) == 2
    assert record["data_cutoff"]["signal_date"] == DAY


def test_forward_record_survives_legacy_selector_schema(tmp_path):
    """旧 ai_selector 存档（只有 date/matched_count，无 evaluation_metadata）。"""
    legacy = {"date": DAY, "datetime": f"{DAY} 16:00:00", "total_selected": 3,
              "matched_count": 0, "matched": [], "results": {},
              "reference_date": DAY, "market_status": "已收盘"}
    _archive(tmp_path, legacy)

    record = build_daily_snapshot(DAY, data_dir=tmp_path)
    summary = record["input_summary"]

    assert summary["contract"]["problems"] == [
        "signal_date_missing_or_invalid=None",
        "point_in_time_complete_missing_or_non_bool=None",
    ]
    assert summary["signal_date"] == DAY
    assert summary["point_in_time_complete"] is False


def test_forward_record_keeps_none_only_when_no_archive_exists(tmp_path):
    record = build_daily_snapshot(DAY, data_dir=tmp_path)

    assert record["predictions_status"] == "archive_not_found"
    assert record["input_summary"]["signal_date"] is None
    assert record["input_summary"]["point_in_time_complete"] is None
    # 没有归档就没有原件可抄：这里留 None 是「没东西」，不是「抄丢了」
    assert record["input_summary"]["contract"] is None
