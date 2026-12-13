"""tests/test_forward_schema_guard.py — q-732 forward 台账 schema 守卫的单测。

覆盖 accept 要求的三类：**缺必备字段**、**类型漂移**、**空台账不崩**，
外加枚举漂移、整文件不可解析、时区缺失、字段清单口径同步与真实台账对账。
每条都通过 ``main([...])`` 走一次真实 CLI 路径（含退出码），不只测内部函数。
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ops import forward_schema_guard as g  # noqa: E402

VALID = {
    "record_type": "daily_forecast_snapshot",
    "schema_version": 1,
    "run_id": "627bc91f14404cc3822a418c806d64f8",
    "trade_date": "2026-12-04",
    "predicted_at": "2026-12-05T21:53:20+08:00",
    "factor_snapshot_version": "consensus-v2-tiebreak",
    "model_fingerprint": {"fingerprint": "4eb41e9e6da4", "ranking_version": "consensus-v2-tiebreak"},
    "data_cutoff": {"signal_date": "2026-12-04",
                    "archive_generated_at": "2026-12-04T21:58:53+08:00",
                    "data_as_of": "2026-12-04"},
    "backfill": 0,
    "source_archive": "2026-12-04_215853_654238",
    "predictions_status": "ok",
    "content_hash": "05bf8d6da722ea3aad6e87a9eacfcfb1a2ef0ed53231b471fa103dfb96e97061",
}


def _write(tmp_path: Path, payload) -> Path:
    path = tmp_path / "daily_snapshots.json"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _run(tmp_path: Path, payload, *extra: str, capsys) -> tuple[int, str]:
    path = _write(tmp_path, payload)
    rc = g.main(["--path", str(path), "--no-sync", *extra])
    return rc, capsys.readouterr().out


def _records(*records: dict) -> dict:
    return {"version": 1, "records": list(records)}


# ---------------------------------------------------------------- 合规基线
def test_clean_ledger_passes(tmp_path, capsys):
    rc, out = _run(tmp_path, _records(VALID), capsys=capsys)
    assert rc == g.EXIT_OK
    assert "结论 OK" in out and "ERROR 0" in out


def test_json_mode_shape(tmp_path, capsys):
    rc, out = _run(tmp_path, _records(VALID), "--json", capsys=capsys)
    assert rc == g.EXIT_OK
    report = json.loads(out)
    assert report["status"] == "OK" and report["records"] == 1
    assert report["errors"] == [] and report["exit_code"] == 0


# ---------------------------------------------------------------- 缺字段
@pytest.mark.parametrize("field", ["record_type", "run_id", "source_archive", "content_hash"])
def test_missing_required_field_is_error_with_path(tmp_path, capsys, field):
    broken = copy.deepcopy(VALID)
    broken.pop(field)
    rc, out = _run(tmp_path, _records(VALID, broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert f"records[1].{field}" in out
    assert "缺少必备字段" in out


def test_missing_canonical_field_counted_against_schema(tmp_path, capsys):
    """pipeline.REQUIRED_FIELDS 里的六个字段缺任一都必须报。"""
    broken = copy.deepcopy(VALID)
    broken.pop("factor_snapshot_version")   # 写入端允许显式 None，但不允许“键缺失”
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].factor_snapshot_version" in out


# ---------------------------------------------------------------- 类型漂移
def test_type_drift_backfill_string(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["backfill"] = "0"          # 字符串 "0" 会让 backfill 统计悄悄算错
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].backfill" in out and "0/1" in out


def test_type_drift_trade_date_int(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["trade_date"] = 20261204
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].trade_date" in out and "YYYY-MM-DD" in out


def test_type_drift_schema_version_bool(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["schema_version"] = True   # bool 是 int 子类，必须单独挡
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].schema_version" in out


def test_predicted_at_without_timezone_is_error(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["predicted_at"] = "2026-12-05T21:53:20"      # 无 +08:00，跨机换时区会漂
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].predicted_at" in out and "缺少时区" in out


def test_content_hash_must_be_64_hex(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["content_hash"] = "abc123"
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].content_hash" in out


def test_model_fingerprint_without_short_hash(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["model_fingerprint"] = {"ranking_version": "consensus-v2-tiebreak"}
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "model_fingerprint" in out and "fingerprint" in out


def test_explicit_none_on_degradable_field_is_warning_only(tmp_path, capsys):
    degraded = copy.deepcopy(VALID)
    degraded["factor_snapshot_version"] = None   # 写入端明确允许的降级值
    rc, out = _run(tmp_path, _records(degraded), capsys=capsys)
    assert rc == g.EXIT_OK          # 只有 WARN 不算 FAIL
    assert "WARN" in out and "ERROR 0" in out


def test_archive_not_found_null_is_honest_warning(tmp_path, capsys):
    """12-07 实测：归档缺失时写入端落 null + predictions_status=archive_not_found，
    这是如实的空观测，不该被 schema 守卫判成损坏行（判断更是 check_forward 的事）。"""
    row = copy.deepcopy(VALID)
    row.update({"trade_date": "2026-12-07", "predicted_at": "2026-12-07T06:57:59+08:00",
                "backfill": 1, "source_archive": None, "predictions_status": "archive_not_found",
                "data_cutoff": {"signal_date": None, "archive_generated_at": None,
                                "data_as_of": "2026-12-07"}})
    rc, out = _run(tmp_path, _records(row), capsys=capsys)
    assert rc == g.EXIT_OK
    assert "ERROR 0" in out and "WARN 3" in out


def test_null_source_archive_without_archive_status_is_error(tmp_path, capsys):
    row = copy.deepcopy(VALID)
    row.update({"source_archive": None, "predictions_status": "ok"})   # 声称 ok 却没有归档
    rc, out = _run(tmp_path, _records(row), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].source_archive" in out


# ---------------------------------------------------------------- 枚举漂移
def test_enum_drift_record_type(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["record_type"] = "b1_observation"    # 不是每日快照，混进来会污染统计
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0].record_type" in out and "枚举外取值" in out


def test_enum_drift_schema_version(tmp_path, capsys):
    broken = copy.deepcopy(VALID)
    broken["schema_version"] = 2
    rc, out = _run(tmp_path, _records(broken), capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "schema_version" in out and "枚举外取值" in out


# ---------------------------------------------------------------- 空台账 / 不可读
def test_empty_ledger_exit_3_without_crash(tmp_path, capsys):
    rc, out = _run(tmp_path, {"version": 1, "records": []}, capsys=capsys)
    assert rc == g.EXIT_EMPTY
    assert "结论 EMPTY" in out and "记录：0 条" in out


@pytest.mark.parametrize("payload", ["{not json", "[]", '{"version": 1}'])
def test_broken_ledger_is_unreadable_not_traceback(tmp_path, capsys, payload):
    rc, out = _run(tmp_path, payload, capsys=capsys)
    assert rc in (g.EXIT_UNREADABLE, g.EXIT_FAIL)
    assert "Traceback" not in out


def test_missing_file_exit_2(tmp_path, capsys):
    rc = g.main(["--path", str(tmp_path / "nope.json"), "--no-sync"])
    out = capsys.readouterr().out
    assert rc == g.EXIT_UNREADABLE
    assert "文件不存在" in out


def test_non_dict_record_does_not_crash(tmp_path, capsys):
    rc, out = _run(tmp_path, {"version": 1, "records": ["oops", VALID]}, capsys=capsys)
    assert rc == g.EXIT_FAIL
    assert "records[0]" in out and "JSON 对象" in out


# ---------------------------------------------------------------- 口径同步
def test_field_list_matches_repo_sources():
    """三条口径同值：本守卫 / pipeline 写入端 / autonomy_gate_check 体检端。"""
    assert g.check_field_list_sync() == []
    assert g._tuple_constant(g.WRITER_SRC, "REQUIRED_FIELDS") == g.CANONICAL_REQUIRED
    import scripts.autonomy_gate_check as gate   # 纯 stdlib，可安全 import
    assert tuple(gate.FORWARD_REQUIRED_FIELDS) == g.CANONICAL_REQUIRED


def test_sync_detects_drift(tmp_path, monkeypatch):
    drifted = g.GATE_SRC.read_text(encoding="utf-8").replace(
        '    "backfill",\n)', '    "backfill",\n    "extra_field",\n)')
    fake = tmp_path / "autonomy_gate_check.py"
    fake.write_text(drifted, encoding="utf-8")
    monkeypatch.setattr(g, "GATE_SRC", fake)
    issues = g.check_field_list_sync()
    assert any("字段清单漂移" in i["detail"] for i in issues)


# ---------------------------------------------------------------- 真实台账
def test_real_ledger_report_is_honest():
    """仓库现网台账：不崩、退出码合法，且报告条数与 JSON 实际条数一致。"""
    path = PROJECT_ROOT / g.LEDGER_REL
    report = g.build_report(path)
    assert report["exit_code"] in (g.EXIT_OK, g.EXIT_FAIL, g.EXIT_EMPTY)
    actual = len(json.loads(path.read_text(encoding="utf-8"))["records"])
    assert report["records"] == actual
    if report["status"] == "OK":
        assert report["errors"] == [] and report["warnings"] == []
