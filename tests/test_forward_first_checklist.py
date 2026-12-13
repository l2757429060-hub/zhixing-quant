"""tests/test_forward_first_checklist.py — 首条快照落盘审计清单（q-826）。

守四件事：

1. 四项各判各的：坏样本每次只坏一项，其余项必须仍绿——不许一项判死把整行连坐，
   掩盖真正原因（与 q-686 的人工核验同一口径）。
2. 三态退出码不许混：rc0 全过、rc1 逐项点名（项名+期望/实际）、rc2 缺快照 / 字段契约
   不成立（缺归档、无自报数据日、backfill 缺字段、predicted_at 无时区）。
3. 「还没落盘」不许签成 PASS：该日台账无记录必须是 rc2，不是 rc0。
4. 夹具不读实时台账：全部在 tmp_path 里造，避免 22:30 后并发追写让测试飘。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "forward_first_checklist_under_test",
    ROOT / "scripts" / "forward_first_checklist.py")
fc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fc  # dataclass 解析注解要能从 sys.modules 找到本模块
_SPEC.loader.exec_module(fc)

TRADE_DATE = "2026-12-07"
ARCHIVE = "2026-12-07_223000_000000"

#: 一条「全过」的合成快照（结构照抄 pipeline.forward_ledger 的记录契约）。
GOOD_RECORD = {
    "record_type": "daily_forecast_snapshot",
    "schema_version": 1,
    "run_id": "abcdef0123456789abcdef0123456789",
    "trade_date": TRADE_DATE,
    "predicted_at": "2026-12-07T22:35:10+08:00",
    "captured_at": "2026-12-07T22:35:12+08:00",
    "factor_snapshot_version": "consensus-v2-tiebreak",
    "model_fingerprint": {"fingerprint": "deadbeefcafe"},
    "data_cutoff": {
        "signal_date": TRADE_DATE,
        "archive_generated_at": "2026-12-07T22:29:41.123456+08:00",
        "data_as_of": TRADE_DATE,
    },
    "backfill": 0,
    "source_archive": ARCHIVE,
    "predictions_status": "ok",
    "input_summary": {"signal_date": TRADE_DATE, "valid_candidates": 30},
    "amv_timing": {"active": False, "signal_date": TRADE_DATE},
    "predictions": {
        "consensus": [
            {"rank": 1, "code": "000001", "name": "平安银行", "composite_score": 8.68},
            {"rank": 2, "code": "600519", "name": "贵州茅台", "composite_score": 8.10},
            {"rank": 3, "code": "300750", "name": "宁德时代", "composite_score": 7.42},
        ],
        "matched": [],
        "consensus_count": 3,
        "matched_count": 0,
    },
}


def _write_fixture(tmp_path: Path, record: dict | None = None,
                   archive_payload: dict | None = None,
                   with_ledger: bool = True, with_archive: bool = True) -> tuple[Path, Path]:
    ledger = tmp_path / "daily_snapshots.json"
    if with_ledger:
        payload = {"version": 1, "records": [copy.deepcopy(record or GOOD_RECORD)]}
        ledger.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    selections = tmp_path / "selections"
    if with_archive:
        adir = selections / ARCHIVE
        adir.mkdir(parents=True, exist_ok=True)
        if archive_payload is None:
            archive_payload = {
                "timestamp": ARCHIVE,
                "evaluation_metadata": {"schema_version": 1, "signal_date": TRADE_DATE},
                "consensus": [
                    {"code": "000001", "name": "平安银行", "composite_score": 8.68},
                    {"code": "600519", "name": "贵州茅台", "composite_score": 8.10},
                    {"code": "300750", "name": "宁德时代", "composite_score": 7.42},
                ],
                "matched": [],
            }
        (adir / "selection.json").write_text(
            json.dumps(archive_payload, ensure_ascii=False), encoding="utf-8")
    return ledger, selections


def _report(tmp_path: Path, record: dict | None = None, **kwargs) -> fc.Report:
    ledger, selections = _write_fixture(tmp_path, record, **kwargs)
    return fc.build_report(ledger, selections, None,
                           ledger_mtime=datetime(2026, 12, 7, 22, 35, 30, tzinfo=fc.SHANGHAI))


def _statuses(report: fc.Report) -> dict[str, str]:
    return {i.name: i.status for i in report.items}


# ── 全过 ─────────────────────────────────────────────────────────────────────


def test_all_four_pass(tmp_path):
    report = _report(tmp_path)
    assert report.rc == fc.RC_PASS, report.note
    assert _statuses(report) == {name: "pass" for name in fc.CHECK_ORDER}
    # 输出里四项都点名，且结论是 PASS
    text = fc.render(report)
    for label in fc.CHECK_LABELS.values():
        assert label in text


# ── 单项坏：只红一项 ─────────────────────────────────────────────────────────


def test_picks_mismatch_single_item(tmp_path):
    """快照多了一只、少了一只：只有 picks 红，其余仍绿，差异票要点名。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["predictions"]["consensus"] = [
        {"rank": 1, "code": "000001"},
        {"rank": 2, "code": "002415"},  # 归档里没有
    ]
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_FAIL
    statuses = _statuses(report)
    assert statuses["picks"] == "fail"
    assert [statuses[n] for n in ("trade_date", "predicted_at", "backfill")] == ["pass"] * 3
    detail = next(i.detail for i in report.items if i.name == "picks")
    assert "600519" in detail and "002415" in detail


def test_predicted_at_before_gate_single_item(tmp_path):
    """22:00 落盘（早于 22:30 下闸）：只有 predicted_at 红。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["predicted_at"] = "2026-12-07T22:00:00+08:00"
    record["captured_at"] = "2026-12-07T22:00:05+08:00"
    record["data_cutoff"]["archive_generated_at"] = "2026-12-07T21:55:00+08:00"
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_FAIL
    statuses = _statuses(report)
    assert statuses["predicted_at"] == "fail"
    assert [statuses[n] for n in ("trade_date", "picks", "backfill")] == ["pass"] * 3
    detail = next(i.detail for i in report.items if i.name == "predicted_at")
    assert "22:30" in detail


def test_predicted_at_wrong_day_single_item(tmp_path):
    """隔日补跑：predicted_at 日期 != trade_date，只红这一项。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["predicted_at"] = "2026-12-08T00:12:00+08:00"
    record["captured_at"] = "2026-12-08T00:12:03+08:00"
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_FAIL
    assert _statuses(report)["predicted_at"] == "fail"


def test_predicted_at_after_landing_time_single_item(tmp_path):
    """predicted_at 晚于落盘时刻（补写/时钟前跳）：只红这一项。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["predicted_at"] = "2026-12-07T23:50:00+08:00"
    record["captured_at"] = None
    ledger, selections = _write_fixture(tmp_path, record)
    report = fc.build_report(ledger, selections, None,
                             ledger_mtime=datetime(2026, 12, 7, 22, 40, tzinfo=fc.SHANGHAI))
    assert report.rc == fc.RC_FAIL
    statuses = _statuses(report)
    assert statuses["predicted_at"] == "fail"
    assert statuses["trade_date"] == "pass"
    assert "落盘时刻" in next(i.detail for i in report.items if i.name == "predicted_at")


def test_trade_date_mismatch_single_item(tmp_path):
    """amv_timing 报的是前一天：只有 trade_date 红。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["amv_timing"]["signal_date"] = "2026-12-04"
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_FAIL
    statuses = _statuses(report)
    assert statuses["trade_date"] == "fail"
    assert [statuses[n] for n in ("predicted_at", "picks", "backfill")] == ["pass"] * 3
    assert "amv_timing.signal_date" in next(
        i.detail for i in report.items if i.name == "trade_date")


def test_backfill_nonzero_single_item(tmp_path):
    """补录行（backfill=1）：只有 backfill 红，不许当成前瞻签。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["backfill"] = 1
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_FAIL
    statuses = _statuses(report)
    assert statuses["backfill"] == "fail"
    assert [statuses[n] for n in ("trade_date", "predicted_at", "picks")] == ["pass"] * 3


@pytest.mark.parametrize("bad", [0.0, "0", None])
def test_backfill_type_not_int_is_contract_break(tmp_path, bad):
    """0.0 / "0" / None 都不算 0（类型不像 int 就不猜）：rc2，不冒充「真实前瞻」。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["backfill"] = bad
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_CANNOT_CHECK
    statuses = _statuses(report)
    assert statuses["backfill"] == "blocked"
    assert statuses["trade_date"] == "pass"


def test_backfill_bool_true_is_fail_not_blocked(tmp_path):
    """JSON 里的 true 就是补录（与 forward_snapshot_check 同口径）：判 FAIL 而不是 rc2。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["backfill"] = True
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_FAIL
    assert _statuses(report)["backfill"] == "fail"


# ── 缺东西：rc2 ─────────────────────────────────────────────────────────────


def test_missing_ledger_file(tmp_path):
    ledger, selections = _write_fixture(tmp_path, with_ledger=False)
    report = fc.build_report(ledger, selections, None)
    assert report.rc == fc.RC_CANNOT_CHECK
    assert report.record is None
    assert "不存在" in report.note


def test_date_absent_is_cannot_check(tmp_path):
    """该日还没落盘：rc2，不是 rc0（「没有」不等于「全过」）。"""
    ledger, selections = _write_fixture(tmp_path)
    report = fc.build_report(ledger, selections, "2026-12-08")
    assert report.rc == fc.RC_CANNOT_CHECK
    assert report.record is None
    assert "2026-12-08" in report.note


def test_missing_archive_is_cannot_check(tmp_path):
    """归档目录不在：picks 无从对账 → rc2（字段契约不成立），不判 PASS 也不判 FAIL。"""
    report = _report(tmp_path, with_archive=False)
    assert report.rc == fc.RC_CANNOT_CHECK
    statuses = _statuses(report)
    assert statuses["picks"] == "blocked"
    assert statuses["trade_date"] == "pass"


def test_naive_predicted_at_is_cannot_check(tmp_path):
    """无时区的 predicted_at 判不了落在哪一刻：rc2。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["predicted_at"] = "2026-12-07T22:35:10"
    report = _report(tmp_path, record)
    assert report.rc == fc.RC_CANNOT_CHECK
    assert _statuses(report)["predicted_at"] == "blocked"


def test_no_self_reported_signal_date_is_cannot_check(tmp_path):
    """记录里一个自报数据日都没有：契约不成立，不当成「恰好全过」。"""
    record = copy.deepcopy(GOOD_RECORD)
    record["input_summary"] = {"valid_candidates": 30}
    record["data_cutoff"] = {"archive_generated_at": "2026-12-07T22:29:41+08:00"}
    record["amv_timing"] = {"active": False}
    record["source_archive"] = ""
    report = _report(tmp_path, record, with_archive=False)
    assert report.rc == fc.RC_CANNOT_CHECK
    statuses = _statuses(report)
    assert statuses["trade_date"] == "blocked"
    assert "自报" in next(i.detail for i in report.items if i.name == "trade_date")


# ── CLI 接口 ────────────────────────────────────────────────────────────────


def test_cli_json_and_rc(tmp_path, capsys):
    ledger, selections = _write_fixture(tmp_path)
    rc = fc.main(["--ledger", str(ledger), "--selections-dir", str(selections), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == fc.RC_PASS == payload["rc"]
    assert payload["verdict"] == "PASS"
    assert [i["item"] for i in payload["items"]] == list(fc.CHECK_ORDER)


def test_cli_date_filter_returns_rc2(tmp_path, capsys):
    ledger, selections = _write_fixture(tmp_path)
    rc = fc.main(["--ledger", str(ledger), "--selections-dir", str(selections),
                  "--date", "2026-12-08"])
    assert rc == fc.RC_CANNOT_CHECK
    assert "没有快照" in capsys.readouterr().out


def test_constants_follow_single_source():
    """22:30 口径不在本脚本里复写：直接引用 GATE_OPEN_TIME。"""
    assert fc.GATE_OPEN_TIME.hour == 22 and fc.GATE_OPEN_TIME.minute == 30
    assert fc.CHECK_ORDER == ("trade_date", "predicted_at", "picks", "backfill")


def test_select_record_prefers_last_for_same_date():
    """同一天多行（旧行+新行）：取最后追加的那一行，不随机挑。"""
    rows = [{"trade_date": TRADE_DATE, "run_id": "old"},
            {"trade_date": TRADE_DATE, "run_id": "new"},
            {"trade_date": "2026-12-04", "run_id": "other"}]
    index, record = fc.select_record(rows, TRADE_DATE)
    assert (index, record["run_id"]) == (1, "new")
    assert date.fromisoformat(record["trade_date"]) == date(2026, 12, 7)
