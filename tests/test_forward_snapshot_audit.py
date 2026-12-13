"""tests/test_forward_snapshot_audit.py — 首条快照落盘结构审计（q-747）。

覆盖 accept 的四个样本形态：齐 / 缺日（缺当日日线行或整日无记录）/ 缺字段 / 同日双写；
外加输入不可读（rc=2）与名单冲突。口径不另写：必备字段与真实前瞻都取自
``pipeline.forward_ledger``，测试只造夹具。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


audit_mod = _load("forward_snapshot_audit_under_test", "scripts/forward_snapshot_audit.py")

DAY = "2026-12-08"
PREV = "2026-12-07"
CSV_HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap"


def _record(trade_date: str = DAY, *, backfill: int = 0, predicted_at: str | None = None,
            codes: tuple[tuple[str, str], ...] = (("000001", "平安银行"),),
            run_id: str = "run-ok") -> dict:
    picks = [{"rank": i, "code": c, "name": n, "composite_score": 8.68 - i}
             for i, (c, n) in enumerate(codes, start=1)]
    return {
        "record_type": "daily_forecast_snapshot",
        "trade_date": trade_date,
        "predicted_at": predicted_at if predicted_at is not None else f"{trade_date}T22:31:00+08:00",
        "backfill": backfill,
        "run_id": run_id,
        "content_hash": "deadbeef",
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "fp-1"},
        "data_cutoff": {"signal_date": trade_date, "data_as_of": trade_date,
                        "archive_generated_at": f"{trade_date}T21:58:53+08:00"},
        "input_summary": {"signal_date": trade_date, "valid_candidates": 38},
        "amv_timing": {"signal_date": trade_date, "status": "validated"},
        "predictions": {"consensus": picks, "matched": [],
                        "consensus_count": len(picks), "matched_count": 0},
    }


def _ledger(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _bar_csv(data_dir: Path, code: str, rows: list[str]) -> Path:
    """rows 每行是 ``日期,open,...,market_cap``；按降序写，和真实存档一致。"""
    code_dir = data_dir / code[:2]
    code_dir.mkdir(parents=True, exist_ok=True)
    path = code_dir / f"{code}.csv"
    path.write_text("\n".join([CSV_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def _good_bar(day: str = DAY) -> str:
    return f"{day},12.09,12.2,11.92,12.19,153325541,1849946977.0,0.7901,236555300040.0"


def _setup(tmp_path: Path, rows: list[dict], code: str = "000001",
           bars: list[str] | None = None) -> tuple[Path, Path]:
    ledger = _ledger(tmp_path / "daily_snapshots.json", rows)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _bar_csv(data_dir, code, bars if bars is not None else [_good_bar()])
    return ledger, data_dir


def _kinds(result: dict) -> list[str]:
    return [g["kind"] for g in result["gaps"]]


# ── 0 齐 ───────────────────────────────────────────────────────────────────
def test_all_good_is_rc0(tmp_path):
    ledger, data_dir = _setup(tmp_path, [_record()])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["rc"] == audit_mod.RC_OK, result["gaps"]
    assert result["gaps"] == []
    assert result["records"] == 1 and result["forward"] == 1
    lines = audit_mod.render(result)
    assert lines[0].startswith("1/4 快照记录")
    assert any("0 齐" in line for line in lines)


# ── 缺日：当日日线没有这一行 ──────────────────────────────────────────────
def test_missing_bar_row_names_code_date_field(tmp_path):
    ledger, data_dir = _setup(tmp_path, [_record()], bars=[_good_bar(PREV)])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["rc"] == audit_mod.RC_GAP
    gap = next(g for g in result["gaps"] if g["kind"] == "pick_bar_row_missing")
    assert gap["code"] == "000001"
    assert gap["trade_date"] == DAY
    assert gap["field"] == "date"
    assert "无当日行" in gap["detail"]


def test_missing_bar_file_is_reported(tmp_path):
    ledger = _ledger(tmp_path / "daily_snapshots.json", [_record()])
    data_dir = tmp_path / "data"
    data_dir.mkdir()  # 空目录：CSV 一个都没有
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert "pick_bar_file_missing" in _kinds(result)


def test_whole_day_absent_is_a_gap(tmp_path):
    ledger, data_dir = _setup(tmp_path, [_record(PREV, predicted_at=f"{PREV}T22:31:00+08:00")])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["rc"] == audit_mod.RC_GAP
    assert "no_record_for_date" in _kinds(result)


# ── 缺字段 ─────────────────────────────────────────────────────────────────
def test_missing_required_field_is_named(tmp_path):
    record = _record()
    record.pop("model_fingerprint")
    ledger, data_dir = _setup(tmp_path, [record])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["rc"] == audit_mod.RC_GAP
    gap = next(g for g in result["gaps"] if g["kind"] == "record_field_missing")
    assert gap["field"] == "model_fingerprint"


def test_bar_field_empty_is_named(tmp_path):
    bad_row = f"{DAY},12.09,12.2,11.92,,153325541,1849946977.0,0.7901,236555300040.0"
    ledger, data_dir = _setup(tmp_path, [_record()], bars=[bad_row])
    result = audit_mod.audit(ledger, data_dir, DAY)
    gap = next(g for g in result["gaps"] if g["kind"] == "pick_bar_field_missing")
    assert gap["field"] == "close" and gap["code"] == "000001"


def test_signal_date_mismatch_is_named(tmp_path):
    record = _record()
    record["data_cutoff"]["signal_date"] = PREV
    ledger, data_dir = _setup(tmp_path, [record])
    result = audit_mod.audit(ledger, data_dir, DAY)
    gap = next(g for g in result["gaps"] if g["kind"] == "signal_date_mismatch")
    assert gap["field"] == "data_cutoff.signal_date"


def test_predicted_at_next_day_is_not_forward(tmp_path):
    """隔日补跑却写 backfill=0：记录保留，但不是真实前瞻，也要算同源缺口。"""
    ledger, data_dir = _setup(
        tmp_path,
        [_record(predicted_at="2026-12-09T21:53:20+08:00", run_id="late")],
        bars=[_good_bar()])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["forward"] == 0
    assert "predicted_at_not_trade_date" in _kinds(result)
    gap = next(g for g in result["gaps"] if g["kind"] == "predicted_at_not_trade_date")
    assert "晚于" in gap["detail"]


def test_predicted_at_earlier_still_gap_but_pipeline_forward(tmp_path):
    """口径分歧原样留痕：pipeline 允许早于 trade_date，本审计按「同日」判并标缺口。"""
    ledger, data_dir = _setup(
        tmp_path, [_record(predicted_at=f"{PREV}T21:53:20+08:00", run_id="early")])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["forward"] == 1
    gap = next(g for g in result["gaps"] if g["kind"] == "predicted_at_not_trade_date")
    assert "早于" in gap["detail"]


# ── 同日双写 ───────────────────────────────────────────────────────────────
def test_same_day_double_write_same_picks(tmp_path):
    ledger, data_dir = _setup(tmp_path, [
        _record(backfill=1, run_id="bf"),
        _record(backfill=0, run_id="live"),
    ])
    result = audit_mod.audit(ledger, data_dir, DAY)
    assert result["rc"] == audit_mod.RC_GAP
    gap = next(g for g in result["gaps"] if g["kind"] == "duplicate_same_day")
    assert gap["count"] == 2
    assert gap["run_ids"] == ["bf", "live"]
    assert gap["backfill"] == [1, 0]
    assert gap["picks_identical"] is True


def test_same_day_double_write_conflicting_picks(tmp_path):
    ledger = _ledger(tmp_path / "daily_snapshots.json", [
        _record(codes=(("000001", "平安银行"),), run_id="a"),
        _record(codes=(("600000", "浦发银行"),), run_id="b"),
    ])
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _bar_csv(data_dir, "000001", [_good_bar()])
    _bar_csv(data_dir, "600000", [_good_bar()])
    result = audit_mod.audit(ledger, data_dir, DAY)
    gap = next(g for g in result["gaps"] if g["kind"].startswith("duplicate"))
    assert gap["kind"] == "duplicate_picks_conflict"
    assert gap["picks_identical"] is False


# ── 2 输入不可读 ───────────────────────────────────────────────────────────
def test_missing_ledger_is_rc2(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    result = audit_mod.audit(tmp_path / "nope.json", data_dir, DAY)
    assert result["rc"] == audit_mod.RC_UNREADABLE
    assert "不存在" in result["error"]


def test_corrupt_ledger_is_rc2(tmp_path):
    bad = tmp_path / "daily_snapshots.json"
    bad.write_text("{not json", encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    result = audit_mod.audit(bad, data_dir, DAY)
    assert result["rc"] == audit_mod.RC_UNREADABLE


def test_missing_data_dir_is_rc2(tmp_path):
    ledger = _ledger(tmp_path / "daily_snapshots.json", [_record()])
    result = audit_mod.audit(ledger, tmp_path / "no_data", DAY)
    assert result["rc"] == audit_mod.RC_UNREADABLE
    assert "日线根目录" in result["error"]


# ── CLI ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("expect", [0, 1])
def test_cli_exit_code(tmp_path, capsys, expect):
    if expect == 0:
        ledger, data_dir = _setup(tmp_path, [_record()])
    else:
        ledger, data_dir = _setup(tmp_path, [_record()], bars=[_good_bar(PREV)])
    rc = audit_mod.main(["--date", DAY, "--ledger", str(ledger), "--data-dir", str(data_dir)])
    out = capsys.readouterr().out
    assert rc == expect
    assert "4/4 判定:" in out
