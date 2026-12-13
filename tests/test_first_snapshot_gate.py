"""tests/test_first_snapshot_gate.py — 首条快照落盘三闸的坏样本与投影一致性（q-624）

覆盖：
* 健康记录 → PASS（rc=0），不写 incidents；
* 三闸各自判红：predicted_at 隔日 / 同日 22:29 / backfill=1；
* 目标日无记录 → PENDING（rc=3），且 PENDING 也落 incidents（到点未落盘是事故，不是静默）；
* 名单自洽：consensus 前 30 与 predicted_cost.basket.codes 逐位比对（分歧给位置）；
* 投影不漂移：本脚本 verdict 必须与签字门 scripts.forward_snapshot_check.check_date 一致；
* incidents 只追加、一行一条 JSON。
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import _content_hash, _hash_body  # noqa: E402
from scripts import first_snapshot_gate as gate  # noqa: E402
from scripts.forward_snapshot_check import check_date  # noqa: E402

TARGET = "2026-12-07"
ARCHIVE = f"{TARGET}_220000_000000"
GENERATED = f"{TARGET}T22:00:00+08:00"
VALID = 4800


def _consensus() -> list[dict]:
    rows = [("600000", "浦发银行", 9.1), ("000001", "平安银行", 8.68), ("600519", "贵州茅台", 8.22)]
    return [
        {"rank": i, "code": code, "name": name, "composite_score": score,
         "strategies": ["BrickChartStrategy"], "macd_status": "dif_positive",
         "strongest_signal": "brick_xg", "industry": "探针行业", "resonance": "single"}
        for i, (code, name, score) in enumerate(rows, start=1)
    ]


def _record(
    trade_date: str = TARGET,
    *,
    predicted_at: str = f"{TARGET}T22:31:00+08:00",
    backfill: int = 0,
    basket_codes: list[str] | None = None,
    with_cost: bool = True,
) -> dict:
    consensus = _consensus()
    record: dict = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": f"test-{trade_date}",
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "testfp000001", "ranking_version": "consensus-v2-tiebreak"},
        "data_cutoff": {"signal_date": trade_date, "archive_generated_at": GENERATED,
                        "data_as_of": trade_date},
        "backfill": backfill,
        "source_archive": f"{trade_date}_220000_000000",
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": VALID, "signal_date": trade_date,
                          "point_in_time_complete": True,
                          "ranking_version": "consensus-v2-tiebreak",
                          "archives_on_date": 1},
        "predictions": {"consensus": consensus, "matched": [],
                        "consensus_count": len(consensus), "matched_count": 0},
        "amv_timing": None,
        "disclaimer": "test fixture",
    }
    if with_cost:
        codes = [c for c in (basket_codes if basket_codes is not None
                             else [item["code"] for item in consensus])]
        record["predicted_cost"] = {
            "schema": "cost_band_v1", "trade_date": trade_date,
            "basket": {"size": len(codes), "rule": "consensus 排名前 30",
                       "source": "predictions.consensus", "consensus_count": len(consensus),
                       "codes": codes},
            "degraded": False,
        }
    record["content_hash"] = _content_hash(_hash_body(record))
    return record


def _archive(trade_date: str = TARGET) -> dict:
    return {
        "probe_fixture": "q-624",
        "synthetic_data": False,
        "evaluation_metadata": {"signal_date": trade_date, "point_in_time_complete": True,
                                "generated_at": f"{trade_date}T22:00:00+08:00"},
        "stats": {"valid": VALID, "guards_skipped": False},
        "consensus": [{k: v for k, v in item.items() if k in
                       ("rank", "code", "name", "composite_score")} for item in _consensus()],
    }


def _make_probe(tmp_path: Path, records: list[dict], trade_date: str = TARGET) -> tuple[Path, Path]:
    """自容 data_dir：台账 + 一份生产外观归档；返回 (ledger, selections)。"""
    data = tmp_path / "data"
    ledger = data / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                      encoding="utf-8")
    selections = data / "reports" / "selections"
    archive = selections / f"{trade_date}_220000_000000"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "selection.json").write_text(json.dumps(_archive(trade_date), ensure_ascii=False),
                                            encoding="utf-8")
    return ledger, selections


def _run(tmp_path: Path, records: list[dict], **kwargs) -> dict:
    ledger, selections = _make_probe(tmp_path, records, kwargs.pop("probe_date", TARGET))
    return gate.run_gate(TARGET, ledger=ledger, selections_dir=selections, **kwargs)


def test_healthy_record_passes_and_writes_no_incident(tmp_path):
    incidents = tmp_path / "incidents.jsonl"
    result = _run(tmp_path, [_record()], incidents=incidents)
    assert result["verdict"] == "PASS" and result["rc"] == 0
    assert all(p["ok"] for p in result["pits"])
    assert result["basket_identity"]["ok"] is True
    assert not incidents.exists() or incidents.read_text(encoding="utf-8") == ""
    assert result["incident"] is None


def test_prev_day_predicted_at_fails_and_records_incident(tmp_path):
    incidents = tmp_path / "incidents.jsonl"
    record = _record(predicted_at="2026-12-06T22:31:00+08:00")
    result = _run(tmp_path, [record], incidents=incidents)
    assert result["verdict"] == "FAIL" and result["rc"] == 1
    pit = next(p for p in result["pits"] if p["name"] == "g2_predicted_at")
    assert pit["ok"] is False and "!=" in pit["detail"]
    row = json.loads(incidents.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert row["verdict"] == "FAIL" and "g2_predicted_at" in row["failed_gates"]
    assert row["target"] == TARGET and row["template_line"].startswith("- 2026-")


def test_same_day_2229_fails_on_minute(tmp_path):
    result = _run(tmp_path, [_record(predicted_at=f"{TARGET}T22:29:00+08:00")])
    assert result["verdict"] == "FAIL"
    pit = next(p for p in result["pits"] if p["name"] == "g2_predicted_at")
    assert pit["ok"] is False and "22:29:00" in pit["detail"] and "疑似补录/错日" in pit["detail"]


def test_backfill_one_fails_gate3(tmp_path):
    incidents = tmp_path / "incidents.jsonl"
    result = _run(tmp_path, [_record(backfill=1)], incidents=incidents)
    assert result["verdict"] == "FAIL"
    pit = next(p for p in result["pits"] if p["name"] == "g3_backfill")
    assert pit["ok"] is False and "事后补录" in pit["detail"]
    row = json.loads(incidents.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert "g3_backfill" in row["failed_gates"]


def test_missing_record_is_pending_and_still_incidented(tmp_path):
    incidents = tmp_path / "incidents.jsonl"
    # 只有 12-06 的记录：目标日 12-07 无记录 → 不许签字
    result = _run(tmp_path, [_record(trade_date="2026-12-06",
                                    predicted_at="2026-12-06T22:31:00+08:00")],
                  incidents=incidents, probe_date="2026-12-06")
    assert result["verdict"] == "PENDING" and result["rc"] == 3
    assert result["pits"] == [] and result["rows_on_date"] == 0
    row = json.loads(incidents.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert row["verdict"] == "PENDING" and "missing_record" in row["failed_gates"]


def test_basket_mismatch_reports_position(tmp_path):
    # 成本篮子少了最后一只：签字门不受影响（PASS），但名单自洽必须报出来
    result = _run(tmp_path, [_record(basket_codes=["600000", "000001"])])
    assert result["verdict"] == "PASS"
    basket = result["basket_identity"]
    assert basket["ok"] is False and basket["status"] == "MISMATCH"
    assert basket["diff"][0] == {"pos": 3, "consensus": "600519", "basket": None}


def test_old_schema_without_cost_is_missing_not_ok(tmp_path):
    result = _run(tmp_path, [_record(with_cost=False)])
    assert result["basket_identity"]["status"] == "MISSING"
    assert result["basket_identity"]["ok"] is False


def test_gate_projection_matches_sign_check_verdict(tmp_path):
    """本脚本不另立判据：同一条记录两边 verdict 必须一致（防投影漂移）。"""
    cases = [
        _record(),
        _record(predicted_at="2026-12-06T22:31:00+08:00"),
        _record(predicted_at=f"{TARGET}T22:29:00+08:00"),
        _record(backfill=1),
    ]
    for record in cases:
        ledger, selections = _make_probe(tmp_path / record["run_id"], [record])
        mine = gate.run_gate(TARGET, ledger=ledger, selections_dir=selections,
                             incidents=None)
        sign = check_date(TARGET, ledger, selections)
        assert mine["verdict"] == sign["verdict"]


def test_incidents_append_only_multiple_lines(tmp_path):
    incidents = tmp_path / "incidents.jsonl"
    _run(tmp_path / "a", [_record(backfill=1)], incidents=incidents)
    _run(tmp_path / "b", [_record(predicted_at="2026-12-06T22:31:00+08:00")], incidents=incidents)
    lines = incidents.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["kind"] == "first_snapshot_gate" for line in lines)


def test_multi_row_projects_each_row(tmp_path):
    """同日双写：主投影取失败最少的那行，另一行照样列出来（不静默折叠）。"""
    good = _record()
    bad = _record(backfill=1)
    bad["run_id"] = "test-second-row"
    # 用台账同一套哈希重算，避免 hash 项把结论带偏
    from pipeline.forward_ledger import _content_hash, _hash_body
    bad["content_hash"] = _content_hash(_hash_body(bad))
    result = _run(tmp_path, [good, bad], incidents=None)
    assert result["rows_on_date"] == 2 and len(result["pits_by_row"]) == 2
    assert result["verdict"] == "PASS" and all(g["ok"] for g in result["pits"])
    other = [r for r in result["pits_by_row"] if r["run_id"] == "test-second-row"][0]
    assert [g["name"] for g in other["gates"] if not g["ok"]] == ["g3_backfill"]


def test_record_contract_reads_b023_fields(tmp_path):
    """b-023/b-374 要核的 factor/cost/count 字段在一条命令里读全。"""
    result = _run(tmp_path, [_record()], incidents=None)
    contract = result["record_contract"]
    assert contract["available"] is True
    assert contract["factor_snapshot_version"] == "consensus-v2-tiebreak"
    assert contract["cost_basket_size"] == 3 and contract["consensus_count"] == 3
    assert contract["valid_candidates"] == VALID and contract["is_forward"] is True
    assert "is_forward=True" in contract["detail"]


def test_record_contract_without_record(tmp_path):
    result = _run(tmp_path, [], incidents=None)
    assert result["record_contract"]["available"] is False


def test_paper_crosscheck_flags_other_signal_date(tmp_path):
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps({"signal_date": "2026-12-04",
                                 "picks": [{"rank": 1, "code": "300014", "name": "亿纬锂能",
                                            "score": 0.79}]}), encoding="utf-8")
    paper = gate.paper_crosscheck(picks, TARGET)
    assert paper["available"] is True and paper["same_signal_date"] is False
    assert paper["n"] == 1 and "不参与签字" in paper["detail"]
    assert "交集 0" in paper["detail"]


def test_main_cli_rc_and_json(tmp_path, capsys):
    ledger, selections = _make_probe(tmp_path, [_record(backfill=1)])
    incidents = tmp_path / "inc.jsonl"
    rc = gate.main(["--date", TARGET, "--ledger", str(ledger), "--selections-dir",
                    str(selections), "--incidents", str(incidents), "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "FAIL" and out["rc"] == 1


def test_bad_date_returns_cannot_run(capsys):
    assert gate.main(["--date", "2026/12/07"]) == 2
    assert "CANNOT_RUN" in capsys.readouterr().out


def test_gate_date_checks_are_pure(tmp_path):
    # 纯函数：不改入参
    record = _record(predicted_at=f"{TARGET}T22:29:00+08:00")
    snapshot = json.dumps(record, sort_keys=True)
    gate.three_gates(record, TARGET)
    gate.basket_identity(record)
    assert json.dumps(record, sort_keys=True) == snapshot
