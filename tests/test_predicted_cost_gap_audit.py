"""q-508：predicted_cost 缺失定位审计的只读性与判据单测。

守住：
1. 逐行统计能分开「含 predicted_cost.basket」与「缺失」两类样本；
2. 判因靠时间戳先后（记录早于写入路径提交）与同日干跑结果；
3. 干跑只 build：台账文件字节不变、不存在时也不会被创建；
4. 缺当日成交额时 predicted_cost_block 自报 degraded，供判因区分「数据缺」。
"""
import csv
import json
from datetime import date, timedelta
from pathlib import Path

from scripts.predicted_cost_gap_audit import (
    coverage,
    diagnose,
    dry_run_build,
    liquidity_probe,
    load_records,
    render_markdown,
    scan,
)

TRADE_DATE = "2026-12-04"


def _trading_days_before(n: int, end: str = TRADE_DATE) -> list[str]:
    end_day = date.fromisoformat(end)
    return [(end_day - timedelta(days=k)).isoformat() for k in range(n, 0, -1)]


def _write_stock(root: Path, code: str, amounts: list[tuple[str, float]]) -> None:
    shard = root / code[:2]
    shard.mkdir(parents=True, exist_ok=True)
    with (shard / f"{code}.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "open", "high", "low", "close", "volume", "amount",
                         "turnover", "market_cap"])
        for day, amount in amounts:
            writer.writerow([day, 10, 11, 9, 10, 100, amount, 1.0, 1e9])


def _write_archive(root: Path, codes: list[str], trade_date: str = TRADE_DATE) -> Path:
    arch = root / "reports" / "selections" / f"{trade_date}_204049_064526"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
            "generated_at": f"{trade_date}T20:40:49+08:00",
        },
        "stats": {"valid": len(codes), "amv_timing": {"status": "validated"}},
        "consensus": [{"code": code, "name": f"票{code}"} for code in codes],
        "matched": [],
    }
    (arch / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return arch


def _full_day_data(root: Path, codes: list[str]) -> None:
    prior = _trading_days_before(20)
    for code in codes:
        _write_stock(root, code, [(d, 100.0) for d in prior] + [(TRADE_DATE, 300.0)])


def _record(trade_date: str, predicted_at: str, with_cost: bool = False) -> dict:
    record = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "test-fp"},
        "run_id": f"run-{trade_date}-{with_cost}",
        "backfill": 0,
        "source_archive": f"{trade_date}_204049_064526",
        "predictions_status": "ok",
        "predictions": {"consensus": [{"code": "000001"}], "matched": [],
                        "consensus_count": 1, "matched_count": 0},
    }
    if with_cost:
        record["predicted_cost"] = {
            "schema": "cost-v1",
            "basket": {"size": 1, "codes": ["000001"], "consensus_count": 1},
            "liquidity": {"m_adv_over_day": 1.0},
            "degraded": False,
            "degraded_reason": None,
        }
    return record


def test_scan_separates_rows_with_and_without_predicted_cost():
    records = [
        _record("2026-12-03", "2026-12-03T20:40:00+08:00", with_cost=False),
        _record("2026-12-04", "2026-12-04T20:40:00+08:00", with_cost=True),
    ]
    rows = scan(records)
    assert rows[0]["has_predicted_cost"] is False
    assert rows[0]["basket_size"] is None
    assert rows[1]["has_predicted_cost"] is True
    assert rows[1]["basket_size"] == 1
    assert rows[1]["pc_m"] == 1.0

    cov = coverage(rows)
    assert cov["n_records"] == 2
    assert cov["n_with_predicted_cost"] == 1
    assert cov["n_without_predicted_cost"] == 1
    assert cov["with_ratio"] == 0.5
    assert cov["missing"][0]["index"] == 0
    assert [item["has_predicted_cost"] for item in cov["timeline"]] == [False, True]


def test_diagnose_marks_record_older_than_code_path():
    row = scan([_record("2026-12-04", "2026-12-05T19:43:18+08:00")])[0]
    intro = {"commit": "87bed64", "iso": "2026-12-07T03:07:57+08:00"}
    dry = {"trade_date": "2026-12-04", "has_predicted_cost": True, "basket_size": 30,
           "basket_consensus_count": 132, "m": 1.02, "degraded": False,
           "ledger_untouched": True}
    verdict = diagnose(row, intro, dry)
    assert verdict["verdict"] == "code_path_after_record"
    assert any("早于写入路径" in item for item in verdict["evidence"])
    assert any("degraded=False" in item for item in verdict["evidence"])
    assert verdict["evidence"][0].startswith("记录 predicted_at=")


def test_diagnose_marks_degraded_when_day_amount_missing():
    row = scan([_record("2026-12-04", "2026-12-05T21:53:20+08:00")])[0]
    dry = {"trade_date": "2026-12-04", "has_predicted_cost": True, "basket_size": 0,
           "basket_consensus_count": 0, "m": None, "degraded": True,
           "degraded_reason": "missing_day_amount:2只(000001,600000)",
           "ledger_untouched": True}
    verdict = diagnose(row, None, dry)
    assert verdict["verdict"] == "data_unavailable_degraded"
    assert "missing_day_amount" in verdict["reason"]


def test_dry_run_does_not_touch_existing_ledger(tmp_path):
    data_dir = tmp_path / "data"
    _write_archive(data_dir, ["000001", "600000"])
    _full_day_data(data_dir, ["000001", "600000"])
    ledger = data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"version": 1, "records": [
        _record("2026-12-03", "2026-12-03T20:40:00+08:00")]}, ensure_ascii=False),
        encoding="utf-8")
    before_bytes = ledger.read_bytes()

    dry = dry_run_build(TRADE_DATE, data_dir=data_dir, ledger=ledger)

    assert ledger.read_bytes() == before_bytes
    assert dry["ledger_untouched"] is True
    assert dry["has_predicted_cost"] is True
    assert dry["basket_size"] == 2
    assert dry["degraded"] is False
    assert dry["content_hash"]


def test_dry_run_leaves_no_ledger_behind_when_absent(tmp_path):
    data_dir = tmp_path / "data"
    _write_archive(data_dir, ["000001"])
    _full_day_data(data_dir, ["000001"])
    ledger = data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"
    assert not ledger.exists()

    dry = dry_run_build(TRADE_DATE, data_dir=data_dir, ledger=ledger)

    assert not ledger.exists()
    assert dry["ledger_untouched"] is True
    assert dry["ledger_stat_before"] is None


def test_liquidity_probe_reports_missing_day_amount(tmp_path):
    prior = _trading_days_before(20)
    _write_stock(tmp_path, "000001", [(d, 100.0) for d in prior] + [(TRADE_DATE, 300.0)])
    _write_stock(tmp_path, "600000", [(d, 100.0) for d in prior])

    probe = liquidity_probe(["000001", "600000"], TRADE_DATE, tmp_path)

    assert probe["degraded"] is True
    assert "missing_day_amount" in (probe["degraded_reason"] or "")
    assert probe["m"] is None


def test_render_markdown_carries_rows_and_verdict():
    records = [
        _record("2026-12-04", "2026-12-05T19:43:18+08:00"),
        _record("2026-12-04", "2026-12-05T21:53:20+08:00"),
        _record("2026-12-07", "2026-12-07T22:31:00+08:00", with_cost=True),
    ]
    rows = scan(records)
    cov = coverage(rows)
    verdicts = [
        {"verdict": "code_path_after_record", "reason": "记录早于写入路径", "evidence": ["e1"]},
        {"verdict": "code_path_after_record", "reason": "记录早于写入路径", "evidence": ["e1"]},
        {"verdict": "present", "reason": "已含 predicted_cost", "evidence": []},
    ]
    text = render_markdown(rows, cov, {"commit": "87bed64", "iso": "2026-12-07T03:07:57+08:00"},
                           [], [], verdicts)
    assert "predicted_cost" in text
    assert "code_path_after_record" in text
    assert "1 / 3" not in text  # 覆盖率按小数报，不写成两段拼接
    assert "0.3333" in text
    assert "不回填" in text


def test_load_records_reads_ledger(tmp_path):
    path = tmp_path / "daily_snapshots.json"
    path.write_text(json.dumps({"version": 1, "records": [
        _record("2026-12-05", "2026-12-05T20:30:00+08:00")]}, ensure_ascii=False),
        encoding="utf-8")
    records = load_records(path)
    assert len(records) == 1
    assert records[0]["trade_date"] == "2026-12-05"
