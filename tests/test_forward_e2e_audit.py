"""tests/test_forward_e2e_audit.py — 首条 A 级前瞻记录端到端审计（q-146）。

守四件事：

1. 八项检查各自能单独判死（哈希、时点、归档、池子、名单、指纹），不是只看
   ``backfill=0`` 就盖章——12-04 那条 backfill=0 的记录就是隔日补跑，timing 一票否。
2. 名单对账是**逐位**比归档 consensus（code/rank/score/name），pick 里分数漂移
   要报出来，不能因为条数一样就过。
3. 没有合格记录时是 PENDING（rc=3），不是 PASS——首个 22:30 快照落盘前不许签字。
4. CLI 的 --report 写出的报告第一行结论就是 PASS/FAIL/PENDING，人不用再猜。
5. 跳门禁（``stats.guards_skipped``）归档不得当生产前瞻；记录池子比当日最大生产
   归档小一个数量级也判红（q-304，防 38 只夹具冒充全市场）。

全部走 tmp 台账 / tmp 归档，不读真实台账（十二路并发 tick 正在改它）。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_e2e_audit_under_test",
                                               ROOT / "scripts" / "forward_e2e_audit.py")
fea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fea)

SHANGHAI = timezone(timedelta(hours=8))
DATE = "2026-12-07"
CODES = [
    ("000001", "平安银行", 8.68),
    ("600000", "浦发银行", 8.42),
    ("600519", "贵州茅台", 8.10),
]


def _selection_json(date: str, *, valid: int = 38, consensus=None, generated=None,
                    signal_date=None, complete=True) -> dict:
    generated = generated or f"{date}T21:58:53.655895+08:00"
    consensus = CODES if consensus is None else consensus
    return {
        "evaluation_metadata": {
            "signal_date": date if signal_date is None else signal_date,
            "point_in_time_complete": complete,
            "ranking_version": "consensus-v2-tiebreak",
            "ranking_frozen_on": "2026-09-04",
            "generated_at": generated,
        },
        "stats": {"valid": valid},
        "consensus": [
            {"code": c, "name": n, "composite_score": s, "strategies": ["BrickChartStrategy"]}
            for c, n, s in consensus
        ],
        "matched": [],
    }


def _record(date: str = DATE, *, predicted_at: str | None = None, backfill: int = 0,
            selection: dict | None = None, archive: str | None = None,
            archives_on_date: int = 1, status: str = "ok",
            fingerprint: str | None = "4eb41e9e6da4", legacy: bool = False,
            rehash: bool = True) -> dict:
    selection = selection or _selection_json(date)
    predicted_at = predicted_at or f"{date}T22:31:05+08:00"
    meta = selection["evaluation_metadata"]
    record = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": "627bc91f14404cc3822a418c806d64f8",
        "trade_date": date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": meta["ranking_version"],
        "model_fingerprint": {"fingerprint": fingerprint,
                              "ranking_version": meta["ranking_version"], "legacy": legacy},
        "data_cutoff": {"signal_date": meta["signal_date"],
                        "archive_generated_at": meta["generated_at"],
                        "data_as_of": date},
        "backfill": backfill,
        "source_archive": archive or f"{date}_215853_654238",
        "predictions_status": status,
        "input_summary": {"valid_candidates": selection["stats"]["valid"],
                          "signal_date": meta["signal_date"],
                          "point_in_time_complete": meta["point_in_time_complete"],
                          "ranking_version": meta["ranking_version"],
                          "archives_on_date": archives_on_date},
        "predictions": {
            "consensus": [
                {"rank": i, "code": c, "name": n, "composite_score": s,
                 "strategies": ["BrickChartStrategy"], "macd_status": "dif_positive",
                 "strongest_signal": "brick_xg", "industry": "深市主板", "resonance": "single"}
                for i, (c, n, s) in enumerate(
                    [(x["code"], x["name"], x["composite_score"]) for x in selection["consensus"]],
                    start=1)
            ],
            "matched": [],
            "consensus_count": len(selection["consensus"]),
            "matched_count": 0,
        },
        "amv_timing": {"active": False, "signal_date": date},
    }
    if rehash:
        record["content_hash"] = fea._content_hash(fea._hash_body(record))
    return record


def _tmp_ledger(tmp: Path, records: list[dict], *, write_archive: bool = True,
                selection: dict | None = None) -> Path:
    data = tmp / "data"
    ledger_dir = data / "reports" / "forward_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    (ledger_dir / "daily_snapshots.json").write_text(
        json.dumps({"version": 1, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    if write_archive:
        for record in records:
            archive = record.get("source_archive")
            if not archive:
                continue
            arch_dir = data / "reports" / "selections" / archive
            arch_dir.mkdir(parents=True, exist_ok=True)
            (arch_dir / "selection.json").write_text(
                json.dumps(selection or _selection_json(str(record["trade_date"])),
                           ensure_ascii=False, indent=2),
                encoding="utf-8")
    return data


def _audit(record: dict, data: Path) -> dict[str, dict]:
    # 带上整本台账：q-613 的 dedup 项要拿「这台账里这条身份出现几次」判红，
    # 不传就只能标「未查重」——测试要走 CLI 同一条路。
    checks = fea.audit_record(record, data / "reports" / "selections",
                              records=fea.list_snapshots(data))
    return {c["name"]: c for c in checks}


# ── 八项检查各自判死 ─────────────────────────────────────────────────────────


def test_pass_when_everything_matches(tmp_path: Path):
    record = _record()
    data = _tmp_ledger(tmp_path, [record])
    checks = _audit(record, data)
    assert [c["name"] for c in checks.values()][:8] == [
        "provenance", "timing", "factor", "hash", "archive", "pool", "picks", "fingerprint"]
    assert all(c["ok"] for c in checks.values())


def test_next_day_predicted_at_kills_timing_only(tmp_path: Path):
    """12-04 那条真事：其余各项都对，唯独 predicted_at 是次日 → 不是前瞻。"""
    record = _record(DATE, predicted_at="2026-12-08T21:53:20+08:00")
    data = _tmp_ledger(tmp_path, [record])
    checks = _audit(record, data)
    assert not checks["timing"]["ok"]
    assert "隔日补跑" in checks["timing"]["detail"]
    assert [name for name, c in checks.items() if not c["ok"]] == ["timing"]


def test_hash_mismatch_is_caught(tmp_path: Path):
    record = _record()
    record["content_hash"] = "0" * 64
    data = _tmp_ledger(tmp_path, [record])
    checks = _audit(record, data)
    assert not checks["hash"]["ok"]
    assert record["content_hash"] in checks["hash"]["detail"]


def test_archive_missing_kills_archive_pool_picks(tmp_path: Path):
    record = _record()
    data = _tmp_ledger(tmp_path, [record], write_archive=False)
    checks = _audit(record, data)
    assert not checks["archive"]["ok"] and "不存在" in checks["archive"]["detail"]
    assert not checks["pool"]["ok"]
    assert not checks["picks"]["ok"]


def test_archive_signal_date_must_equal_trade_date(tmp_path: Path):
    """q-577：pit=True 只说明数据完整，不证明名单是给这一天打的；signal_date 差一天判死。"""
    good = _record()
    good_data = _tmp_ledger(tmp_path / "good", [good])
    good_checks = _audit(good, good_data)
    assert good_checks["archive"]["ok"]
    assert "'2026-12-07'" in good_checks["archive"]["detail"] or \
        "signal_date=2026-12-07" in good_checks["archive"]["detail"]

    stale = _selection_json(DATE, signal_date="2026-12-04")
    bad = _record(selection=stale)
    bad_data = _tmp_ledger(tmp_path / "bad", [bad], selection=stale)
    checks = _audit(bad, bad_data)
    assert not checks["archive"]["ok"]
    detail = checks["archive"]["detail"]
    assert "signal_date='2026-12-04'" in detail and "trade_date='2026-12-07'" in detail
    assert all(c["ok"] for name, c in checks.items() if name != "archive")


def test_archive_signal_date_absent_is_not_a_pass(tmp_path: Path):
    """缺省不许静默过关：evaluation_metadata 没有 signal_date 就是 None，必须报出来。"""
    archive = _selection_json(DATE)
    archive["evaluation_metadata"].pop("signal_date")
    record = _record()
    record["data_cutoff"]["signal_date"] = None
    record["input_summary"]["signal_date"] = None
    record["content_hash"] = fea._content_hash(fea._hash_body(record))
    data = _tmp_ledger(tmp_path, [record], selection=archive)
    checks = _audit(record, data)
    assert not checks["archive"]["ok"]
    assert "signal_date=None" in checks["archive"]["detail"]
    assert "trade_date='2026-12-07'" in checks["archive"]["detail"]


def test_future_date_in_archive_is_rejected(tmp_path: Path):
    selection = _selection_json(DATE)
    selection["evaluation_metadata"]["notes"] = "next run 2026-12-08"
    record = _record(selection=selection)
    data = _tmp_ledger(tmp_path, [record], selection=selection)
    checks = _audit(record, data)
    assert not checks["archive"]["ok"]
    assert "晚于" in checks["archive"]["detail"]


def test_score_drift_in_archive_kills_picks(tmp_path: Path):
    selection = _selection_json(DATE, consensus=[("000001", "平安银行", 8.68),
                                                 ("600000", "浦发银行", 8.90),
                                                 ("600519", "贵州茅台", 8.10)])
    record = _record(selection=selection)
    # 记录里按归档原样写，但归档随后被改（模拟打分漂移）
    data = _tmp_ledger(tmp_path, [record], selection=selection)
    selection["consensus"][1]["composite_score"] = 8.42
    (data / "reports" / "selections" / record["source_archive"] / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False), encoding="utf-8")
    checks = _audit(record, data)
    assert not checks["picks"]["ok"]
    assert "score" in checks["picks"]["detail"]


def test_empty_consensus_is_not_evidence(tmp_path: Path):
    record = _record(selection=_selection_json(DATE, consensus=[]))
    data = _tmp_ledger(tmp_path, [record])
    checks = _audit(record, data)
    assert not checks["picks"]["ok"] and "空" in checks["picks"]["detail"]


def test_legacy_fingerprint_kills_fingerprint_check(tmp_path: Path):
    record = _record(fingerprint="legacy-2026-12-04_215853_654238", legacy=True)
    data = _tmp_ledger(tmp_path, [record])
    checks = _audit(record, data)
    assert not checks["fingerprint"]["ok"] and "legacy" in checks["fingerprint"]["detail"]


def test_factor_version_drift_is_caught(tmp_path: Path):
    record = _record()
    record["factor_snapshot_version"] = "consensus-v3"
    data = _tmp_ledger(tmp_path, [record])
    checks = _audit(record, data)
    assert not checks["factor"]["ok"]
    assert "consensus-v3" in checks["factor"]["detail"]


# ── 跳门禁归档与池子量级（q-304）────────────────────────────────────────────


def _add_archive(data: Path, name: str, selection: dict) -> Path:
    arch = data / "reports" / "selections" / name
    arch.mkdir(parents=True, exist_ok=True)
    (arch / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    return arch


def test_guards_skipped_archive_is_not_production(tmp_path: Path):
    """夹具归档（38 只/1 票）即使与记录自洽，也不能签成 A 级前瞻。"""
    selection = _selection_json(DATE, valid=38, consensus=[("000001", "平安银行", 8.68)])
    selection["stats"]["guards_skipped"] = True
    record = _record(selection=selection, archives_on_date=1)
    data = _tmp_ledger(tmp_path, [record], selection=selection)
    checks = _audit(record, data)
    assert not checks["archive"]["ok"]
    assert "guards_skipped" in checks["archive"]["detail"]
    # 只由 archive 这一条判死：其余各项仍应通过，说明闸门是就事论事
    assert [name for name, c in checks.items() if not c["ok"]] == ["archive"]


def test_synthetic_archive_is_not_production(tmp_path: Path):
    selection = _selection_json(DATE, valid=38)
    selection["synthetic_data"] = True
    record = _record(selection=selection)
    data = _tmp_ledger(tmp_path, [record], selection=selection)
    checks = _audit(record, data)
    assert not checks["archive"]["ok"] and "synthetic" in checks["archive"]["detail"]


def test_tiny_pool_against_production_ceiling_fails(tmp_path: Path):
    """38 只夹具 vs 同日 4984 只生产归档：记录与自己的归档一致也要判红。"""
    fixture = _selection_json(DATE, valid=38, consensus=[("000001", "平安银行", 8.68)])
    record = _record(selection=fixture)
    data = _tmp_ledger(tmp_path, [record], selection=fixture)
    _add_archive(data, f"{DATE}_220000_000000", _selection_json(DATE, valid=4984))
    checks = _audit(record, data)
    assert not checks["pool"]["ok"]
    assert "1/10" in checks["pool"]["detail"] and "4984" in checks["pool"]["detail"]
    assert checks["archive"]["ok"]          # 自己的归档本身不跳门禁


def test_production_size_pool_passes(tmp_path: Path):
    selection = _selection_json(DATE, valid=4984)
    record = _record(selection=selection)
    data = _tmp_ledger(tmp_path, [record], selection=selection)
    checks = _audit(record, data)
    assert all(c["ok"] for c in checks.values())
    assert "当日生产上限=4984" in checks["pool"]["detail"]


def test_pool_ceiling_ignores_skipped_archives(tmp_path: Path):
    selection = _selection_json(DATE, valid=38)
    record = _record(selection=selection)
    data = _tmp_ledger(tmp_path, [record], selection=selection)
    skipped = _selection_json(DATE, valid=200)
    skipped["stats"]["guards_skipped"] = True
    _add_archive(data, f"{DATE}_225000_000000", skipped)
    ceiling, skipped_archives = fea._production_pool_ceiling(
        data / "reports" / "selections", DATE)
    assert ceiling == 38
    assert [name for name, _ in skipped_archives] == [f"{DATE}_225000_000000"]


# ── 22:30 时窗门禁（q-221）─────────────────────────────────────────────────


def _timing(record: dict, data: Path, **kw) -> dict:
    checks = fea.audit_record(record, data / "reports" / "selections", **kw)
    return {c["name"]: c for c in checks}["timing"]


def test_pick_time_at_2230_exactly_passes(tmp_path: Path):
    """边界：22:30:00 算收盘后落盘，不能因为「差了 0 秒」判死。"""
    record = _record(DATE, predicted_at=f"{DATE}T22:30:00+08:00")
    data = _tmp_ledger(tmp_path, [record])
    timing = _timing(record, data)
    assert timing["ok"], timing["detail"]


def test_pick_time_one_second_early_fails_with_actual_and_threshold(tmp_path: Path):
    record = _record(DATE, predicted_at=f"{DATE}T22:29:59+08:00")
    data = _tmp_ledger(tmp_path, [record])
    timing = _timing(record, data)
    assert not timing["ok"]
    assert "22:29:59" in timing["detail"] and "22:30" in timing["detail"]


def test_pick_time_utc_input_is_converted_to_cst(tmp_path: Path):
    """14:20+00:00 = 22:20+08:00 判死；14:30+00:00 = 22:30 整过。"""
    early = _record(DATE, predicted_at="2026-12-07T14:20:00+00:00")
    data_early = _tmp_ledger(tmp_path, [early])
    assert not _timing(early, data_early)["ok"]

    tmp2 = tmp_path / "second"
    ok = _record(DATE, predicted_at="2026-12-07T14:30:00+00:00")
    data_ok = _tmp_ledger(tmp2, [ok])
    timing = _timing(ok, data_ok)
    assert timing["ok"], timing["detail"]


def test_pick_time_threshold_is_overridable(tmp_path: Path):
    record = _record(DATE, predicted_at=f"{DATE}T22:29:00+08:00")
    data = _tmp_ledger(tmp_path, [record])
    assert not _timing(record, data)["ok"]
    assert _timing(record, data, min_pick_time=fea.time(22, 0))["ok"]


def test_min_pick_time_cli_override_changes_verdict(tmp_path: Path, capsys):
    record = _record(DATE, predicted_at=f"{DATE}T21:50:00+08:00")
    data = _tmp_ledger(tmp_path, [record])
    assert fea.main(["--data-dir", str(data)]) == 1
    capsys.readouterr()
    assert fea.main(["--data-dir", str(data), "--min-pick-time", "21:45"]) == 0


def test_min_pick_time_bad_format_is_usage_error(tmp_path: Path, capsys):
    data = _tmp_ledger(tmp_path, [_record()])
    assert fea.main(["--data-dir", str(data), "--min-pick-time", "25:99"]) == 2
    assert "不是 HH:MM" in capsys.readouterr().out


def test_cross_day_record_is_not_double_counted_as_early_pick(tmp_path: Path):
    """跨日仍由日期判据判死；detail 里不该再叠一条「早于 22:30」，避免同一事实记两遍。"""
    record = _record(DATE, predicted_at="2026-12-08T09:10:00+08:00")
    data = _tmp_ledger(tmp_path, [record])
    timing = _timing(record, data)
    assert not timing["ok"]
    assert "隔日补跑" in timing["detail"]
    assert "早于计划落盘时刻" not in timing["detail"]


# ── 选目标：PENDING 不是 PASS ────────────────────────────────────────────────


def test_select_first_eligible_skips_backfill_and_mislabelled():
    records = [
        _record(DATE, backfill=1),
        _record(DATE, predicted_at="2026-12-08T21:53:20+08:00"),  # mislabelled
        _record(DATE),
    ]
    target = fea.select_target(records)
    assert target["state"] == "AUDIT" and target["index"] == 2


def test_no_eligible_record_is_pending_with_named_suspects():
    records = [_record(DATE, predicted_at="2026-12-08T21:53:20+08:00")]
    target = fea.select_target(records)
    assert target["state"] == "PENDING" and target["rc"] == 3
    assert "predicted_at=2026-12-08" in target["reason"]


def test_unknown_date_is_pending_not_pass():
    target = fea.select_target([_record(DATE)], date="2026-12-08")
    assert target["state"] == "PENDING"
    assert "无 2026-12-08 的记录" in target["reason"]


def test_index_out_of_range_is_fail():
    target = fea.select_target([_record(DATE)], index=5)
    assert target["state"] == "FAIL" and target["rc"] == 1


# ── CLI 与报告 ───────────────────────────────────────────────────────────────


def test_cli_pass_writes_report_with_pass_headline(tmp_path: Path, capsys):
    record = _record()
    data = _tmp_ledger(tmp_path, [record])
    report = tmp_path / "audit.md"
    rc = fea.main(["--data-dir", str(data), "--report", str(report)])
    out = capsys.readouterr().out
    assert rc == 0 and out.startswith("PASS")
    text = report.read_text(encoding="utf-8")
    assert "**结论：PASS" in text and "| 8 | fingerprint | PASS |" in text


def test_cli_pending_returns_3_and_does_not_claim_pass(tmp_path: Path, capsys):
    record = _record(DATE, backfill=1)
    data = _tmp_ledger(tmp_path, [record])
    report = tmp_path / "audit.md"
    rc = fea.main(["--data-dir", str(data), "--report", str(report)])
    out = capsys.readouterr().out
    assert rc == 3 and out.startswith("PENDING")
    assert "**结论：PENDING" in report.read_text(encoding="utf-8")


def test_pending_report_shows_where_the_mislabelled_row_is_stuck(tmp_path: Path):
    """PENDING 时报告要摆出最近 backfill=0 那条卡在哪项——一句 PENDING 没有信息量。"""
    record = _record(DATE, predicted_at="2026-12-08T21:53:20+08:00")
    data = _tmp_ledger(tmp_path, [record])
    report = tmp_path / "audit.md"
    fea.main(["--data-dir", str(data), "--report", str(report)])
    text = report.read_text(encoding="utf-8")
    assert "参照：最近一条 backfill=0 记录" in text
    assert "未过项：timing" in text


def test_cli_fail_returns_1(tmp_path: Path):
    record = _record()
    data = _tmp_ledger(tmp_path, [record], write_archive=False)
    assert fea.main(["--data-dir", str(data)]) == 1
