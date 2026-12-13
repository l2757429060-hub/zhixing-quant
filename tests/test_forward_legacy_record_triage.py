"""tests/test_forward_legacy_record_triage.py — 非 A 级存量记录处置准备件（q-779）。

守 accept 的几件事：12-04 两条记录逐条点名、三档建议（keep/survey/migrate）各有覆盖、
链头 count/verdict 对账一致 rc=0、不一致 rc=1 并点名、读不了 rc=3、名单差异与
q-773 复核器同口径、全程只读不改台账与链头。

夹具都造在 tmp 目录；真实台账只做只读干跑。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


triage = _load("forward_legacy_record_triage_under_test", "scripts/forward_legacy_record_triage.py")
recheck = _load("forward_day1_recheck_for_caliber", "scripts/forward_day1_recheck.py")

FIXTURE_ARCHIVE = "2026-12-04_215853_654238"
PROD_ARCHIVE = "2026-12-04_204049_064526"


# ---------------------------------------------------------------- 夹具

def _seal(record: dict) -> dict:
    from pipeline.forward_ledger import _content_hash, _hash_body

    record["content_hash"] = _content_hash(_hash_body(record))
    return record


def _archive(directory: Path, name: str, codes: list[str], *,
             valid: int = 4984, guards_skipped: bool = False) -> Path:
    path = directory / name
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "stats": {"valid": valid, "guards_skipped": guards_skipped},
        "consensus": [{"rank": i + 1, "code": code} for i, code in enumerate(codes)],
        "evaluation_metadata": {"signal_date": name[:10]},
    }
    (path / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _record(*, day: str = "2026-12-04", backfill: int = 0, predicted_at: str,
            archive: str = PROD_ARCHIVE, codes: list[str] | None = None,
            generated_at: str | None = None, valid_candidates: int = 38) -> dict:
    codes = codes if codes is not None else ["000001"]
    return _seal({
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": day,
        "predicted_at": predicted_at,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "fp-test", "ranking_version": "consensus-v2-tiebreak"},
        "run_id": "run-test",
        "backfill": backfill,
        "source_archive": archive,
        "data_cutoff": {
            "signal_date": day,
            "archive_generated_at": generated_at or predicted_at,
        },
        "input_summary": {"valid_candidates": valid_candidates},
        "predictions": {"consensus": [{"code": c} for c in codes], "consensus_count": len(codes)},
    })


def _ledger(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False), encoding="utf-8")
    return path


def _head(path: Path, rows: list[dict], *, verdict: str, count: int | None = None,
          status: str = "UNCHANGED") -> Path:
    chain = triage._audit_chain()
    hashes = [str(row.get("content_hash") or "") for row in rows]
    payload = {
        "count": len(rows) if count is None else count,
        "head": chain.chain_digest(hashes),
        "verdict": verdict,
        "chain_status": status,
        "updated_at": "2026-12-07T09:44:40+08:00",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _two_1204(tmp_path: Path) -> tuple[Path, Path, Path]:
    """复刻 12-04 实况：夹具池补录 + 标了 0 的隔天回填，同日另有生产归档。"""
    selections = tmp_path / "selections"
    _archive(selections, FIXTURE_ARCHIVE, ["000001"], valid=38, guards_skipped=True)
    _archive(selections, PROD_ARCHIVE, ["002966", "600000", "600001"], valid=4984)
    rows = [
        _record(backfill=1, predicted_at="2026-12-05T19:43:18+08:00", archive=FIXTURE_ARCHIVE),
        _record(backfill=0, predicted_at="2026-12-05T21:53:20+08:00", archive=FIXTURE_ARCHIVE),
    ]
    ledger = _ledger(tmp_path / "daily_snapshots.json", rows)
    head = _head(tmp_path / "head.json", rows, verdict="FAIL")
    return ledger, head, selections


# ---------------------------------------------------------------- 12-04 逐条点名

def test_two_1204_records_named_and_survey_only(tmp_path: Path) -> None:
    ledger, head, selections = _two_1204(tmp_path)
    result = triage.triage(ledger, head, selections, focus_date="2026-12-04")

    assert result["rc"] == triage.RC_OK
    assert len(result["rows"]) == 2
    assert len(result["focus_rows"]) == 2
    assert [row["index"] for row in result["focus_rows"]] == [0, 1]
    assert all(row["tier"] == triage.TIER_SURVEY for row in result["focus_rows"])
    # 两条的理由不同：一条夹具池、一条既夹具又隔天回填
    assert result["focus_rows"][0]["timing_kind"] == "na_backfill"
    assert result["focus_rows"][1]["timing_kind"] == "after_trade_date"
    assert result["focus_rows"][0]["picks_diff"] == "#1 000001≠002966"
    assert result["focus_rows"][0]["archive"]["trust"] == "fixture"
    assert result["focus_rows"][1]["archive"]["valid"] == 38
    assert result["focus_rows"][1]["production_pool"]["name"] == PROD_ARCHIVE


def test_report_names_both_records(tmp_path: Path) -> None:
    ledger, head, selections = _two_1204(tmp_path)
    result = triage.triage(ledger, head, selections)
    text = triage.render(result, "2026-12-08T04:00:00+08:00")
    assert "重点日 2026-12-04" in text
    assert "#0 run_id" in text and "#1 run_id" in text
    assert "guards_skipped" in text
    assert "晚于 trade_date（隔天回填）" in text
    assert "#1 000001≠002966" in text


# ---------------------------------------------------------------- 链头对账

def test_head_consistent_rc0(tmp_path: Path) -> None:
    ledger, head, selections = _two_1204(tmp_path)
    result = triage.triage(ledger, head, selections)
    recon = result["reconcile"]
    assert recon["consistent"] is True
    assert recon["measured"]["verdict"] == "FAIL"  # 台账有病，但链头说的是同一件事
    assert result["rc"] == triage.RC_OK


def test_head_verdict_mismatch_rc1(tmp_path: Path) -> None:
    ledger, head, selections = _two_1204(tmp_path)
    rows = json.loads(ledger.read_text(encoding="utf-8"))["records"]
    _head(head, rows, verdict="PASS")  # 链头谎称健康
    result = triage.triage(ledger, head, selections)
    assert result["rc"] == triage.RC_MISMATCH
    assert any("verdict 不符" in diff for diff in result["diffs"])


def test_head_count_mismatch_rc1(tmp_path: Path) -> None:
    ledger, head, selections = _two_1204(tmp_path)
    rows = json.loads(ledger.read_text(encoding="utf-8"))["records"]
    _head(head, rows, verdict="FAIL", count=3)
    result = triage.triage(ledger, head, selections)
    assert result["rc"] == triage.RC_MISMATCH
    assert any("count 不符" in diff for diff in result["diffs"])


def test_missing_head_rc1(tmp_path: Path) -> None:
    ledger, _head_path, selections = _two_1204(tmp_path)
    result = triage.triage(ledger, tmp_path / "nope.json", selections)
    assert result["rc"] == triage.RC_MISMATCH
    assert any("链头文件不存在" in diff for diff in result["diffs"])


def test_missing_ledger_rc3(tmp_path: Path) -> None:
    result = triage.triage(tmp_path / "nope.json", tmp_path / "head.json", tmp_path)
    assert result["rc"] == triage.RC_CANNOT_RUN
    assert "台账不存在" in result["reason"]


# ---------------------------------------------------------------- 三档建议覆盖

def test_keep_tier_when_production_archive_matches(tmp_path: Path) -> None:
    selections = tmp_path / "selections"
    _archive(selections, PROD_ARCHIVE, ["000001", "600000"], valid=4984)
    rows = [_record(backfill=1, predicted_at="2026-12-05T19:43:18+08:00", codes=["000001", "600000"])]
    ledger = _ledger(tmp_path / "daily_snapshots.json", rows)
    head = _head(tmp_path / "head.json", rows, verdict="PASS")
    result = triage.triage(ledger, head, selections)
    assert result["rc"] == triage.RC_OK
    assert result["rows"][0]["tier"] == triage.TIER_KEEP
    assert "v1 存量" in result["rows"][0]["tier_reason"]


def test_migrate_tier_for_legacy_shaped_record(tmp_path: Path) -> None:
    selections = tmp_path / "selections"
    _archive(selections, FIXTURE_ARCHIVE, ["000001"], valid=38, guards_skipped=True)
    legacy = {
        "trade_date": "2026-12-04",
        "captured_at": "2026-12-05T19:43:18+08:00",
        "source_archive": FIXTURE_ARCHIVE,
        "backfill": True,
        "predictions": {"consensus": [{"code": "000001"}]},
    }  # 缺 run_id / factor_snapshot_version / model_fingerprint / predicted_at
    ledger = _ledger(tmp_path / "daily_snapshots.json", [legacy])
    head = _head(tmp_path / "head.json", [], verdict="FAIL", count=0)
    result = triage.triage(ledger, head, selections)
    assert result["rows"][0]["tier"] == triage.TIER_MIGRATE
    assert result["rows"][0]["legacy_shaped"] is True
    assert "migrate_ledger" in result["rows"][0]["tier_reason"]


def test_manual_review_when_not_legacy_and_unreadable(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path / "daily_snapshots.json", [{"trade_date": "2026-12-04"}])
    head = _head(tmp_path / "head.json", [], verdict="FAIL", count=0)
    result = triage.triage(ledger, head, tmp_path / "selections")
    assert result["rows"][0]["tier"] == triage.TIER_MANUAL
    assert result["rc"] == triage.RC_CANNOT_RUN


# ---------------------------------------------------------------- 同口径与只读

def test_first_diff_matches_q773_recheck() -> None:
    cases = [
        (["000001", "600000"], ["002966", "600000"]),
        (["000001", "600000"], ["000001"]),
        (["000001"], ["000001", "600000"]),
        (["000001", "600000"], ["000001", "600000"]),
    ]
    for left, right in cases:
        assert triage.first_diff(left, right) == recheck._first_diff(left, right)


def test_cli_report_only_touches_report_path(tmp_path: Path) -> None:
    ledger, head, selections = _two_1204(tmp_path)
    before = (ledger.read_bytes(), head.read_bytes())
    report = tmp_path / "out.md"
    rc = triage.main(["--ledger", str(ledger), "--head", str(head),
                      "--selections", str(selections), "--report", str(report)])
    assert rc == triage.RC_OK
    assert report.exists()
    assert (ledger.read_bytes(), head.read_bytes()) == before  # 台账/链头没被写


def test_real_ledger_dry_run_is_read_only() -> None:
    """真实台账只读干跑：不落库、不写链头；rc 0/1/3 都合法，但绝不能改文件。"""
    ledger_path = triage.DEFAULT_LEDGER
    head_path = triage.DEFAULT_HEAD
    if not ledger_path.exists() or not head_path.exists():
        return  # 空仓环境跳过，不拿缺件冒充通过
    before = (ledger_path.read_bytes(), head_path.read_bytes())
    result = triage.triage(ledger_path, head_path, triage.DEFAULT_SELECTIONS)
    assert result["rc"] in (triage.RC_OK, triage.RC_MISMATCH, triage.RC_CANNOT_RUN)
    assert (ledger_path.read_bytes(), head_path.read_bytes()) == before
