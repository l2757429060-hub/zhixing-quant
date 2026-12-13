"""tests/test_autonomy_gate_check.py — q-510 判据机器可检性体检的单测。

覆盖：全齐（17 项全 PASS）、缺 forward、缺 holdout、报告与封存件结论相反、
fail 无死因、只有 backfill=1（不能当真实前瞻）、跨度不足 6 个月、工程指标缺字段、
退出码 0/1/2，以及本地前瞻判定与 pipeline 唯一口径一致。
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import pytest

from scripts.autonomy_gate_check import (
    PASS,
    MISSING,
    UNKNOWN,
    FORWARD_REQUIRED_FIELDS,
    _forward_eligible,
    main,
    run_checks,
    summarize,
)

NOW = datetime(2026, 12, 7, 13, 0)
TODAY = date(2026, 12, 7)
MONTH = "2026-12"
DEATH = "7 个因子成本后为负"


def _dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _rec(day: str, *, backfill: int = 0, predicted: str | None = None) -> dict:
    return {
        "trade_date": day,
        "predicted_at": predicted or f"{day}T22:35:00+08:00",
        "factor_snapshot_version": "v1",
        "model_fingerprint": {"fingerprint": "abc123"},
        "run_id": f"run-{day}",
        "backfill": backfill,
        "data_cutoff": {"archive_generated_at": f"{day}T22:30:00+08:00"},
        "content_hash": "0" * 64,
    }


def build_repo(tmp_path: Path) -> Path:
    """一套全 PASS 的临时仓库（各测试按需删/改其中一块）。"""
    root = tmp_path

    _dump(root / "data/reports/forward_ledger/daily_snapshots.json",
          {"version": 1, "records": [_rec("2026-01-05"), _rec("2026-12-04")]})
    (root / "pipeline").mkdir(parents=True, exist_ok=True)
    (root / "pipeline/forward_score.py").write_text(
        "DEFAULT_HORIZONS = (5, 10, 20)\n\n\ndef score_pick(*args, **kwargs):\n    return 0.0\n",
        encoding="utf-8",
    )

    result = {
        "month": MONTH,
        "verdict": "fail",
        "death_cause": DEATH,
        "metrics": {},
        "meta": {"evaluated_at": f"{MONTH}-01T00:10:00+08:00"},
    }
    result_path = root / "data/holdout/sealed" / f"result_{MONTH}.json"
    _dump(result_path, result)
    _dump(root / "data/holdout/sealed/manifest.json", {"entries": [{
        "artifact": result_path.name,
        "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "size_bytes": result_path.stat().st_size,
        "revealed": False,
    }]})
    report = root / "reports" / f"holdout_{MONTH}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        f"# Holdout {MONTH}\n\n- 结论：不通过\n- 死因：{DEATH}\n",
        encoding="utf-8",
    )

    _dump(root / "data/logs/system_health.json", {
        "ts": NOW.isoformat(),
        "ports": {"dashboard_8091": True, "legacy_8090": True, "teacher_8081": True},
        "tests": {"passed": 100, "total": 100},
    })
    (root / "data/logs").mkdir(parents=True, exist_ok=True)
    journal_rows = [
        {"ts": "2026-12-07T12:00:00", "action": "warn", "detail": "槽位账目拒写"},
        {"ts": "2026-12-07T12:30:00", "action": "warn",
         "detail": "同一问题窗内共 3 条（期间又 2 次｜x3）已合并｜首条 12:00:00｜槽位账目拒写"},
    ]
    (root / "data/logs/journal.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in journal_rows) + "\n",
        encoding="utf-8",
    )
    _dump(root / "data/logs/journal.dedup.json", {"version": 1, "entries": {}})

    _dump(root / ".pytest_cache/v/cache/nodeids", ["tests/a.py::test_a", "tests/b.py::test_b"])
    _dump(root / ".pytest_cache/v/cache/lastfailed", {})
    _dump(root / "ops/test_baseline_baseline.json", {"entries": []})

    run = root / "data/reports/qwen_tuning/self_train/run_20261201_0000/reports"
    run.mkdir(parents=True, exist_ok=True)
    (run / "round_1.md").write_text("ok", encoding="utf-8")
    (run / "round_2.md").write_text("ok", encoding="utf-8")
    return root


def status_map(root: Path) -> dict[str, str]:
    return {c.id: c.status for c in run_checks(root, today=TODAY, now=NOW)}


def test_all_pass_fixture(tmp_path):
    root = build_repo(tmp_path)
    checks = run_checks(root, today=TODAY, now=NOW)
    counts = summarize(checks)
    assert counts == {PASS: len(checks), MISSING: 0, UNKNOWN: 0}, [
        (c.id, c.status, c.missing) for c in checks if c.status != PASS
    ]
    assert len(checks) == 17


def test_missing_forward_ledger(tmp_path):
    root = build_repo(tmp_path)
    (root / "data/reports/forward_ledger/daily_snapshots.json").unlink()
    statuses = status_map(root)
    assert statuses["forward_ledger_file"] == MISSING
    # 文件缺失时不再对后续 forward 判据给出假 PASS
    assert "forward_real_records" not in statuses


def test_missing_holdout(tmp_path):
    root = build_repo(tmp_path)
    for p in (root / "data/holdout/sealed").glob("*"):
        p.unlink()
    (root / "data/holdout/sealed/manifest.json").unlink(missing_ok=True)
    statuses = status_map(root)
    for cid in ("holdout_result_file", "holdout_verdict_fields", "holdout_monthly_report",
                "holdout_seal_hash", "holdout_month_cadence", "holdout_reveal_flag"):
        assert statuses[cid] == MISSING, cid


def test_report_verdict_mismatch_is_missing(tmp_path):
    root = build_repo(tmp_path)
    result_path = root / f"data/holdout/sealed/result_{MONTH}.json"
    _dump(result_path, {"month": MONTH, "verdict": "pass", "death_cause": "",
                        "meta": {"evaluated_at": f"{MONTH}-01T00:10:00+08:00"}})
    # manifest 里的哈希同步改掉，避免把哈希问题混进来
    manifest = json.loads((root / "data/holdout/sealed/manifest.json").read_text(encoding="utf-8"))
    manifest["entries"][0]["sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    _dump(root / "data/holdout/sealed/manifest.json", manifest)

    checks = run_checks(root, today=TODAY, now=NOW)
    by_id = {c.id: c for c in checks}
    assert by_id["holdout_verdict_fields"].status == PASS      # pass + 空死因是合法组合
    assert by_id["holdout_monthly_report"].status == MISSING   # 报告仍写「不通过」
    assert "相反" in by_id["holdout_monthly_report"].missing


def test_fail_without_death_cause_is_missing(tmp_path):
    root = build_repo(tmp_path)
    result_path = root / f"data/holdout/sealed/result_{MONTH}.json"
    _dump(result_path, {"month": MONTH, "verdict": "fail", "death_cause": "",
                        "meta": {"evaluated_at": f"{MONTH}-01T00:10:00+08:00"}})
    manifest = json.loads((root / "data/holdout/sealed/manifest.json").read_text(encoding="utf-8"))
    manifest["entries"][0]["sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    _dump(root / "data/holdout/sealed/manifest.json", manifest)
    statuses = status_map(root)
    assert statuses["holdout_verdict_fields"] == MISSING


def test_backfill_only_records_are_not_forward(tmp_path):
    root = build_repo(tmp_path)
    _dump(root / "data/reports/forward_ledger/daily_snapshots.json", {
        "version": 1,
        "records": [
            _rec("2026-01-05", backfill=1),
            _rec("2026-12-04", backfill=0, predicted="2026-12-05T09:00:00+08:00"),
        ],
    })
    checks = run_checks(root, today=TODAY, now=NOW)
    by_id = {c.id: c for c in checks}
    assert by_id["forward_record_schema"].status == PASS
    assert by_id["forward_real_records"].status == MISSING
    assert "forward=0" in by_id["forward_real_records"].evidence
    assert by_id["forward_six_month_span"].status == MISSING


def test_short_span_is_missing(tmp_path):
    root = build_repo(tmp_path)
    _dump(root / "data/reports/forward_ledger/daily_snapshots.json", {
        "version": 1,
        "records": [_rec("2026-11-02"), _rec("2026-11-11")],  # 9 天
    })
    checks = run_checks(root, today=TODAY, now=NOW)
    by_id = {c.id: c for c in checks}
    assert by_id["forward_real_records"].status == PASS
    assert by_id["forward_six_month_span"].status == MISSING
    assert "9 天" in by_id["forward_six_month_span"].missing


def test_engineering_fields_missing(tmp_path):
    root = build_repo(tmp_path)
    (root / ".pytest_cache/v/cache/nodeids").unlink()
    (root / "data/logs/system_health.json").unlink()
    run = root / "data/reports/qwen_tuning/self_train/run_20261201_0000/reports"
    (run / "round_3.md").write_text("ok", encoding="utf-8")
    (run / "round_2.md").unlink()  # 1、3 在，缺 2：完整率 2/3
    statuses = status_map(root)
    assert statuses["tests_collectable"] == MISSING
    assert statuses["tests_pass_count"] == MISSING
    assert statuses["service_alive"] == MISSING
    assert statuses["reports_completeness"] == PASS  # 缺号可算
    checks = run_checks(root, today=TODAY, now=NOW)
    by_id = {c.id: c for c in checks}
    assert "缺号 1" in by_id["reports_completeness"].evidence
    assert "66.7%" in by_id["reports_completeness"].evidence


def test_cadence_not_first_is_unknown(tmp_path):
    root = build_repo(tmp_path)
    result_path = root / f"data/holdout/sealed/result_{MONTH}.json"
    _dump(result_path, {"month": MONTH, "verdict": "fail", "death_cause": DEATH,
                        "meta": {"evaluated_at": f"{MONTH}-05T23:53:30+08:00"}})
    manifest = json.loads((root / "data/holdout/sealed/manifest.json").read_text(encoding="utf-8"))
    manifest["entries"][0]["sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    _dump(root / "data/holdout/sealed/manifest.json", manifest)
    statuses = status_map(root)
    assert statuses["holdout_month_cadence"] == UNKNOWN
    assert MISSING not in statuses.values()


def test_main_exit_codes(tmp_path, capsys):
    root = build_repo(tmp_path)
    assert main(["--root", str(root), "--now", NOW.isoformat(), "--json"]) == 0
    capsys.readouterr()

    (root / "data/reports/forward_ledger/daily_snapshots.json").unlink()
    assert main(["--root", str(root), "--now", NOW.isoformat(), "--json"]) == 1
    capsys.readouterr()

    root2 = build_repo(tmp_path / "unknown")
    result_path = root2 / f"data/holdout/sealed/result_{MONTH}.json"
    _dump(result_path, {"month": MONTH, "verdict": "fail", "death_cause": DEATH,
                        "meta": {"evaluated_at": f"{MONTH}-05T23:53:30+08:00"}})
    manifest = json.loads((root2 / "data/holdout/sealed/manifest.json").read_text(encoding="utf-8"))
    manifest["entries"][0]["sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    _dump(root2 / "data/holdout/sealed/manifest.json", manifest)
    assert main(["--root", str(root2), "--now", NOW.isoformat(), "--json"]) == 2


def test_forward_rule_matches_pipeline():
    """本地判定与 pipeline.forward_ledger.forward_eligible 必须同结论（q-358 唯一口径）。"""
    fl = pytest.importorskip("pipeline.forward_ledger")
    assert tuple(fl.REQUIRED_FIELDS) == tuple(FORWARD_REQUIRED_FIELDS)
    samples = [
        _rec("2026-12-04"),
        _rec("2026-12-04", backfill=1),
        _rec("2026-12-04", predicted="2026-12-05T09:00:00+08:00"),
        _rec("2026-12-04", predicted="bad-timestamp"),
        {**_rec("2026-12-04"), "data_cutoff": {"archive_generated_at": "2026-12-05T00:00:00+08:00"}},
        {**_rec("2026-12-04"), "trade_date": "2026-12-04", "backfill": False},
    ]
    for rec in samples:
        assert bool(fl.forward_eligible(rec)) == _forward_eligible(rec), rec
