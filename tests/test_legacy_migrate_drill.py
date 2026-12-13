"""tests/test_legacy_migrate_drill.py — migrate_legacy 副本演练（q-786）。

守 accept 的五件事，逐条落到单测：
1. 两条记录 backfill 保持 1/0；
2. 旧行 predicted_at←captured_at / run_id←source_archive / 指纹标 legacy；
3. 迁后 _record_problems 全 None；
4. 迁移前后 consensus 逐位相同；
5. 原台账（及旧行来源）bytes/mtime 全程不变。
另加：幂等 no-op、无迁移前备份时 rc=3、负例（缺 source_archive 的旧行必须判 FAIL）、
哈希确定性、--json 输出可解析。

夹具都造在 tmp_path，真实台账只在一条只读用例里被读。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

drill_mod = importlib.util.spec_from_file_location(
    "legacy_migrate_drill_under_test", ROOT / "scripts" / "legacy_migrate_drill.py"
)
drill = importlib.util.module_from_spec(drill_mod)
sys.modules["legacy_migrate_drill_under_test"] = drill
drill_mod.loader.exec_module(drill)

from pipeline import forward_ledger as fl  # noqa: E402

LEDGER_REL = Path("reports") / "forward_ledger" / "daily_snapshots.json"


# ---------------------------------------------------------------- 夹具

def _seal(record: dict) -> dict:
    record["content_hash"] = fl._content_hash(fl._hash_body(record))
    return record


def _legacy_row(*, day: str = "2026-12-04", captured_at: str = "2026-12-05T19:43:18+08:00",
                backfill=True, archive: str = "2026-12-04_215853_654238",
                ranking: str | None = "consensus-v2-tiebreak",
                codes: tuple[str, ...] = ("000001",), with_archive: bool = True) -> dict:
    """旧格式行：只有 captured_at / source_archive，没有新 schema 必备字段。"""
    row = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": day,
        "captured_at": captured_at,
        "backfill": backfill,
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": 38, "signal_date": day},
        "predictions": {
            "consensus": [
                {
                    "rank": i + 1,
                    "code": code,
                    "name": f"票{code}",
                    "composite_score": 8.68 - i,
                    "strategies": ["BrickChartStrategy"],
                    "macd_status": "dif_positive",
                    "strongest_signal": "brick_xg",
                    "industry": "深市主板",
                    "resonance": "single",
                }
                for i, code in enumerate(codes)
            ],
            "matched": [],
            "consensus_count": len(codes),
            "matched_count": 0,
        },
        "disclaimer": "paper only",
    }
    if ranking is not None:
        row["input_summary"]["ranking_version"] = ranking
    if with_archive:
        row["source_archive"] = archive
    return row


def _valid_row(*, day: str = "2026-12-04", predicted_at: str = "2026-12-05T21:53:20+08:00",
               backfill: int = 0, archive: str = "2026-12-04_215853_654238",
               codes: tuple[str, ...] = ("000001",)) -> dict:
    return _seal({
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": day,
        "predicted_at": predicted_at,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "fp-real", "ranking_version": "consensus-v2-tiebreak"},
        "run_id": "run-real",
        "backfill": backfill,
        "source_archive": archive,
        "data_cutoff": {"signal_date": day, "archive_generated_at": predicted_at,
                        "data_as_of": day},
        "input_summary": {"valid_candidates": 38},
        "predictions": {"consensus": [{"rank": 1, "code": c} for c in codes],
                        "consensus_count": len(codes)},
    })


def _write_ledger(directory: Path, rows: list[dict], name: str = "daily_snapshots.json") -> Path:
    path = directory / LEDGER_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return path


def _run(ledger: Path, legacy: Path | None, tmp_path: Path, **kw) -> dict:
    return drill.drill(ledger=ledger, legacy_source=legacy,
                       workdir=tmp_path / "work", keep=True, **kw)


def _check(report: dict, prefix: str) -> dict:
    for item in report["checks"]:
        if item["check"].startswith(prefix):
            return item
    raise AssertionError(f"找不到检查项 {prefix}: {[c['check'] for c in report['checks']]}")


# ---------------------------------------------------------------- 用例

def test_real_repo_drill_passes_and_leaves_ledger_untouched(tmp_path):
    """现网台账 + 真实迁移前备份：三相位全过，原文件 bytes/mtime 不变。"""
    ledger = ROOT / "data" / LEDGER_REL
    if not ledger.exists():
        import pytest
        pytest.skip(f"现网台账不存在: {ledger}")
    before = (drill._sha256(ledger), ledger.stat().st_mtime_ns)
    report = _run(ledger, None, tmp_path)
    assert report["rc"] == drill.RC_PASS, [c for c in report["checks"] if not c["ok"]]
    assert all(c["ok"] for c in report["checks"])
    assert "P1.9" in "".join(c["check"] for c in report["checks"])
    assert (drill._sha256(ledger), ledger.stat().st_mtime_ns) == before


def test_idempotent_noop_on_valid_ledger(tmp_path):
    """有效台账副本上迁移是 no-op：不生成备份、字节不变。"""
    live = _write_ledger(tmp_path / "live", [_valid_row(), _valid_row(predicted_at="2026-12-04T22:30:00+08:00")])
    legacy = _write_ledger(tmp_path / "legacy", [_legacy_row()], name="seed.json")
    # find_legacy_sources 只认 .bak-<ts> 命名，显式指定来源
    report = _run(live, legacy, tmp_path)
    assert report["rc"] == drill.RC_PASS
    p0 = report["phases"]["P0"]
    assert p0["summary"]["migrated"] == 0
    assert p0["summary"]["backup"] is None
    assert _check(report, "P0.3")["ok"]


def test_legacy_mapping_backfill_true_and_false(tmp_path):
    """旧行 backfill=True→1、False→0，都不翻；映射与 legacy 指纹如实。"""
    legacy = _write_ledger(tmp_path / "legacy", [
        _legacy_row(backfill=True, archive="arch-keep"),
        _legacy_row(backfill=False, archive="arch-zero", day="2026-12-03"),
    ], name="seed.json")
    live = _write_ledger(tmp_path / "live", [_valid_row()])
    report = _run(live, legacy, tmp_path)
    assert report["rc"] == drill.RC_PASS, [c for c in report["checks"] if not c["ok"]]

    rows = json.loads((tmp_path / "work" / "p1" / LEDGER_REL).read_text(encoding="utf-8"))["records"]
    assert [r["backfill"] for r in rows] == [1, 0]
    assert rows[0]["run_id"] == "arch-keep"
    assert rows[0]["model_fingerprint"] == {"fingerprint": "legacy-arch-keep", "legacy": True,
                                            "ranking_version": "consensus-v2-tiebreak"}
    assert "artifacts" not in rows[0]["model_fingerprint"]
    assert rows[1]["backfill"] == 0 and rows[1]["run_id"] == "arch-zero"
    assert all(fl._record_problems(r) is None for r in rows)


def test_consensus_preserved_field_by_field(tmp_path):
    """迁移不改名单：多只票、全字段逐位相同。"""
    codes = ("000001", "000002", "600519")
    legacy = _write_ledger(tmp_path / "legacy", [_legacy_row(codes=codes)], name="seed.json")
    live = _write_ledger(tmp_path / "live", [_valid_row()])
    report = _run(live, legacy, tmp_path)
    assert report["rc"] == drill.RC_PASS

    src = json.loads((tmp_path / "legacy" / LEDGER_REL).read_text(encoding="utf-8"))["records"][0]
    dst = json.loads((tmp_path / "work" / "p1" / LEDGER_REL).read_text(encoding="utf-8"))["records"][0]
    assert dst["predictions"]["consensus"] == src["predictions"]["consensus"]
    assert dst["predictions"]["matched"] == src["predictions"]["matched"]
    assert dst["input_summary"]["valid_candidates"] == 38


def test_mixed_ledger_keeps_both_backfill_flags(tmp_path):
    """旧行+有效行同台账：migrated=1/already_ok=1，两条 backfill 1/0 同时在位，有效行不动。"""
    legacy = _write_ledger(tmp_path / "legacy", [_legacy_row(backfill=True)], name="seed.json")
    valid = _valid_row(backfill=0)
    live = _write_ledger(tmp_path / "live", [valid])
    report = _run(live, legacy, tmp_path)
    assert report["rc"] == drill.RC_PASS
    p2 = report["phases"]["P2"]
    assert p2["summary"]["migrated"] == 1 and p2["summary"]["already_ok"] == 1
    rows = json.loads((tmp_path / "work" / "p2" / LEDGER_REL).read_text(encoding="utf-8"))["records"]
    assert len(rows) == 2
    assert [r["backfill"] for r in rows] == [1, 0]
    assert rows[1] == valid


def test_cannot_run_without_legacy_source(tmp_path):
    """没有含旧格式行的 .bak-* → rc=3，且不写任何文件。"""
    live = _write_ledger(tmp_path / "live", [_valid_row()])
    (live.parent / "daily_snapshots.json.bak-20261207_070000").write_text(
        json.dumps({"version": 1, "records": [_valid_row()]}, ensure_ascii=False), encoding="utf-8")
    report = drill.drill(ledger=live, legacy_source=None,
                         workdir=tmp_path / "work", keep=True)
    assert report["rc"] == drill.RC_CANNOT_RUN
    assert "没有含旧格式行" in report["error"]
    assert report["checks"] == []


def test_negative_legacy_without_archive_fails_loudly(tmp_path):
    """缺 source_archive 的旧行必须判 FAIL（不许把 run_id=None 的坏结果盖成 PASS）。"""
    legacy = _write_ledger(tmp_path / "legacy", [_legacy_row(with_archive=False)], name="seed.json")
    live = _write_ledger(tmp_path / "live", [_valid_row()])
    report = _run(live, legacy, tmp_path)
    assert report["rc"] == drill.RC_FAIL
    bad = [c["check"] for c in report["checks"] if not c["ok"]]
    assert any(n.startswith("P1.0.3") for n in bad), bad
    assert any(n.startswith("P1.0.6") for n in bad), bad


def test_hash_is_deterministic(tmp_path):
    """同一旧行两次迁移 content_hash 相同（重放可复现）。"""
    row = _legacy_row()
    first = fl.migrate_legacy(row)
    second = fl.migrate_legacy(row)
    assert first == second
    assert first["content_hash"] == fl._content_hash(fl._hash_body(first))


def test_backup_name_and_bytes_match_input(tmp_path):
    """P1 备份名合规、字节与迁移前输入一致（回滚全靠它）。"""
    legacy = _write_ledger(tmp_path / "legacy", [_legacy_row()], name="seed.json")
    live = _write_ledger(tmp_path / "live", [_valid_row()])
    report = _run(live, legacy, tmp_path)
    assert report["rc"] == drill.RC_PASS
    backup = Path(report["phases"]["P1"]["summary"]["backup"])
    assert backup.exists()
    assert drill.BACKUP_RE.search(backup.name)
    assert backup.read_bytes() == legacy.read_bytes()
    assert _check(report, "P1.3")["ok"] and _check(report, "P1.4")["ok"]


def test_json_output_is_parseable(tmp_path, capsys):
    """--json 输出可解析，rc 与 report 一致。"""
    live = _write_ledger(tmp_path / "live", [_valid_row()])
    legacy = _write_ledger(tmp_path / "legacy", [_legacy_row()], name="seed.json")
    rc = drill.main([
        "--ledger", str(live), "--legacy-source", str(legacy),
        "--workdir", str(tmp_path / "work"), "--keep", "--json",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc == drill.RC_PASS and payload["rc"] == drill.RC_PASS
    assert payload["legacy_records"] == 1 and payload["live_records"] == 1
    assert all(c["ok"] for c in payload["checks"])
