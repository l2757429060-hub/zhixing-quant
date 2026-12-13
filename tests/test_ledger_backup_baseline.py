"""tests/test_ledger_backup_baseline.py — 台账备份基线哈希清单的口径（q-581）

验收要求 4 例（首次生成 / 重复跑无新增 / bak 被改 drift=true / 目录无 bak rc=2），外加：
    - sidecar ``.sha256`` 不是备份，不能被当成条目（同前缀通配很容易误捞）
    - 同 sha、只 mtime 变 → 不追加（内容没变），但 run 记录里要计数
    - 基线里有、目录里没了 → vanished + rc=2（备份消失要有人答）
    - 只读红线：跑完备份字节与 mtime 都不变
    - 清单路径落进台账目录 → 拒绝写出 rc=2，一个字节都不写
    - 清单坏掉 → 不覆盖（那是证据），rc=2
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import ledger_backup_baseline as B  # noqa: E402


def _write_bak(path: Path, recs: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": recs}, ensure_ascii=False), encoding="utf-8")
    return path


def _rec(trade_date: str, run_id: str) -> dict:
    return {"trade_date": trade_date, "run_id": run_id, "content_hash": run_id}


def _load(manifest: Path) -> dict:
    return json.loads(manifest.read_text(encoding="utf-8"))


@pytest.fixture()
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    manifest = tmp_path / "reports" / "baseline.json"
    return ledger, manifest


def test_first_run_creates_manifest(dirs):
    ledger, manifest = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-20261205_202542",
               [_rec("2026-12-04", "r1")])
    _write_bak(ledger / "daily_snapshots.json.bak-20261207_0708_selfclean",
               [_rec("2026-12-04", "r1"), _rec("2026-12-05", "r2")])

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 0
    assert result["status"] == "created"
    assert result["appended"] == 2 and result["scanned"] == 2
    m = _load(manifest)
    assert m["schema"] == B.SCHEMA
    assert "采样基线不等于写时认证" in m["disclaimer"]
    assert len(m["entries"]) == 2
    by_name = {e["name"]: e for e in m["entries"]}
    assert by_name["daily_snapshots.json.bak-20261205_202542"]["records"] == 1
    assert by_name["daily_snapshots.json.bak-20261207_0708_selfclean"]["records"] == 2
    for e in m["entries"]:
        assert len(e["sha256"]) == 64
        assert e["size"] > 0 and e["mtime"] and e["sampled_at"]
        assert e["drift"] is False


def test_rerun_is_noop_and_byte_identical(dirs):
    ledger, manifest = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    assert B.run(ledger, manifest)["status"] == "created"
    first_bytes = manifest.read_bytes()
    first_mtime = manifest.stat().st_mtime_ns

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 0
    assert result["status"] == "unchanged"
    assert result["appended"] == 0 and result["wrote"] is False
    assert manifest.read_bytes() == first_bytes
    assert manifest.stat().st_mtime_ns == first_mtime


def test_changed_bytes_appends_drift_entry(dirs):
    ledger, manifest = dirs
    bak = _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    B.run(ledger, manifest)
    old_sha = _load(manifest)["entries"][0]["sha256"]

    _write_bak(bak, [_rec("2026-12-04", "r1"), _rec("2026-12-05", "r2")])
    result = B.run(ledger, manifest)

    assert result["exit_code"] == 0
    assert result["status"] == "appended"
    assert result["appended"] == 1 and result["unchanged"] == 0
    assert result["drift"] and "daily_snapshots.json.bak-x" in result["drift"][0]
    entries = _load(manifest)["entries"]
    assert len(entries) == 2
    newest = entries[-1]
    assert newest["drift"] is True
    assert newest["prev_sha256"] == old_sha
    assert newest["records"] == 2
    # 历史条目不许被回改：第一条仍是原来的 sha、drift=False
    assert entries[0]["sha256"] == old_sha and entries[0]["drift"] is False


def test_no_backups_returns_2_and_writes_nothing(dirs):
    ledger, manifest = dirs
    result = B.run(ledger, manifest)
    assert result["exit_code"] == 2
    assert result["status"] == "no_backups"
    assert not manifest.exists()


def test_sidecar_is_not_a_backup(dirs):
    ledger, manifest = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    (ledger / "daily_snapshots.json.bak-x.sha256").write_text(
        "sha256=" + "a" * 64 + "\nrecords=1\n", encoding="utf-8")

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 0 and result["scanned"] == 1
    names = [e["name"] for e in _load(manifest)["entries"]]
    assert names == ["daily_snapshots.json.bak-x"]


def test_unreadable_records_keeps_byte_fingerprint(dirs):
    ledger, manifest = dirs
    (ledger / "daily_snapshots.json.bak-broken").write_text("{not json", encoding="utf-8")

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 0 and result["scanned"] == 1
    e = _load(manifest)["entries"][0]
    assert e["records"] is None and e["records_state"] == "not_json"
    assert len(e["sha256"]) == 64


def test_read_only_backup_bytes_and_mtime(dirs):
    ledger, manifest = dirs
    bak = _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    before = (bak.read_bytes(), bak.stat().st_mtime_ns)

    B.run(ledger, manifest)

    assert (bak.read_bytes(), bak.stat().st_mtime_ns) == before


def test_mtime_only_change_does_not_append(dirs):
    ledger, manifest = dirs
    bak = _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    B.run(ledger, manifest)
    os.utime(bak, (time.time() + 3600, time.time() + 3600))

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 0 and result["status"] == "unchanged"
    assert result["appended"] == 0
    assert result["mtime_only"] == ["daily_snapshots.json.bak-x"]
    assert len(_load(manifest)["entries"]) == 1


def test_vanished_backup_flags_review(dirs):
    ledger, manifest = dirs
    bak = _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    B.run(ledger, manifest)
    bak.unlink()

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 2
    assert result["status"] == "vanished"
    assert result["vanished"] == ["daily_snapshots.json.bak-x"]
    m = _load(manifest)
    assert len(m["entries"]) == 1  # 没有追加，只是记了这次消失
    assert m["runs"][-1]["vanished"] == ["daily_snapshots.json.bak-x"]


def test_manifest_inside_ledger_dir_is_refused(dirs):
    ledger, _ = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    bad = ledger / "baseline.json"

    result = B.run(ledger, bad)

    assert result["exit_code"] == 2 and result["status"] == "refused"
    assert not bad.exists()
    # 也不算"写进了台账目录"
    assert [p.name for p in ledger.iterdir()] == ["daily_snapshots.json.bak-x"]


def test_broken_manifest_is_not_overwritten(dirs):
    ledger, manifest = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    manifest.parent.mkdir(parents=True)
    manifest.write_text("[oops", encoding="utf-8")

    result = B.run(ledger, manifest)

    assert result["exit_code"] == 2 and result["status"] == "manifest_broken"
    assert manifest.read_text(encoding="utf-8") == "[oops"


def test_dry_run_reports_without_writing(dirs):
    ledger, manifest = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])

    result = B.run(ledger, manifest, dry_run=True)

    assert result["exit_code"] == 0 and result["appended"] == 1
    assert result["wrote"] is False and result["dry_run"] is True
    assert not manifest.exists()


def test_render_text_mentions_counters(dirs):
    ledger, manifest = dirs
    _write_bak(ledger / "daily_snapshots.json.bak-x", [_rec("2026-12-04", "r1")])
    text = B.render_text(B.run(ledger, manifest))
    assert "台账备份基线采样" in text and "退出码 0" in text
