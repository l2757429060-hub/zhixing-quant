"""tests/test_ledger_backup_audit.py — 台账 .bak-* 备份卫生审计的口径（q-534 + q-571 sidecar）

验收要求 4 例（新增行 / 删除行 / 同 run_id 改哈希 / 空备份），外加：
    - 文件名时间与 mtime 不一致要标出来（实测两份备份都差 10~42 分钟）
    - 删掉的「误写行」要能被识别（archive_not_found / 空名单），并因此判 keep
    - 旧 schema 行哈希不自洽 = legacy_schema（预期），字段齐全却不一致 = mismatch（review）
    - 只读红线：跑完台账文件字节与 mtime 都不变
    - sidecar（q-571）：verified / hash_mismatch / records_mismatch / malformed / missing / 孤儿
      六种状态各有断言；哈希不符与孤儿必须把 rc 拉到 2，缺 sidecar 只计数不升级
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import ledger_backup_audit as F  # noqa: E402


def _rec(trade_date: str, run_id: str | None, chash: str, **kw) -> dict:
    rec = {
        "trade_date": trade_date,
        "run_id": run_id,
        "content_hash": chash,
        "record_type": "daily_forecast_snapshot",
        "predictions_status": "ok",
        "predictions": {"consensus": [{"code": "000001"}], "consensus_count": 1},
        "source_archive": "2026-12-04_215853_654238",
        "input_summary": {"valid_candidates": 1},
        "amv_timing": None,
        "factor_snapshot_version": "v1",
        "data_cutoff": {"data_as_of": trade_date},
        "model_fingerprint": {"fingerprint": "f"},
    }
    rec.update(kw)
    return rec


def _write(path: Path, recs: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": recs}, ensure_ascii=False), encoding="utf-8")
    return path


def _setup(tmp_path: Path, current: list[dict], backup: list[dict], name: str) -> tuple[Path, Path]:
    ledger = _write(tmp_path / F.LEDGER_NAME, current)
    bak = _write(tmp_path / name, backup)
    return ledger, bak


def _run(tmp_path: Path) -> dict:
    # scan_other=False：测试不扫整个仓库
    return F.run(tmp_path, tol_seconds=120, integrity=False, scan_other=False)


def test_added_rows_in_current(tmp_path):
    """现台账比备份多出来的行 = 备份之后新增。"""
    ledger, _ = _setup(
        tmp_path,
        [_rec("2026-12-04", "r1", "h1"), _rec("2026-12-07", "r2", "h2")],
        [_rec("2026-12-04", "r1", "h1")],
        "daily_snapshots.json.bak-20261205_202542",
    )
    result = _run(tmp_path)
    b = result["backups"][0]
    assert b["records"] == 1
    assert b["unchanged"] == 1 and b["added_in_current"] == 1
    assert b["removed_from_current"] == 0
    assert b["verdict"] == "archive"          # 没有独有行 → 可归档
    assert result["exit_code"] == 0
    assert F.file_sha(ledger)  # 台账可读


def test_removed_rows_force_keep(tmp_path):
    """备份里有、现台账没有的行 = 已删行，备份是唯一副本 → keep。"""
    _, bak = _setup(
        tmp_path,
        [_rec("2026-12-04", "r1", "h1")],
        [_rec("2026-12-04", "r1", "h1"), _rec("2026-12-05", "r9", "h9")],
        "daily_snapshots.json.bak-20261205_202542",
    )
    b = _run(tmp_path)["backups"][0]
    assert b["removed_from_current"] == 1
    assert b["verdict"] == "keep"
    assert any("独有行" in r for r in b["reasons"])


def test_same_run_id_changed_hash(tmp_path):
    """同 trade_date+run_id 但哈希变了 = 同一行被改过，需要人判是迁移还是改写。"""
    _setup(
        tmp_path,
        [_rec("2026-12-04", "r1", "h_new")],
        [_rec("2026-12-04", "r1", "h_old")],
        "daily_snapshots.json.bak-20261205_202542",
    )
    b = _run(tmp_path)["backups"][0]
    assert b["rewritten"] == 1
    assert b["added_in_current"] == 0 and b["removed_from_current"] == 0
    assert b["unchanged"] == 0
    assert b["verdict"] == "review"
    assert any("同 run_id" in r or "被改" in r for r in b["reasons"])


def test_empty_backup(tmp_path):
    """空备份不崩：0 行、全部算新增、可归档。"""
    _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")], [], "daily_snapshots.json.bak-20261206_0101")
    b = _run(tmp_path)["backups"][0]
    assert b["records"] == 0
    assert b["added_in_current"] == 1
    assert b["verdict"] == "archive"
    assert any("空备份" in r for r in b["reasons"])


def test_name_time_differs_from_mtime(tmp_path):
    """文件名时间写在 mtime 之后 42 分钟（实测 bak-20261205_202542 就是这个形态）。"""
    name = "daily_snapshots.json.bak-20261205_202542"
    ledger, bak = _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")], [_rec("2026-12-04", "r1", "h1")], name)
    anchor = datetime(2026, 12, 5, 19, 43, 18).timestamp()
    os.utime(bak, (anchor, anchor))
    b = _run(tmp_path)["backups"][0]
    assert b["name_time_state"] == "name_ahead"
    assert b["name_delta_seconds"] == 2544
    assert any("按 mtime" in r for r in b["reasons"])


def test_unanchored_name_goes_review(tmp_path):
    """名字里没有时间戳 → 无法核对新鲜度，归档前要人看一眼。"""
    _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")], [_rec("2026-12-04", "r1", "h1")],
           "daily_snapshots.json.bak-selfclean")
    b = _run(tmp_path)["backups"][0]
    assert b["name_time_state"] == "unanchored"
    assert b["verdict"] == "review"


def test_deleted_miswrite_row_is_evidence(tmp_path):
    """被删的是 archive_not_found / 空名单行 → 标成误写形态，且备份判 keep。"""
    miswrite = _rec("2026-12-07", "b9f6", "h_bad", predictions_status="archive_not_found",
                    predictions={"consensus": [], "consensus_count": 0}, source_archive=None)
    _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")], [_rec("2026-12-04", "r1", "h1"), miswrite],
           "daily_snapshots.json.bak-20261207_0708_selfclean")
    b = _run(tmp_path)["backups"][0]
    assert b["verdict"] == "keep"
    assert len(b["miswrites"]) == 1
    assert "archive_not_found" in b["miswrites"][0]["why"][0]


def test_hash_state_legacy_vs_mismatch():
    """缺哈希正文字段 → legacy_schema；字段齐全却不一致 → mismatch。"""
    tools = (lambda r: r, lambda body: "sha_now")
    legacy = _rec("2026-12-04", None, "h_old")
    for k in ("run_id", "factor_snapshot_version", "data_cutoff", "model_fingerprint"):
        legacy.pop(k, None)
    assert F.hash_state(legacy, tools) == "legacy_schema"
    assert F.hash_state(_rec("2026-12-04", "r1", "h_old"), tools) == "mismatch"
    assert F.hash_state(_rec("2026-12-04", "r1", "sha_now"), tools) == "ok"
    assert F.hash_state(_rec("2026-12-04", "r1", None), tools) == "no_hash"
    assert F.hash_state(_rec("2026-12-04", "r1", "h"), None) == "skipped"


def test_read_only_no_write(tmp_path):
    """跑完台账字节与 mtime 不变（只读红线），且不会凭空多出文件。"""
    ledger, bak = _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
                         [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (ledger, bak)}
    time.sleep(0.02)
    _run(tmp_path)
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (ledger, bak)}
    assert before == after
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before)


def _real_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar(bak: Path, sha: str | None = None, records: int | str | None = 1, text: str | None = None) -> Path:
    """按 ledger_backup.py 的格式写 ``<bak>.sha256``；sha/records 缺省取备份实际值。"""
    side = bak.with_name(bak.name + F.SIDECAR_SUFFIX)
    if text is not None:
        side.write_text(text, encoding="utf-8")
        return side
    body = f"sha256={sha or _real_sha(bak)}\n"
    if records is not None:
        body += f"records={records}\n"
    side.write_text(body, encoding="utf-8")
    return side


def test_sidecar_verified_and_not_a_backup(tmp_path):
    """新行为（q-571）：sidecar 不再"跳过"，而是核验后单列；它自己仍不算备份。

    实测（q-547）：不排除时演练目录审计 rc 从 0 变 2，噪声把真问题埋掉；
    但排除之后如果只写一句"已跳过"，就等于把唯一能离线自证的证据扔了。
    """
    ledger, bak = _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
                         [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    side = _sidecar(bak)
    result = _run(tmp_path)
    assert [b["name"] for b in result["backups"]] == [bak.name]   # 只审备份本身
    assert result["backups"][0]["sidecar"]["state"] == "verified"
    assert result["sidecars"]["counts"]["verified"] == 1
    assert result["sidecars"]["counts"]["orphan"] == 0
    assert result["exit_code"] == 0
    text = F.render_text(result)
    assert "sidecar：verified" in text
    assert side.name in text


def test_sidecar_hash_mismatch_goes_review(tmp_path):
    """备份写出后被改（字节变了，sidecar 还是旧哈希）→ review，证据本身不可信。"""
    _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
           [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    bak = tmp_path / "daily_snapshots.json.bak-20261205_202542"
    _sidecar(bak)
    bak.write_text(bak.read_text(encoding="utf-8").replace("h1", "h1_tampered"), encoding="utf-8")
    b = _run(tmp_path)["backups"][0]
    assert b["sidecar"]["state"] == "hash_mismatch"
    assert b["verdict"] == "review"
    assert any("sidecar 记录不符" in r for r in b["reasons"])
    assert _run(tmp_path)["exit_code"] == 2


def test_sidecar_records_mismatch_goes_review(tmp_path):
    """哈希对得上但 records 写错 → 记账问题，也要人看（否则行数就是假的）。"""
    _, bak = _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
                    [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    _sidecar(bak, records=99)
    b = _run(tmp_path)["backups"][0]
    assert b["sidecar"]["state"] == "records_mismatch"
    assert b["sidecar"]["recorded_records"] == 99 and b["sidecar"]["actual_records"] == 1
    assert b["verdict"] == "review"
    assert any("records=99" in r for r in b["reasons"])


def test_sidecar_malformed_goes_review(tmp_path):
    """截断/占位符哈希（实测 q-547 的 deadbeef）→ malformed，不能当"大致对上"。"""
    _, bak = _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
                    [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    _sidecar(bak, text="sha256=deadbeef\nrecords=1\n")
    result = _run(tmp_path)
    b = result["backups"][0]
    assert b["sidecar"]["state"] == "malformed"
    assert b["verdict"] == "review"
    assert result["exit_code"] == 2


def test_sidecar_missing_counted_but_not_escalated(tmp_path):
    """历史手工备份没有 sidecar：不判 review（否则每次 rc=2 变噪声），但必须写明不可自证。"""
    _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
           [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    result = _run(tmp_path)
    b = result["backups"][0]
    assert b["sidecar"]["state"] == "missing"
    assert b["verdict"] == "archive"
    assert result["sidecars"]["counts"]["missing"] == 1
    assert result["sidecars"]["missing"] == [b["name"]]
    assert result["exit_code"] == 0
    assert any("离线自证" in r for r in b["reasons"])
    assert "sidecar：missing" in F.render_text(result)


def test_orphan_sidecar_is_reported(tmp_path):
    """``.sha256`` 在、对应 ``.bak`` 不在 → 单列 + rc=2，不许静默。"""
    _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
           [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    ghost = "daily_snapshots.json.bak-20261207_0708_selfclean"
    sha = hashlib.sha256(b"gone").hexdigest()
    (tmp_path / (ghost + F.SIDECAR_SUFFIX)).write_text(f"sha256={sha}\nrecords=3\n", encoding="utf-8")
    result = _run(tmp_path)
    assert [b["name"] for b in result["backups"]] == ["daily_snapshots.json.bak-20261205_202542"]
    assert len(result["sidecars"]["orphan"]) == 1
    o = result["sidecars"]["orphan"][0]
    assert o["name"] == ghost + F.SIDECAR_SUFFIX and o["expected_bak"] == ghost
    assert o["recorded_sha256"] == sha and o["recorded_records"] == 3
    assert result["exit_code"] == 2
    assert "孤儿 sidecar" in F.render_text(result)


def test_sidecar_verifies_even_if_backup_json_broken(tmp_path):
    """备份 JSON 坏掉（差集做不了）时哈希这一层仍然要判——别因解析失败丢掉 sidecar 证据。"""
    ledger, bak = _setup(tmp_path, [_rec("2026-12-04", "r1", "h1")],
                         [_rec("2026-12-04", "r1", "h1")], "daily_snapshots.json.bak-20261205_202542")
    _sidecar(bak)
    bak.write_text("{not json", encoding="utf-8")
    _sidecar(bak, sha=_real_sha(bak))
    b = _run(tmp_path)["backups"][0]
    assert b["error"].startswith("unreadable")
    assert b["sidecar"]["state"] == "verified"
    assert b["verdict"] == "review"  # 结构不可用仍然 review，但原因不是 sidecar
    assert not any("sidecar 记录不符" in r for r in b["reasons"])


