"""tests/test_check_ledger_sidecar.py — 台账备份写时自证存活性日检（q-602）

必须覆盖（accept 五条 + 边界）：目录不存在 rc=2 / sidecar 为 0 rc=1 且文案 / 哈希一致 rc=0 /
哈希不符 rc=1 / 孤儿 sidecar 单独计数；另加：malformed、records 记账错不改 rc、
最新备份按 mtime 而不是名字选、有 verified 但最新版没证书时的提示、JSON health 片段与退出码。

全部写 tmp_path，不碰真实 data/reports/forward_ledger。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("check_ledger_sidecar_under_test",
                                              ROOT / "ops" / "check_ledger_sidecar.py")
cls = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cls)


def ledger_bytes(n: int = 2) -> bytes:
    return json.dumps({"version": 1, "records": [{"trade_date": f"2026-12-0{i + 1}"}
                                                  for i in range(n)]}, ensure_ascii=False).encode("utf-8")


def make_bak(tmp_path: Path, name: str, data: bytes, mtime_s: int = 1_780_000_000) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    os.utime(p, ns=(mtime_s * 10**9, mtime_s * 10**9))
    return p


def make_sidecar(tmp_path: Path, bak: Path, sha: str | None = None, records: int | None = None,
                 mtime_s: int = 1_780_000_100) -> Path:
    sha = sha if sha is not None else hashlib.sha256(bak.read_bytes()).hexdigest()
    lines = [f"sha256={sha}"]
    if records is not None:
        lines.append(f"records={records}")
    p = tmp_path / (bak.name + cls.SIDECAR_SUFFIX)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.utime(p, ns=(mtime_s * 10**9, mtime_s * 10**9))
    return p


def test_missing_dir_is_rc2(tmp_path):
    missing = tmp_path / "nope"
    r = cls.review(missing)
    assert r["status"] == "no_dir" and r["rc"] == cls.RC_NO_DIR
    assert cls.main(["--ledger-dir", str(missing)]) == 2


def test_zero_sidecar_is_rc1_with_required_text(tmp_path):
    """现实形态：2 份手工备份、0 个 sidecar → 必须红，且文案写死。"""
    make_bak(tmp_path, "daily_snapshots.json.bak-20261205_202542", ledger_bytes(1))
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_0708_selfclean", ledger_bytes(3))
    r = cls.review(tmp_path)
    assert r["status"] == "no_sidecar" and r["count"] == 0 and r["rc"] == 1
    assert r["missing_text"] == cls.MISSING_TEXT
    assert cls.MISSING_TEXT in cls.render(r)
    assert len(r["uncovered_baks"]) == 2
    assert cls.main(["--ledger-dir", str(tmp_path)]) == 1


def test_verified_sidecar_is_rc0(tmp_path):
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2))
    make_sidecar(tmp_path, bak, records=2)
    r = cls.review(tmp_path)
    assert r["count"] == 1 and r["rc"] == 0 and r["status"] == "ok"
    assert r["sidecars"][0]["state"] == "verified"
    assert r["latest_bak"]["verified"] is True
    assert "verified" in cls.render(r)


def test_hash_mismatch_is_rc1(tmp_path):
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2))
    make_sidecar(tmp_path, bak, sha="0" * 64)
    r = cls.review(tmp_path)
    assert r["hash_mismatch"] == 1 and r["rc"] == 1
    assert r["sidecars"][0]["state"] == "hash_mismatch"


def test_orphan_sidecar_counted_and_rc1(tmp_path):
    keep = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2))
    make_sidecar(tmp_path, keep, records=2)
    (tmp_path / ("daily_snapshots.json.bak-20261205_202542" + cls.SIDECAR_SUFFIX)).write_text(
        "sha256=" + "a" * 64 + "\n", encoding="utf-8")
    r = cls.review(tmp_path)
    assert len(r["orphans"]) == 1 and r["orphans"][0].endswith(".bak-20261205_202542.sha256")
    assert r["count"] == 2 and r["paired"] == 1 and len(r["sidecars"]) == 1  # 孤儿不进已核验列表
    assert r["rc"] == 1 and "孤儿 sidecar 1" in cls.render(r)


def test_malformed_sidecar_is_rc1(tmp_path):
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2))
    make_sidecar(tmp_path, bak, sha="deadbeef")
    r = cls.review(tmp_path)
    assert r["malformed"] == 1 and r["rc"] == 1
    assert r["sidecars"][0]["state"] == "malformed"
    assert "64 位" in r["sidecars"][0]["error"]


def test_records_mismatch_keeps_rc0_but_warns(tmp_path):
    """hash 是自证主键：哈希对上就 rc=0；records 记账错只记 warn，不否定字节一致。"""
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2))
    make_sidecar(tmp_path, bak, records=5)
    r = cls.review(tmp_path)
    assert r["records_mismatch"] == 1 and r["rc"] == 0
    assert r["sidecars"][0]["state"] == "records_mismatch"
    assert "records 记账 5 vs 实际 2" in cls.render(r)


def test_uncovered_bak_with_verified_one_is_rc0_but_notes_latest(tmp_path):
    """部分覆盖：至少一份可自证 → 不红；但最新那份没证书必须在 why 里写明。"""
    old = make_bak(tmp_path, "daily_snapshots.json.bak-20261205_202542", ledger_bytes(1), mtime_s=1_780_000_000)
    make_sidecar(tmp_path, old, records=1)
    new = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(3), mtime_s=1_780_100_000)
    r = cls.review(tmp_path)
    assert r["rc"] == 0
    assert r["uncovered_baks"] == [new.name]
    assert r["latest_bak"]["has_sidecar"] is False and r["latest_bak"]["verified"] is False
    assert "最新备份" in r["why"] and "无 sidecar" in r["why"]


def test_latest_bak_selected_by_mtime_not_name(tmp_path):
    """历史手工备份名字不可信：名字晚、mtime 早的那份不能当选「最新」。"""
    name_late = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_150000", ledger_bytes(1), mtime_s=1_780_000_000)
    name_early = make_bak(tmp_path, "daily_snapshots.json.bak-20261205_202542", ledger_bytes(2), mtime_s=1_780_100_000)
    r = cls.review(tmp_path)
    assert r["latest_bak"]["name"] == name_early.name
    assert list(r["latest_bak"]) and name_late.name in r["uncovered_baks"]


def test_sidecar_older_than_bak_is_flagged(tmp_path):
    """sidecar mtime 才是真写出时刻；比备份版本时间还早 → 可疑（不改 rc）。"""
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2), mtime_s=1_780_000_000)
    make_sidecar(tmp_path, bak, records=2, mtime_s=1_779_999_000)
    r = cls.review(tmp_path)
    assert r["rc"] == 0 and r["sidecars"][0]["state"] == "verified"
    assert any("比备份版本时间早" in w for w in r["sidecars"][0]["warn"])


def test_json_has_health_fragment(tmp_path, capsys):
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_090000", ledger_bytes(2))
    make_sidecar(tmp_path, bak, records=2)
    assert cls.main(["--ledger-dir", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    frag = payload["health"]["ledger_sidecar"]
    assert frag["rc"] == 0 and frag["warn"] is False and frag["count"] == 1
    assert frag["latest_bak_verified"] is True
