"""``ops/data_guard.py`` 单测：临时目录造真实样本，不 mock 文件系统。

覆盖：分层判定 / 哈希漂移被抓 / 未归档不可再生计 UNBACKED / 退出码 /
sampled 标记 / 空目录不入清单 / archive 产物可解开 / manifest 字段完整性 /
source_missing 标记 / backup_ref 登记。
"""
from __future__ import annotations

import json
import os
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))

import data_guard as g  # noqa: E402


def _make_file(root: Path, rel: str, content: bytes = b"hello\n") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


@pytest.fixture()
def fake_repo(tmp_path: Path):
    """造一个最小仓库骨架：data/ 下各层样本。"""
    data = tmp_path / "data"
    _make_file(data, "decisions/ledger.jsonl", b'{"tick": 1}\n')
    _make_file(data, "logs/journal.jsonl", b"audit line\n")
    _make_file(data, "probe/drill_x/evidence.txt", b"probe\n")
    _make_file(data, "60/600000.csv", b"date,close\n2026-12-07,10\n")
    _make_file(data, "models/w.bin", b"model-weight" * 100)
    (data / "empty_dir").mkdir(parents=True)
    manifest = tmp_path / "ops" / "data_manifest.json"
    g.scan(root=tmp_path, manifest_path=manifest)
    return tmp_path, manifest


def _entry(manifest: Path, rel: str) -> dict:
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    for e in docs["entries"]:
        if e["path"] == rel:
            return e
    raise AssertionError(f"清单中缺少 {rel}")


def test_tier_classification_correct(fake_repo):
    """例 1：分层判定正确 —— decisions=L0，logs/probe=L1，行情 CSV=L2，模型=L3。"""
    _, manifest = fake_repo
    assert _entry(manifest, "data/decisions/ledger.jsonl")["tier"] == "L0"
    assert _entry(manifest, "data/logs/journal.jsonl")["tier"] == "L1"
    assert _entry(manifest, "data/probe/drill_x/evidence.txt")["tier"] == "L1"
    assert _entry(manifest, "data/60/600000.csv")["tier"] == "L2"
    assert _entry(manifest, "data/models/w.bin")["tier"] == "L3"


def test_sha256_drift_is_caught(fake_repo):
    """例 2：文件内容被改，verify 必须抓到哈希漂移，状态 DRIFT、rc=1。"""
    root, manifest = fake_repo
    target = root / "data" / "models" / "w.bin"
    target.write_bytes(b"z" * 1200)  # 等长篡改，只触发哈希漂移
    result = g.verify(root=root, manifest_path=manifest)
    assert result["status"] == "DRIFT"
    assert result["rc"] == 1
    assert any("w.bin" in p for p in result["hash_drift"])


def test_unbacked_irreplaceable_is_unbacked(fake_repo):
    """例 3：irreplaceable=true 且 backup_ref=null → 计 UNBACKED，rc=2。"""
    root, manifest = fake_repo
    result = g.verify(root=root, manifest_path=manifest)
    assert result["status"] == "UNBACKED"
    assert result["rc"] == 2
    assert any("w.bin" in p for p in result["unbacked"])
    # L2 可再生条目 backup_ref=null 是正确状态，不算失败项。
    l2 = _entry(manifest, "data/60/600000.csv")
    assert l2["irreplaceable"] is False
    assert l2["backup_ref"] is None


def test_verify_ok_exit_code_zero(fake_repo):
    """例 4：不可再生条目全部登记归档后，verify 为 DATA OK、rc=0。"""
    root, manifest = fake_repo
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    for e in docs["entries"]:
        if e["irreplaceable"]:
            g.register_backup(manifest, e["path"], "baidu://A股量化备份/x",
                              verified=True)
    result = g.verify(root=root, manifest_path=manifest)
    assert result["status"] == "DATA OK"
    assert result["rc"] == 0


def test_sampled_hash_flag_for_large_l2(tmp_path):
    """例 5：L2 大件标 hash_mode=sampled（把采样阈值调到 1 字节，不改文件系统）。"""
    data = tmp_path / "data"
    _make_file(data, "60/big.csv", b"x" * 10)
    manifest = tmp_path / "ops" / "data_manifest.json"
    original = g.SAMPLE_LIMIT_BYTES
    g.SAMPLE_LIMIT_BYTES = 1
    try:
        g.scan(root=tmp_path, manifest_path=manifest)
    finally:
        g.SAMPLE_LIMIT_BYTES = original
    entry = _entry(manifest, "data/60/big.csv")
    assert entry["hash_mode"] == "sampled"
    assert entry["size"] == 10


def test_empty_dir_not_listed(fake_repo):
    """例 6：空目录不进清单。"""
    _, manifest = fake_repo
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    assert all("empty_dir" not in e["path"] for e in docs["entries"])


def test_archive_tar_gz_exists_and_extractable(fake_repo):
    """例 7：archive 产出的 tar.gz 存在且可解开，成员与 L1 条目一致。"""
    root, manifest = fake_repo
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    tar_path = g.archive_l1(docs, root)
    assert tar_path.exists()
    with tarfile.open(tar_path, "r:gz") as tar:
        names = tar.getnames()
    assert "data/logs/journal.jsonl" in names
    assert "data/probe/drill_x/evidence.txt" in names


def test_manifest_fields_complete(fake_repo):
    """例 8：每条都带协议 §13.3 的七个字段，类型正确。"""
    _, manifest = fake_repo
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    for e in docs["entries"]:
        for field in g.PROTOCOL_FIELDS:
            assert field in e, f"缺字段 {field}"
        assert isinstance(e["path"], str)
        assert isinstance(e["size"], int)
        assert isinstance(e["sha256"], str)
        assert e["tier"] in ("L0", "L1", "L2", "L3")
        assert isinstance(e["irreplaceable"], bool)
        assert e["source"] is None or isinstance(e["source"], str)
        assert e["backup_ref"] is None or isinstance(e["backup_ref"], str)


def test_source_missing_flag_when_script_absent(tmp_path, monkeypatch):
    """例 9：映射刷新脚本在仓库内找不到时，标 source_missing=true 并留空 source。"""
    data = tmp_path / "data"
    _make_file(data, "pit_finance/facts.csv", b"a,b\n1,2\n")
    manifest = tmp_path / "ops" / "data_manifest.json"
    monkeypatch.setattr(g, "PROJECT_ROOT", tmp_path)
    g.scan(root=tmp_path, manifest_path=manifest)
    entry = _entry(manifest, "data/pit_finance/facts.csv")
    assert entry["tier"] == "L2"
    assert entry["source"] is None
    assert entry["source_missing"] is True


def test_register_backup_records_ref_and_verified(fake_repo):
    """例 10：register 写回 backup_ref，verified 标记随登记落盘。"""
    root, manifest = fake_repo
    g.register_backup(manifest, "data/models/w.bin",
                      "baidu://A股量化备份/baidu_l3_W50_part01.tar.gz",
                      verified=True)
    entry = _entry(manifest, "data/models/w.bin")
    assert entry["backup_ref"].startswith("baidu://")
    assert entry["backup_verified"] is True


# ---- 上传段：隧道/HTTP 生命周期可注入，不真连网盘、不起真隧道 -----------

_FAKE_TUNNEL_URL = '''
import sys, time
sys.stderr.write("2026-12-07 INFO + https://fake-test.trycloudflare.com\\n")
sys.stderr.flush()
time.sleep(1)
'''

_FAKE_TUNNEL_NO_URL = '''
import sys, time
sys.stderr.write("2026-12-07 WARN no quick tunnel hostname\\n")
sys.stderr.flush()
time.sleep(1)
'''


def _fake_tunnel(tmp_path: Path, name: str, script: str) -> list[str]:
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    return [sys.executable, str(path)]


def test_baidu_upload_ok_verifies_and_registers(fake_repo, tmp_path):
    """例 11：上传成功 + 回读 size 一致 → 登记 backup_ref 且 verified=true。"""
    root, manifest = fake_repo
    stage = g.stage_baidu_volumes(manifest, root)
    calls: list[dict[str, str]] = []

    def fake_uploader(url, filename, remote_dir):
        calls.append({"url": url, "filename": filename,
                      "remote_dir": remote_dir})
        return {"path": remote_dir + filename,
                "size": stage["volumes"][0]["bytes"]}

    def fake_verifier(remote_dir):
        return [{"name": v["archive"], "size": v["bytes"]}
                for v in stage["volumes"]]

    tunnel = _fake_tunnel(tmp_path, "tunnel_ok.py", _FAKE_TUNNEL_URL)
    sync = g.sync_baidu_volumes(stage, root, uploader=fake_uploader,
                                verifier=fake_verifier,
                                tunnel_cmd=tunnel, port=18791)
    assert sync["status"] == "VERIFIED"
    assert sync["failed"] == []

    for vol in stage["volumes"]:
        if vol["archive"] in sync["verified"]:
            g.apply_volume_backup(manifest, vol["members"],
                                  sync["remote_dir"] + vol["archive"], True)
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    for entry in docs["entries"]:
        if entry["irreplaceable"]:
            assert entry["backup_ref"]
            assert entry["backup_verified"] is True
    # 远端默认根目录走中文 `/知行量化/<周>/`
    assert "/知行量化/" in calls[0]["remote_dir"]


def test_baidu_upload_failure_not_registered(fake_repo, tmp_path):
    """例 12：上传侧抛错 → BAIDU_UPLOAD_FAILED，不登记任何 backup_ref。"""
    root, manifest = fake_repo
    stage = g.stage_baidu_volumes(manifest, root)

    def boom(url, filename, remote_dir):
        raise RuntimeError("errno=500")

    tunnel = _fake_tunnel(tmp_path, "tunnel_ok.py", _FAKE_TUNNEL_URL)
    sync = g.sync_baidu_volumes(stage, root, uploader=boom,
                                verifier=lambda d: [],
                                tunnel_cmd=tunnel, port=18792)
    assert sync["status"] == "BAIDU_UPLOAD_FAILED"
    assert sync["failed"]
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    assert all(e["backup_ref"] is None for e in docs["entries"])


def test_baidu_size_mismatch_fails(fake_repo, tmp_path):
    """例 13：回读 size 与本地不符 → BAIDU_VERIFY_FAILED，refs 留空。"""
    root, manifest = fake_repo
    stage = g.stage_baidu_volumes(manifest, root)

    def fake_uploader(url, filename, remote_dir):
        return {"path": remote_dir + filename, "size": 1}

    def wrong_verifier(remote_dir):
        return [{"name": v["archive"], "size": 1} for v in stage["volumes"]]

    tunnel = _fake_tunnel(tmp_path, "tunnel_ok.py", _FAKE_TUNNEL_URL)
    sync = g.sync_baidu_volumes(stage, root, uploader=fake_uploader,
                                verifier=wrong_verifier,
                                tunnel_cmd=tunnel, port=18793)
    assert sync["status"] == "BAIDU_VERIFY_FAILED"
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    assert all(e["backup_ref"] is None for e in docs["entries"])


def test_tunnel_no_url_fails(fake_repo, tmp_path):
    """例 14：隧道拿不到公网 URL → BAIDU_UPLOAD_FAILED，不伪造地址。"""
    root, manifest = fake_repo
    stage = g.stage_baidu_volumes(manifest, root)
    tunnel = _fake_tunnel(tmp_path, "tunnel_none.py", _FAKE_TUNNEL_NO_URL)
    sync = g.sync_baidu_volumes(stage, root, uploader=lambda *a: {},
                                verifier=lambda d: [],
                                tunnel_cmd=tunnel, port=18794)
    assert sync["status"] == "BAIDU_UPLOAD_FAILED"
    assert any("tunnel" in f["detail"] for f in sync["failed"])


def test_pending_without_uploader(fake_repo, tmp_path):
    """例 15：未接上传适配器 → PENDING_MCP_UPLOAD，只列本地分卷，不暴露。"""
    root, manifest = fake_repo
    stage = g.stage_baidu_volumes(manifest, root)
    sync = g.sync_baidu_volumes(stage, root)
    assert sync["status"] == "PENDING_MCP_UPLOAD"
    assert sync["pending"][0]["local"]
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    assert all(e["backup_ref"] is None for e in docs["entries"])


# ---- §13.10 同步空间落盘：目录可注入，不连网、不真起客户端 -----------------

def test_sync_stage_writes_weekly_and_ledger(fake_repo, tmp_path):
    """例 17：同步通道落盘 —— weekly 出 L1 包与 L3 分卷，ledger 出 L0 副本。"""
    root, manifest = fake_repo
    sync_root = tmp_path / "知行量化备份"
    stage = g.stage_sync_archive(manifest, root, sync_root=sync_root)

    weekly = Path(stage["weekly_dir"])
    ledger = Path(stage["ledger_dir"])
    assert (weekly / stage["l1_archive"]["archive"]).exists()
    assert stage["volumes"], "至少应有一卷不可再生大件"
    for vol in stage["volumes"]:
        assert (weekly / vol["archive"]).exists()
    # 台账只读副本按相对结构落到 ledger/。
    assert (ledger / "data" / "decisions" / "ledger.jsonl").exists()
    # 批次级合并清单与校验和。
    weekly_label = stage["plan"]["weekly"]
    assert (weekly / f"{weekly_label}_MANIFEST.txt").exists()
    assert (weekly / f"{weekly_label}_sha256sum.txt").exists()

    # 登记口径：sync:// 路径，未接 MCP 回读 → verified=false。
    verified_set = set(stage["verified"])
    for vol in stage["volumes"]:
        g.apply_volume_backup(manifest, vol["members"],
                              g.SYNC_REF_PREFIX + "weekly/" + vol["archive"],
                              vol["archive"] in verified_set)
    l1 = stage["l1_archive"]
    g.apply_volume_backup(manifest, l1["members"],
                          g.SYNC_REF_PREFIX + "weekly/" + l1["archive"],
                          l1["archive"] in verified_set)
    for copy in stage["ledger_copies"]:
        g.apply_volume_backup(manifest, [copy["rel"]],
                              g.SYNC_REF_PREFIX + "ledger/" + copy["rel"], False)

    docs = json.loads(manifest.read_text(encoding="utf-8"))
    by = {e["path"]: e for e in docs["entries"]}
    assert by["data/decisions/ledger.jsonl"]["backup_ref"].startswith("sync://")
    assert by["data/logs/journal.jsonl"]["backup_ref"].startswith("sync://")
    assert by["data/models/w.bin"]["backup_ref"].startswith("sync://")
    # 未回读校验，一律 false；L2 可再生条目不登记。
    assert all(not e["backup_verified"] for e in docs["entries"] if e["backup_ref"])
    assert by["data/60/600000.csv"]["backup_ref"] is None


def test_sync_append_only_does_not_overwrite(fake_repo, tmp_path):
    """例 18：同步目录只增不删 —— 已有归档包跳过，绝不覆盖既有内容。"""
    root, manifest = fake_repo
    sync_root = tmp_path / "sync"
    stage1 = g.stage_sync_archive(manifest, root, sync_root=sync_root)
    vol_name = stage1["volumes"][0]["archive"]
    vol_path = Path(stage1["weekly_dir"]) / vol_name
    vol_path.write_bytes(b"OLD-CONTENT-MARKER")

    stage2 = g.stage_sync_archive(manifest, root, sync_root=sync_root)
    assert stage2["volumes"][0]["archive"] == vol_name
    assert vol_path.read_bytes() == b"OLD-CONTENT-MARKER"


def test_sync_verifier_matches_name_and_size(fake_repo, tmp_path):
    """例 19：注入 verifier 同名同 size → verified=true；对不上 → false。"""
    root, manifest = fake_repo
    sync_root = tmp_path / "sync"

    stage0 = g.stage_sync_archive(manifest, root, sync_root=sync_root)

    def matching(remote_dir):
        items = [{"name": v["archive"], "size": v["bytes"]}
                 for v in stage0["volumes"]]
        items.append({"name": stage0["l1_archive"]["archive"],
                      "size": stage0["l1_archive"]["bytes"]})
        return items

    stage = g.stage_sync_archive(manifest, root, sync_root=sync_root,
                                verifier=matching)
    assert stage["verified"]

    stage_bad = g.stage_sync_archive(manifest, root, sync_root=sync_root,
                                      verifier=lambda d: [])
    assert stage_bad["verified"] == []


def test_sync_excludes_garbage_segments_and_l2(fake_repo, tmp_path):
    """例 20：.git/.venv/__pycache__ 段排除；L2 可再生缓存不进同步目录。"""
    assert g._sync_excluded("data/.venv/site-packages/x.py")
    assert g._sync_excluded("data/models/__pycache__/w.bin")
    assert not g._sync_excluded("data/models/w.bin")

    root, manifest = fake_repo
    stage = g.stage_sync_archive(manifest, root,
                                 sync_root=tmp_path / "sync")
    staged_members = [m for v in stage["volumes"] for m in v["members"]]
    staged_members += stage["l1_archive"]["members"]
    staged_members += [c["rel"] for c in stage["ledger_copies"]]
    assert "data/60/600000.csv" not in staged_members


def test_http_server_serves_and_shuts_down(tmp_path):
    """例 16：本地 HTTP 服务能取回文件，关闭后进程不留存（不经过隧道）。"""
    sample = tmp_path / "sample.txt"
    sample.write_text("hello-guard", encoding="utf-8")
    log = tmp_path / "http.log"
    server = g.launch_http_server(tmp_path, 18795, log)
    try:
        import urllib.request
        body = urllib.request.urlopen(
            "http://127.0.0.1:18795/sample.txt", timeout=5).read()
        assert body == b"hello-guard"
    finally:
        g.shutdown_process(server)
