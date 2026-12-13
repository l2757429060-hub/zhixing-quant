"""跨设备协同快照 ops/collab_transport.py 单测。"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import collab_transport as T  # noqa: E402


def _mkroot(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "worklog").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "rounds" / "round-004").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _seed(root: Path) -> None:
    _write(root / "ops" / "queue.json", {
        "version": 1, "seq": 2,
        "items": [
            {"id": "q-1", "status": "in_progress", "title": "统筹", "priority": 1,
             "files": [], "created_at": "2026-12-07T00:00:00", "lane": "orchestrate"},
            {"id": "q-2", "status": "pending", "title": "研究", "priority": 2,
             "files": [], "created_at": "2026-12-07T00:01:00", "lane": "research"},
        ],
    })
    _write(root / "ops" / "slot_policy.json", {
        "max_parallel": 4, "lanes": {"orchestrate": 1, "research": 1, "ops": 1}, "elastic": 0,
    })
    _write(root / "ops" / "collab_devices.json", {
        "devices": [{"id": "desktop", "name": "D", "os": "windows",
                     "root": str(root), "transport": "local",
                     "capabilities": ["write", "shell"], "max_parallel": 4,
                     "lanes": ["orchestrate", "research", "ops"], "status": "online"}],
    })
    _write(root / "data" / "rounds" / "current.json", {"round": 4, "status": "open"})
    _write(root / "data" / "rounds" / "latest_handoff.json",
           {"round": 4, "status": "open", "unfinished": []})
    _write(root / "data" / "rounds" / "round-004" / "round.json", {"round": 4, "status": "open"})
    _write(root / "data" / "worklog" / "q-1.json", {
        "task": "q-1", "title": "统筹", "goal": "四车道", "accept": ["有报告"],
        "base_commit": "abc", "state": {"status": "in_progress", "phase": "recon",
                                        "next_actions": ["写报告"], "files": [],
                                        "artifacts": [], "tests": [], "blockers": []},
        "segments": [],
    })
    (root / "ops" / "collab.py").write_text("# dummy", encoding="utf-8")
    (root / "ops" / "swarm.py").write_text("# dummy", encoding="utf-8")
    (root / "ops" / "worklog.py").write_text("# dummy", encoding="utf-8")


def test_导出导入快照可校验且不覆盖现场(tmp_path):
    src = _mkroot(tmp_path / "src")
    _seed(src)
    bundle = src / "data" / "collab" / "export" / "b.zip"
    manifest = T.build_bundle(src, bundle, tasks=["q-1"], include_code=True)
    assert bundle.exists()
    assert manifest["head"] == ""  # 临时目录不是 git 仓，不冒充
    assert "ops/collab.py" in manifest["files"]
    assert "data/worklog/q-1.json" in manifest["files"]
    assert "data/rounds/latest_handoff.json" in manifest["files"]

    dst = _mkroot(tmp_path / "dst")
    _write(dst / "ops" / "queue.json", {"items": [{"id": "live", "status": "pending"}]})
    _write(dst / "ops" / "collab_devices.json", {"devices": [{"id": "live-device"}]})
    out = T.import_bundle(bundle, dst)
    assert out["tasks"] == ["q-1"]
    assert Path(out["repo"]).is_dir()
    assert (Path(out["inbox"]) / "repo" / "ops" / "collab.py").exists()
    assert (Path(out["inbox"]) / "capsules" / "q-1.md").exists()
    # 现场 queue 不被覆盖
    data = json.loads((dst / "ops" / "queue.json").read_text(encoding="utf-8"))
    assert data["items"][0]["id"] == "live"
    # 接收方在 inbox 副本里被注册为 online，不改现场设备表
    cfg = json.loads((Path(out["repo"]) / "ops" / "collab_devices.json").read_text(encoding="utf-8"))
    assert any(d.get("id") == "imported" and d.get("status") == "online"
               for d in cfg["devices"])
    live_cfg = json.loads((dst / "ops" / "collab_devices.json").read_text(encoding="utf-8"))
    assert all(d.get("id") != "imported" for d in live_cfg["devices"])
    # 接收方没有 .git：把来源 HEAD 落到仓库根，接管胶囊才不是「HEAD：未知」（q-709 云主机实测）
    baseline = json.loads((Path(out["repo"]) / ".collab_baseline.json").read_text(encoding="utf-8"))
    assert baseline["head"] == manifest["head"]
    assert baseline["bundle_id"] == out["bundle_id"]
    assert baseline["imported_at"]



def test_指定tasks也带在跑任务的胶囊(tmp_path):
    src = _mkroot(tmp_path / "src")
    _seed(src)
    bundle = src / "b.zip"
    manifest = T.build_bundle(src, bundle, tasks=["q-2"], include_code=False)
    assert "q-2" in manifest["tasks"]
    assert "q-1" in manifest["tasks"]  # 在跑任务不能因为没有 --tasks 就丢接手记录
    assert "data/worklog/q-1.json" in manifest["files"]


def test_inspect_拒绝路径穿越(tmp_path):
    p = tmp_path / "bad.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"schema": 1, "bundle_id": "b", "files": {}}))
        zf.writestr("../evil", "x")
    with pytest.raises(ValueError):
        T.inspect_bundle(p)


def test_inspect_拒绝校验失败(tmp_path):
    p = tmp_path / "bad2.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("manifest.json", json.dumps(
            {"schema": 1, "bundle_id": "b", "files": {"a.txt": "deadbeef"}}))
        zf.writestr("repo/a.txt", "actual")
    with pytest.raises(ValueError):
        T.inspect_bundle(p)


def test_file_url_导入(tmp_path):
    src = _mkroot(tmp_path / "src")
    _seed(src)
    bundle = src / "b.zip"
    T.build_bundle(src, bundle, tasks=["q-1"], include_code=False)
    dst = _mkroot(tmp_path / "dst")
    out = T.import_bundle(bundle.as_uri(), dst)
    assert out["bundle_id"].startswith("bundle-")
    assert (Path(out["repo"]) / "ops" / "queue.json").exists()
