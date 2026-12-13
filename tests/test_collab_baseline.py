"""ops/collab.py「当前基线」单一真值单测（q-709 §6.1 口径不一致的收口）。

覆盖：无产物 / 只有导出 / 同包对齐 / 回执落后漂移 / 多包取最新 / 坏包跳过 /
目录与 zip 两种回执 / 时区归一 / 三渲染器同一行 / 只读性 / CLI rc 语义。
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import collab as C  # noqa: E402


def _mkroot(tmp_path: Path) -> Path:
    for rel in ("ops", "data/rounds", "data/collab/export", "data/collab/inbox",
                "data/collab/receipts"):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
    (tmp_path / "ops" / "queue.json").write_text(
        json.dumps({"version": 1, "seq": 1, "items": []}), encoding="utf-8")
    (tmp_path / "ops" / "slot_policy.json").write_text(
        json.dumps({"version": 2, "max_parallel": 4,
                    "lanes": {"orchestrate": 1, "research": 2, "ops": 1}}), encoding="utf-8")
    (tmp_path / "data" / "rounds" / "current.json").write_text(
        json.dumps({"round": 4, "status": "open"}), encoding="utf-8")
    return tmp_path


def _export(root: Path, name: str, bundle: str, at: str, head: str = "abc1234") -> Path:
    path = root / "data" / "collab" / "export" / name
    manifest = {"schema": 1, "bundle_id": bundle, "created_at": at,
                "head": head, "branch": "main", "tasks": ["q-709"], "files": {}}
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
    return path


def _receipt_zip(root: Path, name: str, bundle: str, at: str, head: str = "") -> Path:
    path = root / "data" / "collab" / "receipts" / name
    body = [f"# 回执", f"- at: {at}", f"- bundle: {bundle}"]
    if head:
        body.append(f"- source_head: {head}")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"data/collab/inbox/{bundle}/repo/data/collab/receipts/{name}.md",
                    "\n".join(body) + "\n")
    return path


def _inbox_receipt(root: Path, bundle: str, at: str, head: str = "") -> Path:
    path = root / "data" / "collab" / "inbox" / bundle / "repo" / "data" / "collab"
    path.mkdir(parents=True, exist_ok=True)
    (path / "import_receipt.json").write_text(json.dumps({
        "bundle_id": bundle, "device_id": "vm", "device_name": "云主机",
        "imported_at": at, "source_head": head, "tasks": ["q-709"]}, ensure_ascii=False),
        encoding="utf-8")
    return path


def test_无产物_rc1(tmp_path):
    root = _mkroot(tmp_path)
    p = C.current_baseline(root)
    assert p["rc"] == 1 and p["verdict"] == "无基线"
    assert p["produced"] is None and p["confirmed"] is None
    assert "无" in C._baseline_line(p)


def test_只有导出未确认_rc2(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v1.zip", "bundle-20261208T010000", "2026-12-08T01:00:00")
    p = C.current_baseline(root)
    assert p["rc"] == 2 and p["verdict"] == "导出未确认"
    assert p["drift"] is False
    assert "还没见到" in C._baseline_line(p)


def test_同包对齐_rc0_回执head被解析(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v1.zip", "bundle-20261208T010000", "2026-12-08T01:00:00", head="cac60f4")
    _receipt_zip(root, "r1.zip", "bundle-20261208T010000", "2026-12-08T01:01:30", head="cac60f4")
    p = C.current_baseline(root)
    assert p["rc"] == 0 and p["verdict"].startswith("对齐")
    assert p["confirmed"]["head"] == "cac60f4"
    assert "同一包" in C._baseline_line(p)


def test_回执落后_漂移分钟(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    _inbox_receipt(root, "bundle-20261207T234845", "2026-12-07T23:48:55")
    p = C.current_baseline(root)
    assert p["rc"] == 2 and p["drift"] is True
    assert p["produced"]["bundle_id"] == "bundle-20261208T011351"
    assert p["confirmed"]["bundle_id"] == "bundle-20261207T234845"
    assert p["behind_minutes"] == 85
    assert "漂移 85 分钟" in C._baseline_line(p)


def test_多包取最新(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v3.zip", "bundle-20261208T005805", "2026-12-08T00:58:05")
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    p = C.current_baseline(root)
    assert p["produced"]["bundle_id"] == "bundle-20261208T011351"
    assert p["produced"]["source"] == "v5.zip"


def test_坏包跳过不崩(tmp_path):
    root = _mkroot(tmp_path)
    (root / "data" / "collab" / "export" / "broken.zip").write_bytes(b"not a zip")
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    p = C.current_baseline(root)
    assert p["produced"]["bundle_id"] == "bundle-20261208T011351"


def test_目录与zip两种回执_取at最新(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    md = root / "data" / "collab" / "receipts" / "old" / "receipt.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("# v4\n- bundle：bundle-20261208T010035（sha 4182…）\n", encoding="utf-8")
    _receipt_zip(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:14:23")
    p = C.current_baseline(root)
    assert p["confirmed"]["bundle_id"] == "bundle-20261208T011351"
    assert p["rc"] == 0


def test_全角冒号回执也能解析(tmp_path):
    root = _mkroot(tmp_path)
    md = root / "data" / "collab" / "receipts" / "r.md"
    md.write_text("- bundle：bundle-20261208T010035（sha256 418a…）\n- source_head: 75b44a2\n",
                  encoding="utf-8")
    rows = C._parse_receipt_md("r.md", md.read_text(encoding="utf-8"))
    assert rows and rows[0]["bundle_id"] == "bundle-20261208T010035"
    assert rows[0]["head"] == "75b44a2"


def test_时区不混_naive与aware可比(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    _receipt_zip(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:14:23+08:00")
    p = C.current_baseline(root)  # 不抛 TypeError 即通过
    assert p["rc"] == 0


def test_status与三命令同一行(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    _receipt_zip(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:14:23")
    _inbox_receipt(root, "bundle-20261207T234845", "2026-12-07T23:48:55")
    st = C.status(root)
    line_from_status = C._baseline_line(st["baseline"])
    line_from_cmd = C._baseline_line(C.current_baseline(root))
    assert line_from_status == line_from_cmd
    assert "bundle-20261208T011351" in line_from_status
    rendered = C._render_status(st)
    assert line_from_status in rendered
    # 旧回执只能以「历史快照」出现，不能冒充当前基线
    assert "历史快照" in rendered
    assert "外部快照" not in rendered


def test_只读性_调用前后目录不变(tmp_path):
    root = _mkroot(tmp_path)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    _receipt_zip(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:14:23")

    def snap() -> dict[str, int]:
        return {str(p): p.stat().st_size for base in ("data/collab/export", "data/collab/inbox",
                                                     "data/collab/receipts")
                for p in (root / base).rglob("*") if p.is_file()}

    before = snap()
    C.current_baseline(root)
    assert snap() == before


def test_cli_rc语义(tmp_path):
    root = _mkroot(tmp_path)
    assert C.cli(["baseline", "--root", str(root)]) == 1
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    assert C.cli(["baseline", "--root", str(root)]) == 2
    _receipt_zip(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:14:23")
    assert C.cli(["baseline", "--root", str(root)]) == 0


def _devices_file(root: Path) -> None:
    (root / "ops" / "collab_devices.json").write_text(json.dumps({"version": 1, "devices": [
        {"id": "desktop", "name": "DESKTOP", "os": "windows", "root": str(root),
         "transport": "local", "capabilities": ["write", "shell", "git"],
         "max_parallel": 4, "lanes": list(C.LANES), "status": "online"},
        {"id": "vm", "name": "云主机", "os": "linux", "root": "/tmp",
         "transport": "bundle", "capabilities": ["read", "shell"],
         "max_parallel": 4, "lanes": ["research"], "status": "online"},
    ]}, ensure_ascii=False), encoding="utf-8")


def test_audit_基线漂移报warn(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _devices_file(root)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    _inbox_receipt(root, "bundle-20261207T234845", "2026-12-07T23:48:55")
    monkeypatch.setattr(C.S, "audit", lambda _root=root: {"risks": [], "verdict": "ok"})
    out = C.audit(root)
    rows = [r for r in out["risks"] if r["kind"] == "baseline_drift"]
    assert rows and rows[0]["severity"] == "warn"
    assert "不是同一包" in rows[0]["detail"]
    assert out["verdict"] == "warn"


def test_audit_基线对齐时不报漂移(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _devices_file(root)
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    _receipt_zip(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:14:23")
    monkeypatch.setattr(C.S, "audit", lambda _root=root: {"risks": [], "verdict": "ok"})
    out = C.audit(root)
    assert all(r["kind"] != "baseline_drift" for r in out["risks"])
    assert out["verdict"] == "ok"


def _baseline_file(root: Path, bundle: str, head: str, at: str) -> None:
    (root / ".collab_baseline.json").write_text(json.dumps({
        "schema": 1, "bundle_id": bundle, "head": head, "imported_at": at},
        ensure_ascii=False), encoding="utf-8")


def test_导入副本无git_显示本机副本(tmp_path):
    root = _mkroot(tmp_path)
    _baseline_file(root, "bundle-20261208T011351", "cac60f4", "2026-12-08T01:14:23")
    p = C.current_baseline(root)
    assert p["local_copy"]["bundle_id"] == "bundle-20261208T011351"
    assert p["rc"] == 1  # 本机副本不参与 rc：没有导出/回执就判不了全队基线
    assert "本机副本 bundle-20261208T011351" in C._baseline_line(p)


def test_有git时不拿baseline文件当本机副本(tmp_path):
    root = _mkroot(tmp_path)
    (root / ".git").mkdir()
    _baseline_file(root, "local-baseline", "4bfdc5a", "2026-12-08T01:09:50")
    assert C.current_baseline(root)["local_copy"] is None


def test_本机副本落后于新包要提示(tmp_path):
    root = _mkroot(tmp_path)
    _baseline_file(root, "bundle-20261208T010035", "75b44a2", "2026-12-08T01:01:00")
    _export(root, "v5.zip", "bundle-20261208T011351", "2026-12-08T01:13:51")
    p = C.current_baseline(root)
    line = C._baseline_line(p)
    assert "本机副本仍停在 bundle-20261208T010035" in line
