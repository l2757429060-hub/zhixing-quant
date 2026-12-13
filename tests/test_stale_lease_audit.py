"""stale_lease_audit 单测：点名/分列/阈值/坏文件/只读。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "stale_lease_audit.py"


def _mod():
    spec = importlib.util.spec_from_file_location("stale_lease_audit_mod", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _item(tid, *, files, pid, age_min, claimed_by="tick:q-x"):
    now = datetime.now()
    return {
        "id": tid, "title": f"{tid} 测试条目", "status": "in_progress",
        "files": files, "holder_pid": pid,
        "claimed_at": (now - timedelta(minutes=age_min)).isoformat(timespec="seconds"),
        "claimed_by": claimed_by,
    }


def _run(tmp_path, items, *, slots=None, alive=None, warn_min=15, now=None):
    mod = _mod()
    qpath = tmp_path / "queue.json"
    qpath.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    spath = tmp_path / "slots.json"
    spath.write_text(json.dumps(slots or [], ensure_ascii=False), encoding="utf-8")
    now = now or datetime.now()
    alive = alive or (lambda pid: True)
    rc = mod.main(["--queue", str(qpath), "--slots", str(spath),
                   "--warn-min", str(warn_min)], alive=alive, now=now)
    return mod, rc, qpath


def test_files_empty_long_running_named_as_exclusive(tmp_path, capsys):
    """files=[] 且超预警线 → 点名为「独占整队」；退出码 1。"""
    _mod_, rc, _ = _run(tmp_path, [
        _item("q-a", files=[], pid=1896, age_min=30),
        _item("q-b", files=["scripts/x.py"], pid=1234, age_min=30),
    ], alive=lambda pid: True)
    out = capsys.readouterr().out
    assert rc == 1
    assert "q-a" in out and "files 空（独占整队）" in out
    assert "VERDICT GHOSTS" in out


def test_no_pid_named_after_warn_line(tmp_path, capsys):
    """files 声明正常但 holder_pid=0 且超线 → 单独点名（reclaim 永不回收这一支）。"""
    _mod_, rc, _ = _run(tmp_path, [_item("q-c", files=["a.py"], pid=0, age_min=130)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "无 holder_pid（永不到线" in out
    assert "holder_pid=0（无从判死）" in out


def test_dead_pid_and_no_pid_are_separated(tmp_path, capsys):
    """死 pid 进「可回收」列，不进「无 pid」列，也不被当成无 pid 点名。"""
    mod = _mod()
    qdata = {"items": [_item("q-d", files=["a.py"], pid=999999, age_min=10),
                       _item("q-e", files=["b.py"], pid=0, age_min=10)]}
    res = mod.audit(qdata, [], now=datetime.now(),
                    alive=lambda pid: pid != 999999, warn_min=15)
    assert [r["id"] for r in res["dead_pid"]] == ["q-d"]
    assert [r["id"] for r in res["no_pid"]] == ["q-e"]
    assert res["named_no_pid"] == []          # 未到预警线，不点名
    assert res["ghost_count"] == 0


def test_healthy_lease_is_clean(tmp_path, capsys):
    """声明齐、pid 活、时长正常 → CLEAN / rc=0。"""
    _mod_, rc, _ = _run(tmp_path, [_item("q-f", files=["a.py"], pid=4321, age_min=30)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "VERDICT CLEAN" in out


def test_warn_window_boundary(tmp_path, capsys):
    """刚好低于预警线不点名；超过才点名。"""
    mod = _mod()
    now = datetime.now()
    base = {"items": [_item("q-g", files=[], pid=1, age_min=10),
                      _item("q-h", files=[], pid=1, age_min=16)]}
    res = mod.audit(base, [], now=now, alive=lambda pid: True, warn_min=15)
    assert [r["id"] for r in res["named_no_files"]] == ["q-h"]


def test_truncated_queue_json_returns_rc2(tmp_path, capsys):
    """截断的 JSON 副本 → rc=2 且报错带位置，不许静默当空队列。"""
    mod = _mod()
    qpath = tmp_path / "queue.json"
    good = json.dumps({"items": [_item("q-i", files=[], pid=1, age_min=1)]}, ensure_ascii=False)
    qpath.write_text(good[: len(good) // 2], encoding="utf-8")
    spath = tmp_path / "slots.json"
    spath.write_text("[]", encoding="utf-8")
    rc = mod.main(["--queue", str(qpath), "--slots", str(spath)],
                  alive=lambda pid: True, now=datetime.now())
    err = capsys.readouterr().err
    assert rc == 2
    assert "队列读不出" in err and "line" in err and "column" in err


def test_audit_never_writes_queue(tmp_path, capsys):
    """只读：跑完后 queue 副本字节不变。"""
    _mod_, _rc, qpath = _run(tmp_path, [_item("q-j", files=[], pid=1, age_min=200)])
    before = hashlib.sha256(qpath.read_bytes()).hexdigest()
    _mod().main(["--queue", str(qpath), "--warn-min", "15"],
                alive=lambda pid: True, now=datetime.now())
    after = hashlib.sha256(qpath.read_bytes()).hexdigest()
    assert before == after


def test_thresholds_match_queue_module():
    """阈值同源：默认值必须与 ops/queue.py 的常量逐一对齐，防漂移。"""
    mod = _mod()
    th = mod.thresholds()
    src = (ROOT / "ops" / "queue.py").read_text(encoding="utf-8")
    for key, val in (("STALE_MIN", 90), ("LEASE_MAX_MIN", 120), ("EARLY_RECLAIM_MIN", 3)):
        assert th[key] == val
        assert f"{key} = {val}" in src
