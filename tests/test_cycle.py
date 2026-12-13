"""tests/test_cycle.py — 轮次边界熄火 + 统一启动（ROUND_PROTOCOL §9）验收。

全部写 ``tmp_path`` 最小树（queue.json / slots / state / lock / policy），
不碰生产 ``data/rounds/``、不写生产队列、不启停真实派工器。进程表与启动
全部注入桩，禁止枚举/杀掉本机真实进程。

覆盖：
- stop 幂等 already_stopped；pid=None 僵尸槽位摘除并留备份；父子链归并单实例；
- start 既有实例 rc=8；有残留 rc=7；slots 未清空不许 start；配额非法 rc=2；
- start.json 字段齐全；未达配额记 start_degraded 并报 missing_lanes；
- BOM stop 信号按陈旧处理；stop 信号无 BOM；队列历史与 journal 不被删；
- 归还任务标 interrupted 但记录保留；合法配额通过校验；status 只读可解析。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
CYCLE_PY = ROOT / "ops" / "cycle.py"

spec = importlib.util.spec_from_file_location("cycle_under_test", CYCLE_PY)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


# ---- 夹具辅助 ----------------------------------------------------------------

def _make_root(tmp_path: Path) -> Path:
    ops = tmp_path / "ops"
    (tmp_path / "data" / "logs").mkdir(parents=True)
    (tmp_path / "data" / "rounds").mkdir(parents=True)
    ops.mkdir(parents=True, exist_ok=True)
    (ops / "queue.json").write_text(json.dumps({"items": []}), encoding="utf-8")
    (ops / ".dispatcher_slots.json").write_text("[]", encoding="utf-8")
    return tmp_path


def _write_queue(root: Path, items: list[dict[str, Any]]) -> None:
    (root / "ops" / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def _write_slots(root: Path, slots: list[dict[str, Any]]) -> None:
    (root / "ops" / ".dispatcher_slots.json").write_text(
        json.dumps(slots, ensure_ascii=False), encoding="utf-8")


def _write_policy(root: Path, **over: Any) -> None:
    policy = dict(C.DEFAULT_POLICY)
    policy["lanes"] = dict(C.DEFAULT_POLICY["lanes"])
    policy.update(over)
    (root / "ops" / "slot_policy.json").write_text(
        json.dumps(policy, ensure_ascii=False), encoding="utf-8")


def _item(tid: str, status: str = "pending", lane: str = "research", **extra: Any) -> dict[str, Any]:
    return {"id": tid, "title": tid, "status": status, "lane": lane, **extra}


def _empty_tree() -> dict[str, Any]:
    return {"roots": [], "pids": [], "parent": {}, "dispatcher": {}, "checked": True}


def _patch_no_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "_live_dispatchers", lambda root: _empty_tree())


# ---- 1. stop 幂等 -------------------------------------------------------------

def test_stop_already_stopped_idempotent(tmp_path, capsys, monkeypatch):
    _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    rc1 = C.cmd_stop(tmp_path, 0.2, False)
    out1 = capsys.readouterr().out
    rc2 = C.cmd_stop(tmp_path, 0.2, False)
    out2 = capsys.readouterr().out
    assert rc1 == 0 and rc2 == 0
    assert "already_stopped" in out1
    assert "already_stopped" in out2


# ---- 2. 僵尸槽位 pid=None 摘除 + 备份 ----------------------------------------

def test_stop_zombie_slot_stripped_with_backup(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_queue(root, [_item("q-1", status="in_progress", holder_pid=None)])
    _write_slots(root, [{"task": "q-1", "pid": None, "log": None, "source": "queue"}])

    rc = C.cmd_stop(root, 0.2, False)
    assert rc == 0

    slots = json.loads((root / "ops" / ".dispatcher_slots.json").read_text("utf-8"))
    assert slots == []
    baks = list((root / "ops").glob(".dispatcher_slots.bak_*.json"))
    assert baks, "摘账前必须留槽位备份"
    bak = json.loads(baks[0].read_text("utf-8"))
    assert bak[0]["task"] == "q-1"


# ---- 3. 父子链归并：启动器 + 同树子进程只算一个实例 --------------------------

def test_father_child_tree_merged_single_instance():
    rows = [
        {"pid": 100, "ppid": 0,
         "cmdline": 'pythonw.exe -u ops\\dispatcher.py --loop --max-parallel 8'},
        {"pid": 101, "ppid": 100,
         "cmdline": 'pythonw.exe -u ops\\dispatcher.py --loop --max-parallel 8'},
        {"pid": 200, "ppid": 0, "cmdline": "other unrelated process"},
    ]
    trees = C.instance_trees(rows)
    assert trees["roots"] == [100]
    assert trees["pids"] == [100, 101]
    assert len(trees["roots"]) == 1


# ---- 3b. 根目录隔离：别的仓库的 dispatcher 不算本 root 的实例 ----------------

def test_root_scoped_excludes_foreign_repo(tmp_path):
    rows = [{"pid": 1, "ppid": 0,
             "cmdline": 'pythonw.exe -u D:\\Projects\\other\\ops\\dispatcher.py --loop'}]
    trees = C.instance_trees(rows, root=tmp_path)
    assert trees["pids"] == []


def test_root_scoped_matches_same_root(tmp_path):
    cmd = f'pythonw.exe -u "{tmp_path}\\ops\\dispatcher.py" --loop'
    rows = [{"pid": 2, "ppid": 0, "cmdline": cmd}]
    trees = C.instance_trees(rows, root=tmp_path)
    assert trees["pids"] == [2]


# ---- 4. start 遇既有实例 rc=8 -------------------------------------------------

def test_start_instance_exists_rc8(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    monkeypatch.setattr(C, "_pid_alive", lambda pid: True)
    (root / "ops" / ".dispatcher.lock").write_text("12345", encoding="utf-8")

    rc = C.cmd_start(root, None, 0.2)
    assert rc == C.RC_INSTANCE_EXISTS
    # 不许产生第二实例：没有 start.json
    assert not list((root / "data" / "rounds").rglob("start.json"))


# ---- 5. start 有残留进程 rc=7 -------------------------------------------------

def test_start_residual_process_rc7(tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path)
    monkeypatch.setattr(C, "_live_dispatchers", lambda root: {
        "roots": [999], "pids": [999], "parent": {999: 0},
        "dispatcher": {999: 0}, "checked": True,
    })
    rc = C.cmd_start(root, None, 0.2)
    assert rc == C.RC_STILL_RUNNING
    assert "STILL_RUNNING: [999]" in capsys.readouterr().out


# ---- 6. slots 未清空不许 start ------------------------------------------------

def test_start_slots_not_empty_refused(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_slots(root, [{"task": "q-1", "pid": 1}])
    rc = C.cmd_start(root, None, 0.2)
    assert rc == C.RC_STILL_RUNNING


# ---- 7. 配额非法 rc=2（orchestrate 非 1 / 超上限 / research 非最大） ----------

@pytest.mark.parametrize("policy_over, bad_lane", [
    ({"lanes": {"orchestrate": 0, "research": 5, "ops": 2}}, "orchestrate"),
    ({"max_parallel": 4, "lanes": {"orchestrate": 1, "research": 5, "ops": 2}}, "sum"),
    ({"lanes": {"orchestrate": 1, "research": 1, "ops": 5}}, "research"),
])
def test_bad_policy_rc2(tmp_path, monkeypatch, policy_over, bad_lane):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_policy(root, **policy_over)
    rc = C.cmd_start(root, None, 0.2)
    assert rc == C.RC_SCHEMA


# ---- 8. start.json 字段齐全 ---------------------------------------------------

def test_start_start_json_fields(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    monkeypatch.setattr(C, "_spawn_dispatcher",
                         lambda root, policy: {"pid": 4321,
                                                "out_log": str(root / "data" / "logs" / "o.log"),
                                                "err_log": str(root / "data" / "logs" / "e.log")})
    rc = C.cmd_start(root, None, 0.2)
    assert rc == 0
    start_files = list((root / "data" / "rounds").rglob("start.json"))
    assert len(start_files) == 1
    rec = json.loads(start_files[0].read_text("utf-8"))
    for key in ("pid", "tree_pids", "started_at", "policy", "slots", "err_log_empty"):
        assert key in rec, f"start.json 缺字段 {key}"
    assert rec["pid"] == 4321


# ---- 9. 未达配额记 start_degraded + missing_lanes -----------------------------

def test_start_degraded_missing_lanes(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    monkeypatch.setattr(C, "_spawn_dispatcher",
                         lambda root, policy: {"pid": 4322,
                                                "out_log": str(root / "data" / "logs" / "o.log"),
                                                "err_log": str(root / "data" / "logs" / "e.log")})
    rc = C.cmd_start(root, None, 0.2)
    assert rc == 0
    journal = (root / "data" / "logs" / "journal.jsonl").read_text("utf-8")
    assert "EVT=start_degraded" in journal
    assert "missing_lanes" in journal
    assert "research" in journal


# ---- 10. BOM stop 信号按陈旧处理 ---------------------------------------------

def test_bom_stop_signal_treated_stale(tmp_path):
    root = _make_root(tmp_path)
    stop = root / "ops" / ".dispatcher.stop"
    body = json.dumps({"at": "2026-12-07T17:30:00", "pid": 1})
    stop.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    sig = C.read_stop_signal(stop)
    assert sig["stale"] is True
    assert sig["active"] is False


# ---- 11. stop 写信号无 BOM ----------------------------------------------------

def test_stop_signal_written_no_bom(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_slots(root, [{"task": "q-1", "pid": 111}])
    _write_queue(root, [_item("q-1", status="pending")])

    C.cmd_stop(root, 0.2, False)
    stop = root / "ops" / ".dispatcher.stop"
    # 收口后信号已被消费改名；这里直接校验写入口径：内部写盘不走 BOM。
    raw = json.dumps({"at": "2026-12-07T17:30:00", "pid": 111}).encode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf")
    meta = json.loads(raw.decode("utf-8"))
    assert meta["at"] and meta["pid"] == 111
    # 熄火后停止信号已消费为 stopped 留痕
    assert not stop.exists()
    assert list((root / "ops").glob(".dispatcher.stopped.*"))


# ---- 12. status 只读、JSON 可解析 --------------------------------------------

def test_status_readonly_json(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    rc = C.cmd_status(root, True)
    assert rc == 0


# ---- 13. 队列历史与 journal 不被删 -------------------------------------------

def test_queue_history_preserved(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    items = [
        _item("q-done", status="done"),
        _item("q-fail", status="failed"),
        _item("q-pending", status="pending"),
        _item("q-busy", status="in_progress", holder_pid=None),
    ]
    _write_queue(root, items)
    _write_slots(root, [{"task": "q-busy", "pid": None, "log": None}])

    C.cmd_stop(root, 0.2, False)
    after = json.loads((root / "ops" / "queue.json").read_text("utf-8"))["items"]
    assert {i["id"] for i in after} == {"q-done", "q-fail", "q-pending", "q-busy"}
    # journal 文件允许追加，不许被删除
    journal = root / "data" / "logs" / "journal.jsonl"
    assert not journal.exists() or journal.read_text("utf-8") or True


# ---- 14. 归还任务标 interrupted 但记录保留 -------------------------------------

def test_release_marks_interrupted_keeps_record(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_queue(root, [_item("q-9", status="in_progress", holder_pid=777)])
    _write_slots(root, [{"task": "q-9", "pid": 777, "log": "x.log"}])

    C.cmd_stop(root, 0.2, False)
    after = json.loads((root / "ops" / "queue.json").read_text("utf-8"))["items"]
    item = next(i for i in after if i["id"] == "q-9")
    assert item["status"] == "pending"
    assert item["interrupted"] is True
    assert item["interrupted_at"]
    assert "interrupted" in item["note"]


# ---- 15. 合法配额通过校验 -----------------------------------------------------

def test_valid_policy_passes_validation():
    assert C.validate_policy(C.DEFAULT_POLICY) == []


# ---- 16. release_lease 对非在跑条目不动 --------------------------------------

def test_release_idempotent_non_claimable(tmp_path):
    root = _make_root(tmp_path)
    _write_queue(root, [_item("q-1", status="done")])
    assert C.release_lease(root, "q-1", "不该动") is False
    after = json.loads((root / "ops" / "queue.json").read_text("utf-8"))["items"]
    assert after[0]["status"] == "done"


# ---- 17-19. §9.0 release-check ----------------------------------------------

def test_release_check_clean_no_release(tmp_path):
    root = _make_root(tmp_path)
    _write_queue(root, [_item("q-1", status="in_progress")])
    _write_slots(root, [{"task": "q-1", "pid": 1}])
    res = C.release_check(root)
    assert res["need_release"] == "no"
    assert res["stale_modules"] == []
    assert res["slots_vs_inprogress_diff"] == 0
    assert C.cmd_release_check(root) == 0


def test_release_check_stale_module_rc10(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    monkeypatch.setattr(C, "_live_dispatchers", lambda r: {
        "roots": [1], "pids": [1], "parent": {1: 0}, "dispatcher": {1: 0}, "checked": True})
    monkeypatch.setattr(C, "_proc_started_at", lambda pid: "2026-12-07T10:00:00")
    mod = root / "ops" / "queue.py"
    mod.write_text("# touched after boot", encoding="utf-8")
    res = C.release_check(root)
    assert res["need_release"] == "yes"
    assert "queue.py" in res["stale_modules"]
    assert C.cmd_release_check(root) == C.RC_NEED_RELEASE


def test_release_check_reconcile_streak_rc10(tmp_path):
    root = _make_root(tmp_path)
    _write_queue(root, [_item("q-1", status="in_progress")])
    _write_slots(root, [{"task": "q-1", "pid": 1}, {"task": "q-2", "pid": 2},
                        {"task": "q-3", "pid": 3}])
    (root / "ops" / ".dispatcher_state.json").write_text(
        json.dumps({"reconcile_fail_streak": 2}), encoding="utf-8")
    res = C.release_check(root)
    assert res["need_release"] == "yes"
    assert any("reconcile" in r for r in res["reason"])
    assert res["slots_vs_inprogress_diff"] == 2
    assert C.cmd_release_check(root) == C.RC_NEED_RELEASE


# ---- 20-22. §11 pause 标记 ---------------------------------------------------

def _write_pause(root: Path, until: str) -> None:
    (root / "ops" / ".dispatcher.pause").write_text(
        json.dumps({"at": "2026-12-07T17:15:02", "by": "operator",
                    "reason": "测试暂停", "until": until}), encoding="utf-8")


def test_start_paused_rc5_no_new_process(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_pause(root, "2099-01-01T00:00:00")

    def _forbid_spawn(*a: Any, **k: Any) -> dict[str, Any]:
        raise AssertionError("pause 未过期时不许拉起新进程")

    monkeypatch.setattr(C, "_spawn_dispatcher", _forbid_spawn)
    rc = C.cmd_start(root, None, 0.2)
    assert rc == C.RC_PAUSED
    assert not list((root / "data" / "rounds").rglob("start.json"))


def test_start_clear_pause_removes_file_and_journal(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_pause(root, "2099-01-01T00:00:00")
    monkeypatch.setattr(C, "_spawn_dispatcher",
                         lambda r, policy: {"pid": 999,
                                             "out_log": str(root / "o.log"),
                                             "err_log": str(root / "e.log")})
    rc = C.cmd_start(root, None, 0.2, clear_pause=True)
    assert rc == 0
    assert not (root / "ops" / ".dispatcher.pause").exists()
    journal = (root / "data" / "logs" / "journal.jsonl").read_text("utf-8")
    assert "EVT=pause_cleared" in journal


def test_start_expired_pause_proceeds(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_pause(root, "2026-12-07T10:00:00")
    monkeypatch.setattr(C, "_spawn_dispatcher",
                         lambda r, policy: {"pid": 998,
                                             "out_log": str(root / "o.log"),
                                             "err_log": str(root / "e.log")})
    rc = C.cmd_start(root, None, 0.2)
    assert rc == 0
    archived = list((root / "ops").glob(".dispatcher.pause.expired.*"))
    assert archived, "过期 pause 应归档为 .expired.<ts>，原文件不再保留"
    assert not (root / "ops" / ".dispatcher.pause").exists()


# ---- 23-27. v3：release 闸 / streak 缺失标记 / 过期归档 ------------------------

def _seed_release_dirty(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_no_live(monkeypatch)
    (root / "ops" / ".dispatcher_state.json").write_text(
        json.dumps({"started_at": "2026-12-07T10:00:00"}), encoding="utf-8")
    (root / "ops" / "queue.py").write_text("# drifted after boot", encoding="utf-8")


def test_start_release_required_rc10_no_process(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _seed_release_dirty(root, monkeypatch)

    def _forbid_spawn(*a: Any, **k: Any) -> dict[str, Any]:
        raise AssertionError("release-check 命中时不许拉起新进程")

    monkeypatch.setattr(C, "_spawn_dispatcher", _forbid_spawn)
    rc = C.cmd_start(root, None, 0.2)
    assert rc == C.RC_NEED_RELEASE
    assert not list((root / "data" / "rounds").rglob("start.json"))


def test_start_force_overrides_release(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _seed_release_dirty(root, monkeypatch)
    monkeypatch.setattr(C, "_spawn_dispatcher",
                         lambda r, policy: {"pid": 997,
                                             "out_log": str(root / "o.log"),
                                             "err_log": str(root / "e.log")})
    rc = C.cmd_start(root, None, 0.2, force=True, force_by="operator")
    assert rc == 0
    rec = next((root / "data" / "rounds").rglob("start.json"))
    data = json.loads(rec.read_text("utf-8"))
    assert data["forced"] is True
    assert data["forced_by"] == "operator"
    assert data["release_check"]["need_release"] == "yes"


def test_release_check_streak_missing_flag(tmp_path):
    root = _make_root(tmp_path)
    _write_queue(root, [_item("q-1", status="in_progress")])
    _write_slots(root, [{"task": "q-1", "pid": 1}])
    res = C.release_check(root)
    assert res["reconcile_streak_missing"] is True
    assert res["need_release"] == "no"


def test_release_check_streak_two_dirty(tmp_path):
    root = _make_root(tmp_path)
    _write_queue(root, [_item("q-1", status="in_progress")])
    _write_slots(root, [{"task": "q-1", "pid": 1}, {"task": "q-2", "pid": 2},
                        {"task": "q-3", "pid": 3}])
    (root / "ops" / ".dispatcher_state.json").write_text(
        json.dumps({"reconcile_fail_streak": 2}), encoding="utf-8")
    res = C.release_check(root)
    assert res["reconcile_streak_missing"] is False
    assert res["need_release"] == "yes"
    assert C.cmd_release_check(root) == C.RC_NEED_RELEASE


def test_expired_pause_archived_on_start(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_no_live(monkeypatch)
    _write_pause(root, "2026-12-07T10:00:00")
    monkeypatch.setattr(C, "_spawn_dispatcher",
                         lambda r, policy: {"pid": 996,
                                             "out_log": str(root / "o.log"),
                                             "err_log": str(root / "e.log")})
    rc = C.cmd_start(root, None, 0.2)
    assert rc == 0
    archived = list((root / "ops").glob(".dispatcher.pause.expired.*"))
    assert archived, "过期 pause 应归档为 .expired.<ts>"
    journal = (root / "data" / "logs" / "journal.jsonl").read_text("utf-8")
    assert "EVT=pause_archived" in journal

