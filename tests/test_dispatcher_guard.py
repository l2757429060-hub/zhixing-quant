"""tests/test_dispatcher_guard.py — 派工器「不该挂」的契约

两条线：
- dispatcher 的默认并发必须顶格（用户 2026-12-07：默认最大并发），且仍可用
  --max-parallel / AQS_MAX_PARALLEL 降下来。
- 外部守护 dispatcher_guard 的判断表：谁算活着、什么错该修依赖、什么错只能报人、
  停机开关与退避窗口内不许起进程。全部用注入，不碰真实进程。
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dispatcher_for_guard_test", "ops/dispatcher.py")
gd = _load("dispatcher_guard_under_test", "ops/dispatcher_guard.py")


# ---------------------------------------------------------------- 默认最大并发

def test_default_parallel_is_hard_cap(monkeypatch):
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    assert dp.default_parallel() == dp.MAX_PARALLEL == 8


def test_default_parallel_env_override_and_clamp(monkeypatch):
    monkeypatch.setenv("AQS_MAX_PARALLEL", "3")
    assert dp.default_parallel() == 3
    monkeypatch.setenv("AQS_MAX_PARALLEL", "99")
    assert dp.default_parallel() == dp.MAX_PARALLEL
    monkeypatch.setenv("AQS_MAX_PARALLEL", "0")
    assert dp.default_parallel() == 1
    monkeypatch.setenv("AQS_MAX_PARALLEL", "not-a-number")
    assert dp.default_parallel() == dp.MAX_PARALLEL


# ---------------------------------------------------------------- 报错归类

def test_classify_missing_module():
    kind, detail = gd.classify("Traceback (most recent call last):\nModuleNotFoundError: No module named 'pandas'")
    assert kind == "missing_module"
    assert "pandas" in detail


def test_classify_syntax_is_not_repairable():
    assert gd.classify("  File \"ops/queue.py\", line 3\nSyntaxError: invalid syntax")[0] == "syntax"


def test_classify_ok_and_other():
    assert gd.classify("派工器：存活（pid 1，心跳 0s）｜停机开关=无")[0] == "ok"
    assert gd.classify("something exploded")[0] == "other"
    assert gd.classify("")[0] == "ok"


# ---------------------------------------------------------------- 探活

def test_probe_counts_live_pid(tmp_path):
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    orig = gd.LOCK
    gd.LOCK = lock
    try:
        pr = gd.probe()
        assert pr["alive"] is True
        assert pr["pid"] == os.getpid()
    finally:
        gd.LOCK = orig


def test_probe_dead_pid(tmp_path, monkeypatch):
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("999999", encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    monkeypatch.setattr(gd, "DISPATCHER_STATE", tmp_path / "dispatcher_state.json")
    assert gd.probe()["alive"] is False


# ---------------------------------------------------------------- 主流程边界

def _isolate_paths(tmp_path, monkeypatch):
    off = tmp_path / ".dispatcher_off"
    monkeypatch.setattr(gd, "OFF", off)
    monkeypatch.setattr(gd, "STATE", tmp_path / "guard_state.json")
    monkeypatch.setattr(gd, "GUARD_LOCK", tmp_path / "guard.lock")
    monkeypatch.setattr(gd, "LOCK", tmp_path / ".dispatcher.lock")
    # 运行态台账 / 队列 / stop 信号全部隔离到 tmp，不读真实 queue.json 与 state
    monkeypatch.setattr(gd, "DISPATCHER_STATE", tmp_path / "dispatcher_state.json")
    monkeypatch.setattr(gd, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(gd, "STOP", tmp_path / ".dispatcher.stop")
    # 主流程测试不碰真实进程表：固定成「干净的单实例」，多开检测另有专测
    monkeypatch.setattr(gd, "instance_check", lambda table=None: {
        "instances": 1, "roots": [], "pids": [], "conflicts": [], "checked": True})
    return off


# ---------------------------------------------------------------- 多开检测（q-400）

def _lock(tmp_path, monkeypatch, pid: int, alive: bool = True):
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text(str(pid), encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    monkeypatch.setattr(gd, "_pid_alive", lambda p: bool(alive and p == pid))


def _disp(pid: int, ppid: int = 1) -> dict:
    return {"pid": pid, "ppid": ppid,
            "cmdline": f"D:\\Projects\\a-share-quant-selector\\.venv\\Scripts\\pythonw.exe "
                       f"-u D:\\Projects\\a-share-quant-selector\\ops\\dispatcher.py --loop --max-parallel 8"}


def test_is_dispatcher_cmdline_rejects_tick_prompt():
    """tick 提示词原文里就含 "ops/dispatcher.py 唤起的自动 tick"，不能算成派工器。"""
    tick = ('"C:\\Program Files\\Doubao\\doubao.exe" --prompt "这是 ops/dispatcher.py 唤起的自动 tick'
            '（无人值守，没有人在旁边确认）"')
    assert gd.is_dispatcher_cmdline(tick) is False
    assert gd.is_dispatcher_cmdline(_disp(1)["cmdline"]) is True
    assert gd.is_dispatcher_cmdline("") is False


def test_is_dispatcher_cmdline_accepts_relative_path_launch():
    """相对路径启动的持锁派工器要认出来（2026-12-08 03:34 假「归属冲突」的根因）。"""
    rel = '"D:\\x\\.venv\\Scripts\\python.exe" ops/dispatcher.py --loop --max-parallel 4'
    assert gd.is_dispatcher_cmdline(rel) is True
    dotted = '"python.exe" .\\ops\\dispatcher.py --loop'
    assert gd.is_dispatcher_cmdline(dotted) is True
    # 绝对路径/带 -u 的旧形态继续认。
    assert gd.is_dispatcher_cmdline('"python.exe" -u "D:\\x\\ops\\dispatcher.py" --loop') is True
    # 相对形式只认 argv[1]：提示词里提到该路径的 tick 进程仍不算。
    promptish = '"doubao.exe" --prompt "这是 ops/dispatcher.py 唤起的自动 tick"'
    assert gd.is_dispatcher_cmdline(promptish) is False


def test_instance_check_single(tmp_path, monkeypatch):
    _lock(tmp_path, monkeypatch, 500)
    inst = gd.instance_check([_disp(500)])
    assert inst["checked"] is True
    assert inst["instances"] == 1
    assert inst["roots"] == [500]
    assert inst["conflicts"] == []


def test_instance_check_launcher_and_child_count_as_one(tmp_path, monkeypatch):
    """.venv\\Scripts\\pythonw.exe 只是启动器，会再 exec 一个子进程（实测 30328→31392）。"""
    _lock(tmp_path, monkeypatch, 31392)
    table = [_disp(30328, ppid=1740), _disp(31392, ppid=30328)]
    inst = gd.instance_check(table)
    assert inst["instances"] == 1
    assert inst["roots"] == [30328]
    assert sorted(inst["pids"]) == [30328, 31392]
    assert inst["conflicts"] == []


def test_instance_check_two_instances_warns(tmp_path, monkeypatch):
    _lock(tmp_path, monkeypatch, 500)
    inst = gd.instance_check([_disp(500, ppid=1), _disp(600, ppid=2)])
    assert inst["instances"] == 2
    assert inst["roots"] == [500, 600]
    assert any("多开" in c for c in inst["conflicts"])


def test_instance_check_lock_owner_conflict(tmp_path, monkeypatch):
    """锁里的 pid 活着但不是派工器命令行 —— 这才是「无锁僵尸/双实例」的典型形态。"""
    _lock(tmp_path, monkeypatch, 900)
    table = [_disp(500), {"pid": 900, "ppid": 1, "cmdline": "C:\\Windows\\System32\\notepad.exe"}]
    inst = gd.instance_check(table)
    assert inst["instances"] == 1
    assert any("归属冲突" in c for c in inst["conflicts"])


def test_instance_check_no_table_is_unknown(tmp_path, monkeypatch):
    """拿不到进程表时给 None，不补 0 —— 0 会被误读成「确实没有实例」。"""
    _lock(tmp_path, monkeypatch, 500)
    inst = gd.instance_check([])
    assert inst["checked"] is False
    assert inst["instances"] is None
    assert inst["conflicts"] == []


def test_instance_warn_journals_once_per_cooldown(tmp_path, monkeypatch):
    monkeypatch.setattr(gd, "STATE", tmp_path / "guard_state.json")
    monkeypatch.setattr(gd, "LOCK", tmp_path / "lock")
    calls = []
    monkeypatch.setattr(gd, "journal", lambda action, detail, **k: calls.append((action, detail)))
    inst = {"instances": 2, "roots": [500, 600], "conflicts": ["多开 2 个实例（root pid 500, 600）"]}
    assert gd._instance_warn(inst) is True
    assert gd._instance_warn(inst) is False          # 30 分钟冷却内不重复刷
    assert len(calls) == 1 and calls[0][0] == "warn"
    inst2 = {"instances": 2, "roots": [500, 700], "conflicts": ["多开 2 个实例（root pid 500, 700）"]}
    assert gd._instance_warn(inst2) is True           # 说法变了要重新报
    assert len(calls) == 2


def test_once_json_carries_instances(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe", lambda: {"alive": True, "pid": 123, "age_s": 1, "lock_exists": True})
    monkeypatch.setattr(gd, "instance_check", lambda table=None: {
        "instances": 2, "roots": [1, 2], "pids": [1, 2],
        "conflicts": ["多开 2 个实例（root pid 1, 2）"], "checked": True})
    res = gd.once()
    assert res["status"] == "alive"
    assert res["instances"] == 2
    assert res["instance_roots"] == [1, 2]
    assert res["instance_conflicts"]


def test_once_respects_off_switch(tmp_path, monkeypatch):
    off = _isolate_paths(tmp_path, monkeypatch)
    off.write_text("quota", encoding="utf-8")
    res = gd.once()
    assert res["status"] == "off"


def test_once_alive_never_spawns(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe", lambda: {"alive": True, "pid": 123, "age_s": 1, "lock_exists": True})
    called = {"spawn": 0}
    monkeypatch.setattr(gd, "spawn", lambda *a, **k: called.__setitem__("spawn", called["spawn"] + 1) or 1)
    assert gd.once()["status"] == "alive"
    assert called["spawn"] == 0


def test_once_backoff_blocks_rapid_restart(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe", lambda: {"alive": False, "pid": 0, "age_s": 9999, "lock_exists": True})
    gd.save_state({"last_attempt": datetime.now().isoformat(timespec="seconds"), "fails": 1})
    called = {"spawn": 0}
    monkeypatch.setattr(gd, "spawn", lambda *a, **k: called.__setitem__("spawn", called["spawn"] + 1) or 1)
    assert gd.once()["status"] == "backoff"
    assert called["spawn"] == 0


def test_once_broken_code_reports_instead_of_looping(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe", lambda: {"alive": False, "pid": 0, "age_s": 9999, "lock_exists": False})
    monkeypatch.setattr(gd, "doctor", lambda: {"ok": False, "kind": "syntax", "detail": "queue.py: invalid syntax", "broken": ["queue.py"]})
    called = {"spawn": 0, "journal": []}
    monkeypatch.setattr(gd, "spawn", lambda *a, **k: called.__setitem__("spawn", called["spawn"] + 1) or 1)
    monkeypatch.setattr(gd, "journal", lambda action, detail, **k: called["journal"].append((action, detail)))
    res = gd.once()
    assert res["status"] == "broken"
    assert called["spawn"] == 0            # 坏文件重启一百次也是同一个错
    assert any(a == "error" for a, _ in called["journal"])


def test_once_missing_dependency_triggers_one_repair(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe", lambda: {"alive": False, "pid": 0, "age_s": 9999, "lock_exists": False})
    calls = {"repair": 0, "spawn": 0}

    def doctor():
        # 第一次体检报缺依赖，修完就好
        return {"ok": calls["repair"] > 0, "kind": "missing_module", "detail": "pandas", "broken": []}

    def repair(*a, **k):
        calls["repair"] += 1
        return True, "installed"

    def spawn(*a, **k):
        calls["spawn"] += 1
        return 4321

    monkeypatch.setattr(gd, "doctor", doctor)
    monkeypatch.setattr(gd, "repair_env", repair)
    monkeypatch.setattr(gd, "spawn", spawn)
    monkeypatch.setattr(gd, "wait_beat", lambda pid, **k: True)
    res = gd.once()
    assert res["status"] == "revived"
    assert calls["repair"] == 1
    assert calls["spawn"] == 1


def test_wait_beat_gives_up_on_dead_pid(monkeypatch, tmp_path):
    monkeypatch.setattr(gd, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(gd, "_pid_alive", lambda pid: False)
    assert gd.wait_beat(1234, timeout=1) is False


# ---------------------------------------------------------------- 锁归属三重校验

def test_lock_audit_dead_pid_is_stale(tmp_path, monkeypatch):
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("999999", encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    audit = gd.lock_audit()
    assert audit["stale"] is True
    assert audit["alive"] is False


def test_lock_audit_legacy_alive_pid_not_reuse(tmp_path, monkeypatch):
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    audit = gd.lock_audit()
    assert audit["alive"] is True
    assert audit["stale"] is False
    assert any("legacy" in c for c in audit["checks"])


def test_lock_audit_pid_reuse_epoch_mismatch(tmp_path, monkeypatch):
    """pid 复用：锁内启动时间是两小时前，现存同 pid 进程刚起来 → 锁不可信。"""
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text(f"{os.getpid()}|{time.time() - 7200}|2026-12-07T08:00:00", encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    audit = gd.lock_audit()
    assert audit["stale"] is True
    assert "复用" in audit["reason"]


def test_lock_audit_reboot_residual_dead_lock(tmp_path, monkeypatch):
    """机器重启后残留的死锁：pid 不存活 → 陈旧锁。"""
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("88888|1700000000|2026-12-06T20:00:00", encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    audit = gd.lock_audit()
    assert audit["stale"] is True
    assert audit["alive"] is False


# ---------------------------------------------------------------- 协议状态与队列口径

def test_protocol_state_missing_phase_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(gd, "DISPATCHER_STATE", tmp_path / "state.json")
    assert gd.protocol_state() is None
    (tmp_path / "state.json").write_text(
        '{"launches": {}, "last_check_at": "2026-12-07T10:00:00"}', encoding="utf-8")
    assert gd.protocol_state() is None


def test_protocol_state_parses_b1_fields(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    p.write_text(json.dumps({"pid": 35296, "phase": "running",
                             "started_at": "2026-12-07T09:00:00",
                             "slots": [], "updated_at": "2026-12-07T10:00:00"}), encoding="utf-8")
    monkeypatch.setattr(gd, "DISPATCHER_STATE", p)
    proto = gd.protocol_state()
    assert proto["phase"] == "running" and proto["pid"] == 35296


def test_queue_in_progress_count(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    p.write_text(json.dumps({"items": [
        {"id": "q-1", "status": "in_progress"},
        {"id": "q-2", "status": "in_progress"},
        {"id": "q-3", "status": "done"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(gd, "QUEUE", p)
    assert gd.queue_in_progress() == 2


# ---------------------------------------------------------------- 重启门控

def _write_state(tmp_path, monkeypatch, **fields):
    p = tmp_path / "dispatcher_state.json"
    p.write_text(json.dumps(fields), encoding="utf-8")
    monkeypatch.setattr(gd, "DISPATCHER_STATE", p)


def test_gate_ok_after_protocol_stopped_and_empty_queue(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    _write_state(tmp_path, monkeypatch, phase="stopped", pid=111,
                 updated_at="2026-12-07T10:00:00")
    gate = gd.restart_gate(111)
    assert gate["ok"] is True and gate["mode"] == "protocol-stopped"


def test_gate_blocks_while_draining_with_running_tasks(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    _write_state(tmp_path, monkeypatch, phase="draining", pid=222)
    qp = tmp_path / "queue.json"
    qp.write_text(json.dumps({"items": [{"id": "q-9", "status": "in_progress"}]}), encoding="utf-8")
    monkeypatch.setattr(gd, "QUEUE", qp)
    monkeypatch.setattr(gd, "_pid_alive", lambda pid: True)
    gate = gd.restart_gate(222)
    assert gate["ok"] is False and gate["gone"] is False


def test_gate_ok_legacy_dead_pid_empty_queue(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "_pid_alive", lambda pid: False)
    gate = gd.restart_gate(333)
    assert gate["ok"] is True and gate["mode"] == "legacy-pid-dead"


def test_gate_blocks_legacy_alive_old_instance(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "_pid_alive", lambda pid: True)
    gate = gd.restart_gate(444)
    assert gate["ok"] is False and gate["mode"] == "old-alive"


# ---------------------------------------------------------------- 探活口径

def test_probe_fresh_state_counts_alive(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    _write_state(tmp_path, monkeypatch, last_check_at=gd._ts())
    pr = gd.probe()
    assert pr["alive"] is True and pr["state_fresh"] is True


def test_probe_stale_state_and_dead_pid_not_alive(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    _write_state(tmp_path, monkeypatch, last_check_at="2026-12-07T08:00:00")
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("999999", encoding="utf-8")
    monkeypatch.setattr(gd, "LOCK", lock)
    monkeypatch.setattr(gd, "_pid_alive", lambda pid: False)
    pr = gd.probe()
    assert pr["alive"] is False


# ---------------------------------------------------------------- 退避

def test_backoff_exponential_capped():
    assert gd.backoff_seconds(1) == 60
    assert gd.backoff_seconds(2) == 120
    assert gd.backoff_seconds(3) == 240
    assert gd.backoff_seconds(10) == gd.MAX_GAP


# ---------------------------------------------------------------- 幂等：连调多次只起一个派工器

def test_once_idempotent_repeated_calls_single_spawn(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "doctor", lambda: {"ok": True, "kind": "ok", "detail": "", "broken": []})
    monkeypatch.setattr(gd, "restart_gate",
                         lambda old_pid: {"ok": True, "gone": True, "mode": "legacy-pid-dead",
                                          "in_progress": 0, "reason": "ok"})
    monkeypatch.setattr(gd, "wait_beat", lambda pid, **k: True)
    calls = {"spawn": 0}

    def probe():
        # 第一次探到死，spawn 后后续探活都算活
        if calls["spawn"] == 0:
            return {"alive": False, "pid": 0, "age_s": 999, "lock_exists": False}
        return {"alive": True, "pid": 4321, "age_s": 1, "lock_exists": True}

    def spawn(*a, **k):
        calls["spawn"] += 1
        return 4321

    monkeypatch.setattr(gd, "probe", probe)
    monkeypatch.setattr(gd, "spawn", spawn)
    monkeypatch.setattr(gd, "journal", lambda *a, **k: None)
    for _ in range(3):
        gd.once()
    assert calls["spawn"] == 1


# ---------------------------------------------------------------- 受控重启：旧实例还在则只请求 drain，不双开

def test_once_blocks_and_requests_drain_when_old_alive(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe",
                        lambda: {"alive": False, "pid": 222, "age_s": 999, "lock_exists": True})
    monkeypatch.setattr(gd, "doctor", lambda: {"ok": True, "kind": "ok", "detail": "", "broken": []})
    monkeypatch.setattr(gd, "_pid_alive", lambda pid: True)
    _write_state(tmp_path, monkeypatch, phase="draining", pid=222)
    qp = tmp_path / "queue.json"
    qp.write_text(json.dumps({"items": [{"id": "q-9", "status": "in_progress"}]}), encoding="utf-8")
    monkeypatch.setattr(gd, "QUEUE", qp)
    spawned = {"n": 0}
    monkeypatch.setattr(gd, "spawn",
                        lambda *a, **k: spawned.__setitem__("n", spawned["n"] + 1) or 1)
    monkeypatch.setattr(gd, "journal", lambda *a, **k: None)
    res = gd.once()
    assert res["status"] in ("waiting", "draining")
    assert spawned["n"] == 0
    assert gd.STOP.exists()      # 已写 stop 信号请旧实例 drain


# ---------------------------------------------------------------- 依赖修复失败报红

def test_once_repair_failure_reports_red(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(gd, "probe",
                        lambda: {"alive": False, "pid": 0, "age_s": 999, "lock_exists": False})
    calls = {"repair": 0, "spawn": 0, "journal": []}

    def doctor():
        return {"ok": calls["repair"] > 0, "kind": "missing_module", "detail": "pandas", "broken": []}

    monkeypatch.setattr(gd, "doctor", doctor)
    monkeypatch.setattr(gd, "repair_env", lambda *a, **k: (False, "pip rc=1"))
    monkeypatch.setattr(gd, "spawn",
                        lambda *a, **k: calls.__setitem__("spawn", calls["spawn"] + 1) or 1)
    monkeypatch.setattr(gd, "journal",
                        lambda action, detail, **k: calls["journal"].append(action))
    res = gd.once()
    assert res["status"] == "broken"
    assert calls["spawn"] == 0
    assert "error" in calls["journal"]


# ---------------------------------------------------------------- guard 自身单实例：陈旧锁接管留痕

def test_guard_lock_stale_takeover_journals(tmp_path, monkeypatch):
    monkeypatch.setattr(gd, "GUARD_LOCK", tmp_path / "guard.lock")
    (tmp_path / "guard.lock").write_text("999999", encoding="utf-8")   # 残留死锁
    logs = []
    monkeypatch.setattr(gd, "journal", lambda action, detail, **k: logs.append((action, detail)))
    assert gd._guard_lock_acquire() is True
    assert any("陈旧 guard 锁" in d for _, d in logs)
    gd._guard_lock_release()
    assert not (tmp_path / "guard.lock").exists()
