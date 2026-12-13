"""ops/incident.py 单测：安全自愈白名单逐条 + only-report 模式判出且不改。

口径：
- 队列/槽位/状态/journal 全部经环境变量注入临时目录，绝不碰生产台账；
- 诊断只读：跑检查前后队列文件哈希必须一致；
- 自愈幂等：同一症状连跑两次 apply，第二次不再产生 ok 动作。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses 需要按 __module__ 回查模块字典
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    queue_p = tmp_path / "queue.json"
    slots_p = tmp_path / "slots.json"
    state_p = tmp_path / "state.json"
    logdir = tmp_path / "logs"
    logdir.mkdir()
    journal_p = tmp_path / "journal.jsonl"

    monkeypatch.setenv("AQS_QUEUE_PATH", str(queue_p))
    monkeypatch.setenv("AQS_SLOTS_PATH", str(slots_p))
    monkeypatch.setenv("AQS_DISPATCHER_SLOTS", str(slots_p))
    monkeypatch.setenv("AQS_DISPATCHER_STATE", str(state_p))
    monkeypatch.setenv("INCIDENT_QUEUE_PATH", str(queue_p))
    monkeypatch.setenv("INCIDENT_SLOTS_PATH", str(slots_p))
    monkeypatch.setenv("INCIDENT_STATE_PATH", str(state_p))
    monkeypatch.setenv("INCIDENT_LOG_DIR", str(logdir))
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(journal_p))

    inc = _load_module("incident_under_test", OPS / "incident.py")
    # 队列兄弟模块在本次用例进程内惰性加载；先取出来便于打补丁隔离副作用。
    qmod = inc._sibling("queue", "queue.py")
    if qmod is not None:
        qmod.wake_dispatcher = lambda *a, **k: None  # 不碰生产唤醒哨兵
    return inc, tmp_path, queue_p, slots_p, state_p, journal_p


def _write_queue(path: Path, items: list[dict]) -> None:
    path.write_text(
        json.dumps({"version": 1, "seq": len(items), "items": items, "meta": {}},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_slots(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_snapshot(inc, queue_p, slots_p, state_p):
    snap = inc.Snapshot.load()
    # 供给/派工口径在单测里直接喂确定性快照，不回读生产 backlog。
    snap.plan_view = None
    snap.dispatch = {}
    return snap


# ── 注册表与安全分级 ──────────────────────────────────────────────────────────

def test_registry_covers_frozen_ids(env):
    inc, *_ = env
    ids = [fid for fid, _ in inc.CHECKS]
    expected = ["F-01", "F-02", "F-03", "F-04", "F-05", "F-06", "F-07", "F-08",
                "F-09", "F-10", "F-12", "F-13", "F-14", "F-15", "F-16", "F-17",
                "F-19", "F-24"]
    assert ids == expected
    assert inc.SAFE_HEAL == frozenset({"F-02", "F-05", "F-07"})


# ── F-01：空 files 独占全仓（only-report）──────────────────────────────────────

def test_f01_empty_files_holds_all_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    old = (datetime.now() - timedelta(minutes=10)).isoformat(timespec="seconds")
    _write_queue(queue_p, [{
        "id": "q-478", "status": "in_progress", "files": {},
        "claimed_by": "tick:q-478", "claimed_at": old, "holder_pid": 0,
    }])
    _write_slots(slots_p, [])
    _write_state(state_p, {"max_parallel": 8})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    snap.dispatch = {"claimable": 9}

    before = _sha(queue_p)
    res = inc.check_f01(snap)
    after = _sha(queue_p)

    assert res.status == inc.CONFIRMED
    assert res.needs_human is True
    assert res.id not in inc.SAFE_HEAL
    assert "q-478" in res.summary
    assert before == after  # 诊断只读，没动队列


# ── F-02：僵尸 in_progress（可自动，幂等）────────────────────────────────────

def test_f02_zombie_lease_heals_then_idempotent(env):
    inc, tmp, queue_p, slots_p, state_p, journal_p = env
    old = (datetime.now() - timedelta(minutes=10)).isoformat(timespec="seconds")
    _write_queue(queue_p, [
        {"id": "q-500", "status": "in_progress", "files": ["research/x.py"],
         "claimed_by": "tick:q-500", "claimed_at": old, "holder_pid": 999999},
        {"id": "q-501", "status": "pending", "files": ["research/y.py"]},
    ])
    _write_slots(slots_p, [])
    _write_state(state_p, {"max_parallel": 8})

    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    res = inc.check_f02(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is False
    assert res.heal_kind == "release_lease"

    actions = inc._heal_f02(snap, apply=True)
    assert len(actions) == 1
    assert actions[0].result == "ok"
    assert actions[0].target == "q-500"

    data = json.loads(queue_p.read_text(encoding="utf-8"))
    by_id = {i["id"]: i for i in data["items"]}
    assert by_id["q-500"]["status"] == "pending"
    assert by_id["q-500"]["claimed_by"] is None
    # 旁边待办原样保留
    assert by_id["q-501"]["status"] == "pending"

    # 第二次 apply：已清干净，不再产生 ok 动作（幂等）
    snap2 = inc.Snapshot.load()
    actions2 = inc._heal_f02(snap2, apply=True)
    assert [a for a in actions2 if a.result == "ok"] == []


# ── F-05：真饥荒告警缺失（可自动补发，幂等）──────────────────────────────────

def test_f05_famine_alert_heals_then_idempotent(env):
    inc, tmp, queue_p, slots_p, state_p, journal_p = env
    _write_queue(queue_p, [])
    _write_slots(slots_p, [])
    _write_state(state_p, {})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    snap.plan_view = {"claimable": 0, "dispatchable": 0, "floor": 8, "ready": 0}
    snap.journal_recent = []

    res = inc.check_f05(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is False
    assert res.heal_kind == "famine_alert"

    actions = inc._heal_f05(snap, apply=True)
    assert actions[0].result == "ok"
    text = journal_p.read_text(encoding="utf-8")
    assert "famine_alert" in text

    # 第二次：窗口内已有告警 → refused(already_ok)
    snap2 = inc.Snapshot.load()
    snap2.plan_view = {"claimable": 0, "dispatchable": 0, "floor": 8, "ready": 0}
    snap2.journal_recent = journal_p.read_text(encoding="utf-8").splitlines()
    actions2 = inc._heal_f05(snap2, apply=True)
    assert actions2[0].result == "refused"
    assert actions2[0].reason == "already_ok"


# ── F-07：drain 超时僵尸槽位（可自动摘除，幂等，不动其它）────────────────────

def test_f07_zombie_slot_pruned_then_idempotent(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    _write_queue(queue_p, [
        {"id": "q-395", "status": "in_progress", "files": ["scripts/a.bat"],
         "claimed_by": "tick:q-395", "holder_pid": 12345},
        {"id": "q-600", "status": "done", "files": []},
    ])
    _write_slots(slots_p, [
        {"pid": 12345, "task": "q-395", "log": "live.log", "source": "handle"},
        {"pid": None, "task": "q-600", "log": None},
    ])
    _write_state(state_p, {"max_parallel": 8})

    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    res = inc.check_f07(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is False
    assert [z["task"] for z in res.evidence["zombies"]] == ["q-600"]

    actions = inc._heal_f07(snap, apply=True)
    assert len(actions) == 1
    assert actions[0].result == "ok"
    assert actions[0].target == "q-600"

    rows = json.loads(slots_p.read_text(encoding="utf-8"))
    assert [r["task"] for r in rows] == ["q-395"]
    # 活槽位字段原样保留
    assert rows[0]["pid"] == 12345 and rows[0]["log"] == "live.log"

    # 第二次：已无僵尸 → refused(already_ok)
    snap2 = inc.Snapshot.load()
    actions2 = inc._heal_f07(snap2, apply=True)
    assert actions2[0].result == "refused"
    assert actions2[0].reason == "already_ok"


# ── only-report 模式：判出且不自动改 ──────────────────────────────────────────

def test_f03_supply_divergence_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    _write_queue(queue_p, [])
    _write_slots(slots_p, [])
    _write_state(state_p, {})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    snap.plan_view = {"claimable": 5}
    snap.dispatch = {"claimable": 2}
    res = inc.check_f03(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is True


def test_f04_false_idle_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    _write_queue(queue_p, [])
    _write_slots(slots_p, [])
    _write_state(state_p, {"idle_rounds": 4, "last_action": "wait"})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    snap.dispatch = {"claimable": 3}
    res = inc.check_f04(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is True


def test_f08_oversell_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    items = [{"id": f"q-{i}", "status": "in_progress", "files": []} for i in range(9)]
    _write_queue(queue_p, items)
    _write_slots(slots_p, [])
    _write_state(state_p, {"max_parallel": 8})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    before = _sha(queue_p)
    res = inc.check_f08(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is True
    assert before == _sha(queue_p)  # 不自动杀、不自动收口


def test_f13_slot_queue_mismatch_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    running = [{"id": f"q-{i}", "status": "in_progress"} for i in range(5)]
    _write_queue(queue_p, running)
    _write_slots(slots_p, [{"pid": 1, "task": "q-0"}, {"pid": 2, "task": "q-1"},
                           {"pid": 3, "task": "q-2"}])
    _write_state(state_p, {"max_parallel": 8})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    res = inc.check_f13(snap)
    assert res.status == inc.CONFIRMED
    assert res.evidence["in_progress_missing_slot"] == ["q-3", "q-4"]
    assert res.needs_human is True


def test_f14_owner_mismatch_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    _write_queue(queue_p, [
        {"id": "q-100", "status": "in_progress", "claimed_by": "tick:q-099",
         "holder_pid": 0},
        {"id": "q-099", "status": "done"},
    ])
    _write_slots(slots_p, [])
    _write_state(state_p, {})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    res = inc.check_f14(snap)
    assert res.status == inc.CONFIRMED
    assert res.evidence["problems"][0]["kind"] == "claims_done_task"
    assert res.needs_human is True


def test_f12_corrupt_queue_report_only(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    queue_p.write_text("{not json", encoding="utf-8")
    slots_p.write_text("[]", encoding="utf-8")
    state_p.write_text("{}", encoding="utf-8")
    snap = inc.Snapshot.load()
    res = inc.check_f12(snap)
    assert res.status == inc.CONFIRMED
    assert res.needs_human is True
    # 绝不自动覆盖：坏文件原样留着
    assert queue_p.read_text(encoding="utf-8") == "{not json"


def test_f09_same_tree_launcher_child_counts_one(env):
    inc, *_ = env
    rows = [
        {"pid": 40836, "ppid": 900,
         "cmdline": r".venv\Scripts\python.exe ops\dispatcher.py --loop --max-parallel 8"},
        {"pid": 10536, "ppid": 40836,
         "cmdline": r".venv\Scripts\python.exe ops\dispatcher.py --loop --max-parallel 8"},
    ]
    assert inc._instance_roots(rows) == [40836]
    assert inc._is_dispatcher_cmdline("提示词里提到 ops/dispatcher.py 唤起的自动 tick") is False


def test_f09_two_independent_roots_count_multi(env):
    inc, *_ = env
    rows = [
        {"pid": 111, "ppid": 1, "cmdline": r"python ops\dispatcher.py --loop"},
        {"pid": 222, "ppid": 1, "cmdline": r"python ops\dispatcher.py --loop"},
    ]
    assert inc._instance_roots(rows) == [111, 222]


def test_f07_clean_when_no_zombie(env):
    inc, tmp, queue_p, slots_p, state_p, _ = env
    _write_queue(queue_p, [{"id": "q-1", "status": "in_progress", "holder_pid": 1}])
    _write_slots(slots_p, [{"pid": 1, "task": "q-1"}])
    _write_state(state_p, {})
    snap = _load_snapshot(inc, queue_p, slots_p, state_p)
    res = inc.check_f07(snap)
    assert res.status == inc.OK
