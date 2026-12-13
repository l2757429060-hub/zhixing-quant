"""tests/test_unattended_soak.py — 证据采样器 ops/unattended_soak.py 的纯逻辑单测

不连真实进程、不读生产队列：所有取数入口都可被 monkeypatch 到 tmp_path。
覆盖：队列/槽位计数、探活年龄、命令行匹配、日志事件解析、增量偏移、
实例父子链去重、快照 schema、采样器 pid 锁单实例。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_soak():
    spec = importlib.util.spec_from_file_location(
        "ops_unattended_soak", ROOT / "ops" / "unattended_soak.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def soak():
    return _load_soak()


# ──────────────────────── 计数口径 ────────────────────────


def test_queue_counts(soak):
    qdata = {"items": [
        {"status": "done"}, {"status": "done"}, {"status": "done"},
        {"status": "in_progress"}, {"status": "in_progress"},
        {"status": "pending"}, {"status": "pending"}, {"status": "pending"},
        {"status": "failed"},
    ]}
    counts = soak.queue_counts(qdata)
    assert counts == {"pending": 3, "in_progress": 2, "done": 3, "failed": 1, "total": 9}


def test_queue_counts_broken(soak):
    assert soak.queue_counts(None)["total"] == 0
    assert soak.queue_counts({"items": None})["pending"] == 0


def test_slots_count(soak):
    assert soak.slots_count([{"pid": 1}, {"pid": 2}]) == 2
    assert soak.slots_count(None) == 0
    assert soak.slots_count({"not": "a list"}) == 0


# ──────────────────────── 探活字段 ────────────────────────


def test_probe_state_no_state(soak):
    probe = soak.probe_state(None)
    assert probe["heartbeat_age_s"] is None
    assert probe["last_action"] is None


def test_probe_state_age(soak):
    past = (datetime.now() - timedelta(seconds=12)).isoformat(timespec="seconds")
    probe = soak.probe_state({"last_check_at": past, "last_action": "idle",
                              "last_reason": "可干 0 条"})
    assert probe["last_check_at"] == past
    assert probe["last_action"] == "idle"
    assert 11 <= probe["heartbeat_age_s"] <= 14


# ──────────────────────── 命令行匹配 ────────────────────────


def test_cmdline_dispatcher_loop_positive(soak):
    line = (r"D:\Projects\a-share-quant-selector\.venv\Scripts\pythonw.exe -u "
            r"D:\Projects\a-share-quant-selector\ops\dispatcher.py --loop --max-parallel 8")
    assert soak.is_dispatcher_loop_cmdline(line) is True


def test_cmdline_dispatcher_relative_path_loop(soak):
    """相对路径启动的 --loop 派工器要认出来（同 dispatcher_guard 03:34 假归属冲突）。"""
    line = r'"D:\x\.venv\Scripts\python.exe" ops/dispatcher.py --loop'
    assert soak.is_dispatcher_loop_cmdline(line) is True
    assert soak.is_dispatcher_loop_cmdline(r'"python.exe" .\ops\dispatcher.py --loop') is True


def test_cmdline_dispatcher_status_not_loop(soak):
    line = (r"python.exe D:\Projects\a-share-quant-selector\ops\dispatcher.py --status")
    assert soak.is_dispatcher_loop_cmdline(line) is False


def test_cmdline_tick_prompt_mentions_file(soak):
    # tick 提示词原文里含 "ops/dispatcher.py 唤起的自动 tick"，不是派工器进程
    line = r'node.exe doubao.cmd -p "这是 ops/dispatcher.py 唤起的自动 tick（无人值守）"'
    assert soak.is_dispatcher_loop_cmdline(line) is False


def test_cmdline_non_python(soak):
    line = r"node.exe D:\Projects\a-share-quant-selector\ops\dispatcher.py --loop"
    assert soak.is_dispatcher_loop_cmdline(line) is False


# ──────────────────────── 日志事件解析 ────────────────────────


def test_parse_log_events(soak):
    lines = [
        "09:42:26 supply｜可干 0、空槽 3，主动补货 rc=0｜REFILL +0（候选 9：x）",
        "09:57:34 supply｜可干 0、空槽 4，主动补货 rc=0｜REFILL +2（候选 3：y）",
        "09:15:40 launch｜q-390 某任务 → pid 35536 日志 x.log",
        "09:50:38 launch｜q-406 claim 前自动 board check → pid 7312 日志 y.log",
        "09:15:51 warn｜slot_task_mismatch｜派出 q-390，实际认领 无",
        "09:15:00 idle｜可干 0 条（12 条被 defer 挡住）（在跑 2/8）",
    ]
    events = soak.parse_log_events(lines)
    kinds = [e["kind"] for e in events]
    assert kinds == ["refill", "refill", "launch", "launch", "mismatch"]
    assert events[0]["added"] == 0
    assert events[1]["added"] == 2
    assert events[2]["task"] == "q-390" and events[2]["pid"] == 35536
    assert events[3]["kind"] == "launch" and events[3]["task"] == "q-406"


def test_read_new_log_lines_offset_and_truncation(soak, tmp_path):
    log = tmp_path / "dispatcher_main.log"
    log.write_text("line1\nline2\nline3\n", encoding="utf-8")
    lines, total = soak.read_new_log_lines(log, 0)
    assert lines == ["line1", "line2", "line3"]
    assert total == 3
    # 从第 1 行偏移再读，只拿到剩余
    lines2, _ = soak.read_new_log_lines(log, 1)
    assert lines2 == ["line2", "line3"]
    # 日志被截断（总行数 < 偏移）：从头重读，不报错
    log.write_text("fresh\n", encoding="utf-8")
    lines3, off3 = soak.read_new_log_lines(log, total)
    assert lines3 == ["fresh"]
    assert off3 == 1


# ──────────────────────── 实例去重 ────────────────────────


def test_dispatcher_instances_parent_child_dedup(soak):
    # 启动器 35296 exec 子进程 25688，同一棵树只算 1 个实例
    exe = r"D:\Projects\a-share-quant-selector\.venv\Scripts\pythonw.exe"
    table = [
        {"pid": 31800, "ppid": 0, "cmdline": "svchost.exe"},
        {"pid": 35296, "ppid": 31800,
         "cmdline": f"{exe} D:\\Projects\\a-share-quant-selector\\ops\\dispatcher.py --loop"},
        {"pid": 25688, "ppid": 35296,
         "cmdline": f"{exe} D:\\Projects\\a-share-quant-selector\\ops\\dispatcher.py --loop"},
    ]
    inst = soak.dispatcher_instances(table)
    assert inst["pids"] == [25688, 35296]
    assert inst["roots"] == [35296]
    assert inst["instances"] == 1


def test_dispatcher_instances_two_roots(soak):
    exe = r"D:\Projects\a-share-quant-selector\.venv\Scripts\pythonw.exe"
    table = [
        {"pid": 100, "ppid": 0,
         "cmdline": f"{exe} D:\\Projects\\a-share-quant-selector\\ops\\dispatcher.py --loop"},
        {"pid": 200, "ppid": 0,
         "cmdline": f"{exe} D:\\Projects\\a-share-quant-selector\\ops\\dispatcher.py --loop"},
    ]
    inst = soak.dispatcher_instances(table)
    assert inst["roots"] == [100, 200]
    assert inst["instances"] == 2


def test_dispatcher_instances_empty_table(soak):
    inst = soak.dispatcher_instances([])
    assert inst["instances"] is None


# ──────────────────────── 快照 schema（tmp 路径 + 打桩取数） ────────────────────────


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def test_build_snapshot_schema(soak, tmp_path, monkeypatch):
    queue_json = tmp_path / "queue.json"
    slots_json = tmp_path / ".slots.json"
    state_json = tmp_path / ".state.json"
    main_log = tmp_path / "dispatcher_main.log"
    jsonl_out = tmp_path / "unattended_ops.jsonl"

    _write_json(queue_json, {"items": [
        {"status": "done"}, {"status": "in_progress"}, {"status": "in_progress"},
        {"status": "pending"},
    ]})
    _write_json(slots_json, [{"pid": 1}, {"pid": 2}])
    _write_json(state_json, {"last_check_at": datetime.now().isoformat(timespec="seconds"),
                             "last_action": "idle", "last_reason": "可干 0 条"})
    main_log.write_text("10:00:00 launch｜q-400 x → pid 1234 日志 a.log\n", encoding="utf-8")

    monkeypatch.setattr(soak, "QUEUE_JSON", queue_json)
    monkeypatch.setattr(soak, "SLOTS_JSON", slots_json)
    monkeypatch.setattr(soak, "STATE_JSON", state_json)
    monkeypatch.setattr(soak, "MAIN_LOG", main_log)
    monkeypatch.setattr(soak, "JSONL_OUT", jsonl_out)
    monkeypatch.setattr(soak, "process_table", lambda: [
        {"pid": 25688, "ppid": 35296,
         "cmdline": r"D:\Projects\a-share-quant-selector\.venv\Scripts\pythonw.exe "
                    r"D:\Projects\a-share-quant-selector\ops\dispatcher.py --loop"},
    ])
    monkeypatch.setattr(soak, "load_plan_health", lambda: {
        "ready": 3, "floor": 8, "ok": False, "open": 10, "queued": 6, "blocked": 0,
        "ready_open": 0, "ready_queued": 0, "ready_manual": 3,
        "deferred_queued": 6, "gated": 0, "injectable": 0,
    })

    snap = soak.build_snapshot()

    # 顶层字段齐全
    for key in ["ts", "ts_epoch", "sampler_pid", "dispatcher", "probe", "queue",
                "slots", "health", "claimable", "empty_slots", "refill_events",
                "log_offset", "errors"]:
        assert key in snap, f"缺字段 {key}"

    assert snap["queue"]["in_progress"] == 2
    assert snap["queue"]["pending"] == 1
    assert snap["slots"]["count"] == 2
    assert snap["slots"]["gap"] == 2 - 2          # slots 条数 - in_progress 条数
    assert snap["empty_slots"] == 8 - 2           # 空槽 = 8 - in_progress
    assert snap["claimable"] == 3
    assert snap["health"]["ready"] == 3
    assert snap["dispatcher"]["pids"] == [25688]
    assert snap["dispatcher"]["instances"] == 1
    assert snap["refill_events"][0]["kind"] == "launch"
    assert snap["errors"] == []

    soak.append_snapshot(snap)
    reloaded = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()]
    assert len(reloaded) == 1
    assert reloaded[0]["ts"] == snap["ts"]


# ──────────────────────── 采样器 pid 锁 ────────────────────────


def test_lock_decision_busy_when_holder_alive(soak):
    # 已有活实例：不重复启动，返回持有者 pid
    action, holder = soak.lock_decision(existing=25688, self_pid=34844, alive=True)
    assert action == "busy" and holder == 25688


def test_lock_decision_takeover_when_stale(soak):
    # 锁里是早已退出的 pid（stale）：判定可接管，写本进程 pid
    action, holder = soak.lock_decision(existing=999999, self_pid=34844, alive=False)
    assert action == "run" and holder == 34844


def test_lock_decision_no_existing_lock(soak):
    action, holder = soak.lock_decision(existing=None, self_pid=34844, alive=False)
    assert action == "run" and holder == 34844
