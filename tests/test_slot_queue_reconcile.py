"""tests/test_slot_queue_reconcile.py — 槽位账 vs 队列 in_progress 账四类差异（q-774）

验收要求的三例各钉一条：
- 空槽位（槽位没有、队列在跑）→ QUEUE_ONLY；
- 槽位与队列错位（派出 q-A 实际认领 q-B / q-A 被别人认领）→ TASK_MISMATCH，且不重复报 QUEUE_ONLY；
- 派工器归属冲突（槽位 pid 活着但命令行是 chrome.exe）→ PID_ALIEN。
另外补：宽限期内待认领是软差异（rc 0，不哭狼）、输入缺失 rc 2、真机跑完三份文件字节不变（只读）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "slot_queue_reconcile_under_test", ROOT / "scripts" / "slot_queue_reconcile.py")
rec = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rec          # dataclass 解析 __module__ 需要它已在 sys.modules
_spec.loader.exec_module(rec)

NOW = datetime(2026, 12, 8, 4, 0, 0)
TICK_CMD = ('C:\\WINDOWS\\system32\\cmd.exe /c C:\\Users\\x\\doubao.cmd -C '
            'D:\\Projects\\a-share-quant-selector --permission-mode always_allow '
            '--output-format text -p -')


def _slot(task: str, pid: int | None = 100, ts_start: str | None = None) -> dict:
    return {"task": task, "pid": pid, "ts_start": ts_start or "2026-12-08T03:50:00",
            "source": "handle"}


def _item(task: str, by: str | None = None, status: str = "in_progress") -> dict:
    return {"id": task, "status": status, "claimed_by": by or f"tick:{task}",
            "holder_pid": 100, "claimed_at": "2026-12-08T03:51:00"}


def _proc(pid: int, cmdline: str = TICK_CMD, ppid: int = 6536) -> dict:
    return {"pid": pid, "ppid": ppid, "cmdline": cmdline}


# ---------------------------------------------------------------- 第 2 类：空槽位
def test_empty_slots_with_queue_in_progress_is_queue_only():
    report = rec.reconcile([], [_item("q-A")], [_proc(100)], now=NOW)
    assert report.counts()["QUEUE_ONLY"] == 1
    assert report.diffs[0].task == "q-A"
    assert report.rc() == 1
    assert "claimed_by=tick:q-A" in report.diffs[0].detail


def test_slots_and_queue_agree_has_no_diff():
    report = rec.reconcile([_slot("q-A")], [_item("q-A")], [_proc(100)], now=NOW)
    assert report.counts() == {"SLOT_ONLY": 0, "QUEUE_ONLY": 0,
                               "TASK_MISMATCH": 0, "PID_ALIEN": 0}
    assert report.rc() == 0


# ------------------------------------------------------------ 第 3 类：任务号错位
def test_slot_dispatched_a_but_tick_claimed_b_is_mismatch_not_queue_only():
    # 槽位派出 q-A，实际 tick:q-A 去认领了 q-B；q-B 没有自己的槽位。
    report = rec.reconcile([_slot("q-A")], [_item("q-B", by="tick:q-A")],
                           [_proc(100)], now=NOW, grace_sec=0)
    c = report.counts()
    assert c["TASK_MISMATCH"] == 1 and c["QUEUE_ONLY"] == 0
    d = next(d for d in report.diffs if d.kind == "TASK_MISMATCH")
    assert d.task == "q-A" and "实际认领 q-B" in d.detail
    assert report.rc() == 1


def test_queue_task_taken_by_other_tick_is_mismatch():
    # 槽位派出 q-A，但队列里 q-A 被 tick:q-B 拿走了（2026-12-07 q-175 实测型）。
    report = rec.reconcile([_slot("q-A")], [_item("q-A", by="tick:q-B")],
                           [_proc(100)], now=NOW)
    c = report.counts()
    assert c["TASK_MISMATCH"] == 1
    detail = report.diffs[0].detail
    assert "tick:q-B" in detail


# ------------------------------------------------------------ 第 4 类：pid 归属冲突
def test_pid_alive_but_alien_cmdline_is_pid_alien():
    chrome = "C:\\Program Files\\Google\\Chrome\\chrome.exe --type=renderer"
    report = rec.reconcile([_slot("q-A")], [_item("q-A")],
                           [_proc(100, chrome, ppid=4242)], now=NOW,
                           dispatcher_pid=6536)
    c = report.counts()
    assert c["PID_ALIEN"] == 1
    d = report.diffs[0]
    assert d.pid == 100 and "chrome.exe" in d.detail and "ppid=4242" in d.detail
    assert report.rc() == 1


def test_is_dispatched_tick_matches_real_launch_shape():
    assert rec.is_dispatched_tick(TICK_CMD, ROOT) is True
    assert rec.is_dispatched_tick(
        '"C:\\WINDOWS\\system32\\cmd.exe /c C:\\x\\doubao.cmd -C D:/Projects/a-share-quant-selector -p -"',
        ROOT) is True
    assert rec.is_dispatched_tick("C:\\Windows\\explorer.exe", ROOT) is False
    assert rec.is_dispatched_tick("", ROOT) is False


def test_dead_slot_pid_is_note_not_pid_alien():
    # pid 已不在进程表：死租约交给 queue 回收，不算「命令行不对」。
    report = rec.reconcile([_slot("q-A")], [_item("q-A")], [], now=NOW)
    assert report.counts()["PID_ALIEN"] == 0
    assert any("已不在进程表" in n for n in report.notes)


# --------------------------------------------------- 宽限期软差异 / 输入缺失 / 只读
def test_claim_grace_window_is_soft_not_hard():
    ts = (NOW - timedelta(seconds=60)).isoformat(timespec="seconds")
    report = rec.reconcile([_slot("q-A", ts_start=ts)], [], [_proc(100)], now=NOW)
    assert len(report.soft) == 1 and report.diffs == []
    assert report.rc() == 0


def test_beyond_grace_without_claim_is_hard_slot_only():
    ts = (NOW - timedelta(seconds=600)).isoformat(timespec="seconds")
    report = rec.reconcile([_slot("q-A", ts_start=ts)], [], [_proc(100)], now=NOW)
    assert report.counts()["SLOT_ONLY"] == 1 and report.rc() == 1


def test_slot_for_closed_task_is_soft_stale():
    """队列已 done、槽位还没被 reconcile 摘掉：是待摘的陈旧槽，不判硬差异。"""
    done_item = {"id": "q-A", "status": "done", "claimed_by": "tick:q-A", "holder_pid": 100}
    report = rec.reconcile([_slot("q-A")], [done_item], [_proc(100)], now=NOW)
    assert report.diffs == [] and len(report.soft) == 1
    assert "队列已 done" in report.soft[0].detail
    assert report.rc() == 0


def test_missing_inputs_rc2(tmp_path, capsys):
    assert rec.main(["--slots", str(tmp_path / "nope.json"),
                     "--queue", str(tmp_path / "q.json")]) == 2
    assert "槽位文件缺失" in capsys.readouterr().err
    queue = tmp_path / "queue.json"
    queue.write_text('{"items": []}', encoding="utf-8")
    assert rec.main(["--slots", str(tmp_path / "nope.json"), "--queue", str(queue)]) == 2


def test_cli_read_only_keeps_inputs_byte_identical(tmp_path):
    slots = tmp_path / "slots.json"
    queue = tmp_path / "queue.json"
    slots.write_text(json.dumps([_slot("q-A")]), encoding="utf-8")
    queue.write_text(json.dumps({"items": [_item("q-A")]}), encoding="utf-8")
    before = (slots.read_bytes(), queue.read_bytes())
    rc = rec.main(["--slots", str(slots), "--queue", str(queue), "--no-proc"])
    assert rc == 0
    assert (slots.read_bytes(), queue.read_bytes()) == before
    assert not (tmp_path / "data").exists()


def test_watch_mode_single_frame_does_not_sleep(tmp_path, capsys):
    # interval 远大于 watch 窗口 → 只取 1 帧、不 sleep；同时钉住 frames 的整数运算。
    slots = tmp_path / "slots.json"
    queue = tmp_path / "queue.json"
    slots.write_text(json.dumps([_slot("q-A")]), encoding="utf-8")
    queue.write_text(json.dumps({"items": [_item("q-A")]}), encoding="utf-8")
    rc = rec.main(["--slots", str(slots), "--queue", str(queue),
                   "--watch", "1", "--interval", "600", "--no-proc"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "槽位 1 / 队列 1" in out and "SLOT_ONLY=0" in out


def test_pick_slots_file_prefers_main_and_reports_baks(tmp_path):
    main = tmp_path / ".dispatcher_slots.json"
    bak = tmp_path / ".dispatcher_slots.bak_20261207_165101.json"
    main.write_text("[]", encoding="utf-8")
    bak.write_text("[]", encoding="utf-8")
    chosen, ignored = rec.pick_slots_file(str(tmp_path / ".dispatcher_slots*.json"))
    assert chosen == main and ignored == [bak]
