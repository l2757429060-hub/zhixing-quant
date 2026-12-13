"""next 发放的两条死路（q-611，2026-12-07 实测）。

一、`next` 不读槽位预留：派工器已经把「这条派给谁」写进 `.dispatcher_slots.json`，
    `pick` 却只按 pending+fles+时点发，于是把别的路正在跑的号发出去，认领必 rc=5。
    实测 q-605（预留 pid 5268）、q-603（pid 29692）都被 next 发出过，两条都白跑一趟 claim。

二、`files` 占位词被当成路径：tick 习惯写 `--files none` 表示「这轮不动文件」，登记侧
    也出现过 `files: ["none"]`。`_overlaps("none","none")` 判成完全相等，于是两路被
    一条不存在的文件互相挡住——15:42 实测 q-600 因此 rc=6 空转一枪。

守四件事：
1. 有预留（pid 存活）时 next 只发自由那条；
2. 预留者 pid 已死 → 照常发放（死槽位不许把队列一起卡死）；
3. 预留的就是本路自己（槽位任务号 == --by 的任务号）→ 照常发放；
4. `none/None/空串/-/—` 六种占位写法按「未声明」处理；真实的路径重叠仍然 rc=6，
   不声明的独占语义也不变；`EMPTY` 首行契约不动。

测试不碰真实 ops/queue.json 与 .dispatcher_slots.json：全部走 tmp store + AQS_SLOTS_PATH。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ops import queue

REAL_QUEUE = Path(queue.__file__).resolve().parent / "queue.json"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    slots = tmp_path / "slots.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(queue, "evt_log", lambda *a, **k: None)
    monkeypatch.setenv(queue.SLOTS_ENV, str(slots))
    monkeypatch.delenv("ASTOCK_HOLDER_PID", raising=False)
    monkeypatch.delenv(queue.TASK_ENV, raising=False)

    def write(items, slot_rows=None):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items, "meta": {}},
                                ensure_ascii=False), encoding="utf-8")
        slots.write_text(json.dumps(slot_rows or [], ensure_ascii=False), encoding="utf-8")
        return p

    return write


def _item(iid: str, *, status: str = "pending", files=None, priority: int = 5) -> dict:
    return {
        "id": iid, "title": f"标题{iid}", "priority": priority,
        "files": [] if files is None else files, "accept": ["x"],
        "status": status, "created_at": "2026-12-07T00:00:00",
        "claimed_by": None, "claimed_at": None, "holder_pid": None, "note": "",
    }


def _ns(iid: str, files: str = "", by: str = "tick:q-800") -> "queue.argparse.Namespace":
    return queue.argparse.Namespace(id=iid, by=by, files=files)


# ── 一、预留 ────────────────────────────────────────────────────────────────
def test_next_skips_item_reserved_by_live_pid(env, capsys, monkeypatch):
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    store = env([_item("q-901", priority=1), _item("q-902", priority=2)],
                slot_rows=[{"task": "q-901", "pid": 5001, "ts_start": "2026-12-07T15:00:00"}])
    queue.cmd_next(queue.argparse.Namespace(dry_run=True, by="tick:q-800"))
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "q-902", out


def test_next_issues_item_when_reserving_pid_is_dead(env, capsys, monkeypatch):
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)
    env([_item("q-901", priority=1), _item("q-902", priority=2)],
        slot_rows=[{"task": "q-901", "pid": 5001, "ts_start": "2026-12-07T15:00:00"}])
    queue.cmd_next(queue.argparse.Namespace(dry_run=True, by="tick:q-800"))
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "q-901", out


def test_next_issues_item_reserved_for_self(env, capsys):
    """槽位里记的就是本路自己的号（tick:q-901）→ 不把自己挡在外面。"""
    env([_item("q-901", priority=1)],
        slot_rows=[{"task": "q-901", "pid": 5001, "ts_start": "2026-12-07T15:00:00"}])
    queue.cmd_next(queue.argparse.Namespace(dry_run=True, by="tick:q-901"))
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "q-901", out


def test_pick_reserved_skip_is_opt_in(env):
    """不传 by 的老调用路径（纯 pick(data)）保持原语义，免得别的脚本被静默改变行为。"""
    env([_item("q-901", priority=1)],
        slot_rows=[{"task": "q-901", "pid": 5001, "ts_start": "2026-12-07T15:00:00"}])
    data = json.loads(queue.STORE.read_text(encoding="utf-8"))
    assert queue.pick(data)["id"] == "q-901"


def test_empty_queue_still_prints_empty_first(env, capsys, monkeypatch):
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    env([])
    queue.cmd_next(queue.argparse.Namespace(dry_run=True, by="tick:q-800"))
    assert capsys.readouterr().out.splitlines()[0] == "EMPTY"


# ── 二、files 占位词 ────────────────────────────────────────────────────────
@pytest.mark.parametrize("placeholder", ["none", "None", "", "-", "—", "–"])
def test_placeholder_forms_are_undeclared(placeholder):
    assert queue._real_files([placeholder]) == []
    assert queue._real_files(["none", placeholder, "  "]) == []


def test_real_files_keeps_paths():
    assert queue._real_files(["ops/queue.py", " none", "tests/x.py"]) == ["ops/queue.py", "tests/x.py"]


def test_placeholder_does_not_block_claim(env, capsys):
    """q-600 的真实场景：自己 --files none，对手登记 files=['none'] —— 不该 rc=6。"""
    store = env([_item("q-602", status="in_progress", files=["none"]),
                 _item("q-600", files=["scripts/x.py"])])
    rc = queue.cmd_claim(_ns("q-600", "none"))
    out = capsys.readouterr().out
    assert rc == 0, out
    items = {i["id"]: i for i in json.loads(store.read_text(encoding="utf-8"))["items"]}
    assert items["q-600"]["status"] == "in_progress"
    # 占位词不落库：声明回落到任务自己登记的真实文件
    assert items["q-600"]["files"] == ["scripts/x.py"]


def test_real_overlap_still_busy(env, capsys):
    store = env([_item("q-086", status="in_progress", files=["ops/queue.py"]),
                 _item("q-600", files=[])])
    rc = queue.cmd_claim(_ns("q-600", "ops/queue.py"))
    out = capsys.readouterr().out
    assert rc == 6, out
    assert "NOT_CLAIMABLE:file_conflict" in out


def test_undeclared_candidate_not_blocked_by_declared_running(env, capsys):
    """新口径：在跑任务已声明 files，候选未声明不再被「全仓独占」挡下（q-478 事故回归）。

    缺声明 ≠ 碰全仓：已声明在跑只按真实路径重叠判冲突，不会把未声明候选整体 BUSY。
    """
    store = env([_item("q-086", status="in_progress", files=["ops/queue.py"]),
                 _item("q-600", files=[])])
    rc = queue.cmd_claim(_ns("q-600", "—"))
    out = capsys.readouterr().out
    assert rc == 0, out
    items = {i["id"]: i for i in json.loads(store.read_text(encoding="utf-8"))["items"]}
    assert items["q-600"]["status"] == "in_progress"


@pytest.mark.live
def test_two_undeclared_tasks_respect_parallel_cap(env, capsys):
    """安全阀：两条都未声明 files 的任务，在池未声明数达上限后第三条拒发。

    放宽「全仓独占」不等于不防互踩：未声明并发受 UNDECLARED_PARALLEL_MAX 兜底。
    """
    items = [_item(f"q-{k}", status="in_progress", files=[]) for k in range(queue.UNDECLARED_PARALLEL_MAX)]
    items.append(_item("q-new", files=[]))
    env(items)
    rc = queue.cmd_claim(_ns("q-new", ""))
    out = capsys.readouterr().out
    assert rc == 6, out
    assert "undeclared_parallel_full" in out


def test_real_queue_untouched(env):
    real = REAL_QUEUE.stat().st_mtime
    env([_item("q-600", files=["scripts/x.py"])])
    queue.cmd_claim(_ns("q-600", "none"))
    assert REAL_QUEUE.stat().st_mtime == real
