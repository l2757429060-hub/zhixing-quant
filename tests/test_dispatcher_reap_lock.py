"""tests/test_dispatcher_reap_lock.py — q-580：reap 判死时顺手回收该路持有的写锁

事故形状（reports/dead_tick_lock_2026.md §4 第 1 条）：写锁是**跨命令持有**的，
``acquire`` 子进程写完记录就退出，真正持锁的是一路 tick 的常驻进程。tick 被 Ctrl+C /
控制台终止时没有任何命令能执行 release；``acquire`` 侧遇到 ``pid_missing`` 按 q-503
只告警不抢（没有死亡证据时凭探测猜，猜错就是抢活锁）。于是最坏路径固定成「等满
STALE=600s 由下一路强收」——12-07 q-515 pid 28144 就占满 600s，7 路让位/超时 1689 路·秒。

本文件钉死的验收口径（对应 q-580 accept ①②③④）：
1. 死 pid 持锁 → reap 收槽位后锁**立即**空，journal 有 task/pid/trigger=reap；
2. 活 pid 持锁 → 不动（跨命令持有本来就是活的，抢了就是双写）；
3. 无锁 → 无动作、不写 journal；
4. 回放 q-515 pid 28144：锁本来 ``reclaimable=False``（pid_missing 不自动抢），
   reap 后 <1s 收掉——不是等 600s；
5. 阈值 WARN_AT/STALE 与 pid_missing 口径不因本改动变化。
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Handoff:
    def __init__(self):
        self.records = []

    def record(self, entry):
        self.records.append(entry)
        return entry

    def git_commits(self, *a, **kw):
        return []


class _Journal:
    def __init__(self):
        self.rows = []

    def log(self, action, detail, target="", **kw):
        self.rows.append({"action": action, "detail": detail, "target": target, **kw})
        return {}


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    """隔离开的 gitlock + dispatcher：临时锁、临时 journal、假 handoff/journal 兄弟模块。

    顺序很关键：`ASTOCK_GITLOCK_PATH` / `ASTOCK_GITLOCK_JOURNAL` 必须在 import gitlock
    之前设好（LOCK 是模块级常量），否则会碰到真实的 ``ops/.git_write.lock``——测试抢一下
    真实锁，正在提交的 tick 就撞 ``.git/index.lock``，测试直接变事故。
    """
    lock_path = tmp_path / ".git_write.lock"
    journal_path = tmp_path / "journal.jsonl"
    monkeypatch.setenv("ASTOCK_GITLOCK_PATH", str(lock_path))
    monkeypatch.setenv("ASTOCK_GITLOCK_JOURNAL", str(journal_path))

    g = _load("gitlock_reap_lock_under_test", "ops/gitlock.py")
    dp = _load("dispatcher_reap_lock_under_test", "ops/dispatcher.py")
    handoff, journal = _Handoff(), _Journal()
    monkeypatch.setattr(dp, "_sibling",
                        lambda name: {"handoff": handoff, "journal": journal, "gitlock": g}[name])
    # 槽位侧判活：本文件的用例关心的是「reap 已判死之后」那一步，进程树判定不在这里复测
    monkeypatch.setattr(dp, "_pid_tree_alive", lambda *a, **kw: False)
    return {"g": g, "dp": dp, "lock": lock_path, "journal": journal_path,
            "handoff": handoff, "fjournal": journal}


def _hold(lock: Path, pid: int, by: str, age_seconds: float = 0.0) -> Path:
    """构造「某进程 age_seconds 秒前拿下的锁」，带 owner（新格式的 pid+epoch 两列可省）。"""
    from datetime import datetime, timedelta
    at = (datetime.now() - timedelta(seconds=age_seconds)).isoformat(timespec="seconds")
    lock.write_text(f"{pid} {at} {by}", encoding="utf-8")
    return lock


def _dead(rig):
    """让 gitlock 认为 holder 已死——不依赖「哪个 pid 恰好不存在」这种碰运气的前提。"""
    rig["g"]._pid_probe = lambda pid: (False, None)


def _reclaim_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("action") == "gitlock_reclaim":
            rows.append(row)
    return rows


def _slot(task: str, pid: int) -> dict:
    return {"task": task, "pid": pid, "ts_start": "2026-12-07T13:53:03", "log": ""}


# --- 验收 ①：reap 判死后锁当场空，journal 带 task/pid/trigger=reap -------------------

def test_死pid持锁_reap后锁立即空并留痕(rig):
    _hold(rig["lock"], 28144, "q-515")
    _dead(rig)
    alive = rig["dp"].reap_slots([_slot("q-515", 28144)], confirm_dead=0)
    assert alive == [], "死槽位应当被回收"
    assert not rig["lock"].exists(), "reap 判死后写锁必须当场收掉"
    rows = _reclaim_rows(rig["journal"])
    assert len(rows) == 1
    detail = rows[0]["detail"]
    assert "pid 28144" in detail
    assert "task=q-515" in detail
    assert "trigger=reap" in detail


# --- 验收 ②-a：活 pid 持锁 → 不动 ---------------------------------------------------

def test_活pid持锁_正常跨命令持有不被抢(rig):
    # 真实探活：holder 就是当前进程（存活）。cross-command 持有的正常形状，抢它才是事故。
    epoch = rig["g"]._self_epoch()
    assert epoch > 0, "本机取不到 epoch 的用例环境不成立（Windows 专用探测）"
    rig["lock"].write_text(
        f"{os.getpid()} {epoch:.3f} 2026-12-07T15:00:00 q-515", encoding="utf-8")
    rig["dp"].reap_slots([_slot("q-515", 4242)], confirm_dead=0)
    assert rig["lock"].exists(), "活着持有的锁不许被 reap 抢走"
    assert _reclaim_rows(rig["journal"]) == []


# --- 验收 ②-b：无锁 → 无动作 --------------------------------------------------------

def test_无锁时reap不动作也不写journal(rig):
    res = rig["dp"].reclaim_dead_lock(_slot("q-515", 28144))
    assert res["action"] == "free"
    assert not rig["lock"].exists()
    assert _reclaim_rows(rig["journal"]) == []


# --- 验收 ③：回放 12-07 q-515 pid 28144，600s 降到 <1s -------------------------------

def test_回放_q515_pid28144_从等满STALE到秒级(rig):
    _hold(rig["lock"], 28144, "q-515")
    _dead(rig)
    # 前提：旧口径下这把「新鲜 + pid 缺失」的锁不可自动回收（pid_missing 只告警不抢）
    assert rig["g"]._diagnose()["state"] == "pid_missing"
    assert rig["g"]._diagnose()["reclaimable"] is False
    started = time.monotonic()
    res = rig["dp"].reclaim_dead_lock(_slot("q-515", 28144))
    elapsed = time.monotonic() - started
    assert res["action"] == "reclaimed"
    assert res["matched_by"] == "owner"
    assert not rig["lock"].exists()
    assert elapsed < 1.0, f"必须秒级收锁，实际 {elapsed:.3f}s（旧路径要等 STALE 600s）"


# --- 安全边界：别人的锁 / 探测未知 都一律不动 ---------------------------------------

def test_别的任务的锁不动(rig):
    _hold(rig["lock"], 55555, "q-600")
    _dead(rig)
    res = rig["dp"].reclaim_dead_lock(_slot("q-515", 28144))
    assert res["action"] == "not_ours"
    assert rig["lock"].exists()
    assert _reclaim_rows(rig["journal"]) == []


def test_探活未知时不抢_退回等STALE(rig):
    _hold(rig["lock"], 28144, "q-515")
    rig["g"]._pid_probe = lambda pid: (None, None)
    res = rig["dp"].reclaim_dead_lock(_slot("q-515", 28144))
    assert res["action"] == "unknown"
    assert rig["lock"].exists()
    assert _reclaim_rows(rig["journal"]) == []


def test_slot_pid与holder匹配时也认(rig):
    """owner 缺失（旧锁）时退到 pid 比对：holder pid 就是槽位 pid → 认这一路。"""
    _hold(rig["lock"], 28144, "")
    _dead(rig)
    res = rig["dp"].reclaim_dead_lock(_slot("q-515", 28144))
    assert res["action"] == "reclaimed"
    assert res["matched_by"] == "pid"
    assert not rig["lock"].exists()


# --- 验收 ④：阈值与 pid_missing 口径一个字不改 -------------------------------------

def test_阈值与pid_missing口径未变(rig):
    assert rig["g"].WARN_AT == 300
    assert rig["g"].STALE == 600
    # 新鲜 + pid 缺失的锁：仍判 pid_missing、仍 reclaimable=False（reap 之外没人能抢）
    _hold(rig["lock"], 28144, "q-515")
    _dead(rig)
    diag = rig["g"]._diagnose()
    assert diag["state"] == "pid_missing" and diag["reclaimable"] is False
