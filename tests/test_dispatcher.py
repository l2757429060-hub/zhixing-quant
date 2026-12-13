"""tests/test_dispatcher.py — 派工器的判断表与护栏

重点不是「能不能起进程」，而是「不该起的时候一定别起」：
在跑必须等、冷却必须等、只有 defer 挡着的任务不许唤起、日上限必须拦住、防套娃。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import time
import types
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dispatcher_under_test", "ops/dispatcher.py")

NOW = datetime(2026, 12, 6, 17, 0, 0)


def st(busy: str = "", pending: int = 0, claimable: int = 0, deferred: int = 0, error: str = "") -> dict:
    return {"error": error, "busy": busy, "pending": pending,
            "claimable": claimable, "deferred": deferred, "done": 0}


def test_busy_waits_even_when_ready():
    """有人在干就绝不再起一个 —— 这是整个机制的核心互斥。"""
    action, reason = dp.decide(
        st(busy="q-050", pending=4, claimable=4),
        now=NOW, last_launch=NOW - timedelta(hours=5), launches_today=0,
    )
    assert action == "wait" and "q-050" in reason


def test_idle_with_work_launches():
    action, reason = dp.decide(
        st(pending=4, claimable=4), now=NOW, last_launch=None, launches_today=0
    )
    assert action == "launch" and "4 条" in reason


def test_cooldown_blocks_burst():
    """空闲不等于可以狂起：两次唤起之间要隔够 min_interval。"""
    action, reason = dp.decide(
        st(pending=4, claimable=4),
        now=NOW,
        last_launch=NOW - timedelta(seconds=120),
        launches_today=1,
        min_interval=600,
    )
    assert action == "wait" and "480" in reason


def test_only_deferred_pending_is_idle_not_launch():
    """一条 defer 到明早的任务，不该在凌晨为它白开一次 run。"""
    action, reason = dp.decide(
        st(pending=1, claimable=0, deferred=1), now=NOW, last_launch=None, launches_today=0
    )
    assert action == "idle" and "defer" in reason


def test_empty_refills_once_then_idles():
    first, _ = dp.decide(st(pending=0), now=NOW, last_launch=None, launches_today=0)
    assert first == "refill"
    second, reason = dp.decide(
        st(pending=0), now=NOW, last_launch=None, launches_today=0, just_refilled=True
    )
    assert second == "idle" and "补货后" in reason


def test_daily_cap_holds():
    action, reason = dp.decide(
        st(pending=4, claimable=4), now=NOW, last_launch=None, launches_today=12, max_per_day=12
    )
    assert action == "hold" and "上限" in reason


def test_unreadable_queue_holds_instead_of_crashing():
    action, reason = dp.decide(st(error="ValueError: x"), now=NOW, last_launch=None, launches_today=0)
    assert action == "hold" and "读不出" in reason


def test_read_state_counts_deferral(tmp_path):
    store = tmp_path / "ops" / "queue.json"
    store.parent.mkdir(parents=True)
    stamp = (datetime.now() + timedelta(hours=12)).isoformat(timespec="seconds")
    store.write_text(
        json.dumps(
            {
                "items": [
                    {"id": "q-a", "status": "pending", "priority": 1},
                    {"id": "q-b", "status": "pending", "defer_until": stamp},
                    {"id": "q-c", "status": "in_progress"},
                    {"id": "q-d", "status": "done"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    s = dp.read_state(tmp_path)
    assert (s["busy"], s["pending"], s["claimable"], s["deferred"], s["done"]) == ("q-c", 2, 1, 1, 1)


def test_read_state_survives_corrupt_json(tmp_path):
    store = tmp_path / "ops" / "queue.json"
    store.parent.mkdir(parents=True)
    store.write_text("{ not json", encoding="utf-8")
    s = dp.read_state(tmp_path)
    assert s["error"] and s["claimable"] == 0


def test_launch_cmd_wraps_scripts(tmp_path):
    """CreateProcess 起不了 .cmd/.ps1，必须经解释器；这行错了就是「静默不干活」。"""
    cmd = dp.build_launch_cmd(r"C:\node\doubao.cmd", tmp_path, "干活", "always_allow")
    assert cmd[1:3] == ["/c", r"C:\node\doubao.cmd"] and "-C" in cmd
    # 提示词走 stdin（`-p -`），不进 argv：argv 模式会被 CLI 当交互会话弹「请允许写入」
    assert cmd[-2:] == ["-p", "-"] and "干活" not in cmd
    ps = dp.build_launch_cmd(r"C:\x\doubao.ps1", tmp_path, "干活")
    assert ps[0] == "powershell" and "-File" in ps
    exe = dp.build_launch_cmd(r"C:\x\doubao.exe", tmp_path, "干活")
    assert exe[0] == r"C:\x\doubao.exe" and "--permission-mode" in exe and "always_allow" in exe


def test_second_dispatcher_refuses_to_start(tmp_path):
    lock = tmp_path / ".dispatcher.lock"
    with dp.guard(lock):
        try:
            with dp.guard(lock):
                raise AssertionError("第二个派工器竟然起来了")
        except SystemExit as exc:
            assert "已有派工器" in str(exc)
    assert not lock.exists()


def test_child_session_cannot_daemonize(monkeypatch, tmp_path):
    """被唤起的 tick 里再起常驻派工器 = 指数级套娃，必须直接拒绝。"""
    monkeypatch.setenv("ASTOCK_DISPATCHED", "1")
    rc = dp.main(["--loop", "--root", str(tmp_path)])
    assert rc == 2


def test_launch_timeout_does_not_kill_the_pool(monkeypatch, tmp_path):
    """子进程超时是常驻进程最可能的死法：必须记账后活着回来，而不是抛穿。"""
    import argparse
    import subprocess

    def boom(*a, **kw):
        raise subprocess.TimeoutExpired("doubao", 1)

    monkeypatch.setattr(dp, "do_launch", boom)
    monkeypatch.setattr(dp, "find_cli", lambda explicit=None: "doubao.cmd")
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    monkeypatch.setattr(dp, "record", lambda *a, **kw: None)
    store = tmp_path / "ops" / "queue.json"
    store.parent.mkdir(parents=True)
    store.write_text(json.dumps({"items": [{"id": "q-a", "status": "pending"}]}), encoding="utf-8")

    args = argparse.Namespace(
        root=str(tmp_path), dry_run=False, min_interval=0, max_per_day=12,
        permission_mode="always_allow", timeout=1, cli=None,
    )
    action, reason = dp.cycle(args)
    assert action == "launch" and "超时" in reason
    saved = dp.load_state(tmp_path / ".dispatcher_state.json")
    assert saved["last_launch_rc"] == -1
    # 记账必须发生在等子进程之前：否则崩一次就会在冷却里再起一次
    assert saved["launches"][dp._now().date().isoformat()] == 1


def _patch_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "LOCK", tmp_path / ".dispatcher.lock")
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    monkeypatch.setattr(dp, "OFF", tmp_path / ".dispatcher_off")
    monkeypatch.setattr(dp, "STOP", tmp_path / ".dispatcher.stop")


def test_revive_never_fights_the_kill_switch(monkeypatch, tmp_path):
    """人主动关的，绝不能被 watchdog 又拉起来。"""
    _patch_paths(monkeypatch, tmp_path)
    (tmp_path / ".dispatcher_off").write_text("stop", encoding="utf-8")
    ok, why = dp.revive(tmp_path, spawn=lambda r: 1)
    assert ok is False and "停机开关" in why


def test_revive_skips_live_process(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    (tmp_path / ".dispatcher.lock").write_text(str(os.getpid()), encoding="utf-8")
    ok, why = dp.revive(tmp_path, spawn=lambda r: 1)
    assert ok is False and "还活着" in why


def test_revive_spawns_and_confirms_heartbeat(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    calls = []

    def fake_spawn(root):
        calls.append(root)
        (tmp_path / ".dispatcher.lock").write_text(str(os.getpid()), encoding="utf-8")
        return 4242

    ok, why = dp.revive(tmp_path, spawn=fake_spawn, wait_s=2)
    assert ok is True and calls == [tmp_path] and "已复活" in why
    assert dp.load_state(tmp_path / ".dispatcher_state.json")["revive"]["fails"] == 0


def test_revive_cooldown_blocks_storm(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, tmp_path)
    st = dp.load_state(tmp_path / ".dispatcher_state.json")
    st["revive"] = {"day": dp._now().date().isoformat(), "count": 1, "fails": 0,
                    "last_at": dp._now().isoformat(timespec="seconds")}
    dp.save_state(st, tmp_path / ".dispatcher_state.json")
    ok, why = dp.revive(tmp_path, spawn=lambda r: 1, min_gap=600)
    assert ok is False and "冷却" in why


def test_revive_stops_after_repeated_failures(monkeypatch, tmp_path):
    """连续拉不起来就不许每 5 分钟开一次进程 —— 那是进程风暴，不是复活。"""
    _patch_paths(monkeypatch, tmp_path)
    st = dp.load_state(tmp_path / ".dispatcher_state.json")
    st["revive"] = {"day": dp._now().date().isoformat(), "count": 5, "fails": 5}
    dp.save_state(st, tmp_path / ".dispatcher_state.json")
    ok, why = dp.revive(tmp_path, spawn=lambda r: 1)
    assert ok is False and "停手等人工" in why


def test_dead_pid_lock_is_not_alive(monkeypatch, tmp_path):
    """进程刚崩时锁文件还「新」，只看 mtime 会把复活挡在门外。"""
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("999999", encoding="utf-8")
    assert dp.alive(stale=900, lock=lock) is False


def test_kill_switch_stops_loop(monkeypatch, tmp_path):
    """留一个不用杀进程的停机开关：建 ops/.dispatcher_off 即停。"""
    # tick 内部跑测试时环境里有防套娃标记；本用例测的是停机开关，不是套娃闸。
    monkeypatch.delenv("ASTOCK_DISPATCHED", raising=False)
    off = tmp_path / ".dispatcher_off"
    off.write_text("stop", encoding="utf-8")
    monkeypatch.setattr(dp, "OFF", off)
    assert dp.main(["--loop", "--root", str(tmp_path)]) == 0


def test_tick_prompt_keeps_red_lines():
    for word in ("strategy/", "FlClash", "定时任务", "第二个 dispatcher", "40 分钟"):
        assert word in dp.TICK_PROMPT


def test_launch_closes_stdin_and_marks_child(monkeypatch, tmp_path):
    """回归：不关 stdin 时 CLI 会当交互会话挂在等输入（实测 0 CPU 卡 13 分钟）。
    2026-12-07 改为 `-p -`：提示词从 stdin 喂完立刻 EOF，不再用 DEVNULL。"""
    seen = {}

    class R:
        returncode = 0

    def fake_run(cmd, **kw):
        seen.update(kw)
        return R()

    monkeypatch.setattr(dp.subprocess, "run", fake_run)
    monkeypatch.setattr(dp, "LOGDIR", tmp_path)
    rc, log = dp.do_launch(tmp_path, r"C:\x\doubao.exe", "干活", "always_allow", 60)
    assert rc == 0 and log.exists()
    assert seen["input"] == "干活".encode("utf-8")
    assert seen["env"]["ASTOCK_DISPATCHED"] == "1"
    # 提示词不再进 argv，日志里只剩命令；以 `-p -` 作为“走 stdin”的记号
    assert "-p -" in log.read_text(encoding="utf-8")


def test_adaptive_budget_grows_with_backlog():
    action, _ = dp.decide(st(pending=6, claimable=6), now=NOW, last_launch=None,
                          launches_today=30, max_per_day=0)
    assert action == "launch"
    action2, reason2 = dp.decide(st(pending=1, claimable=1), now=NOW, last_launch=None,
                                 launches_today=60, max_per_day=0)
    assert action2 == "hold" and "55" in reason2


def test_review_pending_detects_flag(tmp_path):
    """单槽模式靠队列里的 review 标记选复核提示词，不能把复核活派成开发活。"""
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-001", "status": "pending", "review": True},
    ]}), encoding="utf-8")
    assert dp._review_pending(tmp_path) is True
    (ops / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-001", "status": "pending", "review": False},
    ]}), encoding="utf-8")
    assert dp._review_pending(tmp_path) is False


def test_read_state_同id重复条目只算一条(tmp_path):
    """「N 条可干」必须和 plan 的候选数同口径：同 id 两条不能算两条。"""
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-a", "status": "pending"},
        {"id": "q-a", "status": "pending"},
        {"id": "q-b", "status": "pending"},
    ]}), encoding="utf-8")
    s = dp.read_state(tmp_path)
    assert s["pending"] == 2 and s["claimable"] == 2


def test_同轮重复候选只起一路():
    """plan 若给了两条同 id（旧版 orchestrator / 队列重复条目），派工前再拦一次。"""
    jobs = [{"id": "q-x"}, {"id": "q-x"}, {"id": "q-y"}]
    keep, held = dp.dedupe_launch(jobs, {"q-z"})
    assert [j["id"] for j in keep] == ["q-x", "q-y"]
    assert [h["id"] for h in held] == ["q-x"] and "同一" in held[0]["reason"]


def test_槽位里已有该task就跳过():
    """q-131/q-141 双开的形状：同一个 id 已经在槽位里跑着，就不能再起第二路。"""
    keep, held = dp.dedupe_launch([{"id": "q-x"}, {"id": "q-y"}], {"q-x"})
    assert [j["id"] for j in keep] == ["q-y"]
    assert [h["id"] for h in held] == ["q-x"]


def test_sibling_热加载_改完orchestrator不用重启(monkeypatch, tmp_path):
    """常驻进程只在启动时读一次代码：文件变了必须重新 exec，否则修复永远不生效。"""
    import time as _time

    ops = tmp_path / "ops"
    ops.mkdir()
    target = ops / "hotmod.py"
    target.write_text("VALUE = 'v1'\n", encoding="utf-8")
    monkeypatch.setattr(dp, "__file__", str(ops / "dispatcher.py"))
    monkeypatch.setattr(dp, "_SIBLING_MODS", {})
    monkeypatch.setattr(dp, "_SIBLING_MTIME", {})
    assert dp._sibling("hotmod").VALUE == "v1"
    target.write_text("VALUE = 'v2'\n", encoding="utf-8")
    stamp = _time.time() + 5
    os.utime(target, (stamp, stamp))
    assert dp._sibling("hotmod").VALUE == "v2", "mtime 变了却没热加载，线上会一直跑旧逻辑"


def _once_args(tmp_path, **kw):
    import argparse

    base = dict(root=str(tmp_path), dry_run=True, min_interval=0, max_per_day=12,
                permission_mode="always_allow", timeout=1, cli=None, max_parallel=8)
    base.update(kw)
    return argparse.Namespace(**base)


def test_once_不重派槽位里的任务(monkeypatch, tmp_path):
    """--once 只看队列会漏掉「槽位里刚派出去、还没 claim」的那几路，必须问一次统筹。"""
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "queue.json").write_text(
        json.dumps({"items": [{"id": "q-a", "status": "pending"}]}), encoding="utf-8")
    (ops / ".dispatcher_slots.json").write_text(
        json.dumps([{"pid": 1, "task": "q-a"}]), encoding="utf-8")
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    monkeypatch.setattr(dp, "record", lambda *a, **kw: None)
    action, reason = dp.cycle(_once_args(tmp_path))
    assert action == "wait" and "统筹" in reason, reason


def test_同秒抢锁只允许一个派工器常驻(tmp_path):
    """锁的 TOCTOU 窗口：旧 guard 「先 exists() 再 write_text()」，同秒两路都能进来。

    注意口径：2026-12-07 白天看到的那对 pid（19264/27528、18380/28376）其实是
    `.venv` 启动器 + base-python 子进程，不是两个派工器；当天双开的真因是常驻进程跑着
    旧代码。这条测试守的是另一个（理论上存在的）风险：锁必须原子创建，抢输的那一路
    当场 SystemExit，不能两个都以为自己是唯一。
    """
    import threading

    lock = tmp_path / ".dispatcher.lock"
    winners: list[int] = []
    losers: list[SystemExit] = []
    barrier = threading.Barrier(2)

    def race():
        barrier.wait()
        try:
            with dp.guard(lock):
                winners.append(os.getpid())
                # 持有 50ms：Critical section 只有一次 append 的话，赢家会在对手还没走到
                # open() 之前就释放锁，两个都能进——那是测试的时序假设错，不是锁的错。
                time.sleep(0.05)
        except SystemExit as exc:
            losers.append(exc)

    threads = [threading.Thread(target=race) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(winners) == 1 and len(losers) == 1, (winners, losers)
    assert "已有派工器在跑" in str(losers[0])


def test_锁刚建出还没写pid时第二路也要被拒(tmp_path):
    """对手进程刚 O_EXCL 建出文件、pid 还没落盘的几微秒里，第二路不许把它当空锁回收。"""
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("", encoding="utf-8")
    try:
        with dp.guard(lock):
            raise AssertionError("空锁文件还是新的，第二路竟然起来了")
    except SystemExit as exc:
        assert "已有派工器在跑" in str(exc)


def test_抢锁失败的重复进程不给锁续心跳(tmp_path):
    """重复派工器若也 touch 心跳，watchdog 会一直以为「还活着」，僵尸进程永远清不掉。"""
    lock = tmp_path / ".dispatcher.lock"
    with dp.guard(lock) as g:
        before = lock.stat().st_mtime
        # 模拟「锁里写的是别人（真正持有者）的 pid」
        lock.write_text("4242", encoding="utf-8")
        stamp = before - 30
        os.utime(lock, (stamp, stamp))
        g.beat()
        assert lock.stat().st_mtime == stamp, "锁不属于自己却续了心跳"


def test_once_候选里同一id只出现一次(monkeypatch, tmp_path):
    """队列同 id 两条时，--once 的候选清单也只能出现一次（实跑 --once --dry-run 的据）。"""
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-a", "status": "pending", "files": ["scripts/a.py"]},
        {"id": "q-a", "status": "pending", "files": ["scripts/a.py"]},
        {"id": "q-b", "status": "pending", "files": ["scripts/b.py"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    monkeypatch.setattr(dp, "record", lambda *a, **kw: None)
    action, reason = dp.cycle(_once_args(tmp_path))
    assert action == "launch" and "候选 q-a,q-b" in reason, reason


def test_identity_prompt_orders_claim_before_next():
    """回归：派了 q-A 的 tick 却去 next 抢别人的活（2026-12-07 02:02 三路互抢）。

    认领协议 v2（132fcbd 改提示词）后措辞变成「claim 失败禁止无痕 next、回落要显式
    --fallback」，旧断言找的 `queue.py next` 已不存在；这里按新措辞钉同一件事：
    claim 仍是第一步、回落必须显式带 --fallback、next 只能做当场给的那一条。
    """
    text = dp.identity_prompt("q-175")
    assert "claim --id q-175 --by tick:q-175" in text
    next_at = text.index("next --by tick:q-175")
    assert text.index("claim --id q-175") < next_at
    # 回落闸：显式 --fallback 必须在「next 选活」那句之前交代清楚
    assert "--fallback" in text
    assert text.index("--fallback") < next_at
    assert "claim 非 0" in text and "只能做 next 当场给你的那一条" in text
    # 拿不到活就收工，不许撑场
    assert "直接结束本次 tick" in text


def test_slot_task_mismatches_detects_cross_claiming():
    slots = [{"pid": 1, "task": "q-A"}, {"pid": 2, "task": "q-B"},
             {"pid": 3, "task": "q-C"}, {"pid": 4, "task": ""}]
    items = [
        {"id": "q-A", "status": "in_progress", "claimed_by": "tick:q-A"},   # 正常
        {"id": "q-B", "status": "in_progress", "claimed_by": "tick:q-C"},   # B 被别人拿着
        {"id": "q-C", "status": "pending", "claimed_by": None},             # C 什么都没认领
    ]
    got = dict(dp.slot_task_mismatches(slots, items))
    assert "q-A" not in got and "" not in got
    assert got["q-B"] is None          # 这一路没认领到任何自己的任务
    assert got["q-C"] == "q-B"         # C 路去干了 B 的活（正是要抓的互抢）


def test_note_slot_mismatches_warns_once_per_slot():
    slots = [{"pid": 1, "task": "q-B"}, {"pid": 2, "task": "q-A"}]
    items = [{"id": "q-A", "status": "in_progress", "claimed_by": "tick:q-A"},
             {"id": "q-B", "status": "in_progress", "claimed_by": "tick:q-C"}]
    slots, msgs = dp.note_slot_mismatches(slots, items)
    assert len(msgs) == 1 and "q-B" in msgs[0]
    assert "tick:q-C" in msgs[0]       # 告警要写清是谁拿着自己的任务
    _, msgs2 = dp.note_slot_mismatches(slots, items)
    assert msgs2 == []                  # 同一槽位只告一次，不刷屏

def test_conflict_pairs只认队列files重叠():
    running = [{"id": "q-A", "files": ["reports/x.md", "research/a.py"]}]
    cands = [{"id": "q-B", "files": ["reports/x.md"]},
             {"id": "q-C", "files": ["research/b.py"]}]
    pairs = dp.conflict_pairs(cands, running)
    assert pairs == [("q-B", "q-A", "reports/x.md")]


def test_annotate理由逐条列候选拦截原因并附冲突对():
    """捞到候选却没派发时，必须逐条点名候选 + 拦截原因；真重叠再附冲突对证据。

    旧实现算不出冲突对就回一句「未派因独占/租约/其他闸」黑洞文案，把静默熄火包装成
    正常 idle。新口径：hold 非空就逐条列 id 与原因，冲突对作为可证伪证据附在后面。
    """
    cands = [{"id": "q-B", "files": ["reports/b.md"]}]
    pl = {"reason": "可干的都被文件冲突挡住了",
          "hold": [{"id": "q-B", "reason": "文件与在跑/已选任务冲突：重叠 ['reports/b.md']"}]}
    # 真重叠：逐条候选原因 + 点名候选/在跑/文件的冲突对
    running_hit = [{"id": "q-A", "status": "in_progress", "files": ["reports/b.md"]}]
    out_hit = dp.annotate_conflict_reason(pl, running_hit + cands)
    assert "q-B：文件与在跑/已选任务冲突" in out_hit
    assert "q-B×q-A（reports/b.md）" in out_hit
    # 零重叠：仍逐条列出候选被拦原因，但不附编造的冲突对
    running_zero = [{"id": "q-A", "status": "in_progress", "files": ["research/a.py"]}]
    out_zero = dp.annotate_conflict_reason(pl, running_zero + cands)
    assert "q-B：文件与在跑/已选任务冲突" in out_zero
    assert "×" not in out_zero


def test_mismatch非规范claimed_by自领不误报():
    dp._MISMATCH_STATE.clear()
    slots = [{"pid": 1, "task": "q-444"}, {"pid": 2, "task": "q-437"}]
    items = [{"id": "q-444", "status": "in_progress", "claimed_by": "q-444"},
             {"id": "q-437", "status": "in_progress", "claimed_by": "tick-q437"}]
    got = dict(dp.slot_task_mismatches(slots, items))
    assert "q-444" not in got and "q-437" not in got


def test_mismatch节流一小时内不重打_认领到对象变了才重告():
    dp._MISMATCH_STATE.clear()
    slots = [{"pid": 1, "task": "q-B"}]
    items = [{"id": "q-B", "status": "in_progress", "claimed_by": "tick:q-C"}]
    _, msgs1 = dp.note_slot_mismatches(slots, items)
    assert len(msgs1) == 1
    _, msgs2 = dp.note_slot_mismatches(slots, items)
    assert msgs2 == []                       # 节流窗口内不重打
    # 认领到的对象变了（None → 具体互抢条目）→ 重告一次
    items2 = [{"id": "q-B", "status": "in_progress", "claimed_by": "tick:q-C"},
              {"id": "q-X", "status": "in_progress", "claimed_by": "tick:q-B"}]
    _, msgs3 = dp.note_slot_mismatches(slots, items2)
    assert len(msgs3) == 1


def test_tick_prompt_mandates_path_scoped_commit_and_paths_gate():
    """2026-12-07 q-182：裸 git commit 会吞别的 tick 的暂存条目，提示词必须写死按路径提交。"""
    assert 'git commit -m "<msg>" -- <本路 files>' in dp.TICK_PROMPT
    assert "commit_scale.py check --paths" in dp.TICK_PROMPT
    assert 'git commit -m "<msg>" -- <本路 files>' in dp.REVIEW_PROMPT
    assert "commit_scale.py check --paths" in dp.REVIEW_PROMPT


# ── q-249：起跑前重读队列（defer 期间不 launch / 到点后 launch / 同 id 冷却）────────


def _job(tid: str) -> dict:
    return {"id": tid, "title": f"标题{tid}"}


def _item(tid: str, status: str = "pending", **kw) -> dict:
    item = {"id": tid, "title": f"标题{tid}", "status": status, "files": [f"x/{tid}.py"]}
    item.update(kw)
    return item


def test_起跑前重读_defer期间不launch():
    """06:36:59 起号、06:37:16 才被 defer 的那条：spawn 前重读队列必须把它摘下来。"""
    keep, held = dp.gate_fresh(
        [_job("q-099")], [_item("q-099", defer_until="2026-12-07T07:55:00")],
        now=datetime(2026, 12, 7, 6, 36, 59),
    )
    assert keep == []
    assert held[0]["id"] == "q-099" and "defer_until=2026-12-07T07:55:00" in held[0]["reason"]


def test_起跑前重读_到点后照常launch():
    keep, held = dp.gate_fresh(
        [_job("q-099")], [_item("q-099", defer_until="2026-12-07T07:55:00")],
        now=datetime(2026, 12, 7, 7, 56, 0),
    )
    assert [j["id"] for j in keep] == ["q-099"] and held == []


def test_起跑前重读_not_before未到点也不launch():
    keep, held = dp.gate_fresh(
        [_job("q-196")], [_item("q-196", not_before="2026-12-08T22:20:00")],
        now=datetime(2026, 12, 7, 6, 40, 0),
    )
    assert keep == [] and "not_before" in held[0]["reason"]


def test_起跑前重读_同id冷却期内不再起第二路():
    """崩退→再派 的循环：同一 id 在 min_interval 内不许起第二路。"""
    now = datetime(2026, 12, 7, 6, 40, 0)
    jobs, items = [_job("q-099")], [_item("q-099")]
    keep, held = dp.gate_fresh(jobs, items, now=now,
                               assigned={"q-099": "2026-12-07T06:35:00"}, min_interval=600)
    assert keep == [] and "冷却" in held[0]["reason"] and "300" in held[0]["reason"]
    keep2, held2 = dp.gate_fresh(jobs, items, now=now,
                                 assigned={"q-099": "2026-12-07T06:20:00"}, min_interval=600)
    assert [j["id"] for j in keep2] == ["q-099"] and held2 == []


def test_起跑前重读_已被认领或队列读不出都不派():
    keep, held = dp.gate_fresh([_job("q-a")], [_item("q-a", status="in_progress")],
                              now=datetime(2026, 12, 7, 6, 40, 0))
    assert keep == [] and "不是 pending" in held[0]["reason"]
    keep2, held2 = dp.gate_fresh([_job("q-a")], None, now=datetime(2026, 12, 7, 6, 40, 0))
    assert keep2 == [] and "重读队列失败" in held2[0]["reason"]


def test_once_起跑前重读_快照里可干但已defer则不唤起(monkeypatch, tmp_path):
    """decide 用的是开头那份快照；读完之后被 defer 的，动手指令前必须拦下（q-249 主场景）。"""
    import types

    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-099", "status": "pending", "defer_until": "2999-01-01T00:00:00"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    monkeypatch.setattr(dp, "record", lambda *a, **kw: None)
    monkeypatch.setattr(dp, "read_state", lambda root=None: st(pending=1, claimable=1))
    fake = types.SimpleNamespace(
        plan=lambda *a, **k: {"verdict": "launch", "reason": "1 条可干",
                              "launch": [{"id": "q-099", "title": "x"}], "budget": 12},
        daily_budget=lambda *a, **k: 12,
    )
    monkeypatch.setattr(dp, "_sibling", lambda name: fake)
    launched: list = []
    monkeypatch.setattr(dp, "do_launch",
                        lambda *a, **k: launched.append(a) or (0, Path("x.log")))
    action, reason = dp.cycle(_once_args(tmp_path, dry_run=False))
    assert action == "wait" and "起跑前重读队列" in reason, reason
    assert launched == [], "已 defer 的任务还是被唤起了"


def test_effective_budget_boosts_after_exhausted():
    """预算批完不停摆：上限抬到「已用+一满槽」，默认不降速（用户 2026-12-07「不要降速跑」）。"""
    now = datetime(2026, 12, 7, 14, 0, 0)
    st = {"launches": {"2026-12-07": 130}, "boost": {"2026-12-07": 0}}
    cap, note = dp.effective_budget(st, now, 128)
    assert cap == 130 + dp.BOOST_PER_ROUND and "全速续跑" in note


def test_effective_budget_daily_cap_still_available(monkeypatch):
    """默认不封顶；把 BOOST_DAILY_CAP 设成非 0 时，老封顶逻辑仍然有效（留着给想管住的时候）。"""
    now = datetime(2026, 12, 7, 14, 0, 0)
    monkeypatch.setattr(dp, "BOOST_DAILY_CAP", 48)
    st = {"launches": {"2026-12-07": 200}, "boost": {"2026-12-07": 48}}
    cap, note = dp.effective_budget(st, now, 128)
    assert cap == 128 and "用尽" in note


def test_effective_budget_untouched_before_exhausted():
    now = datetime(2026, 12, 7, 14, 0, 0)
    st = {"launches": {"2026-12-07": 20}, "boost": {}}
    cap, note = dp.effective_budget(st, now, 128)
    assert cap == 128 and note == ""

# ── 额度熔断（q-287，2026-12-07 用户点名） ──────────────────────────────────

def _fake_siblings(monkeypatch):
    """熔断要写 journal + decisions_log：单测里换成内存假体，不碰真实日志。"""
    import types

    rec = {"journal": [], "decisions": []}

    def fake(name):
        if name == "journal":
            return types.SimpleNamespace(
                log=lambda action, detail, task="", **kw: rec["journal"].append((action, detail, task)))
        return types.SimpleNamespace(append=lambda **kw: rec["decisions"].append(kw))

    monkeypatch.setattr(dp, "_sibling", fake)
    return rec


def test_连续两次额度失败自动写停机开关(monkeypatch, tmp_path):
    """q-287：余额耗尽时派工器不能一直起 tick 烧空转——连击 2 次额度类失败就拉闸。"""
    _patch_paths(monkeypatch, tmp_path)
    off = tmp_path / ".dispatcher_off"
    log = tmp_path / "tick.log"
    log.write_text(
        "Error: 402 Payment Required\n"
        '{"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}}\n',
        encoding="utf-8",
    )
    first = dp.note_quota_outcome(1, log, "q-300")
    assert first["quota"] and first["streak"] == 1 and not first["tripped"]
    assert not off.exists(), "第一次就拉闸太敏感：一次抖动不该停掉整个派工器"

    rec = _fake_siblings(monkeypatch)
    second = dp.note_quota_outcome(1, log, "q-301")
    assert second["tripped"] and off.exists()
    head = off.read_text(encoding="utf-8").splitlines()[0]
    assert head.startswith(dp.QUOTA_OFF_TAG) and "q-301" in head
    assert rec["journal"] and rec["decisions"], "拉闸必须留痕：journal + decisions_log 各一条"


def test_成功一轮把额度连击清零(monkeypatch, tmp_path):
    """熔断只认「连续」：中间成功跑完一轮，连击要归零，不能攒着算。"""
    _patch_paths(monkeypatch, tmp_path)
    bad = tmp_path / "bad.log"
    bad.write_text("api error: 余额不足，请充值", encoding="utf-8")
    good = tmp_path / "good.log"
    good.write_text("43 passed in 1.2s", encoding="utf-8")

    assert dp.note_quota_outcome(1, bad, "q-a")["streak"] == 1
    assert dp.note_quota_outcome(0, good, "q-b")["streak"] == 0
    assert dp.note_quota_outcome(1, bad, "q-c")["streak"] == 1
    assert not (tmp_path / ".dispatcher_off").exists()


def test_字节0里出现余额不足不算额度失败(monkeypatch, tmp_path):
    """tick 自己写报告提到「余额不足 / quota」，不能据此把派工器关掉（rc 必须非 0）。"""
    _patch_paths(monkeypatch, tmp_path)
    log = tmp_path / "t.log"
    log.write_text("报告：402 Payment Required、insufficient_quota、余额不足 都是常见报错", encoding="utf-8")
    res = dp.note_quota_outcome(0, log, "q-x")
    assert res["quota"] is False and not (tmp_path / ".dispatcher_off").exists()


def test_普通报错不算额度失败(monkeypatch, tmp_path):
    """失败有很多种，熔断只管额度这一种；普通 traceback 不该写停机开关。"""
    _patch_paths(monkeypatch, tmp_path)
    log = tmp_path / "t.log"
    log.write_text("Traceback (most recent call last):\nValueError: boom\n", encoding="utf-8")
    res = dp.note_quota_outcome(2, log, "q-y")
    assert res["quota"] is False and res["tripped"] is False
    assert not (tmp_path / ".dispatcher_off").exists()


def test_429全局退避且这次不计预算(monkeypatch, tmp_path):
    """用户 2026-12-07「1+2」②：命中 429 要全局退避，且这一次 launch 不从日预算里扣。"""
    _patch_paths(monkeypatch, tmp_path)
    _fake_siblings(monkeypatch)
    # 全局退避是单后端口径；本用例不测多后端换手。
    monkeypatch.delenv("ASTOCK_MULTI_CLI", raising=False)
    monkeypatch.setenv("ASTOCK_CLI", "dsh")
    day = dp._now().date().isoformat()
    st = dp.load_state()
    st.setdefault("launches", {})[day] = 3
    dp.save_state(st)
    log = tmp_path / "429.log"
    log.write_text(
        "Error: Too many requests. Please try again later. (error code 710022004)\n",
        encoding="utf-8",
    )
    res = dp.note_quota_outcome(1, log, "q-429")
    assert res["rate"] and res["rate_streak"] == 1 and res["rate_until"]
    st2 = dp.load_state()
    assert st2["rate_backoff"]["streak"] == 1
    assert int(st2["launches"][day]) == 2, "限流失败不该烧掉日预算"
    assert not (tmp_path / ".dispatcher_off").exists(), "429 是限流不是余额耗尽，不该写硬停机开关"


def test_429连击退避翻倍且成功后清零(monkeypatch, tmp_path):
    """连击要翻倍退避；中间成功跑完一轮就清零，不许攒着算。"""
    _patch_paths(monkeypatch, tmp_path)
    _fake_siblings(monkeypatch)
    monkeypatch.delenv("ASTOCK_MULTI_CLI", raising=False)
    monkeypatch.setenv("ASTOCK_CLI", "dsh")
    log = tmp_path / "429.log"
    log.write_text("Too many requests (710022004)", encoding="utf-8")
    r1 = dp.note_quota_outcome(1, log, "q-a")
    r2 = dp.note_quota_outcome(1, log, "q-b")
    assert r2["rate_streak"] == 2
    assert r2["rate_until"] > r1["rate_until"], "连续限流退避必须拉长"
    good = tmp_path / "ok.log"
    good.write_text("done", encoding="utf-8")
    dp.note_quota_outcome(0, good, "q-c")
    assert dp.load_state()["rate_backoff"]["streak"] == 0


def test_status_显示额度熔断与恢复路径(monkeypatch, tmp_path):
    """验收口径：--status 要能一眼看出「为什么停」以及「怎么恢复」。"""
    import contextlib
    import io

    _patch_paths(monkeypatch, tmp_path)
    off = tmp_path / ".dispatcher_off"
    off.write_text(f"{dp.QUOTA_OFF_TAG}\t2026-12-07T07:40:00\t连续 2 次额度类失败\t最后一路 q-301 rc=1\n",
                   encoding="utf-8")
    st = dp.load_state(tmp_path / ".dispatcher_state.json")
    st["quota"] = {"streak": 2, "task": "q-301", "rc": 1, "marker": "insufficient_quota",
                   "at": "2026-12-07T07:40:00", "tripped_at": "2026-12-07T07:40:00"}
    dp.save_state(st, tmp_path / ".dispatcher_state.json")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = dp.main(["--status", "--root", str(tmp_path)])
    out = buf.getvalue()
    assert rc == 0 and "额度熔断" in out and "恢复" in out, out


def test_槽位收口回调拿到rc(monkeypatch, tmp_path):
    """多槽模式的额度判定挂在「一路真正结束」这一刻，不再等下一次完整体检。"""

    class Proc:
        def __init__(self, rc):
            self._rc = rc

        def poll(self):
            return self._rc

    class Handoff:
        def record(self, *a, **kw):
            return None

        def git_commits(self, *a, **kw):
            return []

    (tmp_path / "x.log").write_text("insufficient_quota\n", encoding="utf-8")
    monkeypatch.setattr(dp, "_sibling", lambda name: Handoff())
    seen = []
    slots = [{"pid": 1, "task": "q-301", "log": str(tmp_path / "x.log"), "_proc": Proc(1)}]
    alive = dp.reap_slots(
        slots, root=tmp_path, confirm_dead=0,
        on_finish=lambda slot, rc: seen.append((slot.get("task"), rc))
    )
    assert alive == [] and seen == [("q-301", 1)]

# ------------------------------------------- --status 在跑口径（q-332）

def test_read_state_counts_every_in_progress_item(tmp_path):
    """q-332：busy 只留第一条给 decide 用；展示必须拿到条数与名单。"""
    store = tmp_path / "ops" / "queue.json"
    store.parent.mkdir(parents=True)
    store.write_text(json.dumps({"items": [
        {"id": f"q-{i}", "status": "in_progress"} for i in range(1, 6)
    ]}), encoding="utf-8")
    s = dp.read_state(tmp_path)
    assert s["busy"] == "q-1" and s["busy_count"] == 5
    assert s["busy_ids"] == [f"q-{i}" for i in range(1, 6)]


def test_status_shows_queue_in_progress_when_slots_empty(monkeypatch, tmp_path):
    """验收：slots 空但队列 in_progress=5，--status 不许再显示「0 路在跑」。"""
    import contextlib
    import io

    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(dp, "SLOTS", tmp_path / ".dispatcher_slots.json")
    store = tmp_path / "ops" / "queue.json"
    store.parent.mkdir(parents=True)
    store.write_text(json.dumps({"items": [
        {"id": f"q-{i}", "status": "in_progress"} for i in range(1, 6)
    ]}), encoding="utf-8")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = dp.main(["--status", "--root", str(tmp_path)])
    out = buf.getvalue()
    assert rc == 0, out
    assert "在跑=5 条" in out and "q-1、q-2、q-3、q-4、q-5" in out, out
    assert "并发槽位：0 路" in out
    assert "队列实有 5 条 in_progress" in out and "以队列为准" in out, out


def test_slots_text_no_warning_when_slots_match():
    state = {"busy": "q-1", "busy_count": 5, "busy_ids": [f"q-{i}" for i in range(1, 6)]}
    text = dp.slots_text(state, [{"pid": i, "task": f"q-{i}"} for i in range(1, 6)])
    assert "5 路" in text and "滞后" not in text and "陈旧" not in text


# ------------------------------------------- cmd 包装槽位探活（q-392）
#
# 事故形状：槽位 pid 是 `cmd.exe /c doubao.cmd` 的包装进程，真正干活的是它拉起的 node。
# 包装先退、node 还在跑时，旧实现只问 _pid_alive(cmd_pid) 就判死 → 写假 finish、
# slots 清空、派工器以为 0 路 → 再派一遍同样的活（两路并行、预算白烧、文件互踩）。

def _fake_reap_siblings(monkeypatch):
    """把 handoff/journal 换成内存假货：回收路径要能被断言，且不往真实日志写。"""
    class Handoff:
        def __init__(self):
            self.records = []

        def record(self, entry):
            self.records.append(entry)
            return entry

        def git_commits(self, *a, **kw):
            return []

    class Journal:
        def __init__(self):
            self.rows = []

        def log(self, action, detail, target="", **kw):
            self.rows.append({"action": action, "detail": detail, "target": target, **kw})
            return {}

    handoff, journal = Handoff(), Journal()
    monkeypatch.setattr(dp, "_sibling", lambda name: {"handoff": handoff, "journal": journal}[name])
    return handoff, journal


def test_cmd包装退出但后代还活着_槽位不被回收(monkeypatch, tmp_path):
    """包装进程 poll() 已返回 rc，但进程树里有活的 node：任务没完，不许收槽。"""
    handoff, journal = _fake_reap_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(dp, "_pid_tree_alive", lambda pid, not_before=None: True)

    class DeadWrapper:
        def poll(self):
            return 0  # cmd.exe 已退出

    slots = [{"pid": 4242, "task": "q-392", "log": "x.log",
              "ts_start": "2026-12-07T09:19:11", "_proc": DeadWrapper()}]
    alive = dp.reap_slots(slots, root=tmp_path, confirm_dead=0)
    assert alive == slots, "包装死、后代活被当成整个任务结束 = slots 清空事故"
    assert handoff.records == [] and journal.rows == [], "没真正结束就不许写 finish / reap"


def test_判死要二次确认且多路同死只等一次(monkeypatch, tmp_path):
    """一次快照撞上退出瞬间会误判：判死必须 sleep 后复核；两路同死也只等一次。"""
    handoff, journal = _fake_reap_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(dp, "_pid_tree_alive", lambda pid, not_before=None: False)
    slept = []
    monkeypatch.setattr(dp.time, "sleep", lambda s: slept.append(s))

    slots = [{"pid": 999, "task": "q-x", "log": "x.log", "ts_start": "2026-12-07T09:00:00"},
             {"pid": 998, "task": "q-y", "log": "y.log", "ts_start": "2026-12-07T09:00:00"}]
    alive = dp.reap_slots(slots, root=tmp_path, confirm_dead=1.5)

    assert alive == [] and slept == [1.5], "每个死槽各睡一次会把 8 路体检拖成慢动作"
    assert len(handoff.records) == 2
    assert [r["action"] for r in journal.rows] == ["reap", "reap"], "回收没有留痕 = 槽位被谁清掉仍是黑箱"


def test_二次确认翻案就不回收(monkeypatch, tmp_path):
    """第一次判死、确认时又活了（刚好重启/句柄回收中）：以第二次为准，保留槽位。"""
    handoff, journal = _fake_reap_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_pid_alive", lambda pid: False)
    calls = {"n": 0}

    def tree(pid, not_before=None):
        calls["n"] += 1
        return calls["n"] >= 2

    monkeypatch.setattr(dp, "_pid_tree_alive", tree)
    monkeypatch.setattr(dp.time, "sleep", lambda s: None)
    slots = [{"pid": 777, "task": "q-z", "ts_start": "2026-12-07T09:00:00"}]

    alive = dp.reap_slots(slots, root=tmp_path, confirm_dead=1.0)
    assert alive == slots and handoff.records == [] and journal.rows == []


def test_不存在的pid不算活():
    """探活不许把 0 / 无效 pid 当成活，否则死槽永远收不掉。"""
    assert dp._pid_tree_alive(0) is False
    assert dp._pid_tree_alive(-5) is False


def test_非持锁实例拒写槽位账目(monkeypatch, tmp_path):
    """双实例现场：旧实例内存 slots 空，每 2 秒把账目写成 []。锁不是它的就不许写。"""
    handoff, journal = _fake_reap_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_SAVE_REFUSED_AT", [0.0])
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text("999999", encoding="utf-8")
    monkeypatch.setattr(dp, "LOCK", lock)

    slots_file = tmp_path / ".dispatcher_slots.json"
    slots_file.write_text("[]\n", encoding="utf-8")
    ok = dp.save_slots([{"pid": 1, "task": "q-x"}], slots_file)

    assert ok is False, "非持锁实例不该写成功"
    assert slots_file.read_text(encoding="utf-8").strip() == "[]", "僵尸实例把在跑槽位清空就是事故本身"
    assert [r["action"] for r in journal.rows] == ["warn"], "拒写必须留痕一次（限流到每分钟一条）"


def test_持锁实例可以写槽位账目(monkeypatch, tmp_path):
    """持锁实例（锁里就是自己）照常写，别把正常派工也拦了。"""
    _fake_reap_siblings(monkeypatch)
    lock = tmp_path / ".dispatcher.lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setattr(dp, "LOCK", lock)
    slots_file = tmp_path / ".dispatcher_slots.json"

    assert dp.save_slots([{"pid": 1, "task": "q-x"}], slots_file) is True
    assert json.loads(slots_file.read_text(encoding="utf-8"))[0]["task"] == "q-x"


def test_没有锁文件时不因归属校验丢账(monkeypatch, tmp_path):
    """锁还没建（单次运行/启动瞬间）时按旧行为写，宁可写也不许静默不写。"""
    _fake_reap_siblings(monkeypatch)
    monkeypatch.setattr(dp, "LOCK", tmp_path / ".dispatcher.lock")
    slots_file = tmp_path / ".dispatcher_slots.json"

    assert dp.save_slots([{"pid": 1, "task": "q-x"}], slots_file) is True
    assert json.loads(slots_file.read_text(encoding="utf-8"))[0]["pid"] == 1


def test_真实cmd包装被杀_子进程仍算活(monkeypatch, tmp_path):
    """真进程复现：杀 cmd.exe 后 _pid_alive=False，但它的 ping 子进程还在 → 树判活。"""
    import subprocess

    import pytest

    if os.name != "nt":
        pytest.skip("Windows 进程树探活")

    handoff, journal = _fake_reap_siblings(monkeypatch)
    wrapper = subprocess.Popen(
        [os.environ.get("COMSPEC", "cmd.exe"), "/c", "ping -n 8 127.0.0.1 >nul"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.8)
        pid = wrapper.pid
        assert dp._pid_alive(pid), "包装进程刚起就该是活的"
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        time.sleep(0.5)
        assert not dp._pid_alive(pid), "包装确实死了（旧判定到这里就收槽）"
        assert dp._pid_tree_alive(pid), "后代（ping）还活着，新判定必须算活"

        slots = [{"pid": pid, "task": "q-392", "log": str(tmp_path / "x.log"),
                  "ts_start": datetime.now().isoformat(timespec="seconds")}]
        assert dp.reap_slots(slots, root=tmp_path, confirm_dead=0.3) == slots
        assert handoff.records == [] and journal.rows == []
    finally:
        # 只清本测试拉起的残留后代，别碰别的进程
        for child, parent in dp._windows_process_parents():
            if parent == wrapper.pid:
                subprocess.run(["taskkill", "/F", "/PID", str(child)], capture_output=True)


def _supply_cycle(
    monkeypatch,
    tmp_path,
    *,
    items,
    state=None,
    slots=None,
    refill_rc=0,
    refill_out="REFILL +3",
    now=None,
    max_parallel=8,
):
    """跑常驻派工器（multi_loop）的一轮，只验证「供给自愈」这一段。

    不去真起进程、不落锁、不写真实状态：sleep 被换成抛哨兵异常，循环跑完第一轮就退出。
    do_refill 由测试注入并记账，返回值原样喂回被测算（所以能断言「补了几次」）。
    """
    import argparse
    import types

    import pytest as _pytest

    now = now or datetime(2026, 12, 7, 9, 30, 0)
    ops = tmp_path / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    store = ops / "queue.json"
    store.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    (ops / ".dispatcher_slots.json").write_text(
        json.dumps(slots or [], ensure_ascii=False), encoding="utf-8"
    )

    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(dp, "WAKE", tmp_path / ".dispatcher_wake")
    if state is not None:
        dp.save_state(state, tmp_path / ".dispatcher_state.json")

    calls: list[dict] = []
    plan_calls: list[dict] = []

    def fake_refill(root=dp.ROOT, timeout=180):
        calls.append({"root": str(root), "at": dp._now().isoformat(timespec="seconds")})
        return refill_rc, refill_out

    monkeypatch.setattr(dp, "do_refill", fake_refill)
    # FAMINE 告警里的 `plan.py famine --warn` 不许在单测里真起子进程。
    monkeypatch.setattr(
        dp.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(dp, "_now", lambda: now)
    monkeypatch.setattr(dp, "load_slots", lambda *a, **k: list(slots or []))
    monkeypatch.setattr(dp, "save_slots", lambda *a, **k: None)
    monkeypatch.setattr(dp, "reap_slots",
                        lambda s, root=None, on_finish=None, **kw: list(s))
    monkeypatch.setattr(dp, "read_pid", lambda *a, **k: os.getpid())

    def fake_plan(items, **kw):
        plan_calls.append(kw)
        return {"verdict": "wait", "reason": "单测：只验供给自愈", "budget": 0, "launch": []}

    fake_orch = types.SimpleNamespace(
        plan=fake_plan,
        daily_budget=lambda *a, **k: 48,
    )
    monkeypatch.setattr(
        dp, "_sibling",
        lambda name: fake_orch if name == "orchestrator"
        else types.SimpleNamespace(log=lambda *a, **k: None),
    )

    class _G:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def beat(self):
            return None

    monkeypatch.setattr(dp, "guard", lambda *a, **k: _G())

    stop = RuntimeError("cycle done")

    def fake_sleep(_s):
        raise stop

    monkeypatch.setattr(dp.time, "sleep", fake_sleep)
    args = argparse.Namespace(
        root=str(tmp_path), interval=10, min_interval=0, max_per_day=1000,
        max_parallel=max_parallel, cli=None, permission_mode="always_allow", timeout=1,
    )
    with _pytest.raises(RuntimeError, match="cycle done"):
        dp.multi_loop(args)
    return calls, dp.load_state(tmp_path / ".dispatcher_state.json"), plan_calls


def _deferred_items(n: int = 2) -> list[dict]:
    """pending 全是 defer 挡着的：可干 0，但队列不是空的（不是「没活」而是「供给断了」）。"""
    return [{"id": f"q-d{i}", "status": "pending", "defer_until": "2026-12-08T00:00:00"}
            for i in range(n)]


def test_供断自愈_可干0且有空槽就补一次货(monkeypatch, tmp_path):
    """白天断档的根因：可干 0、槽位空着，却要等 watchdog 的 5 分钟。这里当轮就补。"""
    calls, st_saved, _ = _supply_cycle(monkeypatch, tmp_path, items=_deferred_items(), slots=[])
    assert len(calls) == 1, calls
    assert st_saved.get("last_supply_refill_at") == "2026-12-07T09:30:00"


def test_供断自愈_900秒冷却内不重复补货(monkeypatch, tmp_path):
    """每 2 秒一轮的探活不能变成每 2 秒一次 queue.py refill —— 冷却挡的是这个。"""
    calls, st_saved, _ = _supply_cycle(
        monkeypatch, tmp_path, items=_deferred_items(),
        state={"last_supply_refill_at": "2026-12-07T09:28:20"},  # 差 100s < 900s
    )
    assert calls == []
    assert st_saved["last_supply_refill_at"] == "2026-12-07T09:28:20", "冷却期不该改写时间戳"


def test_供断自愈_冷却刚好过期就允许补货(monkeypatch, tmp_path):
    """边界：901s 已经是「上一轮很久以前」，不能因为冷却永远不补。"""
    calls, _, _ = _supply_cycle(
        monkeypatch, tmp_path, items=_deferred_items(),
        state={"last_supply_refill_at": "2026-12-07T09:14:59"},  # 差 901s
    )
    assert len(calls) == 1, calls


def test_供断自愈_可干大于0不补货(monkeypatch, tmp_path):
    """队列本身有活时不补：否则每轮都往 backlog 里预支，任务口径被稀释。"""
    calls, _, _ = _supply_cycle(
        monkeypatch, tmp_path,
        items=[{"id": "q-live", "status": "pending"}],
        slots=[],
    )
    assert calls == []


def test_供断自愈_槽位满也不补货(monkeypatch, tmp_path):
    """没空槽补了也派不出去，只会白改一次队列文件。"""
    calls, _, _ = _supply_cycle(
        monkeypatch, tmp_path, items=_deferred_items(),
        slots=[{"pid": os.getpid(), "task": f"q-s{i}"} for i in range(8)],
        max_parallel=8,
    )
    assert calls == []


def test_在跑口径以队列为准_槽位少记不空等(monkeypatch, tmp_path):
    """10:26 事故：队列 7 条在跑、槽位只记 6 条，旧算法按槽位判 8/8 已满白闲 1 路；
    统筹必须收到 running_count=7（队列为准），留出 1 个空槽。"""
    items = [{"id": f"q-b{i}", "status": "in_progress"} for i in range(7)]
    items.append({"id": "q-new", "status": "pending"})
    slots = [{"pid": os.getpid(), "task": f"q-b{i}"} for i in range(6)]
    _, _, plan_calls = _supply_cycle(monkeypatch, tmp_path, items=items, slots=slots)
    assert plan_calls, "统筹应被调用一次"
    assert plan_calls[-1]["running_count"] == 7


# ---------- 槽位账目对账（B1 线） -------------------------------------------

def test_reconcile_少记槽位补齐到队列in_progress条数():
    """现场事故：slots 只记 6 条而队列 8 条 in_progress；对账后条数必须恒等为 8。"""
    items = [{"id": f"q-{n}", "status": "in_progress"} for n in range(387, 395)]
    slots = [{"pid": 1000 + i, "task": f"q-{n}", "ts_start": "2026-12-07T10:00:00"}
             for i, n in enumerate(range(387, 393))]  # 只记 6 条
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: True)
    assert len(new_slots) == 8
    assert len(new_slots) == len([i for i in items if i["status"] == "in_progress"])
    by_task = {s["task"]: s for s in new_slots}
    for n in range(387, 393):
        assert by_task[f"q-{n}"]["pid"] == 1000 + (n - 387)  # 原有存活 pid 保留
    for n in (393, 394):
        missing = by_task[f"q-{n}"]
        assert missing["pid"] is None and missing["source"] == "queue"
    assert any("缺记" in x for x in notes)


def test_reconcile_死pid标stale且不回滚队列():
    items = [{"id": "q-dead", "status": "in_progress", "claimed_by": "tick:q-dead"}]
    slots = [{"pid": 99999, "task": "q-dead", "ts_start": "2026-12-07T09:00:00"}]
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: False)
    assert new_slots[0]["stale"] is True
    assert new_slots[0]["pid"] is None and new_slots[0]["source"] == "queue"
    assert items[0]["status"] == "in_progress", "不许自行把任务改回 pending"
    assert any("stale" in x for x in notes)


def test_reconcile摘除队列已结束的槽位():
    items = [{"id": "q-done", "status": "done"}]
    slots = [{"pid": 888, "task": "q-done", "ts_start": "2026-12-07T08:00:00"}]
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: False)
    assert new_slots == []
    assert any("已 done" in x and "移除陈旧槽位" in x for x in notes)


def test_reconcile_done任务外壳存活仍移除陈旧槽位():
    """现场：q-419/q-427 已 done，但启动外壳 cmd.exe 还挂着，槽位必须摘除。"""
    items = [{"id": "q-shell", "status": "done", "closed_at": "2026-12-07T11:25:45"}]
    slots = [{"pid": 35080, "task": "q-shell", "ts_start": "2026-12-07T10:48:34"}]
    # 外壳进程探活返回 True——队列是事实源，照样摘除，不被存活骗过
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: True)
    assert new_slots == []
    assert any("已 done" in x and "启动外壳" in x for x in notes)


def test_reconcile_in_progress而pid不存活保留槽位标stale():
    """在跑任务的 pid 已死：槽位保留并标 stale=true，队列状态不回滚。"""
    items = [{"id": "q-stale", "status": "in_progress", "claimed_by": "tick:q-stale"}]
    slots = [{"pid": 44444, "task": "q-stale", "ts_start": "2026-12-07T10:00:00"}]
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: False)
    assert len(new_slots) == 1
    assert new_slots[0]["stale"] is True
    assert items[0]["status"] == "in_progress"
    assert any("stale" in x for x in notes)


def test_reconcile存活句柄槽位保留真实pid():
    class FakeProc:
        pid = 7777

    items = [{"id": "q-live", "status": "in_progress"}]
    slots = [{"pid": 7777, "task": "q-live", "_proc": FakeProc()}]
    new_slots, _ = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: True)
    kept = next(s for s in new_slots if s["task"] == "q-live")
    assert kept["pid"] == 7777 and kept["source"] == "handle"


def test_reconcile_刚派出仍pending的存活槽位不摘除():
    """2026-12-07 12:37 现场：派出 6s 后 tick 还没 claim，队列仍是 pending，
    旧逻辑按「已 pending = 陈旧」摘槽，派工器下一轮立刻重派同一条，旧 tick 还在跑
    ——实测并发被放大到 13 路 vs 上限 8。宽限期内且进程存活必须保留。"""
    items = [{"id": "q-fresh", "status": "pending"}]
    started = (dp._now() - __import__("datetime").timedelta(seconds=8)).isoformat(timespec="seconds")
    slots = [{"pid": 27568, "task": "q-fresh", "ts_start": started}]
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: True)
    assert len(new_slots) == 1
    assert new_slots[0]["task"] == "q-fresh"
    assert new_slots[0]["pending_claim"] is True
    assert any("宽限" in x for x in notes)


def test_reconcile_超出claim宽限的pending槽位照旧摘除():
    items = [{"id": "q-old", "status": "pending"}]
    started = (dp._now() - __import__("datetime").timedelta(seconds=dp.CLAIM_GRACE_SEC + 60)
               ).isoformat(timespec="seconds")
    slots = [{"pid": 12345, "task": "q-old", "ts_start": started}]
    new_slots, notes = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: True)
    assert new_slots == []
    assert any("移除陈旧槽位" in x for x in notes)


def test_reconcile_刚派出但进程已死的pending槽位摘除():
    """宽限不是免死金牌：进程真死了照样摘，否则空槽被白占。"""
    items = [{"id": "q-deadfresh", "status": "pending"}]
    started = (dp._now() - __import__("datetime").timedelta(seconds=5)).isoformat(timespec="seconds")
    slots = [{"pid": 4242, "task": "q-deadfresh", "ts_start": started}]
    new_slots, _ = dp.reconcile_slots(slots, items, alive_check=lambda pid, s: False)
    assert new_slots == []


def test_reconcile_slots_cli落盘补齐(monkeypatch, tmp_path):
    """--reconcile-slots 一键修复：临时目录假队列 8 条在跑、槽位只记 6 条。"""
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "queue.json").write_text(json.dumps(
        {"items": [{"id": f"q-{n}", "status": "in_progress"} for n in range(387, 395)]}
    ), encoding="utf-8")
    (ops / ".dispatcher_slots.json").write_text(json.dumps(
        [{"pid": 1000 + i, "task": f"q-{n}"} for i, n in enumerate(range(387, 393))]
    ), encoding="utf-8")
    monkeypatch.setattr(dp, "SLOTS", ops / ".dispatcher_slots.json")
    rc = dp.main(["--reconcile-slots", "--root", str(tmp_path)])
    assert rc == 0
    saved = json.loads((ops / ".dispatcher_slots.json").read_text(encoding="utf-8"))
    assert len(saved) == 8


# ---------- 供给口径接线（B1 线） -------------------------------------------

def test_supply_snapshot_plan缺失时回落旧口径且只warn一次(monkeypatch, tmp_path):
    store = tmp_path / "ops" / "queue.json"
    store.parent.mkdir()
    store.write_text(json.dumps({"items": [
        {"id": "q-a", "status": "pending"},
        # defer 时间必须相对「现在」算：写成固定 2026-12-08T00:00:00 会在过点后
        # 变成已到点可干，claimable 从 1 变 2（2026-12-08 01:28 实测踩到）。
        {"id": "q-b", "status": "pending",
         "defer_until": (datetime.now() + timedelta(hours=1)).isoformat(timespec="seconds")},
    ]}), encoding="utf-8")

    def _missing(name):
        raise AttributeError(f"no sibling {name}")

    monkeypatch.setattr(dp, "_sibling", _missing)
    dp._SUPPLY_FALLBACK_WARNED["v"] = False
    snap1 = dp.supply_snapshot(tmp_path)
    assert snap1["supply_source"] == "legacy" and snap1["claimable"] == 1
    snap2 = dp.supply_snapshot(tmp_path)
    assert snap2["supply_source"] == "legacy" and snap2["claimable"] == 1


def test_famine告警每小时至多一次且只调一次CLI(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    dp._FAMINE_WARN_AT["v"] = 0.0  # 节流内存标志在同会话其他用例后要重置
    calls: list[list[str]] = []

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return FakeProc()

    monkeypatch.setattr(dp.subprocess, "run", fake_run)
    journal_rows: list[tuple[str, str]] = []
    monkeypatch.setattr(dp, "_sibling", lambda name: types.SimpleNamespace(
        log=lambda action, detail, task="", **k: journal_rows.append((action, detail))))

    snap = {"claimable": 0, "refillable": 0, "verdict": "FAMINE", "reasons": ["断供"]}
    first = dp.maybe_alarm_famine(snap, tmp_path)
    second = dp.maybe_alarm_famine(snap, tmp_path)
    assert first is True and second is False
    assert len(calls) == 1, "第二次在节流窗口内，不该再调 plan.py famine --warn"
    assert any("FAMINE" in d for _, d in journal_rows)
    st = dp.load_state(tmp_path / ".dispatcher_state.json")
    assert st["famine"]["last_warn_at"] > 0


def test_busy_count与容量口径():
    """在跑条数 = 队列 in_progress + 未 claim 的存活句柄；容量闸按此判空槽。"""
    items = [{"id": "a", "status": "in_progress"}, {"id": "b", "status": "in_progress"}]
    slots = [{"task": "c", "pending_claim": True}]
    assert dp.busy_count(items, slots) == 3
    assert dp.capacity_open(items, slots, 4) is True
    assert dp.capacity_open(items, slots, 3) is False


def test_双实例claim不重复且不破并发上限():
    """两个派工视角同时抢同一批待办：去重闸 + 容量硬闸双保险，在跑不超上限、无重复 claim。"""
    max_parallel = 3
    claimed: list[str] = []
    for _ in range(2):  # 两个实例各跑一轮选路
        taken = set(claimed)
        candidate = [{"id": f"q-{i}"} for i in range(10)]
        jobs, _held = dp.dedupe_launch(candidate, taken)
        fresh = [{"id": t, "status": "in_progress"} for t in claimed]
        for job in jobs:
            if not dp.capacity_open(fresh, [], max_parallel):
                break
            claimed.append(job["id"])
            fresh.append({"id": job["id"], "status": "in_progress"})
    assert len(claimed) == max_parallel
    assert len(set(claimed)) == len(claimed), "不得重复 claim 同一任务"


# ---------- 优雅停机 drain（B1 线） -----------------------------------------

def test_drain_wait已空槽位直接收敛():
    alive, residual, timed_out = dp.drain_wait([], timeout=1, root=Path("."))
    assert alive == [] and residual == [] and timed_out is False


def test_drain_wait超时不kill子进程并留残留(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "reap_slots",
                        lambda slots, root=None, on_finish=None, confirm_dead=2.0: list(slots))
    slots = [{"pid": 4242, "task": "q-x", "log": "x.log"}]
    alive, residual, timed_out = dp.drain_wait(slots, timeout=0.2, root=tmp_path, poll=0.05)
    assert timed_out is True and len(residual) == 1
    assert residual[0]["pid"] == 4242 and residual[0]["task"] == "q-x"
    # 全程没有 terminate/kill 调用：残留子进程交 B2 守护后续，派工器不杀


def test_drain超时残留转abandoned审计条目():
    """drain 超时后判不了死活的槽位必须标 abandoned 并从在跑账摘除，留审计行。

    旧行为：残留以 ``pid=None`` 空壳留在在跑账，下一任实例开局带着脏槽位误判
    （2026-12-07 q-600 换血残留事故）。审计条目要保留 task/pid/log/起时备查。
    """
    residual = [
        {"task": "q-600", "pid": None, "log": "x.log", "ts_start": "2026-12-07T15:44:00"},
        {"task": "q-601", "pid": 99999, "log": "y.log", "ts_start": "2026-12-07T15:44:05"},
    ]
    audited = dp._abandon_residual(residual)
    assert len(audited) == 2
    for row in audited:
        assert row["abandoned"] is True
    # pid=None 的 q-600 也进审计行，而不是留在在跑账当活槽位
    q600 = next(r for r in audited if r["task"] == "q-600")
    assert q600["pid"] is None and q600["log"] == "x.log"
    assert q600["ts_start"] == "2026-12-07T15:44:00"


def test_启动过滤摘除abandoned空壳槽位():
    """新实例启动接管时，历史 abandoned 空壳不进在跑账；正常槽位保留。"""
    slots = [
        {"task": "q-478", "pid": 628},
        {"task": "q-600", "pid": None, "abandoned": True},
    ]
    kept = dp._filter_abandoned(slots)
    assert [s["task"] for s in kept] == ["q-478"]


def test_runtime_state_增量合并不丢台账(monkeypatch, tmp_path):
    """写 phase/pid/slots 必须读-改-写合并：launches/assigned/budget_today 不许清零。"""
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    path = tmp_path / ".dispatcher_state.json"
    st = dp.load_state(path)
    st["launches"] = {"2026-12-07": 188}
    st["assigned"] = {"q-1": "2026-12-07T10:00:00"}
    st["budget_today"] = 1000
    dp.save_state(st, path)
    dp.write_runtime_state(phase="running", slots=[{"task": "q-1", "pid": 1}], state_path=path)
    after = dp.load_state(path)
    assert after["launches"] == {"2026-12-07": 188}
    assert after["assigned"] == {"q-1": "2026-12-07T10:00:00"}
    assert after["budget_today"] == 1000
    assert after["phase"] == "running" and after["pid"] == os.getpid()
    assert after["slots"] == [{"task": "q-1", "pid": 1}]


def test_stop空壳文件不触发drain并清除(tmp_path):
    p = tmp_path / ".dispatcher.stop"
    p.write_text("", encoding="utf-8")
    active, _ = dp.stop_file_active(p)
    assert active is False
    assert not p.exists(), "空壳 stop 必须被清除，不能残留成地雷"


def test_stop陈旧文件不触发并清除(tmp_path):
    p = tmp_path / ".dispatcher.stop"
    old = (dp._now() - timedelta(minutes=20)).isoformat()
    p.write_text(json.dumps({"pid": os.getpid(), "at": old}), encoding="utf-8")
    active, _ = dp.stop_file_active(p)
    assert active is False
    assert not p.exists()


def test_stop记录pid已死视为失效(tmp_path):
    p = tmp_path / ".dispatcher.stop"
    p.write_text(json.dumps({"pid": 999999, "at": dp._now().isoformat()}), encoding="utf-8")
    active, _ = dp.stop_file_active(p)
    assert active is False
    assert not p.exists()


def test_stop新鲜信号才触发drain(tmp_path):
    p = tmp_path / ".dispatcher.stop"
    p.write_text(json.dumps({"pid": os.getpid(), "at": dp._now().isoformat()}),
                 encoding="utf-8")
    active, reason = dp.stop_file_active(p)
    assert active is True
    assert p.exists()


def test_retire_stop_file改名留痕不留空壳(tmp_path):
    p = tmp_path / ".dispatcher.stop"
    p.write_text("x", encoding="utf-8")
    dp.retire_stop_file(p)
    assert not p.exists()
    assert list(tmp_path.glob(".dispatcher.stopped.*")), "收口后应改名留痕"


def test_剥除理由内嵌旧在跑计数():
    assert dp._strip_busy_count("槽位已满（8/8 在跑）") == "槽位已满"
    assert dp._strip_busy_count("可干 0 条（13 条被 defer 挡住）（在跑 7/8）") == "可干 0 条（13 条被 defer 挡住）"
    assert dp._strip_busy_count("") == ""
    assert dp._strip_busy_count(None) == ""


def test_status台账未就绪不崩(monkeypatch, tmp_path, capsys):
    _patch_paths(monkeypatch, tmp_path)
    (tmp_path / "ops").mkdir(exist_ok=True)
    (tmp_path / "ops" / "queue.json").write_text('{"items": []}', encoding="utf-8")

    def _missing(name):
        raise RuntimeError(f"ledger {name} missing")

    monkeypatch.setattr(dp, "_sibling", _missing)
    rc = dp.main(["--status", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and "台账未就绪" in out


# ── q-462：已派未认领 / 容量闸退避，同一个任务不许连派两路 ────────────────────────


def test_容量闸拒认领能从日志里认出来():
    assert dp.claim_capacity_refused("REFUSE: 并发已满 8/8（槽位占满，等在跑任务收工再认领）")
    assert dp.claim_capacity_refused("...\nREFUSE: 并发已满 8/8\n")
    assert not dp.claim_capacity_refused("CLAIMED q-461 同一 pending 任务")
    assert not dp.claim_capacity_refused("")


def test_容量已满且同号刚派过不再起第二路():
    """q-445 复盘：8 条 in_progress 占满容量，同号 3 分钟前刚派过 → 第二路必须被挡。"""
    items = [_item(f"q-{i}", status="in_progress") for i in range(8)]
    now = datetime(2026, 12, 7, 11, 56, 0)
    keep, held = dp.hold_repushed(
        [_job("q-445")], assigned={"q-445": "2026-12-07T11:53:46"}, now=now,
    )
    assert len(items) == 8, "场景前提：容量已被别人占满"
    assert keep == [] and "派过同一 id" in held[0]["reason"]
    keep2, held2 = dp.hold_repushed(
        [_job("q-445")], assigned={"q-445": "2026-12-07T11:40:00"}, now=now,
    )
    assert [j["id"] for j in keep2] == ["q-445"] and held2 == []


def test_槽位里待认领的同号即使队列看着pending也不重派():
    now = datetime(2026, 12, 7, 12, 6, 0)
    keep, held = dp.hold_repushed(
        [_job("q-460")], slots=[{"task": "q-460", "pid": 38352, "pending_claim": True}], now=now,
    )
    assert keep == [] and "pending_claim" in held[0]["reason"]
    keep2, held2 = dp.hold_repushed(
        [_job("q-460")], slots=[{"task": "q-460", "pid": None}], now=now,
    )
    assert [j["id"] for j in keep2] == ["q-460"] and held2 == []


def test_容量退避未到期前不重派_到期后放行():
    now = datetime(2026, 12, 7, 12, 6, 0)
    keep, held = dp.hold_repushed([_job("q-455")], holds={"q-455": "2026-12-07T12:16:00"}, now=now)
    assert keep == [] and "退避中" in held[0]["reason"]
    keep2, held2 = dp.hold_repushed([_job("q-455")], holds={"q-455": "2026-12-07T11:56:00"}, now=now)
    assert [j["id"] for j in keep2] == ["q-455"] and held2 == []


def test_收口时命中并发已满就进hold并留warn(monkeypatch, tmp_path):
    log = tmp_path / "dispatcher_launch.log"
    log.write_text("$ doubao -p ...\nREFUSE: 并发已满 8/8（槽位占满，等在跑任务收工再认领）\n",
                   encoding="utf-8")
    monkeypatch.setattr(dp, "STATE", tmp_path / "state.json")
    warns: list[str] = []
    monkeypatch.setattr(dp, "_journal_warn", warns.append)
    res = dp.note_capacity_refusal("q-460", log, now=datetime(2026, 12, 7, 12, 6, 0))
    assert res["refused"] is True and res["until"] == "2026-12-07T12:16:00"
    saved = json.loads(dp.STATE.read_text(encoding="utf-8"))
    assert saved["capacity_hold"] == {"q-460": "2026-12-07T12:16:00"}
    assert warns and "并发已满" in warns[0] and "q-460" in warns[0]
    # 正常收工（日志里没有容量闸拒认领）不写 hold、不留 warn；日志读不到也不误锁
    ok = tmp_path / "ok.log"
    ok.write_text("CLAIMED q-461\n", encoding="utf-8")
    warns.clear()
    assert dp.note_capacity_refusal("q-461", ok, now=datetime(2026, 12, 7, 12, 6, 0))["refused"] is False
    assert warns == []
    assert dp.note_capacity_refusal("q-462", tmp_path / "missing.log")["refused"] is False


# ── q-476：派活前的空槽必须按 claim 同源口径算（8/8 满槽不许再起第 9 路）────────────

orc = _load("orchestrator_under_test", "ops/orchestrator.py")


class _FakeProc:
    """假句柄：poll() 返回 None=活着，返回 rc=已退出。"""

    def __init__(self, rc=None):
        self._rc = rc

    def poll(self):
        return self._rc


def test_capacity_view按claim同源口径数在跑():
    """queue.claim 数的是 in_progress **行数**；派工器必须同源，不许按 id 去重少算。"""
    items = [_item(f"q-{i}", status="in_progress") for i in range(8)]
    slots = [{"task": f"q-{i}", "pid": 100 + i} for i in range(8)]
    v = dp.capacity_view(items, slots, 8)
    assert v["queue_rows"] == 8 and v["queue_unique"] == 8
    assert v["inflight"] == 8 and v["free"] == 0
    assert v["note"] == ""
    assert dp.capacity_open(items, slots, 8) is False


def test_槽位8条在跑加队列8条in_progress时plan不发放():
    """q-476 验收②：slots 8 条 + 队列 8 条 in_progress → plan() 必须返回空。"""
    items = [_item(f"q-{i}", status="in_progress") for i in range(8)]
    items += [_item(f"q-9{k}") for k in range(4)]  # 还有 4 条可干候选
    slots = [{"task": f"q-{i}", "pid": 100 + i} for i in range(8)]
    v = dp.capacity_view(items, slots, 8)
    pl = orc.plan(
        items,
        running_count=max(len({i["id"] for i in items if i["status"] == "in_progress"}),
                          v["inflight"]),
        now=NOW,
        last_launch=None,
        launches_today=0,
        max_parallel=8,
        min_interval=600,
        slot_tasks=[str(s["task"]) for s in slots],
    )
    assert pl["verdict"] == "wait"
    assert pl["launch"] == []
    assert pl["slots_free"] == 0
    assert "槽位已满（8/8 在跑）" in pl["reason"]


def test_同id重复残条按行数算不给第9路开口子():
    """队列里有同 id 重复 in_progress 残条时，去重口径会少算一路（q-476 实测差集）。"""
    rows = [_item(f"q-{i}", status="in_progress") for i in range(7)]
    rows.append(_item("q-0", status="in_progress"))          # 同 id 残条：8 行 7 个 id
    slots = [{"task": f"q-{i}", "pid": 100 + i} for i in range(7)]
    v = dp.capacity_view(rows, slots, 8)
    assert v["queue_rows"] == 8 and v["queue_unique"] == 7 and v["dup_rows"] == 1
    assert v["inflight"] == 8 and v["free"] == 0
    assert "同 id 重复" in v["note"]
    # 旧口径（去重 busy_count）只算 7 → 会判有空槽，这就是白烧一次配额的直接原因
    assert dp.busy_count(rows, slots) == 7


def test_刚spawn未claim的活句柄占闸_死句柄不占():
    """reconcile 要等下一轮才打 pending_claim；同一轮刚起的活句柄必须先占住容量。"""
    items = [_item(f"q-{i}", status="in_progress") for i in range(7)]
    pending = _item("q-99", status="pending")
    alive = {"task": "q-99", "_proc": _FakeProc(None)}
    dead = {"task": "q-98", "_proc": _FakeProc(0)}
    v_alive = dp.capacity_view(items + [pending], [alive], 8)
    assert v_alive["slot_only"] == ["q-99"]
    assert v_alive["inflight"] == 8 and v_alive["free"] == 0
    assert "已派未 claim" in v_alive["note"]
    assert dp.capacity_open(items + [pending], [alive], 8) is False
    v_dead = dp.capacity_view(items + [pending], [dead], 8)
    assert v_dead["slot_only"] == [] and v_dead["inflight"] == 7 and v_dead["free"] == 1
    assert dp.capacity_open(items + [pending], [dead], 8) is True


def test_批量派活时刚起的槽位立即计入_不超卖到9路():
    """同一轮 for job in jobs 里，前面刚 spawn 的槽位没有 pending_claim 也必须占闸。"""
    claimed: list[dict] = []
    slots: list[dict] = []
    for i in range(12):
        fresh = list(claimed)
        if not dp.capacity_open(fresh, slots, 8):
            break
        claimed.append(_item(f"q-{i}", status="in_progress"))
        slots.append({"task": f"q-{i}", "_proc": _FakeProc(None)})
        # 队列落盘前（tick 还没 claim），槽位仍是 pending：旧逻辑此刻 busy 仍算 0
    assert len(claimed) == 8, f"最多 8 路，实际起了 {len(claimed)} 路"


def test_口径差打印差集且按较紧的判():
    """q-476 验收④：两侧计数不同源时打印差集（含具体 id / 行数），不是硬起。"""
    rows = [_item(f"q-{i}", status="in_progress") for i in range(7)]
    slots = [{"task": f"q-{i}", "pid": 100 + i} for i in range(7)]
    slots.append({"task": "q-88", "pending_claim": True})     # 已派未 claim 的第 8 路
    v = dp.capacity_view(rows, slots, 8)
    msg = dp.capacity_note(v)
    assert msg.startswith("口径差｜") and "q-88" in msg and "8/8" in msg
    assert v["free"] == 0 and dp.capacity_open(rows, slots, 8) is False
    # 两侧一致时不出口径差文案（别每轮刷屏）
    same = dp.capacity_view([_item("a", status="in_progress")], [], 8)
    assert dp.capacity_note(same) == ""


def test_死pid的pending_claim残留不占容量():
    """重启后 _proc 句柄丢失，只剩 pid+pending_claim 标记：探活为死的残留不得计入 inflight。

    2026-12-07 16:36 现场：槽位账 9 路 vs 队列 in_progress 6 条，多出的幻影路数就是
    已死 pid 残留只凭布尔标记被算成在跑，把真候选挡死。探活存活的残留仍占闸（防同任务双跑）。
    """
    items = [_item(f"q-{i}", status="in_progress") for i in range(7)]
    pending = _item("q-99", status="pending")
    dead_slot = {"task": "q-98", "pid": 38352, "pending_claim": True}
    alive_slot = {"task": "q-97", "pid": 38353, "pending_claim": True}

    def check(pid, slot):
        return pid == 38353

    v = dp.capacity_view(items + [pending], [dead_slot, alive_slot], 8, alive_check=check)
    assert v["slot_only"] == ["q-97"], "死 pid 残留不得进 slot_only"
    assert v["inflight"] == 8 and v["free"] == 0
    assert dp.busy_count(items + [pending], [dead_slot, alive_slot], alive_check=check) == 8


# ------------------------- 会话首行命名（车道 + 任务号 + 标题）

_LANE_CASES = [
    ("orchestrate", "统筹"), ("research", "研究"), ("ops", "运维"),
    ("data", "数据"), ("audit", "审计"), ("docs", "文档"),
]


def test_lane_label_mapping_table():
    """六条车道全枚举：防止以后加车道漏映射；缺失按 research 兜底为「研究」。"""
    for lane, label in _LANE_CASES:
        assert dp._lane_label(lane) == label, lane
    assert dp._lane_label("") == "研究"
    assert dp._lane_label(None) == "研究"


def test_lane_unknown_falls_back_other_and_warns(monkeypatch):
    warned: list[str] = []
    monkeypatch.setattr(dp, "_journal_warn", lambda m: warned.append(m))
    assert dp._lane_label("bogus") == "其他"
    assert len(warned) == 1
    assert "unknown_lane" in warned[0] and "bogus" in warned[0] and "其他" in warned[0]


def test_job_lane_队列还没写lane也要按标题推断统筹():
    """q-864 实测：任务刚 add、lane 未落盘就被捞到，提示词首行错写成「研究」。"""
    job = {"id": "q-864", "title": "统筹车道：round-004 收口与下一轮供给", "lane": ""}
    assert dp._job_lane(job) == "orchestrate"
    assert dp._lane_label(dp._job_lane(job)) == "统筹"
    # 旧快照把 lane 写成 research 也要纠正为统筹
    stale = {**job, "lane": "research"}
    assert dp._job_lane(stale) == "orchestrate"
    # handoff 工具任务即使队列缺失 lane，也不能被推断成统筹
    tool = {"id": "q-855", "title": "handoff brief 标注超预算槽位",
            "files": ["ops/handoff.py"], "lane": ""}
    assert dp._job_lane(tool) == "ops"


def test_identity_prompt_title_and_lane_prefix():
    text = dp.identity_prompt("q-999", title="某任务标题", lane="research")
    first = text.splitlines()[0]
    assert re.fullmatch(
        r"【研究 q-999｜某任务标题】你是这一路的自动 tick（派工器 pid \d+ 唤起）。", first)


def test_identity_prompt_title_truncated_at_28():
    long = "测" * 40
    text = dp.identity_prompt("q-999", title=long, lane="data")
    first = text.splitlines()[0]
    assert "…" in first
    m = re.fullmatch(
        r"【数据 q-999｜(.+)】你是这一路的自动 tick（派工器 pid \d+ 唤起）。", first)
    assert m and len(m.group(1).rstrip("…")) == 28


def test_identity_prompt_no_title_no_pipe():
    text = dp.identity_prompt("q-999", lane="ops")
    first = text.splitlines()[0]
    assert first.startswith("【运维 q-999】") and "｜" not in first
    # 缺 lane 也兜底研究、无标题不出现 ｜
    plain = dp.identity_prompt("q-999")
    assert plain.splitlines()[0].startswith("【研究 q-999】")


def test_统筹车道用专用提示词_不是通用执行提示():
    job = {"id": "q-864", "title": "统筹车道：round-004 收口与下一轮供给",
           "files": ["reports/collab_orchestrate_round004_final.md"]}
    text = dp._prompt_for_job(job, "orchestrate")
    assert text == dp.COORDINATOR_PROMPT
    assert "只做全局调度与收口，不是执行工" in text
    assert "不写业务代码、不跑回测、不替别的车道交付" in text
    assert "别的车道正在跑是正常状态" in text
    # 其它车道仍走通用提示，不被统筹提示污染
    assert dp._prompt_for_job({"id": "q-855", "title": "修 handoff 工具",
                               "files": ["ops/handoff.py"]}, "ops") == dp.TICK_PROMPT
    # 复核任务优先只读提示
    assert dp._prompt_for_job({"review": True}, "audit") == dp.REVIEW_PROMPT


def test_identity_prompt_title_sanitized_brackets():
    text = dp.identity_prompt("q-999", title="标题【含｜换行\n第二行】", lane="audit")
    first = text.splitlines()[0]
    assert first.count("【") == 1 and first.count("】") == 1
    assert "【" not in first.split("【", 1)[1]


def test_identity_prompt_claim_block_unchanged_after_first_line():
    """首行之后的 claim-first 硬指令逐字不动（止血口径不许被命名改动破坏）。"""
    text = dp.identity_prompt("q-999", title="某标题", lane="docs")
    body = "\n".join(text.splitlines()[1:])
    assert body.startswith(
        "派工器已经给你派好任务号，**先认领它再干别的**：\n"
        "1. 第一件事跑 `python ops/queue.py claim --id q-999 --by tick:q-999`；")
    assert "--fallback" in body and "只能做 next 当场给你的那一条" in body


# ------------------------- §11 人工暂停 / §9.0 release_needed

def test_pause_status_none(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "PAUSE", tmp_path / ".dispatcher.pause")
    r = dp.pause_status()
    assert r["paused"] is False and r["expired"] is False


def test_pause_status_active(monkeypatch, tmp_path):
    # 时间必须相对当前时刻生成：写死绝对时间会让用例在那一刻之后必然转红
    # （2026-12-07 曾写死 until=18:00，过了 18:00 就失败）。
    now = datetime.now()
    p = tmp_path / ".dispatcher.pause"
    p.write_text(json.dumps({"at": now.isoformat(timespec="seconds"), "by": "operator",
                             "reason": "人工暂停",
                             "until": (now + timedelta(hours=1)).isoformat(timespec="seconds")}),
                 encoding="utf-8")
    monkeypatch.setattr(dp, "PAUSE", p)
    r = dp.pause_status()
    assert r["paused"] is True and r["expired"] is False
    assert r["by"] == "operator" and r["until"]


def test_pause_status_expired(monkeypatch, tmp_path):
    p = tmp_path / ".dispatcher.pause"
    p.write_text(json.dumps({"by": "operator", "until": "2026-12-07T16:00:00"}),
                 encoding="utf-8")
    monkeypatch.setattr(dp, "PAUSE", p)
    r = dp.pause_status()
    assert r["expired"] is True and r["paused"] is False


def test_pause_status_bad_json(monkeypatch, tmp_path):
    p = tmp_path / ".dispatcher.pause"
    p.write_text("{ broken", encoding="utf-8")
    monkeypatch.setattr(dp, "PAUSE", p)
    r = dp.pause_status()
    assert r["paused"] is False and r["expired"] is False


def test_release_needed_no_when_modules_older(monkeypatch):
    monkeypatch.setattr(dp, "_BOOT_TS", time.time() + 1000)  # 启动时刻在未来 → 模块都更老
    rel, _ = dp.release_needed()
    assert rel is False


def test_release_needed_yes_when_module_newer(monkeypatch):
    monkeypatch.setattr(dp, "_BOOT_TS", 0)  # 启动时刻很早 → 现存模块 mtime 都更新
    rel, why = dp.release_needed()
    assert rel is True and "dispatcher.py" in why

