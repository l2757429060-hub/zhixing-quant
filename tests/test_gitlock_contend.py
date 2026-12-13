"""tests/test_gitlock_contend.py — git 写锁 8 路并发实测（q-085）

要回答的只有两个问题，答案要能落到数字上：

1) 8 路 tick 同时挤 `git add/commit` 时，等锁的代价有多大？
   （拿锁等待 P50/P95、撞锁次数、8 路全部做完的总耗时）
2) 持锁进程崩了没 release（僵尸锁），要多久才能被回收？900s 的 STALE 是松还是紧？

结论门槛（抄队列验收口径，不自行放宽）：
- P95 等待 > 30s 或 僵尸锁回收 > 300s → 把 STALE 从 900 降到 300，并在 README 写清副作用；
- 两条都没越线 → 维持 900，但必须给出「真实持锁时长」与 STALE 的比值，证明松紧有依据。

全程使用临时锁文件（`ASTOCK_GITLOCK_PATH` 注入），绝不碰真实的 `ops/.git_write.lock`：
真实锁被测试抢一下，正在提交的 tick 立刻撞 `.git/index.lock`，测试会变成事故。
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

N_WAY = 8            # 派工器默认 8 路
HOLD_SECONDS = 1.0   # 每路持锁 1s（模拟一次 add+commit+push 里最容易被挤的那段）
WAIT_SECONDS = 120   # 单路最长等 2 分钟，等不到就是锁出了问题，不该让它无限挂
P95_MAX = 30.0       # 验收门槛
RECLAIM_MAX = 300.0  # 验收门槛


def _load_gitlock():
    spec = importlib.util.spec_from_file_location("ops_gitlock_contend_under_test", ROOT / "ops" / "gitlock.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gling = _load_gitlock()


@pytest.fixture(autouse=True)
def _no_journal(monkeypatch):
    """进程内测试不写 journal：压测事件不是真实工作，不能污染审计日志。"""
    monkeypatch.setattr(gling, "_jlog", lambda *a, **k: None)

# 子进程里跑的压测工人：importlib 按路径加载同一个 gitlock.py，拿锁→持锁→放锁→回报 JSON。
# `_jlog` 被换成空函数：压测不是真实工作，不能往 data/logs/journal.jsonl 里灌假事件。
_WORKER_TEMPLATE = r'''
import importlib.util, json, os, sys, time
spec = importlib.util.spec_from_file_location("gl_worker", r"__GITLOCK__")
gl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl)
gl._jlog = lambda *a, **k: None
t0 = time.perf_counter()
ok = gl.acquire(wait=__WAIT__, by="contend-bench")
waited = time.perf_counter() - t0
if ok:
    time.sleep(__HOLD__)
    gl.release(by="contend-bench")
print(json.dumps({"ok": bool(ok), "wait": waited, "collisions": gl.COLLISIONS, "pid": os.getpid()}))
'''


def _p95(values: list[float]) -> float:
    """线性插值 P95，和 reports 里其他分位数口径一致。"""
    xs = sorted(values)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * 0.95
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] * (hi - k) + xs[hi] * (k - lo)


def run_contention(tmp_path: Path, n: int = N_WAY, hold: float = HOLD_SECONDS, wait: int = WAIT_SECONDS) -> dict:
    """起 n 个子进程同时抢同一把（临时）锁，回报等待时长、撞锁次数与总耗时。"""
    lock = Path(tmp_path) / ".git_write.lock"
    code = (_WORKER_TEMPLATE
            .replace("__GITLOCK__", str((ROOT / "ops" / "gitlock.py").resolve()))
            .replace("__WAIT__", str(int(wait)))
            .replace("__HOLD__", repr(float(hold)))
    )
    env = dict(os.environ)
    env["ASTOCK_GITLOCK_PATH"] = str(lock)
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.perf_counter()
    procs = [
        subprocess.Popen([sys.executable, "-c", code], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        for _ in range(n)
    ]
    results, failures = [], []
    for proc in procs:
        out, err = proc.communicate(timeout=wait + hold * n + 60)
        line = next((ln for ln in reversed(out.splitlines()) if ln.strip().startswith("{")), "")
        if proc.returncode != 0 or not line:
            failures.append({"rc": proc.returncode, "out": out[-400:], "err": err[-400:]})
            continue
        results.append(json.loads(line))
    makespan = time.perf_counter() - t0

    waits = [r["wait"] for r in results]
    assert not failures, f"{len(failures)}/路压测工人异常：{failures[:2]}"
    assert all(r["ok"] for r in results), "有人没拿到锁，说明锁被误判僵尸或等待上限不够"
    return {
        "n": n,
        "hold": hold,
        "makespan": makespan,
        "waits": waits,
        "p50": sorted(waits)[len(waits) // 2],
        "p95": _p95(waits),
        "max_wait": max(waits),
        "collisions": sum(r["collisions"] for r in results),
        "serialized": makespan >= n * hold * 0.8,
        "lock_left": lock.exists(),
    }


# --- 并发本体 ---------------------------------------------------------------

def test_eight_way_contention_serializes_within_budget(tmp_path):
    """8 路同时抢锁：必须全部拿到、必须真的串行、P95 与撞锁次数都要有数。"""
    stat = run_contention(tmp_path, n=N_WAY, hold=HOLD_SECONDS)
    assert stat["serialized"], f"总耗时 {stat['makespan']:.1f}s 明显小于 8*{HOLD_SECONDS}s，锁没起作用"
    assert stat["collisions"] > 0, "一次撞锁都没有，说明压测没制造出竞争，结论无效"
    assert stat["p95"] <= P95_MAX, f"P95 等待 {stat['p95']:.1f}s 超过 {P95_MAX}s 门槛"
    assert not stat["lock_left"], "压测结束后锁文件残留，说明 release 没跑通"


def test_single_holder_never_overlaps(tmp_path):
    """两条互补证据：锁文件在同一时刻只允许一个进程写，第二路必须走等待而不是并行。"""
    stat = run_contention(tmp_path, n=2, hold=2.0)
    assert stat["collisions"] >= 1
    assert stat["max_wait"] >= 0.5, "第二路几乎是瞬时拿锁，说明第一路根本没先拿到"


# --- 僵尸锁回收 -------------------------------------------------------------

def test_zombie_lock_reclaim_time(tmp_path, monkeypatch):
    """崩掉的持锁者（时间戳早于 STALE）应在一轮轮询内被回收，而不是把流水线钉死 15 分钟。"""
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    lock.write_text(f"999999 2020-01-01T00:00:00", encoding="utf-8")
    t0 = time.perf_counter()
    assert gling.acquire(0) is True
    elapsed = time.perf_counter() - t0
    assert elapsed <= RECLAIM_MAX, f"僵尸锁回收耗时 {elapsed:.1f}s 超过 {RECLAIM_MAX}s"
    assert str(os.getppid()) in lock.read_text(encoding="utf-8")
    gling.release()


def test_fresh_lock_is_not_reclaimed(tmp_path, monkeypatch):
    """反向证据：刚拿下的锁不能被当僵尸抢走，否则两路同时 commit 直接踩 index。"""
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    epoch = gling._self_epoch()
    lock.write_text(f"{os.getpid()} {epoch:.3f} {gling.now_iso()}", encoding="utf-8")
    assert gling._stale("test") is False
    assert gling.acquire(0) is False, "新锁被误判僵尸"


# --- 等锁提示 ---------------------------------------------------------------

def test_long_wait_prints_holder(tmp_path, monkeypatch, capsys):
    """等锁超时前必须把「在等谁、等了多久」打出来：并发下最贵的是不知道卡在谁身上。"""
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    monkeypatch.setattr(gling, "POLL", 0.2)
    epoch = gling._self_epoch()
    lock.write_text(f"{os.getpid()} {epoch:.3f} {gling.now_iso()}", encoding="utf-8")
    assert gling.acquire(wait=1.2, by="q-test", hint_after=0.5) is False
    out = capsys.readouterr().out
    assert "WAITING" in out and str(os.getpid()) in out
    assert "TIMEOUT" in out


# --- 不碰真实锁 -------------------------------------------------------------

def test_default_lock_path_is_real_lock_unless_env_set():
    """测试若在没注入路径时跑 acquire，会锁住真实提交链——这条钉住默认路径与注入语义。"""
    assert gling.default_lock_path() == ROOT / "ops" / ".git_write.lock"
    # 测试进程本身没设注入变量时，模块里的 LOCK 只能是真实锁（本文件其余用例都 monkeypatch 掉了）
    if "ASTOCK_GITLOCK_PATH" not in os.environ:
        assert gling.LOCK == gling.default_lock_path()


# --- q-518：短命 holder 的 pid 被复用（2026-12-07 复测） ------------------------
#
# 为什么单独测：锁记录写的是 `os.getppid()`（tick 外壳），不是 acquire 子进程。
# 一键式 `python ops/gitlock.py acquire`、「外壳起提交进程后自己立刻退出」都算短命 holder——
# 记录里的 pid 在拿锁后马上变成死号，Windows 又把 pid 号回收给新进程，于是 `_diagnose`
# 看到「pid 存活 + epoch 不符」。q-503 给这一态加了 WARN_AT(300s) 宽限（只报不抢）。
# 要回答两问，答案必须是数字：
#   1) 这种「看起来是僵尸、实际还活着」的锁会不会被误抢 —— 被抢次数必须 0；
#   2) 宽限会不会把可回收拖到 STALE(600s) —— 即最坏干等是 300s 还是 600s。
#
# 时间不做真等：把记录的 `at` 回拨到目标年龄，让 `_age_seconds()` 算出真实秒数；
# 阈值一律取模块里的生产值（WARN_AT/STALE），测试不改任何阈值。

WARN_AT = gling.WARN_AT
STALE = gling.STALE


def _seed_lock(lock: Path, pid: int, epoch: float | None, age_s: float,
               owner: str = "q-518-seed") -> str:
    """造一条「age_s 秒之前拿下」的锁记录；epoch=None 表示不写 epoch 列（旧格式/探测失败）。"""
    at = (datetime.now() - timedelta(seconds=age_s)).isoformat(timespec="seconds")
    fields = [str(pid)]
    if epoch is not None:
        fields.append(f"{epoch:.3f}")
    fields.extend([at, owner])
    text = " ".join(fields)
    lock.write_text(text, encoding="utf-8")
    return text


def _dead_pid() -> int:
    """取一个确定已退出的 pid（短命 holder 死掉后的样子），不硬编码 999999 之类。"""
    proc = subprocess.Popen([sys.executable, "-c", "pass"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.wait(timeout=60)
    return proc.pid


@pytest.mark.parametrize("age", [5.0, WARN_AT - 1])
def test_live_pid_reused_lock_is_not_stolen_within_grace(tmp_path, monkeypatch, age):
    """宽限期内（跑到 299s 临界）撞见「pid 存活但 epoch 不符」只能告警，绝不能抢。

    这是 q-503 那条宽限存在的唯一理由：epoch 探测在权限/兼容性差的环境下会取不到值，
    若因此把「活锁」判成复用而抢掉，两路同时 commit 直接踩 .git/index.lock。
    """
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    real_epoch = gling._self_epoch()
    assert real_epoch > 0, "本机取不到进程 epoch，这条用例的探测口径不成立"
    before = _seed_lock(lock, os.getpid(), real_epoch - 5000, age)

    diag = gling._diagnose()
    assert diag["state"] == "pid_reused_young", f"{age:.0f}s：{diag['state']} / {diag['reason']}"
    assert diag["reclaimable"] is False
    assert gling.acquire(0) is False, f"{age:.0f}s 时这把活锁被抢了（被抢次数必须 0）"
    assert lock.read_text(encoding="utf-8") == before, "宽限期内锁记录被改写，等价于被抢"


def test_reused_pid_reclaimed_at_warn_line_not_stale(tmp_path, monkeypatch):
    """过了 WARN_AT(300s) 的复用锁，第一次轮询就要回收——代价上限是 300s，不是 600s。

    若这里要等到 STALE 才回收，说明宽限被实现成了「300 之后仍不可回收」，
    短命 holder 场景下就等于把活锁拖成 600s 干等。
    """
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    real_epoch = gling._self_epoch()
    _seed_lock(lock, os.getpid(), real_epoch - 5000, WARN_AT + 1)

    diag = gling._diagnose()
    assert diag["state"] == "pid_reused", diag["reason"]
    assert diag["reclaimable"] is True

    t0 = time.perf_counter()
    assert gling.acquire(0) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"过 300s 线后仍等了 {elapsed:.1f}s 才回收，说明被拖向 600s"
    gling.release()


def test_dead_pid_lock_pays_600s_stale_wait(tmp_path, monkeypatch):
    """pid 已死（还没被复用）的锁：300~600s 之间是纯干等，宽限对它一点忙帮不上。

    这就是「600s 干等」的真实来源——不是宽限造成的，而是 `pid_missing` 不自动回收
    （跨命令持锁 + 探测误判的代价）。测试用回拨时间戳把这条线钉住。
    """
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    dead = _dead_pid()
    assert gling._pid_probe(dead)[0] is False

    _seed_lock(lock, dead, None, WARN_AT + 30)          # 330s：已过告警线，仍不可回收
    diag = gling._diagnose()
    assert diag["state"] == "pid_missing", diag["reason"]
    assert diag["reclaimable"] is False
    assert gling.acquire(0) is False, "pid 已死的锁在 330s 被回收，等于跳过了 STALE 线"

    _seed_lock(lock, dead, None, STALE + 1)             # 601s：才可回收
    assert gling._diagnose()["reclaimable"] is True
    assert gling.acquire(0) is True
    gling.release()


def test_legacy_record_without_epoch_reads_healthy_until_stale(tmp_path, monkeypatch):
    """最坏的一条：acquire 时 epoch 探测失败（不写 epoch 列）→ 复用后读侧仍判「正常持有」。

    既不告警也不回收，只剩 600s 时间线；status 还会把它写成「正常持有（pid 存活且 epoch 一致）」。
    这是宽限的盲区，报告里必须写明，不能当成「有宽限就安全」。
    """
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gling, "LOCK", lock)
    _seed_lock(lock, os.getpid(), None, STALE - 50)     # 550s，pid 存活、没有 epoch 列
    diag = gling._diagnose()
    assert diag["state"] == "healthy", diag["reason"]
    assert diag["reclaimable"] is False
    assert gling.acquire(0) is False

    _seed_lock(lock, os.getpid(), None, STALE + 1)
    assert gling.acquire(0) is True
    gling.release()


# --- 8 路压测：每路 holder 的父进程拿锁后立刻退出（accept 指定的场景） ------------

LAUNCHER_CODE = r'''
import subprocess, sys
worker, result = sys.argv[1], sys.argv[2]
subprocess.Popen([sys.executable, worker, result],
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("LAUNCHED")
'''

WORKER_CODE = r'''
import importlib.util, json, os, sys, time
spec = importlib.util.spec_from_file_location("gl_shortlived", r"__GITLOCK__")
gl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl)
t0 = time.perf_counter()
ok = gl.acquire(wait=__WAIT__, by="contend-bench")
waited = time.perf_counter() - t0
rec = gl._record() if ok else None
holder_pid = rec["pid"] if rec else None
if ok:
    time.sleep(__HOLD__)
    # 睡完才探测：此时外壳（记录里的 pid）必然已退出，锁却还由本进程合法持有
    holder_alive = gl._pid_probe(holder_pid)[0] if holder_pid else None
    gl.release(by="contend-bench")
else:
    holder_alive = None
json.dump({"ok": bool(ok), "wait": waited, "collisions": gl.COLLISIONS,
           "self_pid": os.getpid(), "parent_pid": os.getppid(), "holder_pid": holder_pid,
           "holder_alive_at_release": holder_alive}, open(r"__RESULT__", "w"))
'''


def _journal_actions(path: Path) -> list[str]:
    out = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                out.append(str(item.get("action") or ""))
    except OSError:
        pass
    return out


def run_short_lived_contention(tmp_path: Path, n: int = N_WAY, hold: float = HOLD_SECONDS,
                               wait: int = WAIT_SECONDS) -> dict:
    """n 路：每路由一个「起完提交进程就退出」的外壳发起，记录里的 holder pid 即刻成死号。"""
    lock = Path(tmp_path) / ".git_write.lock"
    journal = Path(tmp_path) / "journal.jsonl"
    launcher = Path(tmp_path) / "launcher.py"
    worker = Path(tmp_path) / "worker.py"
    launcher.write_text(LAUNCHER_CODE, encoding="utf-8")
    worker.write_text(WORKER_CODE
                      .replace("__GITLOCK__", str((ROOT / "ops" / "gitlock.py").resolve()))
                      .replace("__WAIT__", str(int(wait)))
                      .replace("__HOLD__", repr(float(hold))), encoding="utf-8")

    env = dict(os.environ)
    env["ASTOCK_GITLOCK_PATH"] = str(lock)
    env["ASTOCK_GITLOCK_JOURNAL"] = str(journal)
    env["PYTHONIOENCODING"] = "utf-8"

    results = [Path(tmp_path) / f"result_{i}.json" for i in range(n)]
    t0 = time.perf_counter()
    for i in range(n):
        wcode = worker.read_text(encoding="utf-8").replace("__RESULT__", str(results[i]))
        wpath = Path(tmp_path) / f"worker_{i}.py"
        wpath.write_text(wcode, encoding="utf-8")
        subprocess.Popen([sys.executable, str(launcher), str(wpath), str(results[i])],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    deadline = time.perf_counter() + wait + hold * n + 90
    while time.perf_counter() < deadline:
        if all(p.exists() and p.stat().st_size > 0 for p in results):
            break
        time.sleep(0.05)
    makespan = time.perf_counter() - t0

    rows = []
    for path in results:
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    assert len(rows) == n, f"只有 {len(rows)}/{n} 路回传结果，短命 holder 压测没跑完"

    waits = [r["wait"] for r in rows]
    reclaims = [a for a in _journal_actions(journal) if a == "gitlock_reclaim"]
    holder_pids = [r["holder_pid"] for r in rows]
    return {
        "n": n,
        "hold": hold,
        "makespan": makespan,
        "waits": waits,
        "p50": sorted(waits)[len(waits) // 2],
        "p95": _p95(waits),
        "max_wait": max(waits),
        "collisions": sum(r["collisions"] for r in rows),
        "stolen": len(reclaims),                                  # 被抢次数
        # 记录里的 pid 是不是那层「起完就退」的外壳（而不是仍在干活的提交进程）
        "recorded_is_parent": sum(1 for r in rows if r["holder_pid"] == r["parent_pid"]),
        # 外壳退出后 pid 还在进程表里挂了多久：Popen 句柄没关时 Windows 会继续列它
        "listed_at_release": sum(1 for r in rows if r["holder_alive_at_release"] is True),
        "dead_after_run": sum(1 for pid in holder_pids if gling._pid_probe(pid)[0] is False),
        "holder_pids": holder_pids,
        "serialized": makespan >= n * hold * 0.8,
        "lock_left": lock.exists(),
    }


def test_eight_way_short_lived_holders_never_stolen(tmp_path):
    """accept 场景本体：8 路 holder 的父进程拿锁后立刻退出，活锁一把都不许被抢。

    其中 `recorded_is_parent` 是场景真的造出来的证据：锁记录的 pid 就是那层外壳，
    它在本进程还持锁时就已经不该活着了；`listed_at_release` 记录 Windows 延迟摘链的秒级窗口。
    """
    stat = run_short_lived_contention(tmp_path)
    assert stat["stolen"] == 0, f"有 {stat['stolen']} 把活锁被当僵尸抢了"
    assert stat["recorded_is_parent"] == stat["n"], (
        f"只有 {stat['recorded_is_parent']}/{stat['n']} 路记录的是外壳 pid，场景没造出来")
    assert stat["serialized"], f"总耗时 {stat['makespan']:.1f}s 太小，锁没起作用"
    assert stat["collisions"] > 0, "一次撞锁都没有，压测没制造出竞争"
    assert stat["p95"] <= P95_MAX, f"P95 等待 {stat['p95']:.1f}s 超过 {P95_MAX}s 门槛"
    assert not stat["lock_left"], "压测结束后锁残留，说明 release 没跑通"


def measure_pid_reuse_rate(sample_pids: list[int], n: int = 200) -> dict:
    """真实测这台机器上「短命 pid 多快被新进程复用」——宽限到底挡不挡得住真实复用。

    不写成 pytest 用例：复用率是环境属性，不是可断言的不变量。
    """
    if sys.platform != "win32":
        return {"spawned": 0, "unique": 0, "reused_from_sample": [], "skipped": "non-win32"}
    seen: list[int] = []
    for _ in range(n):
        proc = subprocess.Popen(["cmd", "/c", "exit"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seen.append(proc.pid)
        proc.wait(timeout=30)
    reused = [pid for pid in sample_pids if pid in seen]
    return {"spawned": n, "unique": len(set(seen)), "reused_from_sample": reused}


def boundary_table(tmp_path: Path) -> list[dict]:
    """同一把锁在 5 / 299 / 301 / 599 / 601 秒时，三种 holder 形态各判什么、能不能抢。"""
    lock = Path(tmp_path) / ".git_write.lock"
    rows = []
    real_epoch = gling._self_epoch()
    dead = _dead_pid()
    saved = gling.LOCK
    gling.LOCK = lock
    try:
        for scenario, pid, epoch in (
            ("pid 复用（存活+epoch 不符）", os.getpid(), real_epoch - 5000),
            ("pid 已死未复用", dead, None),
            ("旧格式无 epoch 列", os.getpid(), None),
        ):
            for age in (5.0, WARN_AT - 1, WARN_AT + 1, STALE - 1, STALE + 1):
                _seed_lock(lock, pid, epoch, age)
                diag = gling._diagnose()
                rows.append({"scenario": scenario, "age": age, "state": diag["state"],
                             "reclaimable": diag["reclaimable"]})
    finally:
        gling.LOCK = saved
    return rows


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        stat = run_contention(Path(td))
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in stat.items()
                          if k != "waits"}, ensure_ascii=False, indent=2))
        print("waits:", [round(w, 2) for w in stat["waits"]])
    with tempfile.TemporaryDirectory() as td:
        sl = run_short_lived_contention(Path(td))
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in sl.items()
                          if k != "waits"}, ensure_ascii=False, indent=2))
        print("waits:", [round(w, 2) for w in sl["waits"]])
        print("短命 holder 的 pid 复用实测:",
              json.dumps(measure_pid_reuse_rate(sl["holder_pids"], n=200), ensure_ascii=False))
    with tempfile.TemporaryDirectory() as td:
        print("边界判定：")
        print(json.dumps(boundary_table(Path(td)), ensure_ascii=False, indent=1))
