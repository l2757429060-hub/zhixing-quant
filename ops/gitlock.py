"""ops/gitlock.py — 跨进程 git 写锁（多槽并行的前提之一，b-026 的另一半）

为什么需要：派工器开到 2 路后，两个 tick 可能同时 `git add` / `git commit`。
Git 用 `.git/index.lock` 互斥，后到的那个直接失败——两个 tick 互相把对方的提交搞崩。
push 更糟：两边同时推同一分支，后推的会把先推的覆盖掉（API 推送不保证 fast-forward）。
还有今天实测到的第三种：某个 tick 为了「清理工作区」跑了 checkout/clean，
把另一个会话里还没提交的改动直接抹了。

所以约定：**git 写操作（add / commit / 推送）必须先拿 `ops/.git_write.lock`**。
锁是 O_EXCL 文件锁；持有者崩了没 release，满足回收条件可被抢。

两档阈值（q-330，2026-12-07）：
    持有 ≥ WARN_AT(300s)   → 打一条 WARN + journal `gitlock_warn`，只报不抢
    持有 > STALE(600s)     → 强制回收（原 900s 下调；实测正常持锁最长 98s，
                             600s 仍是 6 倍余量，且 push 超时 480s 仍压在 540s 安全线内）

死锁/僵尸判定（2026-12-07 升级，四态诊断；q-503 收紧 pid 复用口径）：
    1. pid 在进程表里不存在（持有者已崩）—— **仅告警/诊断，不单独自动回收**；
    2. pid 存在但 **epoch 不符**且持锁 ≥ WARN_AT(300s) —— 可自动回收；
    3. pid 存在但 **epoch 不符**却还在 WARN_AT 宽限内 —— 只告警，不抢（pid_reused_young）；
    4. 持锁时长 > STALE(600s) —— 可自动回收。
    回收一律写 journal `gitlock_reclaim` 留痕。pid 缺失之所以不自动抢：本锁跨命令持有
    （acquire 子进程写完即退出，持锁的是同一路 tick 的后续命令），且 Windows 进程枚举/
    权限探测存在误判，单凭「探测不到 pid」抢锁会把正常锁误杀、多路撞车；这类锁等 STALE
    超时由下一路回收，或人确认后 `reclaim --by`。pid 复用给了 300s 宽限同理：epoch 探测
    在权限/兼容性差的环境下可能取到 0（未知），acquire 侧因此**只写取得到的 epoch**，
    读侧把 0/缺失一律当未知（不当成「epoch 不符」），宽限期内撞见复用也只报不抢。
    探测不到进程信息时保守回落：只按时间判。

reap 触发回收（q-580，2026-12-07）：
    pid_missing「只报不抢」的**前提是没有死亡证据**。dispatcher 的 reap 判死一路时手上
    有硬证据（进程树 + 二次确认），所以由它调 `reclaim_dead_holder(pid, task=..., trigger="reap")`
    立即收锁，把「等满 STALE 600s」压到秒级（reports/dead_tick_lock_2026.md §4 第 1 条）。
    三条件缺一不可：① 锁属于这一路（owner 同任务号，或 holder pid 与槽位 pid 相同）；
    ② 探活得到**确定已死**（True=活→不动、None=未知→不动）；③ 才 unlink + journal。
    阈值与 pid_missing 口径一个字不改——那条规则管的是「没有证据时别猜」，这里用的是证据。

用法（CLI 契约向后兼容，退出码不变）：
    python ops/gitlock.py acquire --wait 600 [--by xxx]  # 拿不到就等；退出码 1 = 放弃
    python ops/gitlock.py acquire --wait 120 [--by xxx]  # tick 建议用这条：等 2 分钟就让位
    python ops/gitlock.py release [--by xxx]              # 放手（成功失败都要放）
    python ops/gitlock.py reclaim [--by xxx]             # 手动强制回收（不看年龄）
    python ops/gitlock.py reclaim-dead --pid N --task q-xxx   # 持有者已确认死亡时立即收（q-580）
    python ops/gitlock.py status [--by xxx]               # 持有者/时长/归属/等待历史

机器可读口径（q-515，给 patrol/看板/巡检用，别再去解析锁文本）：
    python ops/gitlock.py status --json    # 一行 JSON：state/pid/owner/age/reclaimable/reason/history
    python ops/gitlock.py list --json      # 一行 JSON：ops/*.lock 快照（locks 数组，字段同上）
    `--json` 的 stdout **只有那一行 JSON**（不混中文解释），可直接 `json.loads(stdout)`。
    state 与 `_diagnose()` 同源；`reclaimable` 就是「下一次 acquire 会不会抢」的答案，
    调用方不必自己比 300/600 阈值。`list` 只读、不回收；`.`board.lock`/`.queue.lock`
    是秒级互斥，列进 `excluded` 而不是当锁报——否则巡检会把它们误当僵尸锁。

同号双跑告警（q-599，2026-12-07）：
    `acquire --by q-0xx` 撞上的锁 **owner 就是自己这一路**时，不是别人在提交，而是本路
    上一步忘了 release（或同号两个进程同时在跑）。这种排队等满 --wait 是最贵的错：锁不会
    被别人放，只能等到 STALE 由自己回收。所以一撞上就打 WARN（owner/pid/已持有秒数 + 处置
    建议）并写 journal `gitlock_same_owner`；**只报不抢**——阈值与 reclaim 口径一个字不动
    （同号锁真满 600s 仍按 STALE 正常回收）。`status --json` 对应字段 `same_owner`，
    看板/巡检据此把「自己锁死自己」与「别人在提交」区分开。

等待期口径（q-468）：干等不计有效工时，所以等待要被看见、被记账、能让位——
    每 `--progress-every`(20s) 一行进度（已等/上限/剩余/持有者/判定/撞锁数）；
    到 `--yield-after`(120s) 打一条 YIELD 让位建议并写 journal `gitlock_wait`；
    等满 `--wait` 仍拿不到 → rc=1 返回，tick 该转去做不依赖 git 写的活。
    等 ≥ `WAIT_LOG_AT`(30s) 的让位/超时也进 journal，事后能算锁吃掉多少工时。

锁记录格式（新，四字段；旧两/三字段锁照样能解析）：
    <pid> <epoch> <iso 持锁时间> [owner]   ← 取得到 epoch 时
    <pid> <iso 持锁时间> [owner]            ← epoch 探测不可用时（q-503：不写 0.000，
                                               否则读侧会把「未知」误读成「epoch 不符」）
    epoch = 拿锁进程的创建时间（unix 秒），用于识别 pid 复用；缺这一列时按 None 处理。

压测/单测注入：设 `ASTOCK_GITLOCK_PATH` 指向临时路径即可，不碰真实 `ops/.git_write.lock`
（真实锁被测试抢一下，正在提交的 tick 就会撞 `.git/index.lock`）。撞锁次数看 `COLLISIONS`。
等锁超过 `HINT_AFTER`(60s) 会打印当前持有者，卡住时不用靠猜。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LOCK_ENV = "ASTOCK_GITLOCK_PATH"   # 压测/单测注入临时锁路径；不设则用真实锁
# q-488：journal 侧注入口。单测 monkeypatch 的 LOCK 只换了锁文件，`_jlog` 仍写生产
# data/logs/journal.jsonl——实测 12:10~12:50 里 657 条 actor=manual 的 gitlock* 事件
# 全是测试（每次 pytest 换一个 pid，冲掉白干率与 journal 体量）。
#   off/0/false/no → 不写；<路径> → 写该文件（测试全进程隔离）；不设 → 真实 journal。
JOURNAL_ENV = "ASTOCK_GITLOCK_JOURNAL"

# 近 N 次等锁等待时长留痕（sidecar JSON），status 一眼能看出争用烈度
HISTORY_LIMIT = 10


def default_lock_path() -> Path:
    """真实锁路径。单独成函数是为了让测试能核对「默认指向生产锁」，而不是碰运气。"""
    return Path(__file__).resolve().parent / ".git_write.lock"


LOCK = Path(os.environ[LOCK_ENV]) if os.environ.get(LOCK_ENV) else default_lock_path()
WARN_AT = 300        # 长持有告警线：只报不抢（今日 pid 4580 持锁 21 分钟无人知道，缺的就是这一条）
STALE = 600          # 强制回收线：超过就抢（q-330 从 900 下调；实测正常持锁最长 98s，余量 6 倍）
POLL = 1.0
HINT_AFTER = 60      # 等锁超过这么久没进展就打印一次持有者，避免「卡住但没人知道」
COLLISIONS = 0       # 撞锁（FileExistsError）次数，进程内累计；8 路压测靠它量化争用
SAME_OWNER_WARNED: set[tuple[str, int, str]] = set()   # 已报过的「同号锁」(owner,pid,at)，避免等待期每秒刷屏

# --- 等待期口径（q-468）：干等不是工作，得让等的人看得见、让得掉 ---
PROGRESS_EVERY = 20  # 分段打印间隔：每 20s 一行「已等/上限/持有者/判定」，不再只剩一行 WAITING
YIELD_AT = 120       # 让位建议线：等这么久还没拿到，先去做别的（一轮 tick 40 分钟，等 5 分钟 = 12% 预算）
WAIT_LOG_AT = 30     # 等锁超过这么久就写 journal `gitlock_wait`，事后能算「有效工时被锁吃掉多少」
RELEASE_REFUSED = False   # 上一次 release 是否因「非持锁者」被拒，CLI 据此给 rc=2


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def journal_target() -> tuple[bool, Path | None]:
    """读 `ASTOCK_GITLOCK_JOURNAL`：返回 (是否跳过, 目标路径)。

    不设 → (False, None) 写真实 journal；off/0/false/no → (True, None) 不写；
    其余当作路径，落该文件。每次调用现读环境变量，monkeypatch 才能按用例生效。
    """
    raw = (os.environ.get(JOURNAL_ENV) or "").strip()
    if not raw:
        return False, None
    if raw.lower() in {"off", "0", "false", "no"}:
        return True, None
    return False, Path(raw)


def _jlog(action: str, detail: str, by: str = "") -> None:
    """谁在什么时候拿/放 git 写锁——并发出事时这是唯一能复盘先后顺序的证据。

    `by` 由 tick 自报（`--by q-074`）：环境变量在 CLI→PowerShell 链路上会被清洗，
    显式传才是可靠的归属。测试走 `ASTOCK_GITLOCK_JOURNAL` 隔离，不污染生产 journal。
    """
    try:
        skip, target = journal_target()
        if skip:
            return
        import importlib.util

        spec = importlib.util.spec_from_file_location("ops_journal_from_gitlock",
                                                      Path(__file__).resolve().parent / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        actor_id = f"tick:{by}" if by.startswith("q-") else (by or None)
        mod.log(action, detail, "ops/.git_write.lock", actor_id=actor_id,
                 task_id=(by if by.startswith("q-") else None), path=target)
    except Exception:  # noqa: BLE001
        pass


# --- 进程探测：pid 存活与创建 epoch ------------------------------------------

def _pid_exists(pid: int) -> bool | None:
    """用 Toolhelp32 快照枚举判活；不需要打开目标进程（避开 OpenProcess 权限/参数兼容问题）。

    返回 True/False 确定结论；枚举接口异常返回 None（未知，保守不凭 pid 回收）。
    """
    if pid <= 0:
        return False
    if sys.platform != "win32":
        return None
    try:
        k32 = ctypes.windll.kernel32

        class _PE32(ctypes.Structure):
            _fields_ = [("dwSize", ctypes.c_ulong), ("cntUsage", ctypes.c_ulong),
                        ("th32ProcessID", ctypes.c_ulong), ("th32DefaultHeapID", ctypes.c_void_p),
                        ("th32ModuleID", ctypes.c_ulong), ("cntThreads", ctypes.c_ulong),
                        ("th32ParentProcessID", ctypes.c_ulong), ("pcPriClassBase", ctypes.c_long),
                        ("dwFlags", ctypes.c_ulong), ("szExeFile", ctypes.c_wchar * 260)]

        TH32CS_SNAPPROCESS = 0x2
        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == ctypes.c_void_p(-1).value:
            return None
        try:
            pe = _PE32()
            pe.dwSize = ctypes.sizeof(_PE32)
            if not k32.Process32FirstW(snap, ctypes.byref(pe)):
                return None
            while True:
                if pe.th32ProcessID == pid:
                    return True
                if not k32.Process32NextW(snap, ctypes.byref(pe)):
                    break
            return False
        finally:
            k32.CloseHandle(snap)
    except Exception:  # noqa: BLE001
        return None


def _pid_probe(pid: int) -> tuple[bool | None, float | None]:
    """返回 (是否存活, 进程创建 epoch)；探测不到时存活=None（未知，保守不凭 pid 回收）。

    存活判定走 Toolhelp32 快照枚举；epoch 用 OpenProcess + GetProcessTimes 取，
    取不到就置 None（不影响存活结论）。非 Windows 或接口异常一律回落 None，
    把判断交还给时间阈值，避免在探测不可靠的平台上误杀正常跨命令持有的锁。
    """
    if pid <= 0:
        return False, None
    if sys.platform != "win32":
        return None, None
    alive = _pid_exists(pid)
    epoch: float | None = None
    if alive:
        try:
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            k32.GetProcessTimes.restype = ctypes.c_int
            k32.GetProcessTimes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_void_p, ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = k32.OpenProcess(0x1000, False, pid)
            if handle:
                try:
                    class _FT(ctypes.Structure):
                        _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]
                    c, e, k, u = _FT(), _FT(), _FT(), _FT()
                    if k32.GetProcessTimes(handle, ctypes.byref(c), ctypes.byref(e),
                                           ctypes.byref(k), ctypes.byref(u)):
                        epoch = ((c.high << 32) | c.low) / 10_000_000 - 11644473600.0
                finally:
                    k32.CloseHandle(handle)
        except Exception:  # noqa: BLE001
            epoch = None
    return alive, epoch


def _self_epoch(target_pid: int | None = None) -> float:
    """指定进程（默认当前进程）的创建 epoch；取不到返回 0.0（不会误判成 epoch 不符）。"""
    _, epoch = _pid_probe(target_pid or os.getpid())
    return epoch or 0.0


# --- 锁记录解析 ---------------------------------------------------------------

def _holder() -> tuple[int, str] | None:
    """旧接口：(pid, 持锁时间 iso)。读不到返回 None。"""
    rec = _record()
    if rec is None:
        return None
    return rec["pid"], rec["at"]


def _parse_record_text(text: str) -> dict | None:
    """把锁记录文本解析成 dict：pid / epoch / at / owner / raw。空/坏行返回 None。

    兼容两种历史格式：
      新：``<pid> <epoch> <iso> [owner]``
      旧：``<pid> <iso> [owner]``（无 epoch 列，epoch=None）

    单独成函数（q-515）：`list --json` 要读 `.dispatcher.lock` 等其他锁文件，
    解析规则必须与 `_record()` 同一份，不能各写一套——锁记录格式一改就漂移。
    """
    text = (text or "").strip()
    if not text:
        return None
    parts = text.split()
    if not parts:
        return None
    pid = int(parts[0]) if parts[0].isdigit() else -1
    epoch: float | None = None
    rest: list[str] = []
    if len(parts) >= 2:
        try:
            epoch = float(parts[1])
            rest = parts[2:]
        except ValueError:
            rest = parts[1:]
    at = rest[0] if rest else ""
    owner = rest[1] if len(rest) > 1 else ""
    return {"pid": pid, "epoch": epoch, "at": at, "owner": owner, "raw": text}


def _record() -> dict | None:
    """读当前写锁（``LOCK``）并解析；读不到/空文件返回 None。"""
    try:
        # utf-8-sig：PowerShell Set-Content 会带 BOM，带 BOM 的锁记录会把首字段读成
        # "\ufeff424242" → pid 解析成 -1 → 误判「pid 缺失」。读侧容忍 BOM，别让格式坑变事故。
        text = LOCK.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None
    return _parse_record_text(text)


def _holder_owner() -> str:
    """锁记录里的持锁者自报任务号（旧锁没有这一列时返回空串）。

    只有拿到「谁拿的」才能判「谁能放」：2026-12-07 实测 tick:q-417 在 acquire 超时后
    用 release 把别人（pid 7416）的锁放了，另一路 tick 的提交直接裸奔进索引。
    """
    rec = _record()
    return rec["owner"] if rec else ""


def _age_seconds(at: str) -> float:
    try:
        return (datetime.now() - datetime.fromisoformat(at)).total_seconds()
    except (ValueError, TypeError):
        return -1.0


def _diagnose() -> dict:
    """锁状态诊断（四态 + 健康）。

    state 取值：
      healthy            正常持有：pid 存活、epoch 一致、未到回收线；
      stale              持锁超过 STALE —— 可自动回收；
      pid_reused         pid 存活但 epoch 不符且持锁 ≥ WARN_AT —— 可自动回收；
      pid_reused_young   pid 存活但 epoch 不符，还在 WARN_AT 宽限内 —— 仅告警，不抢；
      pid_missing        pid 不在进程表 —— **仅诊断/告警，不单独自动回收**。

    为什么 pid 缺失不自动抢：本锁是跨命令持有的（acquire 子进程写完即退出，真正持锁的是
    同一路 tick 的后续命令），且 Windows 下进程枚举/权限探测存在误判；仅凭「探测不到 pid」
    就抢锁，会把正常持有的锁误判成僵尸锁，多路 tick 直接撞车。这类锁等 STALE 超时由下一路
    acquire 回收，或人确认后 `reclaim --by`。

    pid 复用（epoch 不符）为什么要 300s 宽限（q-503）：epoch 探测在权限不足/兼容性差的
    环境里会取不到值，若 acquire 把「取不到」写成 0.000，读侧就会把 0 当成真实 epoch，
    与真实 epoch 一比就「不符」——把别人正常持有的锁当成僵尸抢掉，正是本锁最贵的错误。
    现在 acquire 取不到就不写 epoch 列，读侧把 epoch 0/缺失一律当未知；确实复用的也先
    报 WARN，等持满 WARN_AT 或越 STALE 再回收。
    """
    rec = _record()
    if rec is None:
        return {"state": "free", "reclaimable": False, "reason": None,
                "pid": -1, "owner": "", "age": -1.0, "alive": None}
    pid, epoch, at, owner = rec["pid"], rec["epoch"], rec["at"], rec["owner"]
    age = _age_seconds(at)
    alive, cur_epoch = _pid_probe(pid)
    state, reason = "healthy", None
    # epoch 0 / 缺失 = 探测不可用（未知），不是「1970 年创建」——不能拿来判复用
    known_epoch = epoch if (epoch and epoch > 0) else None
    if age >= 0 and age > STALE:
        state, reason = "stale", f"持锁 {age:.0f}s 超过强制回收线 {STALE}s"
    elif alive is False:
        state, reason = "pid_missing", f"pid {pid} 不在进程表（持有者已退出，待确认后回收）"
    elif alive is True and known_epoch is not None and cur_epoch is not None \
            and abs(known_epoch - cur_epoch) > 1.0:
        if age >= 0 and age < WARN_AT:
            state, reason = ("pid_reused_young",
                             f"pid {pid} epoch 不符（记录 {known_epoch:.0f} / 现 {cur_epoch:.0f}），"
                             f"但持锁仅 {age:.0f}s < {WARN_AT}s 宽限期——先告警不抢")
        else:
            state, reason = ("pid_reused",
                             f"pid {pid} 复用（epoch 不符：记录 {known_epoch:.0f} / 现 {cur_epoch:.0f}，"
                             f"旧持有者已退出、pid 被新进程占用）")
    reclaimable = state in ("stale", "pid_reused")
    return {"state": state, "reason": reason, "age": age, "alive": alive,
            "cur_epoch": cur_epoch, "pid": pid, "owner": owner, "reclaimable": reclaimable,
            "epoch_recorded": known_epoch}


def _deadlock_reason() -> str | None:
    """可自动回收时返回原因，否则 None（保留给旧调用方/测试的兼容接口）。"""
    diag = _diagnose()
    return diag["reason"] if diag["reclaimable"] else None


def _stale(reason: str) -> bool:
    """满足自动回收条件才判可回收；回收后由调用方 unlink，并已在判定里留痕。

    自动回收只认两类：持锁超 STALE、pid 复用且持锁 ≥ WARN_AT（q-503 起有 300s 宽限）。
    pid 缺失只诊断不抢——跨命令持锁 + 探测误判都会把正常锁误杀，抢了就是双写。
    300~600s 之间只告警不回收：那可能是正在 push（push 超时上限 480s）。
    """
    diag = _diagnose()
    if not diag["reclaimable"]:
        return False
    pid = diag["pid"]
    age = diag["age"]
    age_tail = f"，已持有 {age:.0f}s" if age >= 0 else ""
    print(f"RECLAIM 锁被 pid {pid}{age_tail} 判定为可回收（{diag['reason']}；{reason}），按僵尸锁回收")
    _jlog("gitlock_reclaim", f"强制回收写锁（pid {pid}，{diag['reason']}，触发场景 {reason}）")
    return True


def _long_hold_warn(info: tuple[int, str]) -> None:
    """持有 ≥ WARN_AT(300s)：告警但绝不抢。调用方负责去重，避免每秒刷屏。"""
    pid, at = info
    age = _age_seconds(at)
    if age < WARN_AT:
        return
    print(f"WARN 锁已被 pid {pid} 持有 {age:.0f}s（告警线 {WARN_AT}s，{STALE}s 强制回收）；"
          f"若是本路自己的锁，尽快 release")
    _jlog("gitlock_warn", f"长持有告警（pid {pid} 已持有 {age:.0f}s，告警线 {WARN_AT}s）")


# --- 同号双跑告警（q-599） ---------------------------------------------------

def _same_owner_dead(rec: dict | None, by: str) -> dict | None:
    """owner 与本次 `--by` 相同、且持有者 pid **确定**已死 → 返回证据；否则 None。

    为什么可以抢（q-825）：同号锁等不到别人来放（owner 就是本路），旧逻辑只能陪它等满
    STALE 600s；一轮 tick 40 分钟，600s 是 25% 预算。但「抢」必须只认硬证据：
    `_pid_probe` 返回 False（确定不在进程表）才回收；返回 None（探测不到/非 Windows）
    一律不抢——那与 `pid_missing` 只报不抢同一口径（q-503 抢活锁的代价远高于多等）。
    """
    if not (rec and by and str(rec.get("owner") or "") == by):
        return None
    pid = int(rec.get("pid") or -1)
    if _pid_probe(pid)[0] is not False:
        return None
    return {"pid": pid, "age": _age_seconds(str(rec.get("at") or "")), "at": rec.get("at") }


def _same_owner_warn(rec: dict | None, by: str) -> bool:
    """锁记录 owner 与本次 `--by` 相同 → 报警「自己锁住自己」，返回 True。

    为什么单独报：这种排队是假等待。锁不会被别人放（它属于本路），acquire 只能等到
    STALE 由自己回收——8 路下白耗几分钟预算，日志里却只看到一行行正常 WAITING。
    只报不抢：阈值/回收口径不动，同号锁满 STALE 仍按原逻辑回收。
    去重键带 `at`：同一把锁的等待期只报一次，换了一把新锁（新 at）照报。
    """
    if not (rec and by and rec.get("owner") and rec["owner"] == by):
        return False
    key = (rec["owner"], int(rec.get("pid") or -1), str(rec.get("at") or ""))
    if key in SAME_OWNER_WARNED:
        return True
    SAME_OWNER_WARNED.add(key)
    age = _age_seconds(rec.get("at") or "")
    age_txt = f"{age:.0f}s" if age >= 0 else "未知"
    print(f"WARN 同号双跑：锁的 owner 就是 {by}（pid {rec.get('pid')}，已持有 {age_txt}），"
          f"不是别人在提交——本路忘了 release 或同号进程并行。先 `release --by {by}` 再 acquire；"
          f"确认持有者已死可 `reclaim --by {by}`（{STALE}s 后也会按 STALE 自动回收）")
    _jlog("gitlock_same_owner",
          f"同号锁自锁：owner={rec['owner']} 与本次 --by 相同（pid {rec.get('pid')}，"
          f"已持有 {age_txt}，lock at={rec.get('at')}）——只报不抢，阈值不动", by)
    return True


# --- 等待历史（sidecar） -------------------------------------------------------

def _history_path() -> Path:
    return LOCK.with_name(LOCK.name + ".history.json")


def _history_load() -> list[dict]:
    try:
        data = json.loads(_history_path().read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _history_push(ok: bool, waited: float, by: str, collisions: int) -> None:
    """记录一次 acquire 的等待时长/结果/撞锁数，只留最近 HISTORY_LIMIT 条。

    等待时长必须是非负秒数：负数说明计时口径错了（曾用 perf_counter 减 time.time，
    sidecar 里记出 -1796566671 秒），写盘前先夹到 0，别让脏口径继续传播。
    """
    try:
        hist = _history_load()
        hist.append({"t": now_iso(), "ok": bool(ok), "wait": round(max(0.0, waited), 2),
                     "by": by, "collisions": collisions})
        hist = hist[-HISTORY_LIMIT:]
        _history_path().write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def acquire(wait: float = 600, by: str = "", hint_after: float = HINT_AFTER,
            progress_every: float = PROGRESS_EVERY, yield_at: float = YIELD_AT) -> bool:
    """拿锁，拿不到就等——但等待期要可见、要留痕、要有一个明确的让位点。

    干等不是有效工时（q-468）：一轮 tick 只有 40 分钟，锁上耗 5 分钟就是 12% 的预算，
    而等待期间只能读不能写。所以：
      - 每 ``progress_every``(20s) 打一行进度：已等 / 上限 / 剩余 / 持有者 / 判定；
      - 到 ``yield_at``(120s) 打一条 YIELD 建议让位，并写 journal `gitlock_wait`；
      - 等满 `--wait` 仍拿不到就 rc=1 返回（`--wait 120` 即提前让位）；
      - 等 ≥ ``WAIT_LOG_AT``(30s) 的让位/超时都进 journal，事后能算被锁吃掉多少工时。
    计时一律 time.monotonic()：此前 `perf_counter() - time.time()` 把 sidecar 的
    「等待时长」记成 -1796566671 秒，等于根本没有口径。
    """
    global COLLISIONS
    started = time.monotonic()
    deadline = started + max(0, wait)
    hinted_at = 0.0
    last_progress = 0.0
    yielded = False
    warned: set[int] = set()   # 长持有告警每个持有者只报一次，避免等待期间每秒刷屏
    ok = False
    while True:
        try:
            fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            # 记录父进程（tick 常驻进程）而不是本 acquire 子进程：本命令进程写完即退出，
            # 若记自己的 pid，下一路探测到「pid 已死」会把正常锁误判成僵尸锁而抢掉。
            holder_pid = os.getppid() or os.getpid()
            epoch = _self_epoch(holder_pid)
            # q-503：epoch 探测不到就**不写这一列**。写 0.000 会被读侧当成真实 epoch，
            # 与后来的真实 epoch 一比就「不符」→ 把正常锁误判成 pid 复用而抢掉。
            fields = [str(holder_pid)]
            if epoch > 0:
                fields.append(f"{epoch:.3f}")
            fields.append(now_iso())
            if by:
                fields.append(by)
            record = " ".join(fields)
            os.write(fd, record.encode("utf-8"))
            os.close(fd)
            print(f"LOCKED {LOCK.name} by holder pid {holder_pid} lockpath={LOCK}")
            _jlog("gitlock", f"拿到写锁（holder pid {holder_pid}）", by)
            ok = True
            break
        except FileExistsError:
            COLLISIONS += 1
            rec = _record()
            gone = _same_owner_dead(rec, by)
            if gone:
                # q-825：同号 + 确定死 pid —— 这把锁不会被别人放，等满 600s 纯属空耗预算
                try:
                    LOCK.unlink()
                except OSError:
                    pass
                age_tail = f"，已持有 {gone['age']:.0f}s" if gone["age"] >= 0 else ""
                print(f"RECLAIMED(same_owner_pid_gone) 同号锁 owner={by} 的持有者 pid {gone['pid']} "
                      f"已不在进程表{age_tail}——立即回收，不等 {STALE}s 回收线")
                _jlog("gitlock_reclaim",
                      f"同号锁自动回收（same_owner_pid_gone）：owner={by} 的持有者 pid {gone['pid']} "
                      f"已退出{age_tail}，免等 {STALE}s 强制回收线", by)
                continue
            # 先看是不是「自己锁住自己」：这种等待永远不会被对方解开，值得一句明确的 WARN（q-599）
            _same_owner_warn(rec, by)
            if _stale("acquire"):
                try:
                    LOCK.unlink()
                except OSError:
                    pass
                continue
            info = _holder()
            if info and info[0] not in warned:
                _long_hold_warn(info)
                warned.add(info[0])
            if time.monotonic() >= deadline:
                info = info or (-1, "")
                age = _age_seconds(info[1])
                tail = f"（已持有 {age:.0f}s，{WARN_AT}s 告警 / {STALE}s 回收）" if age >= 0 else ""
                print(f"TIMEOUT 等 {wait}s 没拿到锁，当前持有者 pid {info[0]}{tail}")
                if time.monotonic() - started >= WAIT_LOG_AT:
                    _jlog("gitlock_wait",
                          f"等锁 {time.monotonic() - started:.0f}s 后按 --wait {wait} 让位"
                          f"（持有者 pid {info[0]}，撞锁 {COLLISIONS} 次）", by)
                break
            elapsed = time.monotonic() - started
            # 等太久没进展时把持有者打出来：并发下最贵的不是等待，是「不知道在等谁」。
            if hint_after > 0 and elapsed >= hint_after and elapsed - hinted_at >= hint_after:
                info = _holder() or (-1, "")
                age = _age_seconds(info[1])
                print(f"WAITING 已等 {elapsed:.0f}s：锁在 pid {info[0]} @ {info[1]}（{age:.0f}s 前拿下，"
                      f"{WARN_AT}s 告警 / {STALE}s 自动回收）。"
                      f"若确认持锁者已死，可 reclaim --by {by or 'force'} 立即回收")
                hinted_at = elapsed
            # 分段进度：每 20s 一行，等多久、还差多少、锁在谁手里、判不判可回收，都不用猜
            if progress_every > 0 and elapsed - last_progress >= progress_every:
                last_progress = elapsed
                cur = _holder() or (-1, "")
                cur_age = _age_seconds(cur[1])
                diag = _diagnose()
                remain = max(0.0, wait - elapsed)
                print(f"WAITING 已等 {elapsed:.0f}s / 上限 {wait}s（剩 {remain:.0f}s）："
                      f"锁在 pid {cur[0]} 已持有 {cur_age:.0f}s，判定 {diag['state']}，撞锁 {COLLISIONS} 次")
            # 让位点：到 120s 明说一次「别干等」——并写 journal，事后能统计让位率
            if not yielded and yield_at > 0 and elapsed >= yield_at:
                yielded = True
                cur = _holder() or (-1, "")
                cur_age = _age_seconds(cur[1])
                print(f"YIELD 已等 {elapsed:.0f}s 还没拿到锁：建议本轮先让位（`--wait {int(yield_at)}` "
                      f"让它在 {int(yield_at)}s 就返回 rc=1），先做不依赖 git 写的活；"
                      f"锁在 pid {cur[0]} 已持有 {cur_age:.0f}s，{STALE}s 会自动回收")
                _jlog("gitlock_wait",
                      f"等锁 {elapsed:.0f}s 建议让位（持有者 pid {cur[0]} 已持有 {cur_age:.0f}s，"
                      f"撞锁 {COLLISIONS} 次）", by)
            time.sleep(POLL)
    _history_push(ok, time.monotonic() - started, by, COLLISIONS)
    return ok


def release(by: str = "") -> bool:
    """放锁，但只放「自己的」锁。

    - 锁记录里的 owner 与自己自报的 `--by` 一致 → 放（跨命令持有：拿锁的进程早退出了，
      放锁的是同一路 tick 的下一句命令，pid 必然不同，所以归属只能按 `--by` 判）；
    - 两边都有署名但不一致 → **拒绝**，返回 False 并把 `RELEASE_REFUSED` 置 True（CLI rc=2），
      同时写一条 journal warn。真持锁者自己能放；确认僵死请走 `reclaim --by`（那本来就有留痕）；
    - 锁记录没有 owner（旧锁）或调用方没署名为空（人手动、tick_commit 兜底）→ 放，但打印一行说明。
    """
    global RELEASE_REFUSED
    RELEASE_REFUSED = False
    info = _holder()
    if info is None:
        print("NOT_HELD 没有锁")
        return True
    pid = info[0]
    owner = _holder_owner()
    if owner and by and owner != by:
        RELEASE_REFUSED = True
        print(f"REFUSED 锁属 {owner}（pid {pid}），{by} 不是持锁者，不许代放。"
              f"确认真僵死请 `reclaim --by {by}`（会留痕），别用 release 绕过归属")
        _jlog("warn", f"gitlock_release_refused 非持锁者代放被拒：锁属 {owner}，请求者 {by}（pid {pid}）", by)
        return False
    if owner and not by:
        print(f"RELEASING 锁属 {owner}（pid {pid}），当前调用方未署名，按人工/兜底放锁")
    elif not owner:
        print(f"RELEASING 锁由 pid {pid} 拿且没记 owner（旧锁），当前 {os.getpid()} 代放")
    elif by:
        print(f"RELEASING 锁由 pid {pid} 拿（同一路 {by}），当前 {os.getpid()} 代放")
    try:
        LOCK.unlink()
    except OSError as exc:
        print(f"RELEASE_FAIL {exc}")
        return False
    print("RELEASED")
    _jlog("gitunlock", f"释放写锁（代放者 pid {info[0]} → {os.getpid()}，owner {owner or '未记'}）", by)
    return True


def reclaim(by: str = "") -> bool:
    """手动强制回收：不看持锁年龄，用于人已确认持锁异常（如 pid 已死）时立刻解锁。

    自动回收在满足三态条件时已经替大部分场景做了；这个入口是给「等不到 600 秒、
    又确认没人真在提交」的人用的。回收后 journal 记一条，能查到是谁抢的。
    """
    info = _holder()
    if info is None:
        print("FREE 没有锁可回收")
        return True
    pid, at = info
    age = _age_seconds(at)
    why = _deadlock_reason() or "人工确认异常"
    print(f"RECLAIM 手动强制回收 pid {pid} 的锁（@ {at}"
          + (f"，已持有 {age:.0f}s" if age >= 0 else "")
          + f"，判定：{why}，{by or 'manual'}）")
    try:
        LOCK.unlink()
    except OSError as exc:
        print(f"RECLAIM_FAIL {exc}")
        return False
    _jlog("gitlock_reclaim", f"手动强制回收写锁（pid {pid} @ {at}，判定 {why}，代放者 {os.getpid()}）", by)
    return True


def _lock_belongs_to(rec: dict, pid: int, task: str) -> tuple[bool, str]:
    """锁是不是「这一路」的：先认 owner（同一任务号），再认 holder pid。

    先认 owner 不是拍脑袋：写锁是**跨命令持有**的——`acquire` 子进程写完记录就退出，
    记录里的 holder pid 是它父进程（一路 tick 的常驻进程）；而 dispatcher 槽位里记的是
    `cmd.exe /c doubao.cmd` 的包装 pid。两者一般**不是同一个**，只比 pid 会漏掉大多数
    真实死锁（reports/dead_tick_lock_2026.md 的 q-515 pid 28144 就是这种形状）。
    owner 是 acquire 时 tick 自报的 `--by`，与任务号同一个字串，比 pid 可靠。
    """
    owner = str(rec.get("owner") or "")
    if owner and task and owner == task:
        return True, "owner"
    if pid and rec.get("pid") == pid:
        return True, "pid"
    return False, ""


def reclaim_dead_holder(pid: int = 0, *, task: str = "", trigger: str = "reap",
                        by: str = "", probe=None, quiet: bool = False) -> dict:
    """持有者已被**外部证据**确认死亡时立即收锁，不陪它等满 STALE 600s（q-580）。

    与 `_diagnose()` 里 `pid_missing` 只报不抢不矛盾：那条规则管的是「acquire 侧没有任何
    死亡证据、只凭探测猜」——Windows 进程枚举/权限都会误判，猜错就是抢活锁（q-503 的代价）。
    这里拿的是硬证据：dispatcher 的 reap 已经「进程树 + 二次确认」判定整路已死。所以：

      ① 锁必须属于这一路：owner 同任务号，或 holder pid 与槽位 pid 相同（`_lock_belongs_to`）；
      ② 探活必须得到**确定已死**：True（活）→ 不动，None（未知）→ 也不动，理由同上；
      ③ 两条都满足才 unlink，并写 journal（detail 带 task / pid / trigger，便于事后归因）。

    `probe` 是测试注入口（callable(pid) -> bool|None），不传则用 `_pid_probe`。
    `quiet=True` 只给 CLI 用：`status --json` 的合同是「stdout 只有一行 JSON」，
    这里同理——人类可读那句留给 dispatcher/人跑，CLI 的 JSON 里 action 已经说全了。
    阈值与 `pid_missing` 口径一律不动（reports/dead_tick_lock_2026.md §4）。

    返回 dict：action ∈ free / not_ours / alive / unknown / reclaimed / error，供调用方记账。
    """
    rec = _record()
    base = {"pid": pid or None, "task": task or None, "trigger": trigger or None}
    if rec is None:
        return {**base, "action": "free", "ok": True, "holder_pid": None, "owner": None}
    holder_pid, owner = rec["pid"], rec["owner"]
    belongs, how = _lock_belongs_to(rec, pid, task)
    if not belongs:
        return {**base, "action": "not_ours", "ok": True, "holder_pid": holder_pid,
                "owner": owner, "matched_by": None}
    alive = probe(holder_pid) if probe is not None else _pid_probe(holder_pid)[0]
    age = _age_seconds(rec["at"])
    if alive is True:
        return {**base, "action": "alive", "ok": True, "holder_pid": holder_pid,
                "owner": owner, "matched_by": how, "age": round(age, 1) if age >= 0 else None}
    if alive is None:
        # 探测不可用 = 没有死亡证据：退回原口径（等 STALE 由下一路收，或人确认后 reclaim）
        return {**base, "action": "unknown", "ok": True, "holder_pid": holder_pid,
                "owner": owner, "matched_by": how, "age": round(age, 1) if age >= 0 else None}
    try:
        LOCK.unlink()
    except OSError as exc:
        print(f"RECLAIM_FAIL {exc}")
        return {**base, "action": "error", "ok": False, "holder_pid": holder_pid,
                "owner": owner, "matched_by": how, "error": str(exc)}
    age_tail = f"，已持有 {age:.0f}s" if age >= 0 else ""
    if not quiet:
        print(f"RECLAIM reap 判死收锁：pid {holder_pid}（task {task or '?'}，{trigger}）"
              f"{age_tail}——持有者已退出，免等 {STALE}s 强制回收线")
    _jlog("gitlock_reclaim",
          f"reap 判死顺手回收写锁（pid {holder_pid}，task={task or '?'}，trigger={trigger}，"
          f"匹配={how}，持有者已退出{age_tail}；免等 {STALE}s 强制回收线）", by)
    return {**base, "action": "reclaimed", "ok": True, "holder_pid": holder_pid, "owner": owner,
            "matched_by": how, "age": round(age, 1) if age >= 0 else None}


def status(by: str = "", as_json: bool = False) -> int:
    """只读体检。`as_json=True` 时 stdout **只输出一行 JSON**（不许混中文解释），
    调用方可以直接 `json.loads(stdout)`——这是 q-515 给 patrol/看板的唯一口径。"""
    if as_json:
        print(json.dumps(status_payload(by), ensure_ascii=False))
        return 0
    diag = _diagnose()
    if diag["state"] == "free":
        print("FREE 没人持有 git 写锁")
        hist = _history_load()
        if hist:
            waits = [h["wait"] for h in hist]
            print(f"  近 {len(hist)} 次等待：{waits}；累计撞锁 {sum(h['collisions'] for h in hist)} 次")
        return 0
    pid, owner, age, alive = diag["pid"], diag["owner"], diag["age"], diag["alive"]

    if age < 0:
        tail = ""
    elif age > STALE:
        tail = f"，已持有 {age:.0f}s（超过 {STALE}s 回收线，下一次 acquire 会强制回收）"
    elif age >= WARN_AT:
        tail = f"，已持有 {age:.0f}s（已过 {WARN_AT}s 告警线，{STALE}s 回收）"
    else:
        tail = f"，已持有 {age:.0f}s（告警 {WARN_AT}s / 回收 {STALE}s，正常）"

    alive_txt = {True: "存活", False: "已退出", None: "存活未知"}[alive]
    print(f"LOCKED 拿锁进程 pid {pid}（{alive_txt}）{tail}")

    if owner:
        own_txt = f"归属 {owner}（本线 --by {by}）" if by and owner == by else f"归属 {owner}"
    else:
        own_txt = "归属未署名（旧锁/手动持锁）"
    if alive is True and pid == os.getpid():
        own_txt += "，且为当前进程持有"
    if by and owner and owner == by:
        own_txt += "；同号双跑：这是本路自己的锁，别再排队等它"
    print(f"  {own_txt}")

    state_txt = {
        "healthy": "正常持有（pid 存活且 epoch 一致，未到回收线）",
        "stale": f"可自动回收 —— {diag['reason']}",
        "pid_reused": f"可自动回收 —— {diag['reason']}",
        "pid_reused_young": f"告警：{diag['reason']}（过 {WARN_AT}s 宽限或 {STALE}s 回收线才抢）",
        "pid_missing": f"告警：{diag['reason']}（不单独自动回收；确认僵死可 `reclaim --by`）",
    }[diag["state"]]
    print(f"  判定：{state_txt}")

    hist = _history_load()
    if hist:
        waits = [h["wait"] for h in hist]
        print(f"  近 {len(hist)} 次等待时长（秒）：{waits}")
        long_waits = [w for w in waits if w >= YIELD_AT]
        print(f"  最长等待 {max(waits):.1f}s；≥{YIELD_AT}s 的建议让位次数 {len(long_waits)}/{len(waits)}"
              f"（一次 tick 预算 40 分钟，等锁占比按这个估）")
        print(f"  累计撞锁 {sum(h['collisions'] for h in hist)} 次；最近一次："
              f"{'成功' if hist[-1]['ok'] else '超时'} @ {hist[-1]['t']}")
    else:
        print("  暂无等待历史记录")
    return 0


# --- 机器可读口径（q-515）：patrol/看板不再各自解析锁文本 ---------------------
#
# 起因：同一份锁文本被三处各写一遍解析——patrol 当成 JSON（`json.loads` 必然失败，
# `pid` 恒为 None）、board 用字节偏移取列（q-503 epoch 列可选后就读错）、
# tick 自己 `status` 又只打印中文。锁记录格式一动，三处各漂一次。
# 现在由本模块给出**唯一合同**：`status --json` / `list --json` 一次给全
# state / pid / owner / age / reclaimable / reason，调用方只读字段、不碰文本。
LOCK_JSON_SCHEMA = 1     # 字段合同版本；加字段不改语义不进版本号，删/改名才进
# 秒级进程内互斥，不是「跨命令持有」的写锁——列进来只会被误当成死锁（见 list 说明）
TRANSIENT_LOCKS = (".board.lock", ".queue.lock")
LOCK_KIND = {".git_write.lock": "git_write", ".dispatcher.lock": "dispatcher"}


def _history_summary() -> dict:
    """侧车等待历史的机器可读摘要。旧条目缺字段时按 0/None 兜底，不让 JSON 崩。"""
    hist = _history_load()
    waits = [h.get("wait") for h in hist if isinstance(h.get("wait"), (int, float))]
    last = hist[-1] if hist else None
    return {
        "count": len(hist),
        "waits": waits,
        "collisions": sum(int(h.get("collisions") or 0) for h in hist if isinstance(h, dict)),
        "max_wait": round(max(waits), 2) if waits else None,
        "yield_ge": len([w for w in waits if w >= YIELD_AT]),
        "last": ({"t": last.get("t"), "ok": last.get("ok"),
                  "wait": last.get("wait"), "by": last.get("by")} if isinstance(last, dict) else None),
    }


def status_payload(by: str = "") -> dict:
    """当前写锁的机器可读状态。空锁时 pid/owner/age 一律 None，不给 -1 这种假值。

    `state` 与 `_diagnose()` 同源（free/healthy/stale/pid_reused/pid_reused_young/
    pid_missing），`reclaimable` 直接就是「下一次 acquire 会不会抢」的答案，
    所以看板/巡检不必再自己比 300/600 两个阈值。
    """
    diag = _diagnose()
    held = diag["state"] != "free"
    pid = diag["pid"] if (held and diag["pid"] > 0) else None
    owner = (diag["owner"] or None) if held else None
    age = round(diag["age"], 1) if (held and diag["age"] >= 0) else None
    return {
        "schema": LOCK_JSON_SCHEMA,
        "ts": now_iso(),
        "lock_path": str(LOCK),
        "held": held,
        "state": diag["state"],
        "pid": pid,
        "owner": owner,
        "age": age,
        "alive": diag["alive"] if held else None,
        "reclaimable": bool(diag["reclaimable"]),
        "reason": diag["reason"],
        "epoch_recorded": diag.get("epoch_recorded"),
        "epoch_now": diag.get("cur_epoch"),
        "thresholds": {"warn_at": WARN_AT, "stale": STALE},
        "by": by or None,
        "owner_is_self": bool(by and owner and owner == by),
        # q-599：与 owner_is_self 同源，单独给个名字让「同号双跑」能被 grep 出来
        "same_owner": bool(by and owner and owner == by),
        "pid_is_self": bool(held and pid == os.getpid()),
        "history": _history_summary(),
    }


def _dispatcher_started_at() -> str:
    """派工器持锁起点。`.dispatcher.lock` 里只有 pid，时间只能从 state 文件取（与 board 同源）。"""
    try:
        data = json.loads((Path(__file__).resolve().parent / ".dispatcher_state.json")
                          .read_text(encoding="utf-8"))
        return str(data.get("started_at") or "")
    except (OSError, ValueError):
        return ""


def list_payload(by: str = "") -> dict:
    """ops/*.lock 的统一机器可读快照（只读，绝不删锁）。

    只有 `.git_write.lock` 走完整诊断（state/reclaimable/reason）——那是本模块负责回收的锁。
    `.dispatcher.lock` 与其它锁只报「谁抱着、抱多久」并 `reclaimable=False`：
    本工具无权回收它们，乱判「可回收」会让巡检去抢派工器的锁。
    秒级互斥锁（TRANSIENT_LOCKS）排除在外，列进 `excluded` 让人看得见为什么没算。
    """
    ops_dir = LOCK.parent
    names: list[str] = []
    try:
        names = sorted(p.name for p in ops_dir.iterdir()
                       if p.name.endswith(".lock") and p.is_file())
    except OSError:
        names = []
    locks, excluded = [], []
    for name in names:
        if name in TRANSIENT_LOCKS:
            excluded.append(name)
            continue
        path = ops_dir / name
        kind = LOCK_KIND.get(name, "other")
        entry: dict = {"name": name, "kind": kind, "held": None, "pid": None, "owner": None,
                       "at": None, "age": None, "age_source": None, "alive": None,
                       "state": None, "reclaimable": False, "reason": None, "diagnosed": False}
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            entry.update({"held": None, "state": "unreadable", "reason": f"读不到锁文件：{exc}"})
            locks.append(entry)
            continue
        rec = _parse_record_text(text)
        if rec is None or rec["pid"] <= 0:
            # 首字段不是 pid = 不是锁记录（也可能是别的东西占了这个名字）。空文件也算。
            entry.update({"held": False, "state": "unparseable",
                          "reason": "锁文件为空或首字段不是 pid，不当作持有"})
            locks.append(entry)
            continue
        entry["held"] = True
        entry["at"] = rec["at"] or None
        entry["owner"] = rec["owner"] or None
        entry["pid"] = rec["pid"] if rec["pid"] > 0 else None
        if kind == "git_write" and path.resolve() == LOCK.resolve():
            diag = _diagnose()
            entry.update({"diagnosed": True, "state": diag["state"], "age":
                          round(diag["age"], 1) if diag["age"] >= 0 else None,
                          "age_source": "record" if diag["age"] >= 0 else None,
                          "alive": diag["alive"], "reclaimable": bool(diag["reclaimable"]),
                          "reason": diag["reason"],
                          "epoch_recorded": diag.get("epoch_recorded"),
                          "epoch_now": diag.get("cur_epoch")})
        else:
            at = _dispatcher_started_at() if kind == "dispatcher" else rec["at"]
            age = _age_seconds(at) if at else -1.0
            entry["age_source"] = "dispatcher_state" if (kind == "dispatcher" and at) else (
                "record" if age >= 0 else None)
            if age < 0:
                try:   # 没有时间戳的锁只能拿文件 mtime 当年龄，并标出来源，不假装是记录时间
                    age = time.time() - path.stat().st_mtime
                    entry["age_source"] = "mtime"
                except OSError:
                    age = -1.0
            entry["age"] = round(age, 1) if age >= 0 else None
            entry["at"] = at or None
            entry["alive"] = _pid_probe(entry["pid"])[0] if entry["pid"] else None
            entry["state"] = "held"
            entry["reason"] = "非 git 写锁：本工具只报不回收"
        locks.append(entry)
    return {"schema": LOCK_JSON_SCHEMA, "ts": now_iso(), "lock_dir": str(ops_dir),
            "count": len(locks), "locks": locks, "excluded": excluded,
            "thresholds": {"warn_at": WARN_AT, "stale": STALE}, "by": by or None}


def _print_list_text(payload: dict) -> None:
    if not payload["locks"]:
        print("NO_LOCKS ops/ 下没有可报的锁文件")
    for lk in payload["locks"]:
        age = "未知" if lk["age"] is None else f"{lk['age']:.0f}s"
        pid = lk["pid"] if lk["pid"] is not None else "?"
        owner = lk["owner"] or "未署名"
        tag = "RECLAIMABLE" if lk["reclaimable"] else lk["state"]
        print(f"{lk['name']}｜{lk['kind']}｜pid {pid}｜{owner}｜{age}｜{tag}"
              + (f"｜{lk['reason']}" if lk["reason"] else ""))
    if payload["excluded"]:
        print(f"  跳过秒级互斥锁：{'、'.join(payload['excluded'])}（列进 list 只会被误当死锁）")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨进程 git 写锁：多槽并行时串行化 add/commit/push")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ac = sub.add_parser("acquire", help="拿锁，拿不到就等")
    p_ac.add_argument("--wait", type=float, default=600,
                      help=f"最长等多少秒（0=只试一次；建议 tick 用 {YIELD_AT}，干等更久就干耗预算）")
    p_ac.add_argument("--by", default="", help="留痕署名（tick 自报任务号，如 q-074）")
    p_ac.add_argument("--progress-every", type=float, default=PROGRESS_EVERY,
                      help=f"等待期分段打印间隔秒数（默认 {PROGRESS_EVERY}，0=关）")
    p_ac.add_argument("--yield-after", type=float, default=YIELD_AT,
                      help=f"等这么久还没拿到就打 YIELD 让位建议（默认 {YIELD_AT}，0=关）")
    p_rl = sub.add_parser("release", help="放锁")
    p_rl.add_argument("--by", default="", help="留痕署名（与 acquire 用同一个）")
    p_rc = sub.add_parser("reclaim", help=f"手动强制回收（自动回收在满足三态条件时发生）")
    p_rc.add_argument("--by", default="", help="留痕署名（谁回收的）")
    p_rd = sub.add_parser("reclaim-dead",
                          help="持有者已被外部证据确认死亡时立即收锁（reap 触发，q-580）")
    p_rd.add_argument("--pid", type=int, default=0, help="槽位 pid（与锁记录 holder pid 比对）")
    p_rd.add_argument("--task", default="", help="任务号（与锁记录 owner 比对，优先）")
    p_rd.add_argument("--trigger", default="reap", help="触发场景，写进 journal（默认 reap）")
    p_rd.add_argument("--by", default="", help="留痕署名")
    p_st = sub.add_parser("status", help="谁在抱着、抱了多久、归属、等待历史")
    p_st.add_argument("--by", default="", help="当前线署名，用于标注是否本线持有")
    p_st.add_argument("--json", action="store_true", dest="as_json",
                      help="只输出一行机器可读 JSON（state/pid/owner/age/reclaimable/reason 一次给全）")
    p_ls = sub.add_parser("list", help="ops/*.lock 统一快照（只读，不回收）")
    p_ls.add_argument("--by", default="", help="当前线署名（仅留痕/标注，不参与判定）")
    p_ls.add_argument("--json", action="store_true", dest="as_json",
                      help="输出一行机器可读 JSON（locks 数组，字段同 status --json）")

    args = ap.parse_args(argv)
    if args.cmd == "acquire":
        return 0 if acquire(args.wait, getattr(args, "by", ""),
                            progress_every=args.progress_every,
                            yield_at=getattr(args, "yield_after", YIELD_AT)) else 1
    if args.cmd == "release":
        if release(getattr(args, "by", "")):
            return 0
        return 2 if RELEASE_REFUSED else 1
    if args.cmd == "reclaim":
        return 0 if reclaim(getattr(args, "by", "")) else 1
    if args.cmd == "reclaim-dead":
        res = reclaim_dead_holder(args.pid, task=args.task, trigger=args.trigger,
                                  by=getattr(args, "by", ""), quiet=True)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    if args.cmd == "list":
        payload = list_payload(getattr(args, "by", ""))
        if getattr(args, "as_json", False):
            print(json.dumps(payload, ensure_ascii=False))
        else:
            _print_list_text(payload)
        return 0
    return status(getattr(args, "by", ""), as_json=getattr(args, "as_json", False))


if __name__ == "__main__":
    raise SystemExit(main())
