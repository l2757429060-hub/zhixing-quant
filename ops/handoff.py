"""ops/handoff.py — 自动唤醒的交接存档：每轮干完留下「上一位做了什么」，下一位开工先读。

事实源边界（2026-12-07 收敛）：当前在跑线 / 文件占用 / 锁 / 卡点这一类现状，
统一读 `ops/board.py` 装配的单一事实源 `ops/.collab_state.json`（本模块只读，不写、
不清幽灵）；本文件只是该事实源的下游视图。`slot_snapshot()` 的在跑线清单是事实源
装配结果的子集（slots + 队列 + 黑板三路合并），不再自己扫黑板文件。

设计取舍：
- 起停记录由派工器自动写（`event=start/finish`），不指望 tick 自己记得写字据；
- 简报里的语义信息从三个既有真相源现取，不另造一份事实：
  本轮窗口内的 git 提交、`reports/decisions_log.md` 末几条、队列里 `closed_at` 落在窗口内的任务；
- 落盘 `data/logs/handoff.jsonl`（只追加），`brief` 给人/agent 看，`--json` 给程序读。

用法：
    python ops/handoff.py brief            # 开工先跑这个：上一位干了什么 + 现在什么状态 + 建议下一步
    python ops/handoff.py list --n 10      # 最近 10 条起停记录
    python ops/handoff.py show --last      # 最后一条原始记录
    python ops/handoff.py brief --json     # 结构化输出
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "logs" / "handoff.jsonl"
QUEUE = ROOT / "ops" / "queue.json"
DECISIONS = ROOT / "reports" / "decisions_log.md"
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
SLOTS = ROOT / "ops" / ".dispatcher_slots.json"
ALERT_ACTIONS = ("error", "warn")
#: 单路 tick 的预算（分钟，AUTONOMY §5「一次 run 用满 40 分钟」）。
#: brief 只按这个数给「超预算」标注，不改任何状态、不替派工器做回收判定。
SLOT_BUDGET_MIN = 40
#: 预算可用环境变量临时调小做取证（默认 40；<=0/非数字回落默认，不许把预算调成「永不超」）。
SLOT_BUDGET_ENV = "ASTOCK_SLOT_BUDGET_MIN"


def slot_budget_min() -> float:
    raw = (os.environ.get(SLOT_BUDGET_ENV) or "").strip()
    if not raw:
        return float(SLOT_BUDGET_MIN)
    try:
        value = float(raw)
    except ValueError:
        print(f"handoff: {SLOT_BUDGET_ENV}={raw!r} 不是数字，按默认 {SLOT_BUDGET_MIN} 分钟",
              file=sys.stderr)
        return float(SLOT_BUDGET_MIN)
    return value if value > 0 else float(SLOT_BUDGET_MIN)


def _now() -> datetime:
    return datetime.now()


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def record(entry: dict[str, Any], path: Path = ARCHIVE) -> dict[str, Any]:
    """追加一条交接记录（调用方自带 event/ts_start 等字段）。"""
    rec = {"ts": _iso(_now()), **entry}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec


def load(path: Path = ARCHIVE) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def last_of(records: list[dict[str, Any]], event: str) -> dict[str, Any] | None:
    for rec in reversed(records):
        if rec.get("event") == event:
            return rec
    return None


def open_slots(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """还没等到 finish 的 start（进程可能还活着，也可能是崩了没记账）。"""
    finished = {rec.get("pid") for rec in records if rec.get("event") == "finish"}
    return [rec for rec in records if rec.get("event") == "start" and rec.get("pid") not in finished]


def _pid_alive(pid: int) -> bool:
    """只查询不杀。Windows 上绝不能用 os.kill(pid, 0) —— 那是 TerminateProcess。

    与 dispatcher._pid_alive 同一口径（q-392：HANDLE 必须声明成 wintypes.HANDLE，
    默认 c_int 在 64 位下会把活进程判死）。这里自己留一份，是为了让 handoff 保持叶子模块
    —— dispatcher 反过来要加载 handoff，互相 import 会绕成环。
    """
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def _pid_create_epoch(pid: int) -> float | None:
    """进程创建时间（epoch 秒）。读不到返回 None —— 「无从判龄」不等于「已死」。"""
    if os.name != "nt" or pid <= 0:
        return None
    import ctypes
    from ctypes import wintypes

    class _FT(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(_FT)] * 4
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    handle = k32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        parts = [_FT(), _FT(), _FT(), _FT()]  # creation / exit / kernel / user
        if not k32.GetProcessTimes(handle, *[ctypes.byref(p) for p in parts]):
            return None
        c = parts[0]
        return ((c.dwHighDateTime << 32) | c.dwLowDateTime) / 1e7 - 11644473600.0
    finally:
        k32.CloseHandle(handle)


def _ts_epoch(value: Any) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _start_still_running(rec: dict[str, Any]) -> bool:
    """这条 start 记录对应的进程是不是真的还在跑。

    q-575：pid 存在不够（Windows 会回收复用），所以再核一下创建时间：
    创建时间明显不是这一路启动前后（默认 ±10 分钟）的进程，说明 pid 已经是别人了。
    创建时间读不到（权限/已退竞态）时退回「pid 在就算活」，宁可多显示一行也不误折叠活路。
    """
    try:
        pid = int(rec.get("pid") or 0)
    except (TypeError, ValueError):
        return False
    if not _pid_alive(pid):
        return False
    started = _ts_epoch(rec.get("ts_start") or rec.get("ts"))
    created = _pid_create_epoch(pid)
    if started is None or created is None:
        return True
    return abs(created - started) <= 600


def partition_start_slots(
    records: list[dict[str, Any]], keep: int = 5, probe=None
) -> dict[str, Any]:
    """把「没等到 finish 的 start」拆成：还在跑的 / 最近 keep 条已停的 / 更早折叠的条数。

    派工器一天能开上百个槽位，崩掉或被杀的那一刻不一定来得及写 finish，
    旧版简报把这 170+ 条全打出来，真正的现状（几路在跑）反而被埋掉。
    `probe` 可注入（测试用），默认按 pid + 创建时间核验。
    """
    probe = probe or _start_still_running
    opens = sorted(
        open_slots(records), key=lambda r: str(r.get("ts_start") or r.get("ts") or "")
    )
    live: list[dict[str, Any]] = []
    stopped: list[dict[str, Any]] = []
    for rec in opens:
        if probe(rec):
            live.append(rec)
        else:
            stopped.append(rec)
    tail = stopped[-keep:] if keep > 0 else []
    return {
        "live": live,
        "recent_stopped": tail,
        "folded": max(0, len(stopped) - len(tail)),
        "total_open": len(opens),
    }


def _hint(rec: dict[str, Any]) -> str:
    """启动记录里派工器带的 `hint`（一般是任务号），有就挂在行尾。"""
    hint = str(rec.get("hint") or "").strip()
    return f"（{hint}）" if hint else ""



def git_commits(since: str, until: str | None = None, root: Path = ROOT) -> list[dict[str, str]]:
    """窗口内的提交（并发 tick 时可能混入别人的，简报里会标注）。"""
    cmd = [
        "git", "log", f"--since={since}",
        "--pretty=%h\x1f%ad\x1f%s", "--date=format:%H:%M",
    ]
    if until:
        cmd.append(f"--until={until}")
    try:
        out = subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True, errors="replace", timeout=15
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows: list[dict[str, str]] = []
    for line in out.splitlines():
        parts = line.split("\x1f")
        if len(parts) == 3:
            rows.append({"sha": parts[0], "time": parts[1], "subject": parts[2]})
    return rows


def queue_snapshot(path: Path = QUEUE, now: datetime | None = None) -> dict[str, Any]:
    now = now or _now()
    stamp = _iso(now)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"error": "queue.json 读不出", "done": 0, "pending": 0, "claimable": 0,
                "deferred": 0, "in_progress": None, "next": None}
    items = data.get("items") or []
    pending = [i for i in items if i.get("status") == "pending"]
    deferred = [i for i in pending if str(i.get("defer_until") or "") > stamp]
    running = [i for i in items if i.get("status") == "in_progress"]
    claimable = [i for i in pending if i not in deferred]
    claimable.sort(key=lambda i: (i.get("priority", 9), i.get("created_at", "")))
    nxt = claimable[0] if claimable else None
    return {
        "error": "",
        "done": len([i for i in items if i.get("status") == "done"]),
        "failed": len([i for i in items if i.get("status") == "failed"]),
        "pending": len(pending),
        "claimable": len(claimable),
        "deferred": len(deferred),
        "in_progress": running[0] if running else None,
        "next": nxt,
    }


def closed_in_window(since: str, until: str | None = None, path: Path = QUEUE) -> list[dict[str, str]]:
    try:
        items = (json.loads(path.read_text(encoding="utf-8")).get("items") or [])
    except (OSError, ValueError):
        return []
    out = []
    for item in items:
        closed = str(item.get("closed_at") or "")
        if not closed or closed < since:
            continue
        if until and closed > until:
            continue
        out.append({"id": str(item.get("id")), "status": str(item.get("status")),
                    "title": str(item.get("title") or "")})
    return out


def decisions_tail(n: int = 2, path: Path = DECISIONS) -> list[str]:
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []
    return lines[-max(1, n):]


def _state_lanes(root: Path) -> list[dict[str, Any]]:
    """从单一事实源（ops/.collab_state.json）读已登记线路，只读不清理。

    事实源由 ``ops/board.py`` 唯一写入；本模块与 ``collab_health.py`` 都读这一份，
    不再各自扫黑板文件。读不到返回空，简报不能因为事实源出问题而崩。
    """
    try:
        p = root / "ops" / ".collab_state.json"
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return list((data.get("lanes") or {}).values())
    except (OSError, ValueError):
        return []


def _board_snapshot(root: Path) -> list[dict[str, Any]]:
    """当前几路 tick 各自在改什么（事实源 + 队列补全，只读不清理）。

    8 路并行后「上一位干了什么」已经不够用了：上一位有七个。新 tick 冷启动时
    最需要知道的是别人正在动哪些文件，好避开。

    事实源里没有、但队列里在跑的那几路（改造上线前认领的），这里按队列的 files
    在内存里补全——不写盘、不拿锁，简报要快且绝不能因为事实源出问题而失败。
    """
    rows: list[dict[str, Any]] = _state_lanes(root)
    try:
        items = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8")).get("items") or []
    except (OSError, ValueError):
        return rows
    known = {str(r.get("task")) for r in rows}
    for i in items:
        task = str(i.get("id"))
        if str(i.get("status")) != "in_progress" or task in known:
            continue
        rows.append({
            "task": task,
            "files": sorted(str(f) for f in (i.get("files") or [])),
            "note": f"（队列在跑）{str(i.get('title') or '')[:30]}",
            "since": str(i.get("claimed_at") or ""),
        })
    return rows


def _read_json(path: Path, default: Any) -> tuple[Any, str]:
    """读 JSON，坏文件不抛异常：返回 (数据, 错误说明)。"""
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except OSError:
        return default, "文件缺失"
    except ValueError:
        return default, "文件损坏"


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def slot_snapshot(root: Path = ROOT, *, now: datetime | None = None) -> dict[str, Any]:
    """在跑每一路的实况：派工器槽位 + 队列 in_progress + 黑板，按任务号合并。

    为什么要合并：两个来源各有失灵的时候——`.dispatcher_slots.json` 被写成过 `[]`
    （q-392 槽位账目丢失），队列 `in_progress` 又会因认领延迟短暂为空
    （`slot_task_mismatch` 的来源）。任一来源有这条任务就列出来，`sources` 记下是谁说的；
    两处都缺字段就写「未知」，**不把「查不到」伪装成「没有在跑」**。

    q-855：每行顺手算「已跑多少分钟」并标 `stale`（> SLOT_BUDGET_MIN，AUTONOMY §5 的
    40 分钟预算）。只读判断，不改槽位、不触发回收；`since` 缺失/解析不了时记
    `age_min=None`、**不标 stale**（「算不出」不等于「没超」）。
    """
    raw_slots, slots_error = _read_json(root / "ops" / ".dispatcher_slots.json", [])
    slots = [s for s in raw_slots if isinstance(s, dict)] if isinstance(raw_slots, list) else []
    queue_data, queue_error = _read_json(root / "ops" / "queue.json", {})
    items = (queue_data.get("items") if isinstance(queue_data, dict) else None) or []
    running = [i for i in items if str(i.get("status")) == "in_progress"]
    board_rows: list[dict[str, Any]] = _state_lanes(root)

    rows: dict[str, dict[str, Any]] = {}

    def _touch(task: str) -> dict[str, Any]:
        return rows.setdefault(task, {
            "task": task, "files": [], "since": "", "pid": None,
            "note": "", "sources": [],
        })

    def _add_files(row: dict[str, Any], files: Any) -> None:
        merged = set(row["files"]) | {str(f) for f in (files or []) if str(f).strip()}
        row["files"] = sorted(merged)

    for slot in slots:
        task = str(slot.get("task") or "").strip()
        if not task:
            continue
        row = _touch(task)
        if "slots" not in row["sources"]:
            row["sources"].append("slots")
        _add_files(row, slot.get("files"))
        row["since"] = row["since"] or str(slot.get("ts_start") or slot.get("started_at") or "")
        row["pid"] = row["pid"] or slot.get("pid")
        row["note"] = row["note"] or str(slot.get("note") or "")

    for item in running:
        task = str(item.get("id") or "").strip()
        if not task:
            continue
        row = _touch(task)
        if "queue" not in row["sources"]:
            row["sources"].append("queue")
        _add_files(row, item.get("files"))
        row["since"] = row["since"] or str(item.get("claimed_at") or "")

    for b in board_rows:
        task = str(b.get("task") or "").strip()
        if not task:
            continue
        row = _touch(task)
        if "board" not in row["sources"]:
            row["sources"].append("board")
        _add_files(row, b.get("files"))
        row["since"] = row["since"] or str(b.get("since") or "")
        row["note"] = row["note"] or str(b.get("note") or "")[:40]

    ordered = sorted(rows.values(), key=lambda r: (r["since"] or "9999", r["task"]))
    now_ts = now or _now()
    budget = slot_budget_min()
    for r in ordered:
        started = _parse_ts(r.get("since"))
        if started is None:
            r["age_min"] = None
            r["stale"] = False
            continue
        age_min = (now_ts - started).total_seconds() / 60.0
        r["age_min"] = round(age_min, 1)
        r["stale"] = age_min > budget
    unknown = [r["task"] for r in ordered if not r["files"] or not r["since"]]
    consistent = len(slots) == len(running) and {s.get("task") for s in slots} == {i.get("id") for i in running}
    return {
        "rows": ordered,
        "counts": {"slots": len(slots), "queue": len(running), "board": len(board_rows)},
        "consistent": consistent,
        "budget_min": budget,
        "unknown": unknown,
        "error": "；".join(x for x in (slots_error, queue_error) if x),
    }


def journal_recent(root: Path = ROOT, *, minutes: int = 30, limit: int = 12,
                   now: datetime | None = None) -> dict[str, Any]:
    """最近 N 分钟的事件摘要：总数、按 action 计数、error/warn 明细（最多 limit 条）。"""
    now = now or _now()
    since = now - timedelta(minutes=max(1, minutes))
    path = root / "data" / "logs" / "journal.jsonl"
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            rows.append(rec)

    in_window = [r for r in rows if (ts := _parse_ts(r.get("ts"))) is not None and since <= ts <= now]
    alerts = [r for r in in_window if str(r.get("action") or "") in ALERT_ACTIONS]
    alerts.sort(key=lambda r: str(r.get("ts") or ""))
    by_action: dict[str, int] = {}
    for r in in_window:
        act = str(r.get("action") or "?")
        by_action[act] = by_action.get(act, 0) + 1
    return {
        "window_minutes": max(1, minutes),
        "since": _iso(since),
        "total": len(in_window),
        "by_action": dict(sorted(by_action.items(), key=lambda kv: -kv[1])),
        "alert_total": len(alerts),
        "alerts": alerts[-max(1, limit):],
    }


# ---------------------------------------------------------------- 五段式线路交接简报

#: 固定五段，顺序即简报段落顺序；缺任一段视为不合格。
LINE_SECTIONS = (
    "changed",      # ① 本线改了什么（文件 + 提交号）
    "uncommitted",  # ② 未提交 / 未推送清单（git status + ahead 现取）
    "locks",        # ③ 持有的锁（哪把、多久、是否需要 release）
    "blockers",     # ④ 卡点与等谁（阻塞原因 + 依赖的线）
    "next",         # ⑤ 下一步建议
)

SECTION_TITLES = {
    "changed": "① 本线改了什么（文件 + 提交号）",
    "uncommitted": "② 未提交 / 未推送清单",
    "locks": "③ 持有的锁",
    "blockers": "④ 卡点与等谁",
    "next": "⑤ 下一步建议",
}


class BriefIncompleteError(ValueError):
    """简报缺固定段落：不静默生成，直接报错。"""


def _assemble_board_state(root: Path) -> dict[str, Any]:
    """复用 board.py 的单一事实源装配（只读）；board 不可用时退回空骨架。"""
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "ops_board_handoff", Path(__file__).resolve().parent / "board.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.assemble_state(root)
    except Exception:  # noqa: BLE001 — 简报不能因事实源装配失败而崩
        return {"lanes": [], "locks": [], "blockers": [], "changed": [], "ahead": None}


def _match_lane(state: dict[str, Any], task: str = "", by: str = "") -> dict[str, Any] | None:
    lanes = state.get("lanes") or []
    for lane in lanes:
        if task and (lane.get("task") == task or lane.get("task_ref") == task):
            return lane
    for lane in lanes:
        if by and (lane.get("owner") == by or lane.get("task") == by):
            return lane
    if not task and not by and len(lanes) == 1:
        return lanes[0]
    return None


def line_brief(root: Path = ROOT, task: str = "", by: str = "",
               n_commits: int = 8) -> dict[str, Any]:
    """生成一条线的五段式交接简报。

    所有现状现取（git status / 锁文件 / 队列 / 事实源），不缓存；不足以下结论
    写「未知」，不许补 0。
    """
    state = _assemble_board_state(root)
    lane = _match_lane(state, task=task, by=by)

    # ① 本线改了什么：声明文件 + 本线起跑以来窗口内提交号
    changed_files = list((lane or {}).get("files") or [])
    window_start = str((lane or {}).get("since") or "")
    commits = git_commits(window_start or None, None, root)[:n_commits] if window_start else []

    # ② 未提交 / 未推送：工作区改动 + 本地领先远端数（现取）
    uncommitted = list(state.get("changed") or [])
    ahead = state.get("ahead")

    # ③ 持有的锁：事实源装配出的锁清单，标注是否需要 release
    locks = []
    for lk in state.get("locks") or []:
        locks.append({
            "name": lk.get("name"), "pid": lk.get("pid"), "owner": lk.get("owner"),
            "age_seconds": lk.get("age_seconds"), "verdict": lk.get("verdict"),
            "needs_release": bool(lk.get("needs_release")),
        })

    # ④ 卡点与等谁
    blocker: dict[str, Any] = {"task": "", "reason": "未知（无显式卡点记录）", "waits_on": []}
    for b in state.get("blockers") or []:
        if lane and (b.get("task") == lane.get("task") or b.get("owner") == lane.get("owner")):
            blocker = b
            break

    # ⑤ 下一步建议：队列下一件；队列读坏了先修队列
    q = queue_snapshot(root / "ops" / "queue.json")
    nxt = q.get("next")
    if q.get("error"):
        next_text = "先把 queue.json 修好，别在坏队列上开工"
    elif nxt:
        next_text = f"下一件：{nxt['id']} {nxt.get('title', '')}（priority={nxt.get('priority')}）"
    elif q.get("deferred"):
        next_text = f"可干的 0 条（{q['deferred']} 条被 defer 挡住），先 refill 或做健康检查"
    else:
        next_text = "队列空，先 `python ops/queue.py refill`，没货就只做健康检查"

    return {
        "lane": lane,
        "target": task or by or "",
        "audit": state.get("audit") or {"alerts": [], "counts": {}},
        "sections": {
            "changed": {"files": changed_files, "commits": commits},
            "uncommitted": {"entries": uncommitted, "ahead": ahead},
            "locks": {"items": locks},
            "blockers": blocker,
            "next": {"text": next_text, "queue": q},
        },
    }


def validate_line_brief(payload: dict[str, Any]) -> list[str]:
    """返回缺掉的段落标签；空列表 = 五段齐全。"""
    sections = payload.get("sections") or {}
    missing = [label for label in LINE_SECTIONS if label not in sections]
    return missing


def render_line_brief(payload: dict[str, Any]) -> str:
    """渲染五段简报；缺段直接抛 BriefIncompleteError，不静默出稿。"""
    missing = validate_line_brief(payload)
    if missing:
        raise BriefIncompleteError(
            "简报缺固定段落：" + "、".join(SECTION_TITLES[m] for m in missing))

    sec = payload["sections"]
    lane = payload.get("lane") or {}
    head = f"# 线路交接简报 {_iso(_now())}"
    who = lane.get("owner") or payload.get("target") or "未指定线路"
    head += f"\n线路：{who}｜任务：{lane.get('task') or '未知'}"

    lines = [head, ""]

    # ①
    c = sec["changed"]
    lines.append(SECTION_TITLES["changed"])
    if c["files"]:
        lines.append("- 文件：" + "、".join(c["files"]))
    else:
        lines.append("- 文件：未知（本线未声明占用文件）")
    if c["commits"]:
        for cm in c["commits"]:
            lines.append(f"- 提交：{cm['sha']} {cm['time']} {cm['subject']}")
    else:
        lines.append("- 提交：本窗口无提交（可能是只读巡检或被卡住）")
    lines.append("")

    # ②
    u = sec["uncommitted"]
    lines.append(SECTION_TITLES["uncommitted"])
    if u["entries"]:
        for e in u["entries"]:
            lines.append(f"- [{e['status']}] {e['path']}")
    else:
        lines.append("- 工作区无未提交改动")
    ahead = u["ahead"]
    lines.append(f"- 未推送：本地领先远端 {ahead if ahead is not None else '未知'} 个提交")
    lines.append("")

    # ③
    lk = sec["locks"]
    lines.append(SECTION_TITLES["locks"])
    if lk["items"]:
        for l in lk["items"]:
            age = "未知" if l["age_seconds"] is None else f"{l['age_seconds']:.0f}s"
            rel = "，需要 release" if l["needs_release"] else "，无需本线 release"
            lines.append(f"- {l['name']}｜pid={l['pid']}｜owner={l['owner'] or '未署名'}"
                         f"｜持有 {age}｜{l['verdict']}{rel}")
    else:
        lines.append("- 无持有的锁")
    lines.append("")

    # ④
    b = sec["blockers"]
    lines.append(SECTION_TITLES["blockers"])
    lines.append(f"- 卡点：{b.get('reason') or '未知'}")
    waits = "、".join(b.get("waits_on") or []) or "无显式等待"
    lines.append(f"- 等待：{waits}")
    lines.append("")

    # ⑤
    n = sec["next"]
    lines.append(SECTION_TITLES["next"])
    lines.append(f"- {n['text']}")

    # 协作告警（附加段，不占五段固定标签，缺段校验不受影响）
    audit = payload.get("audit") or {}
    counts = audit.get("counts") or {}
    alerts = audit.get("alerts") or []
    lines.append("")
    lines.append("## 协作告警（越权认领 / 静默回落 / 归属缺失）")
    if not alerts:
        lines.append("- 无告警")
    for a in alerts:
        lines.append(f"- {a['kind']}｜{a.get('actor') or '?'}｜{a.get('task') or '?'}"
                     f"｜{a.get('at') or '?'}｜{a.get('detail') or ''}")
    return "\n".join(lines)


def lock_snapshot(root: Path = ROOT, *, lock: Path | None = None,
                  journal: Path | None = None) -> dict[str, Any]:
    """写锁归属快照（q-516）：锁文件现状 vs journal 最近一次 gitlock/gitunlock。

    巡检逻辑在 `ops/lock_drift.py`：残留锁的 owner 与 journal 归属对不上就报 RED。
    这里只负责「开工简报顺带跑一次」——附加信息，模块缺失或巡检自身出错一律降级成
    `ok=false`，不许把整份交接简报拖垮。
    """
    try:
        import importlib.util
        path = root / "ops" / "lock_drift.py"
        spec = importlib.util.spec_from_file_location("handoff_lock_drift", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rep = mod.inspect(lock=lock if lock is not None else root / "ops" / ".git_write.lock",
                          journal=journal if journal is not None else root / "data" / "logs" / "journal.jsonl")
        return {"ok": True, "rc": rep["rc"], "verdict": rep["verdict"],
                "line": mod.summary_line(rep), "rep": rep}
    except Exception as exc:  # noqa: BLE001 —— 巡检是附加信息，坏了降级不中断
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


SHELL_GAP_TOLERANCE = 2


def shell_gap_note(live_count: Any, slot_count: Any, lane_count: Any,
                   *, tolerance: int = SHELL_GAP_TOLERANCE) -> str | None:
    """「进程层」的存活启动数比槽位数多出 >tolerance 时，点明多的是启动外壳。

    为什么会多：派工器每个槽位先起一个启动外壳，再由外壳拉起 tick 子进程；外壳退出后
    `handoff.jsonl` 里的 start 记录还在，而「进程层」只能按 pid + 创建时间判活，所以同一路
    可能同时挂着两个 pid。旧版简报把两段并排摆着，读者得自己数、自己减——q-595 之前
    实测 10 条存活启动 vs 8 个槽位，就是外壳没退留下的虚数。
    返回 None 表示算不出（槽位数缺失/坏值）或差额在容差内，宁可不提示也不误导。
    """
    try:
        live = int(live_count)
        slots = int(slot_count)
    except (TypeError, ValueError):
        return None
    if slots < 0 or live < 0:
        return None
    gap = live - slots
    if gap <= tolerance:
        return None
    lanes = f"{int(lane_count)} 路" if isinstance(lane_count, (int, float)) or str(lane_count).isdigit() else "未知"
    return (
        f"- ⚠ 外壳未退：存活启动 {live} 条 vs 槽位 {slots} 条（多 {gap}）——"
        f"多出的多半是派出后迟迟没退的启动外壳（一个槽位两个 pid）。"
        f"并发数以「在跑每一路」的 {lanes} 为准，别自己数 pid 行"
    )


def brief(root: Path = ROOT, *, n_commits: int = 8, n_decisions: int = 2) -> dict[str, Any]:
    """开工简报：上一位干了什么 + 现在几路在跑 + 队列 + 建议接手哪件。"""
    archive = root / "data" / "logs" / "handoff.jsonl"
    records = load(archive)
    last_finish = last_of(records, "finish")
    slots = open_slots(records)

    window_start = None
    window_end = None
    board_state = _assemble_board_state(root)
    payload: dict[str, Any] = {
        "last_finish": last_finish,
        "open_slots": slots,
        "slot_liveness": partition_start_slots(records),
        "board": _board_snapshot(root),
        "audit": board_state.get("audit") or {"alerts": [], "counts": {}},
        "slots": slot_snapshot(root),
        "journal": journal_recent(root),
        "lock": lock_snapshot(root),
        "commits": [],
        "closed": [],
        "decisions": decisions_tail(n_decisions, root / "reports" / "decisions_log.md"),
        "queue": queue_snapshot(root / "ops" / "queue.json"),
    }

    if last_finish:
        window_start = str(last_finish.get("ts_start") or last_finish.get("ts") or "")
        window_end = str(last_finish.get("ts_end") or last_finish.get("ts") or "")
        payload["commits"] = git_commits(window_start, window_end, root)[:n_commits]
        payload["closed"] = closed_in_window(window_start, window_end, root / "ops" / "queue.json")
    elif slots:
        window_start = str(slots[-1].get("ts_start") or slots[-1].get("ts") or "")
        payload["commits"] = git_commits(window_start, None, root)[:n_commits]

    return payload


def render(payload: dict[str, Any]) -> str:
    q = payload["queue"]
    lines = [f"# 交接简报 {_iso(_now())}", ""]
    fin = payload.get("last_finish")
    if fin:
        lines.append(
            f"## 上一位：{fin.get('ts_start', '?')} → {fin.get('ts_end', '?')}"
            f"（rc={fin.get('rc', '?')}，{fin.get('trigger', 'dispatcher')}）"
        )
        if fin.get("log"):
            lines.append(f"- 日志：{fin['log']}")
        if payload["closed"]:
            lines.append("- 收口：" + "、".join(f"{c['id']}（{c['status']}）" for c in payload["closed"]))
        if payload["commits"]:
            lines.append("- 落盘提交（窗口内，可能含并发 tick）：")
            for c in payload["commits"]:
                lines.append(f"  - {c['sha']} {c['time']} {c['subject']}")
        else:
            lines.append("- 本轮没有提交（可能是只读巡检或被卡住）")
        if fin.get("note"):
            lines.append(f"- 备注：{fin['note']}")
    else:
        lines.append("## 上一位：没有 finish 记录（今天才启用交接存档）")

    slots = payload.get("slots") or {}
    rows = slots.get("rows") or []
    counts = slots.get("counts") or {}
    lines.append("")
    lines.append(
        f"## 在跑每一路（slots {counts.get('slots', '?')} / 队列 {counts.get('queue', '?')}"
        f" / 黑板 {counts.get('board', '?')}）"
    )
    if not rows:
        lines.append("- 查不到在跑的任务（slots、队列、黑板都没有）——别当成 0 路，先跑 `dispatcher.py --status`")
    for r in rows:
        files = "、".join(r.get("files") or []) or "文件未知"
        since = r.get("since") or "起跑时间未知"
        note = str(r.get("note") or "").strip()
        who = "+".join(r.get("sources") or []) or "来源未知"
        line = f"- {r['task']}｜{files}｜{since}｜来源 {who}"
        if note:
            line += f"｜{note[:40]}"
        if r.get("stale"):
            # 超预算只标在这里，不改槽位/不判死：40 分钟是 AUTONOMY §5 的收工线
            line += (f"｜⚠ 超预算 已 {r.get('age_min')} 分钟 > {slots.get('budget_min', SLOT_BUDGET_MIN):g}"
                     f"（起跑 {since}）")
        lines.append(line)
    if rows:
        lines.append("")
        lines.append("## 接手胶囊（换平台/换 agent 先读这个）")
        for r in rows:
            lines.append(f"- `python ops/worklog.py capsule {r['task']}`")
        lines.append("- 单点/接手缺口：`python ops/swarm.py audit`（critical 先处置再开新路）")
    if slots.get("error"):
        lines.append(f"- 读数告警：{slots['error']}（缺的那一路按「未知」处理）")
    if rows and not slots.get("consistent", True):
        lines.append("- 槽位与队列对不上（q-392 类账目问题）：并发数以这里的路数为准，别信 slots 计数")
    if slots.get("unknown"):
        lines.append(f"- 字段不全（文件或起跑时间未知）：{'、'.join(slots['unknown'])}")

    jr = payload.get("journal") or {}
    lines.append("")
    lines.append(
        f"## 最近 {jr.get('window_minutes', 30)} 分钟 journal"
        f"（{jr.get('total', 0)} 条，error/warn {jr.get('alert_total', 0)} 条）"
    )
    if jr.get("total"):
        top = "、".join(f"{k} {v}" for k, v in list((jr.get("by_action") or {}).items())[:6])
        lines.append(f"- 动作分布：{top}")
    if jr.get("alerts"):
        for a in jr["alerts"]:
            ts = str(a.get("ts") or "")
            lines.append(
                f"- {ts[11:19]} [{a.get('actor') or '?'}] {a.get('action')}：{str(a.get('detail') or '')[:70]}"
            )
    else:
        lines.append("- 无 error/warn（这 30 分钟干净）")

    lk = payload.get("lock") or {}
    lines.append("")
    lines.append("## 写锁")
    if lk.get("ok"):
        lines.append(f"- {lk.get('line')}")
        if int(lk.get("rc") or 0) >= 2:
            lines.append("- ⚠ 锁归属漂移（journal 与锁记录对不上）：先 `python ops/lock_drift.py` 看细节，"
                         "别急着 acquire/release 把别人的提交放走")
    elif lk.get("error"):
        lines.append(f"- 巡检降级：{lk['error']}")
    else:
        lines.append("- 巡检未接（旧 payload 没有 lock 字段）")

    audit = payload.get("audit") or {}
    counts = audit.get("counts") or {}
    audit_alerts = audit.get("alerts") or []
    lines.append("")
    lines.append("## 协作告警（越权认领 / 静默回落 / 归属缺失）")
    if not audit_alerts:
        lines.append("- 无越权认领、无静默回落、无归属缺失")
    else:
        lines.append(f"- 计数：越权 {counts.get('unauthorized', 0)}｜静默回落 {counts.get('silent_fallback', 0)}"
                     f"｜归属缺失 {counts.get('owner_missing', 0)}")
        for a in audit_alerts:
            lines.append(f"- {a['kind']}｜{a.get('actor') or '?'}｜{a.get('task') or '?'}"
                         f"｜{a.get('at') or '?'}｜{a.get('detail') or ''}")

    if payload.get("open_slots"):
        lines.append("")
        lines.append("## 进程层（派工器记录）")
        if "slot_liveness" not in payload:
            # 旧 payload（--json 外部保存的、或别的脚本手工拼的）：保持原样，不吞信息
            for s in payload["open_slots"]:
                lines.append(f"- pid {s.get('pid')} 起于 {s.get('ts_start', '?')}：{s.get('log', '')}")
        else:
            lv = payload.get("slot_liveness") or {}
            live = lv.get("live") or []
            tail = lv.get("recent_stopped") or []
            folded = int(lv.get("folded") or 0)
            if live:
                for s in live:
                    lines.append(f"- 仍在跑 pid {s.get('pid')} 起于 {s.get('ts_start', '?')}：{s.get('log', '')}")
                sc = (payload.get("slots") or {}).get("counts") or {}
                note = shell_gap_note(len(live), sc.get("slots"), len(rows))
                if note:
                    lines.append(note)
            else:
                lines.append("- 没有仍在跑的启动记录（派工器这会儿没开槽；在跑情况以上面的槽位段为准）")
            if tail:
                lines.append(f"- 最近 {len(tail)} 条已结束启动（无 finish 记录、进程已不在，供查异常退出）：")
                for s in tail:
                    lines.append(f"  - pid {s.get('pid')} 起于 {s.get('ts_start', '?')}{_hint(s)}")
            if folded:
                lines.append(
                    f"- 另有 {folded} 条更早的启动同样没记 finish、进程已不在：已折叠"
                    f"（全量看 `python ops/handoff.py list --n {folded + len(tail)}`）"
                )

    lines.append("")
    lines.append("## 现在")
    if q.get("error"):
        lines.append(f"- 队列：{q['error']}")
    else:
        lines.append(
            f"- 队列：完成 {q['done']} / 失败 {q['failed']} / 待办 {q['pending']}"
            f"（可干 {q['claimable']}，defer {q['deferred']}）"
        )
        if q["in_progress"]:
            it = q["in_progress"]
            lines.append(f"- 在跑：{it['id']} {it.get('title', '')}（@{it.get('claimed_at')}）")
        else:
            lines.append("- 在跑：无")

    if payload.get("decisions"):
        lines.append("")
        lines.append("## 最近决策留痕")
        for d in payload["decisions"]:
            lines.append(f"- {d[2:] if d.startswith('- ') else d}")

    lines.append("")
    lines.append("## 接手建议")
    nxt = q.get("next")
    if q.get("error"):
        lines.append("- 先把 queue.json 修好，别在坏队列上开工")
    elif nxt:
        lines.append(f"- 下一件：{nxt['id']} {nxt.get('title', '')}（priority={nxt.get('priority')}）")
    elif q["deferred"]:
        lines.append(f"- 可干的 0 条（{q['deferred']} 条被 defer 挡住），先 refill 或做健康检查，别空转")
    else:
        lines.append("- 队列空，先 `python ops/queue.py refill`，没货就只做健康检查")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="自动唤醒的交接存档")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_brief = sub.add_parser("brief", help="开工简报（派工器级汇总）")
    p_brief.add_argument("--json", action="store_true")
    p_brief.add_argument("--commits", type=int, default=8)
    p_brief.add_argument("--decisions", type=int, default=2)

    p_line = sub.add_parser("line", help="五段式线路交接简报")
    p_line.add_argument("--task", default="", help="目标任务号 q-xxx")
    p_line.add_argument("--by", default="", help="目标线路 owner")
    p_line.add_argument("--json", action="store_true")

    p_list = sub.add_parser("list", help="最近记录")
    p_list.add_argument("--n", type=int, default=10)

    p_show = sub.add_parser("show", help="看最后一条原始记录")
    p_show.add_argument("--last", action="store_true", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "line":
        payload = line_brief(ROOT, task=args.task, by=args.by)
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        try:
            print(render_line_brief(payload))
            return 0
        except BriefIncompleteError as exc:
            print(f"BRIEF_INCOMPLETE {exc}", file=sys.stderr)
            return 2
    if args.cmd == "brief":
        payload = brief(n_commits=args.commits, n_decisions=args.decisions)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else render(payload))
        return 0
    if args.cmd == "list":
        for rec in load()[-max(1, args.n):]:
            tag = rec.get("event", "?")
            print(f"{rec.get('ts')}  {tag:<6} pid={rec.get('pid', '-')}  {rec.get('log', '')}")
        return 0
    last = load()[-1] if load() else None
    print(json.dumps(last, ensure_ascii=False, indent=2) if last else "还没有交接记录")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
