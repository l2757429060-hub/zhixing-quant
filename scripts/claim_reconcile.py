"""scripts/claim_reconcile.py — 认领三方对账（q-382，只读）

「谁在跑」有三本账：队列 `ops/queue.json` 的 in_progress、共享黑板
`ops/.agents_board.json` 的活跃条目、派工槽位 `ops/.dispatcher_slots.json` 的 task。
三本账各自独立写入，任一处漏了 leave / 没登记上，就留下「幽灵认领」：

- 队列说在跑，黑板没人、槽位没登记 —— tick 崩了没回收，或绕过派工器直跑；
- 黑板挂着一条队列已收工的任务 —— `leave` 漏了，别的路会按「独占」避让；
- 槽位被一条早已结束的任务号占着 —— 并发位被幽灵吃掉，`--max-parallel` 虚高。

本脚本只读这三份 JSON，按任务号求并集，标出**只在其中一处出现**的条目，
并探活相关 pid（Windows 用 OpenProcess + STILL_ACTIVE，口径同
`ops/board.py` / `ops/queue.py` / `ops/dispatcher.py`），外加一条交叉判据：
槽位登记的 pid 若正在跑**别的**任务号，说明这条槽位记录是残渣。

不改认领状态、不 release、不摘黑板 —— 回收仍归 `queue.py reclaim` / `board.py reap`。

退出码：0 三方一致｜1 有「只有一处」的不一致（只报）｜2 输入读不了
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT / "ops" / "queue.json"
BOARD_PATH = ROOT / "ops" / ".agents_board.json"
SLOTS_PATH = ROOT / "ops" / ".dispatcher_slots.json"

STALE_MIN = 30  # 黑板 / 槽位心跳超过这么久算「没动静」

CLASS_LABELS = {
    "OK": "三方都有",
    "SLOT_ONLY": "槽位幽灵",
    "QUEUE_ONLY": "队列幽灵",
    "BOARD_ONLY": "黑板幽灵",
    "PARTIAL": "双处登记",
}


def pid_alive(pid: Any) -> bool | None:
    """True 活 / False 已退出 / None 查不到。绝不用 os.kill(pid, 0)（Windows 上是杀进程）。"""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return True if k32.GetLastError() == 5 else False  # 5=拒绝访问：进程还在
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    except Exception:  # noqa: BLE001 — 探活失败只标 unknown，不影响其余判定
        return None


def _parse_ts(value: Any) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _age_min(value: Any, now: datetime) -> float | None:
    dt = _parse_ts(value)
    if dt is None:
        return None
    return round((now - dt).total_seconds() / 60.0, 1)


def load_json(path: Path) -> tuple[Any, str | None]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, f"缺文件 {path}"
    except ValueError as exc:
        return None, f"JSON 解析失败 {path}: {exc}"


def queue_index(data: Any) -> dict[str, dict]:
    items = data.get("items", []) if isinstance(data, dict) else data
    out: dict[str, dict] = {}
    for item in items or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        out[str(item["id"])] = {
            "status": item.get("status"),
            "claimed_by": item.get("claimed_by"),
            "claimed_at": item.get("claimed_at"),
            "holder_pid": item.get("holder_pid"),
            "title": item.get("title"),
        }
    return out


def board_index(data: Any) -> dict[str, dict]:
    agents = data.get("agents", {}) if isinstance(data, dict) else {}
    out: dict[str, dict] = {}
    for key, item in (agents or {}).items():
        if not isinstance(item, dict):
            continue
        tid = str(item.get("task") or key)
        out[tid] = {
            "files": list(item.get("files") or []),
            "since": item.get("since"),
            "last_seen": item.get("last_seen") or item.get("since"),
            "note": item.get("note"),
        }
    return out


def slots_index(data: Any) -> list[dict]:
    out: list[dict] = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "pid": item.get("pid"),
                "task": str(item["task"]) if item.get("task") else None,
                "ts_start": item.get("ts_start"),
                "log": item.get("log"),
            }
        )
    return out


def _task_key(task: str) -> tuple[int, int, str]:
    match = re.search(r"(\d+)\s*$", task or "")
    return (0, int(match.group(1)), task) if match else (1, 0, task or "")


def _alive_text(state: bool | None) -> str:
    return {True: "活", False: "已退出", None: "查不到"}[state]


def collect(
    queue_state: dict[str, dict],
    board_agents: dict[str, dict],
    slots: list[dict],
    alive: Callable[[Any], bool | None] | None = None,
    now: datetime | None = None,
    stale_min: int = STALE_MIN,
) -> dict:
    """三方对账核心（纯函数口径，测试直接喂字典）。"""
    alive = alive or pid_alive
    now = now or datetime.now()

    in_progress = {tid: rec for tid, rec in queue_state.items() if rec.get("status") == "in_progress"}
    board_ids = set(board_agents)
    slot_by_task: dict[str, list[dict]] = defaultdict(list)
    for slot in slots:
        if slot.get("task"):
            slot_by_task[slot["task"]].append(slot)

    pid_to_task: dict[int, str] = {}
    for tid, rec in in_progress.items():
        try:
            pid_to_task[int(rec["holder_pid"])] = tid
        except (TypeError, ValueError, KeyError):
            continue

    tasks = sorted(set(in_progress) | board_ids | set(slot_by_task), key=_task_key)
    rows: list[dict] = []
    for tid in tasks:
        in_q = tid in in_progress
        in_b = tid in board_agents
        slot_list = slot_by_task.get(tid, [])
        sources = [name for name, flag in (("queue", in_q), ("board", in_b), ("slot", bool(slot_list))) if flag]

        if len(sources) == 3:
            cls = "OK"
        elif len(sources) == 2:
            cls = "PARTIAL"
        elif sources == ["slot"]:
            cls = "SLOT_ONLY"
        elif sources == ["queue"]:
            cls = "QUEUE_ONLY"
        else:
            cls = "BOARD_ONLY"

        board_rec = board_agents.get(tid) or {}
        board_age = _age_min(board_rec.get("last_seen"), now) if in_b else None

        slot_rows: list[dict] = []
        for slot in slot_list:
            pid_state = alive(slot.get("pid"))
            pid_task = pid_to_task.get(int(slot["pid"])) if str(slot.get("pid") or "").isdigit() else None
            slot_rows.append(
                {
                    "pid": slot.get("pid"),
                    "pid_alive": pid_state,
                    "pid_doing": pid_task,
                    "ts_start": slot.get("ts_start"),
                    "age_min": _age_min(slot.get("ts_start"), now),
                }
            )

        queue_rec = queue_state.get(tid) or {}
        holder_pid = queue_rec.get("holder_pid")
        holder_state = alive(holder_pid) if in_q else None

        notes: list[str] = []
        if cls == "SLOT_ONLY":
            if queue_rec:
                notes.append(f"队列={queue_rec.get('status')}，槽位仍登记该任务号")
            else:
                notes.append("队列没有这个任务号，槽位残留")
            for row in slot_rows:
                if row["pid_doing"] and row["pid_doing"] != tid:
                    notes.append(f"pid {row['pid']} 实际在跑 {row['pid_doing']}")
                elif row["pid_alive"] is False:
                    notes.append(f"pid {row['pid']} 已退出，占着并发位")
                elif row["pid_alive"] is True and not row["pid_doing"]:
                    notes.append(f"pid {row['pid']} 活着但没持任何在跑任务（空转/未认领）")
        elif cls == "QUEUE_ONLY":
            notes.append("黑板没登记、槽位也没登记")
            if holder_pid in (None, 0, "0"):
                notes.append("无 holder_pid，无法探活")
            elif holder_state is False:
                notes.append(f"holder pid {holder_pid} 已退出，属死认领")
            elif holder_state is True:
                notes.append(f"holder pid {holder_pid} 还活着，疑似绕过派工器直跑")
        elif cls == "BOARD_ONLY":
            if queue_rec:
                notes.append(f"队列={queue_rec.get('status')}，黑板没摘")
            else:
                notes.append("队列没有这个任务号，黑板残留")
            if board_age is not None and board_age > stale_min:
                notes.append(f"last_seen 已 {board_age} 分钟未更新")
        elif cls == "PARTIAL":
            missing = ({"queue", "board", "slot"} - set(sources)).pop()
            notes.append(f"缺{'队列' if missing == 'queue' else '黑板' if missing == 'board' else '槽位'}登记")

        rows.append(
            {
                "task": tid,
                "class": cls,
                "label": CLASS_LABELS[cls],
                "sources": sources,
                "queue_status": queue_rec.get("status"),
                "claimed_by": queue_rec.get("claimed_by"),
                "holder_pid": holder_pid,
                "holder_alive": holder_state,
                "claimed_age_min": _age_min(queue_rec.get("claimed_at"), now) if in_q else None,
                "board_last_seen": board_rec.get("last_seen") if in_b else None,
                "board_age_min": board_age,
                "slots": slot_rows,
                "notes": notes,
            }
        )

    ghosts = [row for row in rows if len(row["sources"]) == 1]
    counts = {
        "queue_in_progress": len(in_progress),
        "board_active": len(board_ids),
        "slots": len(slots),
        "tasks": len(rows),
        "ghosts": len(ghosts),
        "partial": sum(1 for row in rows if row["class"] == "PARTIAL"),
    }
    return {"ts": now.isoformat(timespec="seconds"), "counts": counts, "rows": rows}


def render(report: dict, errors: list[str]) -> str:
    counts = report["counts"]
    lines = [
        f"三方对账 {report['ts']}",
        "队列 in_progress {queue_in_progress}｜黑板活跃 {board_active}｜槽位 {slots}"
        "｜任务号 {tasks}｜只有一处 {ghosts}｜双处缺一 {partial}".format(**counts),
    ]
    for err in errors:
        lines.append(f"! {err}")
    for row in report["rows"]:
        if row["class"] == "OK":
            continue
        queue_txt = "无"
        if row["queue_status"]:
            queue_txt = str(row["queue_status"])
            if row["claimed_by"]:
                queue_txt += f"({row['claimed_by']}"
                if row["claimed_age_min"] is not None:
                    queue_txt += f"，{row['claimed_age_min']}min"
                queue_txt += ")"
        board_txt = "无"
        if row["board_last_seen"]:
            board_txt = str(row["board_last_seen"])
            if row["board_age_min"] is not None:
                board_txt += f"（{row['board_age_min']}min 前）"
        slot_txt = "无"
        if row["slots"]:
            parts = []
            for slot in row["slots"]:
                part = f"pid{slot['pid']} {_alive_text(slot['pid_alive'])}"
                if slot["pid_doing"]:
                    part += f"(在跑{slot['pid_doing']})"
                if slot["age_min"] is not None:
                    part += f" 起{slot['age_min']}min"
                parts.append(part)
            slot_txt = "、".join(parts)
        lines.append(f"{row['task']}  {row['class']}（{row['label']}）队列:{queue_txt}｜黑板:{board_txt}｜槽位:{slot_txt}")
        for note in row["notes"]:
            lines.append(f"    - {note}")
    if counts["ghosts"]:
        lines.append(f"结论：{counts['ghosts']} 条只在其中一处出现（只读，不自动回收；回收归 queue reclaim / board reap）")
    elif errors:
        lines.append("结论：输入不全，无法判定")
    else:
        lines.append("结论：三方一致")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="认领三方对账（只读）")
    parser.add_argument("--json", action="store_true", help="机器可读")
    parser.add_argument("--queue", default=str(QUEUE_PATH))
    parser.add_argument("--board", default=str(BOARD_PATH))
    parser.add_argument("--slots", default=str(SLOTS_PATH))
    parser.add_argument("--stale-min", type=int, default=STALE_MIN)
    args = parser.parse_args(argv)

    errors: list[str] = []
    queue_data, err = load_json(Path(args.queue))
    if err:
        errors.append(err)
    board_data, err = load_json(Path(args.board))
    if err:
        errors.append(err)
    slots_data, err = load_json(Path(args.slots))
    if err:
        errors.append(err)

    report = collect(
        queue_index(queue_data),
        board_index(board_data),
        slots_index(slots_data),
        stale_min=args.stale_min,
    )
    report["errors"] = errors

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render(report, errors))
    if errors:
        return 2
    return 1 if report["counts"]["ghosts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
