#!/usr/bin/env python
"""克隆后 / 人工显式调用的运行态清理（clone_reset，§13.5 第 3 条）。

代码与状态分离：``queue.json`` / ``.dispatcher_state.json`` / ``.dispatcher_slots.json``
都是运行态。克隆出来的副本可能带着上游的 ``in_progress`` 租约与僵尸槽位，**一律不继承**：

- ``queue.json`` 里 ``status=in_progress`` 但对应 pid 已不存在（或根本没 pid）→
  降级为 ``pending``，清掉 ``claimed_by / claimed_at / claimed_pid / holder_pid``；
- ``.dispatcher_slots.json`` 里 ``pid=None`` 的僵尸槽位 → 清掉。

口径红线：
- 默认 **``--dry-run``**：只打印将要改什么、识别到几个僵尸，不落盘；
- 显式 ``--apply`` 才真实改动，且改动前先把 ``queue.json`` 备份为 ``queue.json.bak_<ts>``；
- 本脚本只在克隆后 / 人工显式调用时跑，**不挂派工器自动流程**（不被 dispatcher 引用）。

退出码：0 = 无僵尸或清理完成；1 = 参数/环境错误。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops"
QUEUE = OPS / "queue.json"
SLOTS = OPS / ".dispatcher_slots.json"
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

# Windows 下查进程是否存在：PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def pid_alive(pid: Any) -> bool:
    """Windows 下判断 pid 是否还活着。None / 非数字 / 句柄打不开 → 视为死。"""
    if pid is None:
        return False
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
    if not handle:
        return False
    kernel32.CloseHandle(handle)
    return True


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def plan_queue_zombies(queue: dict[str, Any]) -> list[dict[str, Any]]:
    """找出 in_progress 但 pid 不存在（或没 pid）的僵尸任务条目。"""
    zombies: list[dict[str, Any]] = []
    for item in queue.get("items", []):
        if item.get("status") != "in_progress":
            continue
        pid = item.get("claimed_pid") or item.get("holder_pid")
        reason: str
        if pid is None:
            reason = "in_progress 但无 pid（上游租约残留）"
        elif not pid_alive(pid):
            reason = f"in_progress 但 pid {pid} 已不存在"
        else:
            continue
        zombies.append({
            "id": item.get("id"),
            "claimed_by": item.get("claimed_by"),
            "claimed_pid": item.get("claimed_pid"),
            "holder_pid": item.get("holder_pid"),
            "reason": reason,
        })
    return zombies


def plan_slot_zombies(slots: list[Any]) -> list[dict[str, Any]]:
    """找出 pid=None 的僵尸槽位。"""
    out: list[dict[str, Any]] = []
    for idx, slot in enumerate(slots or []):
        if isinstance(slot, dict) and slot.get("pid") is None:
            out.append({"index": idx, "task": slot.get("task"),
                        "claimed_by": slot.get("claimed_by")})
    return out


def _clear_lease(item: dict[str, Any]) -> None:
    item["status"] = "pending"
    item["claimed_by"] = None
    item["claimed_at"] = None
    item["claimed_pid"] = None
    item["holder_pid"] = None


def append_journal(detail: str) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().isoformat(timespec="seconds")
    line = f"EVT=clone_reset {detail} at={ts}\n"
    with JOURNAL.open("a", encoding="utf-8") as fh:
        fh.write(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="克隆后运行态清理（clone_reset）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印将改什么，不落盘（默认行为）")
    ap.add_argument("--apply", action="store_true",
                    help="真实改动；改动前备份 queue.json")
    ap.add_argument("--root", default=str(ROOT), help="仓库根（测试用）")
    args = ap.parse_args(argv)

    root = Path(args.root)
    queue_path = root / "ops" / "queue.json"
    slots_path = root / "ops" / ".dispatcher_slots.json"
    journal_path = root / "data" / "logs" / "journal.jsonl"

    dry_run = not args.apply  # 默认 dry-run；--apply 才落盘

    queue = _load_json(queue_path, {"version": 1, "seq": 0, "items": [], "meta": {}})
    slots = _load_json(slots_path, [])

    q_zombies = plan_queue_zombies(queue)
    s_zombies = plan_slot_zombies(slots)

    print(f"[clone_reset] 队列僵尸 in_progress：{len(q_zombies)} 条")
    for z in q_zombies:
        print(f"  - {z['id']} by={z['claimed_by']} pid={z['claimed_pid'] or z['holder_pid']}｜{z['reason']}")
    print(f"[clone_reset] 僵尸槽位（pid=None）：{len(s_zombies)} 条")
    for z in s_zombies:
        print(f"  - 槽位#{z['index']} task={z['task']} by={z['claimed_by']}")

    if not q_zombies and not s_zombies:
        print("[clone_reset] 无僵尸租约/槽位，无需清理。")
        return 0

    if dry_run:
        print("[clone_reset] DRY-RUN：未改动任何文件。加 --apply 才落盘（落盘前会备份 queue.json）。")
        return 0

    # --apply：先备份 queue.json，再改队列与槽位。
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if queue_path.exists():
        backup = queue_path.with_name(f"queue.json.bak_{ts}")
        backup.write_bytes(queue_path.read_bytes())
        print(f"[clone_reset] 已备份队列：{backup.name}")

    zombie_ids = {z["id"] for z in q_zombies}
    for item in queue.get("items", []):
        if item.get("id") in zombie_ids:
            _clear_lease(item)
    kept_slots = [s for s in (slots or [])
                  if not (isinstance(s, dict) and s.get("pid") is None)]

    _dump_json(queue_path, queue)
    _dump_json(slots_path, kept_slots)

    detail = (f"zombies_queue={len(q_zombies)} zombies_slots={len(s_zombies)} "
              f"queue_ids={','.join(sorted(zombie_ids))}")
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    ts_now = datetime.now().isoformat(timespec="seconds")
    with journal_path.open("a", encoding="utf-8") as fh:
        fh.write(f"EVT=clone_reset {detail} at={ts_now}\n")
    print(f"[clone_reset] 已清理：{detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
