"""幽灵租约体检：files 空 / holder_pid=0 / 死 pid 的长在跑条目单列点名（F-01/F-02）。

只读：只 load queue.json 与 .dispatcher_slots.json，**不回收、不改状态、不写盘**。
（真正的回收在 `python ops/queue.py reclaim --apply`，本脚本只负责点名与分列。）

为什么要单列 files 空：ops/queue.py 的 `_conflict` 里「任一方 files 为空视为独占」，
所以一条 files=[] 的 in_progress 条目会把整队 8 路全部挡死。2026-12-07 17:03~17:12
实测：q-483 files=[]，q-640/q-638/q-641 三路连续 rc=6 file_conflict，槽位空转。
reclaim 的 `hold` 分支对 holder_pid=0 的条目**永不回收**（pid=0 不是死亡证据），
死 pid 的条目则要等 EARLY_RECLAIM_MIN 分钟。本脚本把它们分开点名，不含糊。

退出码：0 无幽灵；1 有点名（需人看）；2 输入读不出（队列/槽位损坏，显式报错不吞）。

用法：
    python scripts/stale_lease_audit.py                 # 体检当前队列
    python scripts/stale_lease_audit.py --warn-min 10   # 调预警阈值
    python scripts/stale_lease_audit.py --json          # 机器可读
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "ops" / "queue.json"
SLOTS_PATH = ROOT / "ops" / ".dispatcher_slots.json"
QUEUE_MOD_PATH = ROOT / "ops" / "queue.py"

#: 与 ops/queue.py 同源的默认值；真值优先从模块里取（见 thresholds()）。
DEFAULTS = {"STALE_MIN": 90, "LEASE_MAX_MIN": 120, "EARLY_RECLAIM_MIN": 3}

_PLACEHOLDERS = {"none", "null", "nil", "n/a", "na", "-", "—", "–"}


def _load_queue_mod() -> Any:
    """按路径加载 ops/queue.py（不能 import queue：会遮蔽标准库）。"""
    spec = importlib.util.spec_from_file_location("ops_queue_stale_audit", QUEUE_MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def thresholds(mod: Any = None) -> dict[str, int]:
    out = dict(DEFAULTS)
    if mod is not None:
        for key in DEFAULTS:
            val = getattr(mod, key, None)
            if isinstance(val, int):
                out[key] = val
    return out


def real_files(files: Any) -> list[str]:
    """占位词（none/-/—）不算声明——与 ops/queue.py `_real_files` 同口径。"""
    out = []
    for raw in files or []:
        text = str(raw).strip()
        if text and text.lower() not in _PLACEHOLDERS:
            out.append(text)
    return out


def _age_min(claimed_at: Any, now: datetime) -> float | None:
    try:
        t0 = datetime.fromisoformat(str(claimed_at))
    except (TypeError, ValueError):
        return None
    return round((now - t0).total_seconds() / 60, 1)


def audit(queue_data: dict[str, Any], slots: Any, *, now: datetime,
          alive: Callable[[int], bool], warn_min: int = 15,
          th: dict[str, int] | None = None) -> dict[str, Any]:
    """纯函数：吃 queue dict + slots list，返回分组结果（不碰盘、不回收）。"""
    th = th or dict(DEFAULTS)
    named_no_files: list[dict[str, Any]] = []
    named_no_pid: list[dict[str, Any]] = []
    dead_pid: list[dict[str, Any]] = []
    no_pid: list[dict[str, Any]] = []
    unaged: list[dict[str, Any]] = []
    live_ids: set[str] = set()

    for item in (queue_data.get("items") or []):
        if item.get("status") != "in_progress":
            continue
        tid = str(item.get("id") or "")
        live_ids.add(tid)
        pid = int(item.get("holder_pid") or 0)
        files = real_files(item.get("files"))
        age = _age_min(item.get("claimed_at"), now)
        is_alive = bool(pid and alive(pid))
        row = {"id": tid, "title": str(item.get("title") or "")[:40],
               "age_min": age, "holder_pid": pid, "pid_alive": is_alive,
               "claimed_by": str(item.get("claimed_by") or ""),
               "files": files[:3], "n_files": len(files)}

        if age is None:
            row["missing"] = ["无 claimed_at（时长不可判）"]
            unaged.append(row)
        else:
            missing = []
            if not files:
                missing.append("files 空（独占整队）")
            if pid == 0:
                missing.append("holder_pid=0（无从判死）")
            row["missing"] = missing

        # 死 pid 与无 pid 严格分列：死 pid 是「有证据可回收」，无 pid 是「永不到线」。
        if pid == 0:
            no_pid.append(row)
            if age is not None and age >= warn_min:
                named_no_pid.append(row)
        elif not is_alive:
            dead_pid.append(row)
        # files 空单独点名：它与 pid 死活无关，挡的是别人的并行。
        if not files and age is not None and age >= warn_min:
            named_no_files.append(row)

    slot_rows = slots if isinstance(slots, list) else []
    orphans = [s for s in slot_rows
               if str((s or {}).get("task") or "") not in live_ids]
    return {
        "now": now.isoformat(timespec="seconds"),
        "thresholds": {"warn_min": warn_min, **th},
        "live_in_progress": len(live_ids),
        "named_no_files": named_no_files,
        "named_no_pid": named_no_pid,
        "dead_pid": dead_pid,
        "no_pid": no_pid,
        "unaged": unaged,
        "slots_total": len(slot_rows),
        "slots_orphan": orphans,
        "ghost_count": len(named_no_files) + len(named_no_pid),
    }


def _fmt(row: dict[str, Any]) -> str:
    age = row.get("age_min")
    age_txt = f"{age:.0f}min" if isinstance(age, float) else "时长未知"
    pid = row.get("holder_pid") or 0
    pid_txt = ("无 pid" if not pid
               else f"pid={pid}（{'存活' if row.get('pid_alive') else '已死'}）")
    miss = "、".join(row.get("missing") or []) or "—"
    return (f"  {row['id']}｜持有 {age_txt}｜{pid_txt}｜缺：{miss}"
            f"｜files={row['n_files']}｜{row['title']}")


def render(res: dict[str, Any]) -> str:
    th = res["thresholds"]
    lines = [
        f"幽灵租约体检 · {res['now']}（只读，不回收）",
        (f"阈值：预警 {th['warn_min']} 分钟｜延租线 STALE_MIN={th['STALE_MIN']}"
         f"｜硬线 LEASE_MAX_MIN={th['LEASE_MAX_MIN']}（读自 ops/queue.py）"),
        f"在跑条目 {res['live_in_progress']} 条",
    ]
    if res["named_no_files"]:
        lines.append(f"[点名] files 空（独占整队，挡的是别人）：{len(res['named_no_files'])} 条")
        lines += [_fmt(r) for r in res["named_no_files"]]
    if res["named_no_pid"]:
        lines.append(f"[点名] 无 holder_pid（永不到线，reclaim 不回收）：{len(res['named_no_pid'])} 条")
        lines += [_fmt(r) for r in res["named_no_pid"]]
    if res["dead_pid"]:
        lines.append(f"[分列] 死 pid（有证据，可回收——本脚本不动）：{len(res['dead_pid'])} 条")
        lines += [_fmt(r) for r in res["dead_pid"]]
    if res["no_pid"]:
        lines.append(f"[分列] 无 pid（未到预警线也列出）：{len(res['no_pid'])} 条")
        lines += [_fmt(r) for r in res["no_pid"]]
    if res["unaged"]:
        lines.append(f"[分列] 无 claimed_at（时长不可判）：{len(res['unaged'])} 条")
        lines += [_fmt(r) for r in res["unaged"]]
    lines.append(f"槽位：{res['slots_total']} 条，残留（对应任务已不在跑）"
                 f"{len(res['slots_orphan'])} 条"
                 + ("：" + "、".join(str((s or {}).get('task') or '?') for s in res['slots_orphan'][:6])
                    if res['slots_orphan'] else ""))
    verdict = "GHOSTS" if res["ghost_count"] else "CLEAN"
    lines.append(f"VERDICT {verdict}｜点名 {res['ghost_count']} 条"
                 f"（files 空 {len(res['named_no_files'])} / 无 pid {len(res['named_no_pid'])}）")
    return "\n".join(lines)


def _read_json(path: Path) -> Any:
    """严格解析：坏文件抛 ValueError（带行列），调用方转 rc=2，不许静默当空。"""
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None, *, alive: Callable[[int], bool] | None = None,
         now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description="幽灵租约体检（只读）")
    ap.add_argument("--queue", default=str(QUEUE_PATH))
    ap.add_argument("--slots", default=str(SLOTS_PATH))
    ap.add_argument("--warn-min", type=int, default=15)
    ap.add_argument("--now", default=None, help="ISO 时间，缺省取当前本地时间")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if alive is None or now is None:
        mod = _load_queue_mod()
        alive = alive or mod.pid_alive
        now = now or datetime.now()
    else:
        mod = None
    th = thresholds(mod)

    try:
        qdata = _read_json(Path(args.queue))
    except (OSError, ValueError) as exc:
        print(f"ERROR｜队列读不出（不按空队列处理）：{args.queue}｜{exc}", file=sys.stderr)
        return 2
    if not isinstance(qdata, dict):
        print(f"ERROR｜队列顶层不是对象：{args.queue}", file=sys.stderr)
        return 2
    try:
        slots = _read_json(Path(args.slots))
    except (OSError, ValueError) as exc:
        print(f"WARN｜槽位文件读不出（只报警不影响点名）：{args.slots}｜{exc}", file=sys.stderr)
        slots = []

    res = audit(qdata, slots, now=now, alive=alive, warn_min=args.warn_min, th=th)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(render(res))
    return 1 if res["ghost_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
