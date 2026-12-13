#!/usr/bin/env python3
"""无宿主租约画像（q-617）：holder_pid=0 的在跑租约占多少、活多久才被硬线放行。

背景（今天的两次空转都指向同一件事）：``queue.py claim`` 的容量闸用的是
``status=in_progress`` 的条数，而一条租约能不能认领时就拿到宿主 pid，取决于派工器有没有
把这一路的 pid 写进槽位表。拿不到（``holder_pid=None/0``）的租约**没有任何探活证据**，
只能等 ``LEASE_MAX_MIN=120`` 分钟硬线才被 ``reclaim_stale`` 放回 pending——这段占位期间
新认领一律 ``rc=7 并发已满``。本路 tick 开工第一次 claim 就撞上 8/8，正是这类占位。

这个脚本只回答两个数，不改任何行为：

1. **现况**：``ops/queue.json`` 里在跑的条数中，多少条是「无宿主」（holder_pid 为空/0），
   它们各自已经被占了多久（分桶左闭右开 ``[0,30) [30,60) [60,90) [90,120) [120,∞)``）；
2. **今天放过谁**：journal 里今天的 ``reclaim`` 行中 ``holder_pid=0`` 的比例、
   按 ``death`` 码（``hard_line`` / ``pid_dead``）计数——「等了两小时才放」的规模有多大。

只读：只 ``open(..., "r")`` 两个文件，不写队列、不写台账、不动 120 分钟线。

用法::

    .venv\\Scripts\\python.exe scripts/lease_no_host_profile.py
    .venv\\Scripts\\python.exe scripts/lease_no_host_profile.py --json
    .venv\\Scripts\\python.exe scripts/lease_no_host_profile.py --now 2026-12-07T16:00:00

退出码恒为 0（画像工具，不是门禁）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_DEFAULT = ROOT / "ops" / "queue.json"
JOURNAL_DEFAULT = ROOT / "data" / "logs" / "journal.jsonl"

#: 分桶边界（分钟，左闭右开）；最后一档是硬线及以上。
BUCKETS: tuple[tuple[int, int | None], ...] = ((0, 30), (30, 60), (60, 90), (90, 120), (120, None))
LEASE_MAX_MIN = 120

_HOLDER0 = re.compile(r"holder_pid=(\d+)")
_DEATH = re.compile(r"[（(]?\s*(hard_line|pid_dead)")


def bucket_of(age_min: float) -> str:
    """年龄 → 桶名，边界左闭右开（120 分钟以上单独一档）。"""
    for lo, hi in BUCKETS:
        if hi is None:
            if age_min >= lo:
                return f"[{lo}min,∞)"
            continue
        if lo <= age_min < hi:
            return f"[{lo},{hi})"
    return f"[{BUCKETS[0][0]},{BUCKETS[0][1]})"   # 负数（时钟回拨）按第一档


def _parse_ts(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None


def load_queue(path: Path = QUEUE_DEFAULT) -> list[dict]:
    """读队列条目；读不到/不是 JSON 对象时抛 FileNotFoundError / ValueError 给调用方。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"队列文件形状不对：{path}")
    return [i for i in data["items"] if isinstance(i, dict)]


def is_no_host(item: dict) -> bool:
    """holder_pid 为空或 0：认领时没探到宿主，等于「无从判活」，只能等硬线。"""
    try:
        return int(item.get("holder_pid") or 0) <= 0
    except (TypeError, ValueError):
        return True


def profile_queue(items: list[dict], *, now: datetime) -> dict:
    running = [i for i in items if str(i.get("status") or "") == "in_progress"]
    no_host = [i for i in running if is_no_host(i)]
    rows = []
    buckets: dict[str, int] = {}
    for item in no_host:
        t0 = _parse_ts(item.get("claimed_at") or "")
        age = round((now - t0).total_seconds() / 60, 1) if t0 else None
        label = bucket_of(age) if age is not None else "unknown"
        buckets[label] = buckets.get(label, 0) + 1
        rows.append({"id": item.get("id"), "claimed_by": item.get("claimed_by"),
                     "claimed_at": item.get("claimed_at"), "age_min": age, "bucket": label})
    return {
        "in_progress": len(running),
        "no_host": len(no_host),
        "no_host_share": round(len(no_host) / len(running), 4) if running else 0.0,
        "at_hard_line": sum(1 for r in rows if r["age_min"] is not None
                            and r["age_min"] >= LEASE_MAX_MIN),
        "buckets": buckets,
        "rows": rows,
    }


def profile_journal(rows: list[dict], *, day: str) -> dict:
    """journal 今天的 def 行里，无宿主回收占多少、按 death 码分开计数。"""
    def _today(row: dict) -> bool:
        return str(row.get("ts") or "")[:10] == day

    reclaims = [r for r in rows if _today(r) and str(r.get("action")) == "reclaim"]
    no_host = []
    for row in reclaims:
        m = _HOLDER0.search(str(row.get("detail") or ""))
        if m and int(m.group(1)) == 0:
            d = _DEATH.search(str(row.get("detail") or ""))
            no_host.append({"task": row.get("task"), "ts": row.get("ts"),
                            "death": d.group(1) if d else "unknown"})
    by_death: dict[str, int] = {}
    for r in no_host:
        by_death[r["death"]] = by_death.get(r["death"], 0) + 1
    return {
        "reclaim_rows": len(reclaims),
        "no_host_rows": len(no_host),
        "no_host_share": round(len(no_host) / len(reclaims), 4) if reclaims else 0.0,
        "by_death": by_death,
        "tasks": [r["task"] for r in no_host if r.get("task")],
    }


def read_journal(path: Path = JOURNAL_DEFAULT) -> list[dict]:
    """逐行读 jsonl，坏行跳过（journal 是多进程追加写的，别让一行坏行毁掉画像）。"""
    out: list[dict] = []
    try:
        fh = Path(path).open("r", encoding="utf-8", errors="replace")
    except OSError:
        return out
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def build(*, queue_path: Path = QUEUE_DEFAULT, journal_path: Path = JOURNAL_DEFAULT,
          now: datetime | None = None) -> dict:
    now = now or datetime.now()
    items = load_queue(queue_path)
    rows = read_journal(journal_path)
    return {
        "now": now.isoformat(timespec="seconds"),
        "queue_path": str(queue_path),
        "journal_path": str(journal_path),
        "queue": profile_queue(items, now=now),
        "journal": profile_journal(rows, day=now.date().isoformat()),
    }


def render(payload: dict) -> str:
    q, j = payload["queue"], payload["journal"]
    lines = [f"无宿主租约画像 @ {payload['now']}",
             f"  在跑 {q['in_progress']} 条，其中无宿主 {q['no_host']} 条（占 "
             f"{q['no_host_share'] * 100:.1f}%），已在硬线 {q['at_hard_line']} 条"]
    for lo, hi in BUCKETS:
        label = f"[{lo}min,∞)" if hi is None else f"[{lo},{hi})"
        if q["buckets"].get(label):
            lines.append(f"    年龄 {label}: {q['buckets'][label]} 条")
    if q["buckets"].get("unknown"):
        lines.append(f"    claimed_at 缺失: {q['buckets']['unknown']} 条")
    for row in q["rows"]:
        lines.append(f"    - {row['id']}（{row['claimed_by'] or '?'}）age={row['age_min']}min")
    lines.append(f"  今天 journal reclaim {j['reclaim_rows']} 行，其中无宿主 {j['no_host_rows']} 行"
                 f"（{j['no_host_share'] * 100:.1f}%）；按 death 码：{j['by_death'] or '无'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="无宿主租约画像（只读）：holder_pid=0 的占比与年龄分桶")
    ap.add_argument("--queue", default=str(QUEUE_DEFAULT))
    ap.add_argument("--journal", default=str(JOURNAL_DEFAULT))
    ap.add_argument("--now", default=None, help="基准时刻（ISO，默认本机当前时间）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    now = datetime.fromisoformat(args.now) if args.now else datetime.now()
    payload = build(queue_path=Path(args.queue), journal_path=Path(args.journal), now=now)
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else render(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
