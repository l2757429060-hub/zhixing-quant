"""scripts/gitlock_wait_budget.py —— 等锁时长纳入 tick 预算 + pid_missing 持有分档（只读，q-652）。

与 q-530（`scripts/gitlock_wait_audit.py` + 本报告前七节）的分工：
- q-530 已算清「持锁分布 / 等锁病因 / 是否误杀」；
- 本脚本只补两件它没给的：
  1. 把当天 journal `gitlock_wait` 的**等锁秒数按 by 汇总**，折成 40 分钟 tick 预算的占比；
  2. 把「pid_missing 持锁 5s / 90s / 600s」三档坏样本逐档推演：按现行 gitlock 阈值分别
     在什么时点写 journal、什么时点提示持有者、什么时点才真正可回收。
不改 `ops/gitlock.py` 任何阈值，也不写 journal。

口径提醒（重要，防误读）：现行代码**不会**在 pid_missing 满 60s 时回收——
`HINT_AFTER=60` 只是等锁方打印一次持有者；`WAIT_LOG_AT=30` 才写 journal；
真正回收要等 `STALE=600` 或 dispatcher reap 拿到死亡证据后调 `reclaim_dead_holder`。

用法：
    python scripts/gitlock_wait_budget.py            # 结论 + 写报告段
    python scripts/gitlock_wait_budget.py --json
    python scripts/gitlock_wait_budget.py --no-write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
REPORT = ROOT / "reports" / "gitlock_wait_2026.md"

# 与 ops/gitlock.py 现行常量对齐；这里只读引用，不 import（避免把 8 路共享锁带进只读脚本）
WAIT_LOG_AT = 30     # 等锁 ≥30s 才写 journal gitlock_wait
HINT_AT = 60         # 等锁 ≥60s 打印一次持有者（不是回收）
WARN_AT = 300        # 持有 ≥300s 告警
STALE = 600          # 持有 >600s 才可自动回收
TICK_BUDGET_SEC = 40 * 60

RX_WAIT = re.compile(r"等锁\s*(\d+)s")
RX_HOLDER = re.compile(r"持有者 pid (\d+)")
RX_AGE = re.compile(r"已持有\s*(\d+)s")
RX_COLL = re.compile(r"撞锁\s*(\d+) 次")


def read_journal(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    bad = 0
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def parse_wait(row: dict[str, Any]) -> dict[str, Any] | None:
    """一条 gitlock_wait → {by, wait_sec, holder_pid, holder_age, collisions, ts}。"""
    detail = str(row.get("detail") or "")
    m = RX_WAIT.search(detail)
    if not m:
        return None
    age = RX_AGE.search(detail)
    coll = RX_COLL.search(detail)
    return {
        "ts": str(row.get("ts") or ""),
        "by": str(row.get("actor") or "") or "（无 --by）",
        "wait_sec": int(m.group(1)),
        "holder_pid": int(RX_HOLDER.search(detail).group(1)) if RX_HOLDER.search(detail) else None,
        "holder_age": int(age.group(1)) if age else None,
        "collisions": int(coll.group(1)) if coll else 0,
    }


def wait_budget(rows: list[dict[str, Any]], *, since: str = "") -> dict[str, Any]:
    """按 by 汇总等锁秒数，折成 tick 预算占比；同时按持有者状态/持有秒数分档。"""
    events = [e for e in (parse_wait(r) for r in rows if r.get("action") == "gitlock_wait")
              if e and (not since or e["ts"] >= since)]
    by_total = Counter()
    by_count = Counter()
    for e in events:
        by_total[e["by"]] += e["wait_sec"]
        by_count[e["by"]] += 1
    total_wait = sum(by_total.values())

    # pid_missing 判定只认 journal 里带明确死亡证据的 reclaim 描述
    missing_pids = set()
    for r in rows:
        if r.get("action") != "gitlock_reclaim":
            continue
        d = str(r.get("detail") or "")
        m = RX_HOLDER.search(d) or re.search(r"pid (\d+)", d)
        if m and "不在进程表" in d:
            missing_pids.add(int(m.group(1)))

    tiers: Counter[str] = Counter()
    for e in events:
        if e["holder_pid"] in missing_pids:
            tiers["pid_missing"] += 1
        else:
            tiers["alive_or_unknown"] += 1
        age = e["holder_age"]
        if age is None:
            tiers["age_unknown"] += 1
        elif age < HINT_AT:
            tiers["age_<60s"] += 1
        elif age < WARN_AT:
            tiers["age_60-300s"] += 1
        else:
            tiers["age_>=300s"] += 1

    leaders = []
    for by, sec in by_total.most_common():
        leaders.append({
            "by": by, "events": by_count[by], "wait_sec": sec,
            "tick_budget_share": round(sec / TICK_BUDGET_SEC, 4),
            "all_wait_share": round(sec / total_wait, 4) if total_wait else 0.0,
        })
    return {
        "events": len(events), "total_wait_sec": total_wait,
        "budget_hours_consumed": round(total_wait / 3600, 2),
        "tiers": dict(tiers), "leaders": leaders,
        "max_single_wait": max((e["wait_sec"] for e in events), default=0),
    }


def simulate_reclaim(age_sec: int) -> dict[str, Any]:
    """pid_missing 持锁 age 秒时，按现行阈值各时点会发生什么 + 假想 60s 口径的对照。"""
    return {
        "age_sec": age_sec,
        "journal_wait_at": WAIT_LOG_AT if age_sec >= WAIT_LOG_AT else None,
        "hint_at": HINT_AT if age_sec >= HINT_AT else None,
        "warn_at": WARN_AT if age_sec >= WARN_AT else None,
        "reclaim_at_current_policy": STALE if age_sec < STALE else age_sec,
        "reclaimable_now": age_sec >= STALE,
        "hypothetical_60s_policy": 60,
        "note": "60s 只是提示持有者，不是回收线；pid_missing 只诊断不抢",
    }


def render_section(rep: dict[str, Any]) -> str:
    lines = [
        "",
        "## 8. q-652：等锁时长纳入 tick 预算 + pid_missing 持有三档坏样本（只读）",
        "",
        "> 分工：§1–§7 是 q-530 的持锁/等锁口径；本节只补「等锁折算预算」与"
        "「pid_missing 5s/90s/600s 三档该在什么时点回收」，不改 `ops/gitlock.py` 阈值。",
        "",
        f"- 当天 journal `gitlock_wait` 共 **{rep['events']}** 条、合计等锁 **{rep['total_wait_sec']}s**"
        f"（≈{rep['budget_hours_consumed']} 小时）；单次最长 **{rep['max_single_wait']}s**"
        f" = 一个 40 分钟 tick 预算的 {rep['max_single_wait'] / TICK_BUDGET_SEC:.0%}。",
        f"- 持有者分档：{rep['tiers']}。",
        "",
        "| by | 次数 | 等锁秒数 | 占单个 tick 预算 | 占全部等锁 |",
        "|---|---:|---:|---:|---:|",
    ]
    for x in rep["leaders"][:8]:
        lines.append(f"| {x['by']} | {x['events']} | {x['wait_sec']} | "
                     f"{x['tick_budget_share']:.1%} | {x['all_wait_share']:.1%} |")
    lines += [
        "",
        "### pid_missing 三档坏样本：现行阈值 vs 假想 60s 回收",
        "",
        "| 已持有 | journal 等锁行 | 提示持有者 | WARN | 现行可回收时点 | 假想 60s 口径 |",
        "|---:|---|---:|---:|---|---:|",
    ]
    for s in rep["simulations"]:
        j = f"{s['journal_wait_at']}s" if s["journal_wait_at"] else "不写"
        h = f"{s['hint_at']}s" if s["hint_at"] else "不提示"
        w = f"{s['warn_at']}s" if s["warn_at"] else "不告警"
        lines.append(f"| {s['age_sec']}s | {j} | {h} | {w} | "
                     f"{s['reclaim_at_current_policy']}s（{'可立即' if s['reclaimable_now'] else '还要等'}） | "
                     f"{s['hypothetical_60s_policy']}s |")
    lines += [
        "",
        "**读法**：5s 档连 journal 都不写；90s 档只写等锁行 + 60s 提示持有者，仍只能等 STALE 600s；"
        "600s 档才真正可回收。也就是说「pid_missing 满 60s 即回收」**不是现行行为**，"
        "若要改成 60s，得先处理 §5 说的误杀风险（跨命令持有 + Windows 探测误判）。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="等锁预算与 pid_missing 持有分档（只读）")
    ap.add_argument("--journal", default=str(JOURNAL))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--since", default="")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    rows, bad = read_journal(Path(args.journal))
    rep = wait_budget(rows, since=args.since)
    rep["bad_lines"] = bad
    rep["simulations"] = [simulate_reclaim(x) for x in (5, 90, 600)]

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(f"等锁事件 {rep['events']} 条，合计 {rep['total_wait_sec']}s，"
              f"单次最长 {rep['max_single_wait']}s；分档 {rep['tiers']}")
        for s in rep["simulations"]:
            j = f"{s['journal_wait_at']}s" if s["journal_wait_at"] else "不写"
            h = f"{s['hint_at']}s" if s["hint_at"] else "不提示"
            print(f"  pid_missing {s['age_sec']}s → journal {j}，提示 {h}，"
                  f"现行回收 {s['reclaim_at_current_policy']}s")
    if not args.no_write:
        path = Path(args.report)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        marker = "## 8. q-652"
        if marker not in text:
            path.write_text(text + render_section(rep) + "\n", encoding="utf-8")
            print(f"已追加 §8 到 {path}")
        else:
            print(f"{path} 已有 §8，跳过（避免重复追加）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
