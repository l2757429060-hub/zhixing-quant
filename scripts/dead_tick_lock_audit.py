#!/usr/bin/env python
"""scripts/dead_tick_lock_audit.py — tick 被终止后写锁悬空审计（q-550，只读）。

为什么要有它（2026-12-07 现场）：
    派工器 `reap` 判死一路后，只收槽位、还队列租约；**没人管那一路手里还握着
    `ops/.git_write.lock`**。写锁是跨命令持有的，tick 进程一死就再没人 `release`；
    下一路 acquire 只看到「holder pid 已退出」（pid_missing），按 q-503 口径只告警不抢，
    要一直等到持有超过 STALE(600s) 才被回收。14:03 实测：q-515 第三次持锁后进程没了，
    7 路排在同一把锁后面，最后一路等满 601s 超时让位，锁到 600s 才被 STALE 强收。

    这件事的代价要能算出来，否则「reap 已经判死了」看起来像收口完成。本脚本只读
    journal.jsonl，把四类事件串成「死 tick → 悬空锁 → 谁在等、等了多久」：
        reap              派工器判死（rc 非零 = 被终止，3221225786 = Ctrl+C/Ctrl+Break）
        gitlock           拿到写锁（detail 里的 holder pid = tick 常驻进程）
        gitunlock         正常释放
        gitlock_reclaim   锁被收（覆盖「死时持锁、无人 release」的收尾时刻）
        gitlock_wait      别的路等锁 ≥120s 让位 / 等满 --wait 超时（detail 带等待秒数）

    与 `scripts/gitlock_wait_audit.py`（q-530）分工：那份算全量持锁/等待分布；本脚本只算
    「tick 死亡」这一条链路的成本。持锁配对、reclaim 收尾、等待事件解析全部**复用它的函数**，
    不抄第三份正则；它改口径，这里跟着变（tests 有合同用例钉住）。

用法::

    python scripts/dead_tick_lock_audit.py --date 2026-12-07
    python scripts/dead_tick_lock_audit.py --date 2026-12-07 \
        --exclude-window 2026-12-07T12:04 2026-12-07T12:41 --json
    python scripts/dead_tick_lock_audit.py --date 2026-12-07 \
        --exclude-window 2026-12-07T12:04 2026-12-07T12:41 \
        --out reports/dead_tick_lock_2026.md

退出码：0 没发现悬空锁；1 发现（被杀时持锁 / 死时持锁但无 reap 记录）；2 journal 读不出。
`--exclude-window` 用于排除已知的 pytest 风暴（12:04–12:41 那批每 1~2 秒换 pid 的假事件）；
不传时如实统计，报告里要写明。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:      # 直接 `python scripts/xxx.py` 跑时 sys.path[0] 是 scripts/
    sys.path.insert(0, str(ROOT))

from scripts import gitlock_wait_audit as gwa  # noqa: E402 —— 复用它的配对/等待口径

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_JOURNAL = gwa.DEFAULT_JOURNAL
GITLOCK_SRC = gwa.GITLOCK_SRC
# 一次 tick 的进程创建到被杀之间的「同号重跑」窗口：reap 记录可能比持锁晚几分钟
REAP_MATCH_SLACK_S = 600

_RE_REAP_TASK = re.compile(r"task=([A-Za-z0-9_.-]+)")
_RE_REAP_PID = re.compile(r"pid=(-?\d+)")
_RE_REAP_RC = re.compile(r"rc=(-?\d+)")
_RE_RECLAIM_PID = re.compile(r"pid (-?\d+)")
# 锁被收走时能证明「旧持有者已经不在了」的措辞（gitlock._diagnose / reclaim 的三种口吻）
_DEATH_WORDS = ("人工确认异常", "超过强制回收线", "复用", "不在进程表")


def parse_reap(row: dict) -> dict | None:
    """把一条 reap 解析成 (task, pid, rc)。没有 rc 的 reap 是「无证据回收」，单列不判死。"""
    if row.get("action") != "reap":
        return None
    detail = row.get("detail") or ""
    task = str(row.get("task") or "").strip()
    if not task:
        m = _RE_REAP_TASK.search(detail)
        task = m.group(1) if m else ""
    pid_m = _RE_REAP_PID.search(detail)
    rc_m = _RE_REAP_RC.search(detail)
    return {
        "ts": datetime.fromisoformat(row["ts"]),
        "task": task,
        "pid": int(pid_m.group(1)) if pid_m else None,
        "rc": int(rc_m.group(1)) if rc_m else None,
    }


def collect_reaps(rows: list[dict]) -> dict:
    """reap 三分类：被杀（rc≠0）／正常收口（rc=0）／无 rc 证据（pid/rc 都缺）。

    rc=3221225786 是 Windows STATUS_CONTROL_C_EXIT（Ctrl+C / 控制台被终止），
    2026-12-07 14:02:56~14:03:22 那批 11 路全是这个码。
    """
    killed, normal, weak = [], [], 0
    for row in rows:
        rec = parse_reap(row)
        if rec is None:
            continue
        if rec["rc"] is None:
            weak += 1
        elif rec["rc"] != 0:
            killed.append(rec)
        else:
            normal.append(rec)
    return {
        "killed": killed,
        "normal": normal,
        "weak": weak,
        "repeat": {k: v for k, v in Counter(r["task"] for r in killed).items() if v > 1},
    }


def _episode_index(rows: list[dict]) -> dict:
    """复用 gitlock_wait_audit 的配对：pairs（release/reclaim 收尾）+ 仍未 closes 的孤儿。"""
    paired = gwa.pair_holds(rows)
    closure = gwa.reclaim_closure(rows, paired["pairs"], paired["orphans"])
    for p in paired["pairs"]:
        p.setdefault("end_reason", "release")
    return {"pairs": paired["pairs"], "orphans": paired["orphans"], "closure": closure}


def _reap_for(task: str, start: datetime, end: datetime, reaps: list[dict]) -> dict | None:
    """同任务、落在 [持锁前 600s, 收锁后] 的 kill reap：证明这次持锁的进程是被杀的。"""
    cand = [r for r in reaps
            if r["task"] == task and r["rc"] not in (None, 0)
            and start.timestamp() - REAP_MATCH_SLACK_S <= r["ts"].timestamp() <= end.timestamp() + 1]
    return max(cand, key=lambda r: r["ts"]) if cand else None


def _wait_cost(ep: dict, waits: list[dict]) -> dict:
    """锁悬空期间别的路的等待成本：只认 detail 里持有者 pid == 这把锁的 holder。"""
    hit = [w for w in waits
           if w["holder"] == ep["holder_pid"] and ep["start"] <= w["ts"] <= ep["end"]]
    return {
        "events": len(hit),
        "waiters": sorted({w["by"] for w in hit}),
        "lane_seconds": sum(w["wait"] for w in hit),
        "max_wait": max([w["wait"] for w in hit] or [0]),
        "timeouts": sum(1 for w in hit if w["kind"] == "timeout"),
        "yields": sum(1 for w in hit if w["kind"] == "yield"),
    }


def audit(rows: list[dict], thresholds: dict, end_of_log: datetime) -> dict:
    """串起 reap → 持锁 → 收锁 → 等待，输出可复算的聚合。

    两类悬空锁分开记，因为证据强度不同：
      A. killed_with_lock：有 rc≠0 的 reap，且时刻落在该任务的持锁区间内 —— 死时确实握锁；
      B. reclaimed_without_reap：锁被 reclaim 收走、没有任何 release，也没有同任务的 kill reap
         记录，但回收措辞已承认旧持有者不在了（人工确认异常 / 超 STALE / pid 复用 / pid 缺失）。
         q-515 三次都属这一类：任务已 done、进程随后没了，派工器槽位早摘，没人写 reap。
    """
    reaps = collect_reaps(rows)
    kills = reaps["killed"]
    idx = _episode_index(rows)
    waits = gwa.wait_stats(rows, thresholds["YIELD_AT"])["events"]

    killed_with_lock, reclaimed_orphan, health_gaps = [], [], []
    for ep in sorted(idx["pairs"], key=lambda p: p["start"]):
        if ep.get("end_reason") == "release":
            continue
        task, pid = ep["acquired_by"], ep["holder_pid"]
        secs = float(ep["seconds"])
        cost = _wait_cost(ep, waits)
        reap = _reap_for(task, ep["start"], ep["end"], kills)
        reclaim_detail = next((r.get("detail") or "" for r in rows
                               if r.get("action") == "gitlock_reclaim"
                               and _RE_RECLAIM_PID.search(r.get("detail") or "")
                               and int(_RE_RECLAIM_PID.search(r.get("detail") or "").group(1)) == pid
                               and datetime.fromisoformat(r["ts"]) == ep["end"]), "")
        base = {
            "task": task, "holder_pid": pid,
            "acquired_at": ep["start"].isoformat(timespec="seconds"),
            "closed_at": ep["end"].isoformat(timespec="seconds"),
            "hold_seconds": round(secs, 1),
            "end_reason": ep.get("end_reason"),
            "reclaim_detail": reclaim_detail,
            "wait": cost,
        }
        if reap is not None:
            orphan = max(0.0, (ep["end"] - reap["ts"]).total_seconds())
            base.update({"orphan_seconds": round(orphan, 1), "orphan_bound": "exact",
                         "death_evidence": f"reap_rc={reap['rc']}",
                         "reap_ts": reap["ts"].isoformat(timespec="seconds")})
            killed_with_lock.append(base)
        elif any(w in reclaim_detail for w in _DEATH_WORDS):
            # 死亡时刻没有记录：以整段持锁冒充上限，宁可报大不报小
            base.update({"orphan_seconds": round(secs, 1), "orphan_bound": "upper",
                         "death_evidence": "reclaim:" + next(w for w in _DEATH_WORDS
                                                             if w in reclaim_detail)})
            reclaimed_orphan.append(base)
        else:
            health_gaps.append(base)

    repeat = Counter(e["task"] for e in killed_with_lock + reclaimed_orphan)
    repeat = {k: v for k, v in repeat.items() if v > 1}
    lane_seconds = sum(e["wait"]["lane_seconds"] for e in killed_with_lock + reclaimed_orphan)
    return {
        "thresholds": thresholds,
        "end_of_log": end_of_log.isoformat(timespec="seconds"),
        "reaps": {"total": len(reaps["killed"]) + len(reaps["normal"]) + reaps["weak"],
                  "killed": len(kills), "rc_zero": len(reaps["normal"]),
                  "no_rc_evidence": reaps["weak"],
                  "killed_tasks": sorted(r["task"] for r in kills),
                  "repeat_in_reap": reaps["repeat"]},
        "locks": {"paired": len(idx["pairs"]),
                  "reclaim_closed": len(idx["closure"]["closed"]),
                  "reclaim_unmatched": len(idx["closure"]["unmatched"]),
                  "still_open": len(idx["orphans"])},
        "killed_with_lock": killed_with_lock,
        "reclaimed_without_reap": reclaimed_orphan,
        "reclaim_without_death_word": health_gaps,
        "totals": {
            "killed_ticks": len(kills),
            "killed_holding_lock": len(killed_with_lock),
            "orphan_lock_cases": len(killed_with_lock) + len(reclaimed_orphan),
            "orphan_seconds_upper": round(sum(e["orphan_seconds"]
                                              for e in killed_with_lock + reclaimed_orphan), 1),
            "wait_lane_seconds": lane_seconds,
            "wait_events": sum(e["wait"]["events"] for e in killed_with_lock + reclaimed_orphan),
            "max_single_orphan": max([e["orphan_seconds"]
                                      for e in killed_with_lock + reclaimed_orphan] or [0.0]),
            "repeat_death_tasks": repeat,
        },
    }


def render_markdown(s: dict) -> str:
    t = s["thresholds"]
    r, l, tot = s["reaps"], s["locks"], s["totals"]
    lines = [
        f"窗口：`{s['end_of_log']}` 之前（{s.get('date') or '全部'}）；"
        f"阈值 WARN_AT={t['WARN_AT']:.0f}s / STALE={t['STALE']:.0f}s / YIELD_AT={t['YIELD_AT']:.0f}s",
        "",
        "## 一、派工器 reap 判死",
        f"- reap 共 {r['total']} 条：被杀(rc≠0) **{r['killed']}**｜正常退出(rc=0) {r['rc_zero']}"
        f"｜无 rc 证据 {r['no_rc_evidence']}（pid/rc 都缺，只算弱证据，不判死）",
        f"- 被杀任务：{', '.join(r['killed_tasks']) or '无'}；同一任务在 reap 里重复死："
        f"{r['repeat_in_reap'] or '无'}",
        "",
        "## 二、死时持锁（有 reap 直接证据）",
    ]
    if s["killed_with_lock"]:
        lines.append("| 任务 | holder pid | 拿锁 | 判死 | 收锁 | 悬空秒 | 等待路 | 等待路·秒 | 超时 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for e in s["killed_with_lock"]:
            lines.append(f"| {e['task']} | {e['holder_pid']} | {e['acquired_at']} | {e['reap_ts']} | "
                         f"{e['closed_at']} | {e['orphan_seconds']:.0f} | {len(e['wait']['waiters'])} | "
                         f"{e['wait']['lane_seconds']} | {e['wait']['timeouts']} |")
    else:
        lines.append(f"- **0 条**：{r['killed']} 条被杀记录里，判死时刻没有一条正握着写锁。")
    lines += [
        "",
        "## 三、死时持锁但无 reap 记录（更常见，也更贵）",
        "派工器只 reap 还挂在槽位上的 tick；任务已 `done`、进程随后被杀的那一路没有 reap，"
        "锁只能等 acquire 侧的 reclaim 收。下表死亡时刻无记录，悬空秒按「整段持锁」取上限。",
    ]
    if s["reclaimed_without_reap"]:
        lines.append("| 任务 | holder pid | 拿锁 | 收锁 | 持锁秒(上限) | 证据 | 等待路 | 等待路·秒 | 超时 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for e in s["reclaimed_without_reap"]:
            lines.append(f"| {e['task']} | {e['holder_pid']} | {e['acquired_at']} | {e['closed_at']} | "
                         f"{e['orphan_seconds']:.0f} | {e['death_evidence']} | "
                         f"{len(e['wait']['waiters'])} | {e['wait']['lane_seconds']} | "
                         f"{e['wait']['timeouts']} |")
    else:
        lines.append("- 0 条。")
    lines += [
        "",
        "## 四、合计",
        f"- 被杀 tick **{tot['killed_ticks']}** 条，其中死时持锁 {tot['killed_holding_lock']} 条；"
        f"悬空锁案例 **{tot['orphan_lock_cases']}** 条（含无 reap 记录）",
        f"- 悬空时长合计（上限）**{tot['orphan_seconds_upper']:.0f}s**，单条最长 "
        f"**{tot['max_single_orphan']:.0f}s**",
        f"- 别的路为此付出 **{tot['wait_events']}** 次让位/超时，合计 **{tot['wait_lane_seconds']}** 路·秒"
        f"（一条路等 1s = 1 路·秒；并发等待会累加，不等于墙钟）",
        f"- 同一任务重复死（有锁没收尾）：{tot['repeat_death_tasks'] or '无'}",
        "",
        "## 五、配对健康度（证据缺口，不当结论用）",
        f"- 持锁配对 {l['paired']} 对；reclaim 收尾 {l['reclaim_closed']} 条，"
        f"找不到对应 acquire 的 reclaim {l['reclaim_unmatched']} 条（跨日/日志开启前/测试哨兵 pid）；"
        f"到日志末尾仍悬着的 acquire {l['still_open']} 条",
        f"- 被 reclaim 收、但措辞不像「旧持有者已不在」的悬空锁 "
        f"{len(s['reclaim_without_death_word'])} 条：单列，不混进结论",
        "",
        "## 六、可复算",
        "```",
        "python scripts/dead_tick_lock_audit.py --date 2026-12-07 \\",
        "    --exclude-window 2026-12-07T12:04 2026-12-07T12:41 --json",
        "```",
        "`--exclude-window` 排除的是 12:04–12:41 的 pytest 风暴（每次换 pid 的合成事件），"
        "不排除会把假数据算进真实工时。",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="tick 被终止后写锁悬空审计（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--date", help="只算这一天（YYYY-MM-DD），默认 journal 最后一天")
    ap.add_argument("--since", help="起始时间（ISO），优先于 --date")
    ap.add_argument("--until", help="截止时间（ISO），默认 journal 最后事件")
    ap.add_argument("--exclude-window", nargs=2, action="append", metavar=("START", "END"),
                    help="排除一个已知测试风暴窗口（ISO），可重复")
    ap.add_argument("--thresholds-from", default=str(GITLOCK_SRC))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", help="markdown 写到该路径")
    args = ap.parse_args(argv)

    journal = Path(args.journal)
    if not journal.exists():
        print(f"NO_JOURNAL {journal}")
        return 2
    rows, bad = gwa.load_events(journal)
    if not rows:
        print("EMPTY_JOURNAL")
        return 2
    last = datetime.fromisoformat(rows[-1]["ts"])
    since = datetime.fromisoformat(args.since) if args.since else None
    if since is None and args.date:
        since = datetime.fromisoformat(f"{args.date}T00:00:00")
    if since is None:
        since = last.replace(hour=0, minute=0, second=0, microsecond=0)
    until = datetime.fromisoformat(args.until) if args.until else last
    exclude = [(datetime.fromisoformat(a), datetime.fromisoformat(b))
               for a, b in (args.exclude_window or [])]
    kept = [r for r in rows if since <= datetime.fromisoformat(r["ts"]) <= until
            and not any(a <= datetime.fromisoformat(r["ts"]) <= b for a, b in exclude)]

    summary = audit(kept, gwa.read_thresholds(Path(args.thresholds_from)), last)
    summary["date"] = args.date or since.date().isoformat()
    summary["journal"] = {"path": str(journal), "bad_lines": bad,
                          "events_total": len(rows), "events_in_scope": len(kept),
                          "excluded_windows": [[a.isoformat(timespec="seconds"),
                                                b.isoformat(timespec="seconds")] for a, b in exclude]}
    if args.out:
        md = render_markdown(summary)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"WROTE {args.out} ({len(md)} chars)")
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, default=str))
    else:
        print(render_markdown(summary))
    tot = summary["totals"]
    return 1 if (tot["killed_holding_lock"] or tot["orphan_lock_cases"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
