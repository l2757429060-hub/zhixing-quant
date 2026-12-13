#!/usr/bin/env python
"""git 写锁等待/撞锁审计（只读）：从 journal.jsonl 复原持锁与等待的真实成本。

为什么要有它：ops/gitlock.py 只在「等 ≥30s」「YIELD」「超时」「回收」这几处落 journal，
于是同一份数据被三处各解析一遍（巡检、看板、报告）——口径还常打架。
本脚本只做一件事：把 journal 里 gitlock / gitunlock / gitlock_wait / gitlock_reclaim 四类
事件配成「一把锁的一生」，输出可复算的聚合，不改锁行为、不碰 ops/gitlock.py。

口径（与 ops/gitlock.py 同源，阈值不抄常量，用 --thresholds-from 从源码正则读）：
    持锁时长   gitlock（拿到，detail 里的 holder pid）→ gitunlock（同一 holder pid）
    缺 release  有 acquire 无 release 的「孤儿锁」，单列，不许静默丢掉
    等待        gitlock_wait 两种 detail 都认：建议让位 / 按 --wait 让位
    重试        同一个 by 的连续 gitlock_wait，间隔 ≤ YIELD_AT 归为一段等待
    回收        gitlock_reclaim 按 detail 归因：age_stale / pid_reused / pid_missing / manual

用法：
    python scripts/gitlock_wait_audit.py                       # 今天，打印摘要
    python scripts/gitlock_wait_audit.py --date 2026-12-07 --json
    python scripts/gitlock_wait_audit.py --exclude-window 2026-12-07T12:04 2026-12-07T12:41
    python scripts/gitlock_wait_audit.py --out reports/gitlock_wait_2026.md
退出码：0 正常；2 journal 不存在。坏行（并发写撕裂的半行）跳过并计数，不抛异常。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
GITLOCK_SRC = ROOT / "ops" / "gitlock.py"

# 兜底阈值 = gitlock.py 当前值；--thresholds-from 读源码时以源码为准（避免文档里的副本漂移）
FALLBACK = {"WARN_AT": 300, "STALE": 600, "YIELD_AT": 120, "POLL": 1.0}

_RE_ACQ = re.compile(r"holder pid (-?\d+)")
_RE_REL = re.compile(r"代放者 pid (-?\d+) → (\d+)(?:，owner ([^）\s]+))?")
_RE_YIELD = re.compile(
    r"等锁 (\d+)s 建议让位（持有者 pid (-?\d+) 已持有 (\d+)s，撞锁 (\d+) 次）"
)
_RE_TIMEOUT = re.compile(r"等锁 (\d+)s 后按 --wait (\S+) 让位（持有者 pid (-?\d+)，撞锁 (\d+) 次）")
_RE_RECLAIM_PID = re.compile(r"pid (-?\d+)")
_RE_WARN = re.compile(r"pid (-?\d+) 已持有 (\d+)s")

# pytest 造出来的哨兵 pid：这类事件是压测/单测，不该进真实工时统计
SYNTHETIC_PIDS = {-1, 999999, 424242}


def read_thresholds(src: Path | None = GITLOCK_SRC) -> dict:
    """从 ops/gitlock.py 读当前阈值，读不到就用兜底值。"""
    out = dict(FALLBACK)
    if not src or not src.exists():
        return out
    text = src.read_text(encoding="utf-8", errors="replace")
    for key in out:
        m = re.search(rf"^{key} = ([0-9.]+)", text, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def load_events(path: Path) -> tuple[list[dict], int]:
    """逐行读 journal，跳过坏行。返回 (事件, 坏行数)。"""
    events, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(row, dict) and row.get("ts"):
                events.append(row)
    return events, bad


def keep(row: dict, since: datetime | None, exclude: list[tuple]) -> bool:
    ts = datetime.fromisoformat(row["ts"])
    if since and ts < since:
        return False
    return not any(lo <= ts <= hi for lo, hi in exclude)


def norm_actor(actor: str | None) -> str:
    """tick:q-522 → q-522；其余原样（m-main-J、manual 等）。"""
    a = (actor or "").strip()
    return a[5:] if a.startswith("tick:") and len(a) > 5 else (a or "(unknown)")


def pair_holds(rows: list[dict]) -> dict:
    """把 gitlock 与 gitunlock 按 holder pid 配成持锁记录。

    配对键用 detail 里的 holder pid（acquire 写父进程 pid，release 记的就是它），
    pid 配不上时退化为「同一 owner 最早的一条未释放记录」，仍然配不上才算孤儿。
    """
    open_by_pid: dict[int, list[dict]] = defaultdict(list)
    open_by_owner: dict[str, list[dict]] = defaultdict(list)
    pairs, orphans, synthetic = [], [], 0

    for row in rows:
        action = row.get("action")
        detail = row.get("detail") or ""
        if action == "gitlock":
            m = _RE_ACQ.search(detail)
            if not m:
                continue
            pid = int(m.group(1))
            if pid in SYNTHETIC_PIDS:
                synthetic += 1
                continue
            rec = {"start": datetime.fromisoformat(row["ts"]), "pid": pid,
                   "by": norm_actor(row.get("actor"))}
            open_by_pid[pid].append(rec)
            open_by_owner[rec["by"]].append(rec)
        elif action == "gitunlock":
            m = _RE_REL.search(detail)
            if not m:
                continue
            pid = int(m.group(1))
            owner = m.group(3)
            held = open_by_pid.get(pid)
            rec = held.pop(0) if held else None
            if rec is None and owner:
                cand = [r for r in open_by_owner.get(owner, []) if r["pid"] == pid]
                rec = cand.pop(0) if cand else None
            if rec is None:
                continue  # release 找不到对应 acquire：跨日 journal 被截断/旧格式，不计
            if rec in open_by_owner.get(rec["by"], []):
                open_by_owner[rec["by"]].remove(rec)
            pairs.append({
                "start": rec["start"], "end": datetime.fromisoformat(row["ts"]),
                "seconds": (datetime.fromisoformat(row["ts"]) - rec["start"]).total_seconds(),
                "holder_pid": rec["pid"],
                "owner": owner or rec["by"],
                "acquired_by": rec["by"],
                "released_by": norm_actor(row.get("actor")),
            })

    for pid, recs in open_by_pid.items():
        for rec in recs:
            orphans.append(dict(rec))
    return {"pairs": pairs, "orphans": orphans, "synthetic_acquires": synthetic}


def reclaim_closure(rows: list[dict], pairs: list[dict], orphans: list[dict]) -> dict:
    """被 reclaim 的锁按「回收时刻」收尾，而不是挂到日志末尾。

    不补这一步，一把 600s 被强制回收的锁在统计里会变成「几十分钟的孤儿」，
    既掩盖了真实越线（持锁 ≥ STALE 的样本），又把 max 记错。只认 detail 里带
    明确 pid 的回收；哨兵 pid（pytest 造的）不参与配对，避免把真实孤儿收掉。
    """
    closed, unmatched = [], []
    for row in sorted(rows, key=lambda r: r["ts"]):
        if row.get("action") != "gitlock_reclaim":
            continue
        detail = row.get("detail") or ""
        m = _RE_RECLAIM_PID.search(detail)
        if not m:
            continue
        pid = int(m.group(1))
        if pid in SYNTHETIC_PIDS:
            continue
        ts = datetime.fromisoformat(row["ts"])
        cand = [o for o in orphans if o["pid"] == pid and o["start"] <= ts]
        if not cand:
            unmatched.append({"ts": row["ts"], "pid": pid, "detail": detail})
            continue
        rec = max(cand, key=lambda o: o["start"])
        orphans.remove(rec)
        pairs.append({"start": rec["start"], "end": ts,
                      "seconds": (ts - rec["start"]).total_seconds(),
                      "holder_pid": pid, "owner": rec["by"], "acquired_by": rec["by"],
                      "released_by": norm_actor(row.get("actor")), "end_reason": "reclaim"})
        closed.append({"ts": row["ts"], "pid": pid, "seconds": (ts - rec["start"]).total_seconds()})
    return {"closed": closed, "unmatched": unmatched}


def warn_stats(rows: list[dict], orphans: list[dict]) -> dict:
    """长持有告警（gitlock_warn）：告警过而没有 release、也没被回收的持有者。

    这类持有者最危险——告警线响了却没人收尾，下一路只能等 STALE。
    """
    events = []
    for row in rows:
        if row.get("action") != "gitlock_warn":
            continue
        m = _RE_WARN.search(row.get("detail") or "")
        if not m:
            continue
        pid = int(m.group(1))
        if pid in SYNTHETIC_PIDS:
            continue
        events.append({"ts": row["ts"], "pid": pid, "age": int(m.group(2))})
    orphan_pids = {o["pid"] for o in orphans}
    unreleased = {e["pid"] for e in events if e["pid"] in orphan_pids}
    return {"events": len(events), "holders": len({e["pid"] for e in events}),
            "max_age": max([e["age"] for e in events] or [0]),
            "holders_unreleased": len(unreleased)}


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
    return ordered[idx]


def hold_stats(pairs: list[dict], end_of_log: datetime, stale: float, warn: float) -> dict:
    durs = [p["seconds"] for p in pairs]
    over_warn = [p for p in pairs if p["seconds"] >= warn]
    return {
        "count": len(pairs),
        "p50": _percentile(durs, 0.5),
        "p90": _percentile(durs, 0.9),
        "p99": _percentile(durs, 0.99),
        "max": max(durs) if durs else 0.0,
        "mean": (sum(durs) / len(durs)) if durs else 0.0,
        "over_warn": len(over_warn),
        "over_stale": sum(1 for p in pairs if p["seconds"] >= stale),
        "capped_by_reclaim": sum(1 for p in pairs if p.get("end_reason") == "reclaim"),
        "warn_rate": (len(over_warn) / len(durs)) if durs else 0.0,
        "top": sorted(pairs, key=lambda p: -p["seconds"])[:5],
    }


def wait_stats(rows: list[dict], yield_at: float) -> dict:
    """等待事件 + 按 by 聚成等待段（间隔 ≤ yield_at 视为同一次等待的重试）。"""
    events = []
    for row in rows:
        if row.get("action") != "gitlock_wait":
            continue
        detail = row.get("detail") or ""
        m = _RE_YIELD.search(detail)
        if m:
            events.append({"ts": datetime.fromisoformat(row["ts"]), "by": norm_actor(row.get("actor")),
                           "kind": "yield", "wait": int(m.group(1)), "holder": int(m.group(2)),
                           "holder_age": int(m.group(3)), "collisions": int(m.group(4))})
            continue
        m = _RE_TIMEOUT.search(detail)
        if m:
            events.append({"ts": datetime.fromisoformat(row["ts"]), "by": norm_actor(row.get("actor")),
                           "kind": "timeout", "wait": int(m.group(1)), "holder": int(m.group(3)),
                           "holder_age": None, "collisions": int(m.group(4))})

    episodes = []
    for ev in sorted(events, key=lambda e: e["ts"]):
        starts_new = True
        for ep in reversed(episodes):
            if ep["by"] == ev["by"] and (ev["ts"] - ep["last_ts"]).total_seconds() <= yield_at:
                ep["events"].append(ev)
                ep["last_ts"] = ev["ts"]
                starts_new = False
                break
        if starts_new:
            episodes.append({"by": ev["by"], "start": ev["ts"], "last_ts": ev["ts"], "events": [ev]})

    starved = [e for e in events if e["kind"] == "yield" and e.get("holder_age") is not None
               and e["holder_age"] < 30 and e["wait"] >= yield_at]
    collisions_match_wait = sum(1 for e in events if e["collisions"] <= e["wait"])
    return {
        "events": events,
        "episodes": episodes,
        "by_kind": Counter(e["kind"] for e in events),
        "waiters": len({e["by"] for e in events}),
        "median_wait": _percentile([e["wait"] for e in events], 0.5),
        "retries": sum(len(ep["events"]) - 1 for ep in episodes),
        "starved": starved,
        "collisions_match_wait": collisions_match_wait,
        "pid_unreadable": [e for e in events if e["holder"] < 0],
        "holders_waited_on": len({e["holder"] for e in events if e["holder"] > 0}),
        "max_waiters_one_holder": max([len({x["by"] for x in events if x["holder"] == h})
                                       for h in {e["holder"] for e in events if e["holder"] > 0}] or [0]),
    }


def wait_to_lock_gap(events: list[dict], rows: list[dict]) -> list[float]:
    """每个让位/超时之后，同一 by 下一次真正拿到锁还隔多久（秒）。"""
    acquires: dict[str, list[datetime]] = defaultdict(list)
    for row in rows:
        if row.get("action") != "gitlock":
            continue
        m = _RE_ACQ.search(row.get("detail") or "")
        if m and int(m.group(1)) not in SYNTHETIC_PIDS:
            acquires[norm_actor(row.get("actor"))].append(datetime.fromisoformat(row["ts"]))
    gaps = []
    for ev in events:
        later = [t for t in acquires.get(ev["by"], []) if t >= ev["ts"]]
        if later:
            gaps.append((later[0] - ev["ts"]).total_seconds())
    return gaps


def reclaim_stats(rows: list[dict]) -> dict:
    cats = Counter()
    first_last: dict[str, list[str]] = {}
    buckets: list[dict] = []
    for row in rows:
        if row.get("action") != "gitlock_reclaim":
            continue
        detail = row.get("detail") or ""
        if "不在进程表" in detail:
            cat = "pid_missing"
        elif "复用" in detail:
            cat = "pid_reused"
        elif "手动" in detail or "人工确认异常" in detail:
            cat = "manual"
        elif "超过强制回收线" in detail or "超时写锁" in detail:
            cat = "age_stale"
        else:
            cat = "other"
        synthetic = any(f"pid {p}" in detail for p in (999999, 424242))
        cats[(cat, synthetic)] += 1
        first_last.setdefault(cat, [row["ts"], row["ts"]])[1] = row["ts"]
        buckets.append({"ts": row["ts"], "cat": cat, "synthetic": synthetic, "detail": detail})
    return {"counts": cats, "span": first_last, "buckets": buckets}


def busy_ratio(pairs: list[dict], window_start: datetime, window_end: datetime) -> dict:
    intervals = [(max(p["start"], window_start), min(p["end"], window_end)) for p in pairs
                 if p["end"] > window_start and p["start"] < window_end]
    intervals.sort()
    merged: list[list[datetime]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    covered = sum((b - a).total_seconds() for a, b in merged)
    wall = (window_end - window_start).total_seconds()
    return {"covered_s": covered, "wall_s": wall,
            "ratio": (covered / wall) if wall > 0 else 0.0, "busy_segments": len(merged)}


def summarize(rows: list[dict], thresholds: dict, window: tuple[datetime, datetime]) -> dict:
    t = thresholds
    end_of_log = datetime.fromisoformat(rows[-1]["ts"]) if rows else datetime.now()
    paired = pair_holds(rows)
    closure = reclaim_closure(rows, paired["pairs"], paired["orphans"])
    holds = hold_stats(paired["pairs"], end_of_log, t["STALE"], t["WARN_AT"])
    warns = warn_stats(rows, paired["orphans"])
    waits = wait_stats(rows, t["YIELD_AT"])
    gaps = wait_to_lock_gap(waits["events"], rows)
    reclaim = reclaim_stats(rows)
    orphans = paired["orphans"]
    orphan_ages = [(end_of_log - o["start"]).total_seconds() for o in orphans]
    return {
        "window": {"start": window[0].isoformat(timespec="seconds"),
                   "end": window[1].isoformat(timespec="seconds")},
        "thresholds": t,
        "holds": holds,
        "warn": warns,
        "reclaim_closed": {"count": len(closure["closed"]),
                           "unmatched": len(closure["unmatched"]),
                           "max_seconds": max([c["seconds"] for c in closure["closed"]] or [0])},
        "orphans": {"count": len(orphans),
                    "still_open_at_log_end": sum(1 for a in orphan_ages if a > 0),
                    "over_stale_at_log_end": sum(1 for a in orphan_ages if a > t["STALE"]),
                    "max_age": max(orphan_ages) if orphan_ages else 0.0},
        "synthetic_acquires_skipped": paired["synthetic_acquires"],
        "waits": {k: v for k, v in waits.items() if k not in ("events", "episodes", "starved")},
        "waits_detail": {"starved": len(waits["starved"]),
                         "episode_retries": waits["retries"],
                         "episodes": len(waits["episodes"]),
                         "max_retries_one_episode": max([len(e["events"]) - 1 for e in waits["episodes"]] or [0])},
        "gap_after_yield": {"n": len(gaps), "median": _percentile(gaps, 0.5),
                            "max": max(gaps) if gaps else 0.0},
        "reclaim": {f"{cat}{'(synthetic)' if syn else ''}": n
                    for (cat, syn), n in sorted(reclaim["counts"].items())},
        "reclaim_span": reclaim["span"],
        "busy": busy_ratio(paired["pairs"], window[0], window[1]),
        "acquires_in_window": sum(1 for r in rows if r.get("action") == "gitlock"
                                  and window[0] <= datetime.fromisoformat(r["ts"]) <= window[1]),
    }


def render_markdown(s: dict) -> str:
    t, h, w = s["thresholds"], s["holds"], s["waits"]
    b = s["busy"]
    lines = [
        f"窗口 {s['window']['start']} → {s['window']['end']}；阈值 WARN_AT={t['WARN_AT']:.0f}s "
        f"STALE={t['STALE']:.0f}s YIELD_AT={t['YIELD_AT']:.0f}s",
        "",
        "## 持锁时长（acquire→release 配对）",
        f"- 配成 {h['count']} 对，p50 {h['p50']:.0f}s / p90 {h['p90']:.0f}s / p99 {h['p99']:.0f}s / "
        f"max {h['max']:.0f}s / mean {h['mean']:.1f}s",
        f"- 越过 WARN_AT：{h['over_warn']} 条（{h['warn_rate']:.1%}）｜越过 STALE：{h['over_stale']} 条",
        f"- 其中被 reclaim 强制收尾 {h['capped_by_reclaim']} 条（按回收时刻计，不挂到日志末尾）",
        "",
        "## 长持有告警（gitlock_warn）",
        f"- {s['warn']['events']} 条，涉及 {s['warn']['holders']} 个持有者，最大告警时长 "
        f"{s['warn']['max_age']}s（线 {t['WARN_AT']:.0f}s）；到日志末尾仍未释放的持有者 "
        f"{s['warn']['holders_unreleased']} 个",
        "",
        "## 缺 release（孤儿锁）",
        f"- 有 acquire 无 release：{s['orphans']['count']} 条，日志末尾仍悬着 {s['orphans']['still_open_at_log_end']} 条，"
        f"其中超出 STALE 的 {s['orphans']['over_stale_at_log_end']} 条",
        "",
        "## 等待",
        f"- 等待事件 {sum(w['by_kind'].values())} 条（{dict(w['by_kind'])}），涉及 {w['waiters']} 个 by，"
        f"中位等待 {w['median_wait']:.0f}s",
        f"- 等待段 {s['waits_detail']['episodes']} 段，段内重试合计 {s['waits_detail']['episode_retries']} 次，"
        f"单段最多重试 {s['waits_detail']['max_retries_one_episode']} 次",
        f"- 「等满就饿死」样本：{s['waits_detail']['starved']} 条（waiter 已等 ≥{t['YIELD_AT']:.0f}s，"
        f"而当前持有者才持 <30s）",
        f"- 让位后到真正拿锁的间隔：中位 {s['gap_after_yield']['median']:.0f}s，最大 {s['gap_after_yield']['max']:.0f}s"
        f"（n={s['gap_after_yield']['n']}）",
        f"- 撞锁次数 ≤ 等待秒数的样本 {w['collisions_match_wait']} 条：撞锁≈按秒轮询次数，不是争用强度",
        f"- 持锁者 pid 不可读（-1，锁内容解析失败）：{len(w['pid_unreadable'])} 条；"
        f"单个持有者身后最多排 {w['max_waiters_one_holder']} 个不同 by",
        "",
        "## 回收（gitlock_reclaim）",
    ]
    for cat, n in s["reclaim"].items():
        span = s["reclaim_span"].get(cat.replace("(synthetic)", ""))
        tail = f"，{span[0]} → {span[1]}" if span else ""
        lines.append(f"- {cat}: {n}{tail}")
    lines.append(f"- 回收配对：{s['reclaim_closed']['count']} 条找到对应 acquire 并按其收尾"
                 f"（最长 {s['reclaim_closed']['max_seconds']:.0f}s）；"
                 f"{s['reclaim_closed']['unmatched']} 条无对应 acquire（跨日/日志开启前）")
    lines += [
        "",
        "## 占用率",
        f"- 窗口内锁被持有 {b['covered_s']:.0f}s / {b['wall_s']:.0f}s = **{b['ratio']:.1%}**"
        f"（{b['busy_segments']} 段），窗口内 acquire {s['acquires_in_window']} 次",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="git 写锁等待/撞锁审计（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--date", help="只算这一天（YYYY-MM-DD），默认取 journal 最后一天")
    ap.add_argument("--since", help="起始时间（ISO），优先于 --date")
    ap.add_argument("--exclude-window", nargs=2, metavar=("START", "END"),
                    help="排除一个已知的测试风暴窗口（ISO 时间），可重复传入前先合并")
    ap.add_argument("--window-start", help="占用率窗口起点，默认 --since 或当天 00:00")
    ap.add_argument("--window-end", help="占用率窗口终点，默认 journal 最后事件时间")
    ap.add_argument("--thresholds-from", default=str(GITLOCK_SRC))
    ap.add_argument("--json", action="store_true", help="输出一行 JSON")
    ap.add_argument("--out", help="把 markdown 渲染结果写到该路径")
    args = ap.parse_args(argv)

    journal = Path(args.journal)
    if not journal.exists():
        print(f"NO_JOURNAL {journal}")
        return 2

    rows, bad = load_events(journal)
    if not rows:
        print("EMPTY_JOURNAL")
        return 2

    last = datetime.fromisoformat(rows[-1]["ts"])
    since = datetime.fromisoformat(args.since) if args.since else None
    if since is None and args.date:
        since = datetime.fromisoformat(f"{args.date}T00:00:00")
    if since is None:
        since = last.replace(hour=0, minute=0, second=0, microsecond=0)
    exclude = []
    if args.exclude_window:
        exclude.append((datetime.fromisoformat(args.exclude_window[0]),
                        datetime.fromisoformat(args.exclude_window[1])))

    kept = [r for r in rows if keep(r, since, exclude)]
    ws = datetime.fromisoformat(args.window_start) if args.window_start else since
    we = datetime.fromisoformat(args.window_end) if args.window_end else last
    thresholds = read_thresholds(Path(args.thresholds_from) if args.thresholds_from else None)
    summary = summarize(kept, thresholds, (ws, we))
    summary["journal"] = {"path": str(journal), "bad_lines": bad,
                          "events_total": len(rows), "events_in_scope": len(kept)}

    if args.out:
        md = render_markdown(summary)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"WROTE {args.out} ({len(md)} chars)")
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, default=str))
    else:
        print(render_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
