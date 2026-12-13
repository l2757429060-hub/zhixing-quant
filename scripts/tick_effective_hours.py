#!/usr/bin/env python
"""scripts/tick_effective_hours.py — 每路 tick 的有效工时台账（只读 journal）

为什么有这份脚本（q-492）
------------------------
`ops/agent_collab.md` 把「有效工时率」列成协作六指标之一，但落到 `ops/collab_health.py`
只剩一个全局比例（有 claim 的 tick 分钟 / 全部 tick 分钟）——它回答「今天有没有人领活」，
回答不了「每一路到底把 40 分钟花在哪」。8 路并行时，真正的问题是：
每一路的「认领→收口」里，有多少秒被等锁吃掉、有多少段被 reap 提前回收、有多少路根本没写 done。

口径（三段可测，其余一律不猜）
-----------------------------
窗口      = claim → done；没有 done 就到「首次 reap」或窗口末，并标记未收口。
           同一任务被再次 claim 时，上一段按「被重认领打断」收口。
等锁      = 该路 `gitlock_wait` 行 detail 里「等锁 N s」的累加。只在等 ≥30s 时才留痕，
           所以这是**下界**：短等待无痕，报告里必须写明。
reap 打断 = done 之前出现槽位回收：有效段算到 reap 那一刻，此后到 done 记为打断。
           同一任务的连续 reap 行（默认 120s 内）折叠成一个事件，原始行数另计。
有效工时  = 有效段 − 等锁；未收口（没有 done/fail）整段作废，记 0 并在备注里点名。
预算占比  = 有效工时 / 2400s（一轮 tick 40 分钟）。

不做的：不读 dispatcher.jsonl、不看队列状态、不改任何调度或队列文件。只读 journal，
输出表 + 可机读 JSON。

用法：
  python scripts/tick_effective_hours.py                       # 最近 3 小时
  python scripts/tick_effective_hours.py --hours 6 --end "2026-12-07 13:10"
  python scripts/tick_effective_hours.py --json
  python scripts/tick_effective_hours.py --path tmp/journal.jsonl --budget-min 40
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

BUDGET_SEC = 40 * 60          # 一轮 tick 的预算：40 分钟
DEFAULT_HOURS = 3.0
REAP_MERGE_SEC = 120          # 同一任务连续 reap 行折叠窗口
WAIT_RE = re.compile(r"等锁\s*(\d+(?:\.\d+)?)\s*s")
TASK_RE = re.compile(r"q-?(\d+)")            # 老代码写过 q437（没横线），归一成 q-437
ACTOR_TASK_RE = re.compile(r"tick:q-?(\d+)")

CLAIM = "claim"
CLOSE_ACTIONS = {"done"}
FAIL_ACTIONS = {"fail", "failed"}
BREAK_ACTIONS = {"reap"}
WAIT_ACTIONS = {"gitlock_wait"}
NOISE_ACTIONS = {"warn", "error"}
IDLE_ACTIONS = {"claim_refused", "hold"}   # 想拿活被拒 / 派工器轮空


def parse_ts(text: Any) -> datetime | None:
    """journal 的 ts 是本地无时区秒级 ISO；也容忍毫秒/带时区（统一转本地 naive）。"""
    if not text:
        return None
    s = str(text).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def task_of(row: dict[str, Any]) -> str:
    """任务号归一：优先 task 字段；老代码只写 actor=tick（不带任务号）时从 actor 里捞。"""
    t = str(row.get("task") or "").strip()
    m = TASK_RE.fullmatch(t)
    if m:
        return f"q-{m.group(1)}"
    am = ACTOR_TASK_RE.fullmatch(str(row.get("actor") or "").strip())
    return f"q-{am.group(1)}" if am else ""


def read_journal(path: Path) -> tuple[list[dict[str, Any]], int]:
    """只读；坏行计入返回值，不抛异常（journal 是多路并发追加的，坏行不该让台账整份失败）。"""
    rows: list[dict[str, Any]] = []
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def build_sessions(rows: Sequence[dict[str, Any]], lo: datetime,
                   hi: datetime) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按 claim 切段，把同一任务的后续事件接到当前段上。"""
    # 先建 task -> launch 时间表（launch 可能在窗口外几分钟，claim 延迟仍要算）
    launches: dict[str, list[datetime]] = defaultdict(list)
    events: list[tuple[datetime, dict[str, Any]]] = []
    for row in rows:
        ts = parse_ts(row.get("ts"))
        if ts is None:
            continue
        events.append((ts, row))
        if row.get("action") == "launch":
            t = task_of(row)
            if t:
                launches[t].append(ts)
    events.sort(key=lambda e: (e[0],))

    def launch_before(task: str, t: datetime) -> datetime | None:
        cands = [x for x in launches.get(task, []) if x <= t]
        return max(cands) if cands else None

    sessions: list[dict[str, Any]] = []
    active: dict[str, dict[str, Any]] = {}
    unattributed_wait = 0.0
    unattributed_wait_rows = 0
    unattributed_events = 0
    unattributed_claims = 0

    for ts, row in events:
        task = task_of(row)
        if not task:
            if row.get("action") in WAIT_ACTIONS:
                m = WAIT_RE.search(str(row.get("detail") or ""))
                if m:
                    unattributed_wait += float(m.group(1))
                    unattributed_wait_rows += 1
            if row.get("action") == CLAIM:
                ts = parse_ts(row.get("ts"))
                if ts is not None and lo <= ts <= hi:
                    unattributed_claims += 1
            unattributed_events += 1
            continue
        act = str(row.get("action") or "")
        cur = active.get(task)

        if act == CLAIM:
            if not (lo <= ts <= hi):
                continue
            if cur is not None and not cur["closed_by"]:
                # 同一任务被再认领：上一段没写 done，按「被重认领打断」收口
                cur["closed_by"] = "reclaim"
                cur["t_end"] = ts
            t_launch = launch_before(task, ts)
            cur = {
                "task": task,
                "actor": str(row.get("actor") or ""),
                "t_launch": t_launch,
                "t_claim": ts,
                "t_done": None,
                "t_reap_first": None,
                "t_reap_last": None,
                "closed_by": "",
                "lock_wait": 0.0,
                "wait_rows": 0,
                "reap_rows": 0,
                "reap_events": 0,
                "_last_reap": None,
                "raw_rows": 0,
                "warn": 0,
                "noise_rows": 0,
                "idle": Counter(),
                "last_ts": ts,
                "last_action": CLAIM,
                "detail": str(row.get("detail") or ""),
            }
            sessions.append(cur)
            active[task] = cur
            cur["raw_rows"] += 1
            continue

        if cur is None or ts < cur["t_claim"]:
            continue
        if act == "launch":
            continue          # launch 是派工器事件，只用于 claim 延迟，不算该路的「活动」
        cur["raw_rows"] += 1
        cur["last_ts"] = ts
        cur["last_action"] = act

        if act in WAIT_ACTIONS:
            m = WAIT_RE.search(str(row.get("detail") or ""))
            if m:
                cur["lock_wait"] += float(m.group(1))
                cur["wait_rows"] += 1
            continue

        if act in BREAK_ACTIONS:
            cur["reap_rows"] += 1
            if cur["t_reap_first"] is None:
                cur["t_reap_first"] = ts
            cur["t_reap_last"] = ts
            last = cur["_last_reap"]
            if last is None or (ts - last).total_seconds() > REAP_MERGE_SEC:
                cur["reap_events"] += 1
            cur["_last_reap"] = ts
            continue

        if act in NOISE_ACTIONS:
            cur["noise_rows"] += 1
            if act == "warn":
                cur["warn"] += 1
            continue

        if act in IDLE_ACTIONS:
            cur["idle"][act] += 1
            continue

        if act in CLOSE_ACTIONS or act in FAIL_ACTIONS:
            if not cur["closed_by"]:
                cur["closed_by"] = "fail" if act in FAIL_ACTIONS else "done"
                cur["t_done"] = ts
                active.pop(task, None)
            continue

    for s in sessions:
        s.pop("_last_reap", None)
        if not s["closed_by"]:
            # 未收口：窗口末 = 该路最后一条可观测活动（不是窗口终点，免得把后续空白算成工时）
            s["closed_by"] = "reap" if s["last_action"] == "reap" else "truncated"
            s["t_end"] = s["last_ts"] or s["t_claim"]
            if s["closed_by"] == "truncated" and (hi - s["t_end"]).total_seconds() <= 90:
                s["closed_by"] = "running"   # 仍在跑，窗口把它截断了：不是它没写收口
        else:
            s["t_end"] = s["t_done"] if s["closed_by"] in ("done", "fail") else s["t_end"]

    meta = {
        "unattributed_wait_s": round(unattributed_wait, 1),
        "unattributed_wait_rows": unattributed_wait_rows,
        "unattributed_events": unattributed_events,
        "unattributed_claims": unattributed_claims,
    }
    return sessions, meta


def score_session(s: dict[str, Any], budget: float = BUDGET_SEC) -> dict[str, Any]:
    """把窗口拆成「等锁 / reap 打断 / 有效」三段，未收口整段作废。

    reap 行的语义必须先钉死：dispatcher 的「槽位回收」是**日志事件**，不是时长。
    2026-12-07 实测同一任务每秒一行的 reap 洪泛（q-449 306 行贯穿全程，任务最后正常 done），
    把「首个 reap 到 done」当打断会把 28 分钟活干成 5 秒。所以只有「最后一条记录就是 reap、
    之后再没有任何活动」才算真被回收打断；中途被回收却还继续干活的，记 `misreaped`（缺陷，不扣工时）。
    """
    t_claim = s["t_claim"]
    t_end = s["t_end"]
    closed = s["closed_by"] in ("done", "fail")
    running = s["closed_by"] == "running"
    window = max(0.0, (t_end - t_claim).total_seconds())
    break_s = window if (not closed and s["closed_by"] == "reap") else 0.0
    effective = 0.0 if not closed else max(0.0, window - s["lock_wait"])
    ratio = effective / budget if budget > 0 else 0.0
    # 有效占比 = 有效 / 窗口。预算占比低未必是浪费（5 分钟做完也是 12%），
    # 真正读损耗要用这个分母，否则「干得快」会被当成「不干活」。
    efficiency = (effective / window) if (window > 0 and not running) else None
    claim_lag = ((t_claim - s["t_launch"]).total_seconds()
                 if s["t_launch"] is not None else None)
    noise = (s["noise_rows"] + s["reap_rows"]) / s["raw_rows"] if s["raw_rows"] else 0.0
    misreaped = bool(closed and s["t_reap_last"] is not None and s["t_reap_last"] < t_end)
    reasons = []
    if not closed:
        if running:
            reasons.append(f"仍在跑（窗口截断，最后活动 {s['last_ts']:%H:%M:%S} {s['last_action']}）")
        elif s["closed_by"] == "reap":
            reasons.append("未收口（最后一条就是 reap，被提前回收）")
        elif window <= 0:
            reasons.append("未收口（领活后没有任何后续记录）")
        else:
            reasons.append(f"未收口（窗口内没有 done，末条 {s['last_ts']:%H:%M:%S} {s['last_action']}）")
    if s["lock_wait"] >= 30 and window > 0 and s["lock_wait"] / window >= 0.2:
        reasons.append(f"等锁吃掉 {s['lock_wait']:.0f}s（占窗口 {s['lock_wait'] / window:.0%}）")
    if s["closed_by"] == "reclaim":
        reasons.append("同一任务被二次认领，上一段没写 done")
    if misreaped:
        reasons.append(f"回收后仍活着（reap {s['reap_rows']} 行/{s['reap_events']} 次）")
    if closed and window > budget:
        reasons.append(f"窗口 {window:.0f}s 超 40 分钟预算")
    if s["idle"]:
        reasons.append("空转信号 " + "/".join(f"{k}={v}" for k, v in sorted(s["idle"].items())))
    if s["raw_rows"] <= 2 and closed:
        reasons.append(f"全程只有 {s['raw_rows']} 条记录")
    out = dict(s)
    out.update({
        "closed": closed,
        "misreaped": misreaped,
        "window_s": round(window, 1),
        "break_s": round(break_s, 1),
        "effective_s": round(effective, 1),
        "budget_ratio": round(ratio, 4),
        "claim_lag_s": None if claim_lag is None else round(claim_lag, 1),
        "efficiency": None if efficiency is None else round(efficiency, 4),
        "noise_share": round(noise, 4),
        "reasons": reasons,
    })
    return out


def summarize(scored: Sequence[dict[str, Any]], budget: float = BUDGET_SEC,
              meta: dict[str, Any] | None = None) -> dict[str, Any]:
    lanes = len(scored)
    closed = [s for s in scored if s["closed"]]
    total_window = sum(s["window_s"] for s in scored)
    total_eff = sum(s["effective_s"] for s in scored)
    total_wait = sum(s["lock_wait"] for s in scored)
    total_break = sum(s["break_s"] for s in scored)
    worst = sorted([s for s in scored if s["efficiency"] is not None],
                   key=lambda s: (s["efficiency"], -s["window_s"]))[:2]
    unknown = [s for s in scored if s["efficiency"] is None]
    misreaped = [s for s in scored if s["misreaped"]]
    return {
        "lanes": lanes,
        "closed_lanes": len(closed),
        "close_rate": round(len(closed) / lanes, 4) if lanes else 0.0,
        "window_s_total": round(total_window, 1),
        "effective_s_total": round(total_eff, 1),
        "lock_wait_s_total": round(total_wait, 1),
        "break_s_total": round(total_break, 1),
        "misreaped_lanes": len(misreaped),
        "reap_rows_total": sum(s["reap_rows"] for s in scored),
        "reap_events_total": sum(s["reap_events"] for s in scored),
        "avg_budget_ratio": round(total_eff / (budget * lanes), 4) if lanes and budget else 0.0,
        "avg_budget_ratio_closed": (round(sum(s["effective_s"] for s in closed) / (budget * len(closed)), 4)
                                   if closed and budget else None),
        "unattributed": meta or {},
        "unknown_lanes": len(unknown),
        "running_lanes": sum(1 for s in scored if s["closed_by"] == "running"),
        "worst": [{"task": s["task"], "actor": s["actor"], "budget_ratio": s["budget_ratio"],
                   "efficiency": s["efficiency"], "closed_by": s["closed_by"],
                   "window_s": s["window_s"], "effective_s": s["effective_s"],
                   "lock_wait_s": round(s["lock_wait"], 1), "reasons": s["reasons"]} for s in worst],
    }


def fmt_table(scored: Sequence[dict[str, Any]]) -> str:
    head = ("| 任务 | 路（actor） | 派工→认领 | 认领→收口 | 等锁 | 打断 | 有效工时 | 有效占比 | 40min 预算占比 | 收口 | 备注 |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for s in sorted(scored, key=lambda x: x["t_claim"]):
        lag = "—" if s["claim_lag_s"] is None else f"{s['claim_lag_s']:.0f}s"
        close = {"done": "done", "fail": "fail", "reap": "reap(未收口)",
                 "truncated": "无收口", "reclaim": "被重认领", "running": "进行中"}.get(
                     s["closed_by"], s["closed_by"])
        note = "；".join(s["reasons"]) or "—"
        eff_txt = "unknown" if s["efficiency"] is None else f"{s['efficiency']:.0%}"
        lines.append(f"| {s['task']} | {s['actor']} | {lag} | {s['window_s']:.0f}s | "
                     f"{s['lock_wait']:.0f}s | {s['break_s']:.0f}s | {s['effective_s']:.0f}s | "
                     f"{eff_txt} | {s['budget_ratio']:.0%} | {close} | {note} |")
    return "\n".join(lines)


def run(path: Path, hours: float, end: datetime, budget_min: float,
        as_json: bool) -> tuple[int, dict[str, Any]]:
    rows, bad = read_journal(path)
    hi = end
    lo = hi - timedelta(hours=hours)
    sessions, meta = build_sessions(rows, lo, hi)
    budget = budget_min * 60.0
    scored = [score_session(s, budget) for s in sessions]
    summary = summarize(scored, budget, meta)
    summary.update({"window": [lo.isoformat(timespec="seconds"), hi.isoformat(timespec="seconds")],
                    "bad_lines": bad, "journal_rows": len(rows), "budget_min": budget_min})
    result = {"summary": summary, "lanes": scored}
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"# tick 有效工时台账 {lo:%Y-%m-%d %H:%M} → {hi:%H:%M}"
              f"（journal {len(rows)} 行，坏行 {bad}）")
        print()
        print(fmt_table(scored))
        print()
        print(f"- 段数 {summary['lanes']}，收口 {summary['closed_lanes']}"
              f"（{summary['close_rate']:.0%}）")
        print(f"- 窗口合计 {summary['window_s_total'] / 60:.1f} 分钟，"
              f"等锁 {summary['lock_wait_s_total']:.0f}s，打断 {summary['break_s_total']:.0f}s，"
              f"有效 {summary['effective_s_total'] / 60:.1f} 分钟")
        closed_ratio = summary["avg_budget_ratio_closed"]
        closed_txt = "无收口段" if closed_ratio is None else f"{closed_ratio:.1%}"
        print(f"- 平均预算利用率 {summary['avg_budget_ratio']:.1%}（仅收口段 {closed_txt}）")
        print(f"- 收口前被误回收（reap 后仍在干活）{summary['misreaped_lanes']} 段；"
              f"reap 原始行 {summary['reap_rows_total']}，按 120s 折叠后 {summary['reap_events_total']} 次；"
              f"领活后没有后续记录的段 {summary['unknown_lanes']} 个（记 unknown，不补 0）")
        if meta["unattributed_wait_s"]:
            print(f"- 等锁有 {meta['unattributed_wait_s']:.0f}s（{meta['unattributed_wait_rows']} 行）"
                  f"没有任务号，未计入任何一路——这是台账下界的一部分")
        if meta.get("unattributed_claims"):
            print(f"- 另有 {meta['unattributed_claims']} 条 claim 没有任务号（actor=tick、task 为空），"
                  f"这段工时没进上表")
        print("- 有效占比最低 2 段（有效工时 / 认领到收口）：")
        for w in summary["worst"]:
            eff = "unknown" if w["efficiency"] is None else f"{w['efficiency']:.0%}"
            print(f"  - {w['task']}（{w['actor']}）{eff}"
                  f"（有效 {w['effective_s']:.0f}s / 窗口 {w['window_s']:.0f}s，"
                  f"预算占比 {w['budget_ratio']:.0%}）｜{'；'.join(w['reasons']) or '—'}")
    return (0 if scored else 2), result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="每路 tick 有效工时台账（只读 journal）")
    ap.add_argument("--path", default=str(DEFAULT_JOURNAL), help="journal 路径")
    ap.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="回看小时数（默认 3）")
    ap.add_argument("--end", default="", help="窗口终点（默认现在），如 2026-12-07T13:10")
    ap.add_argument("--budget-min", type=float, default=40.0, help="单路预算分钟（默认 40）")
    ap.add_argument("--json", action="store_true", help="输出可机读 JSON")
    args = ap.parse_args(argv)

    end = parse_ts(args.end) if args.end else datetime.now()
    if end is None:
        print(f"BAD --end: {args.end!r}")
        return 2
    path = Path(args.path)
    if not path.exists():
        print(f"MISSING journal: {path}")
        return 2
    if args.hours <= 0:
        print("BAD --hours: must be > 0")
        return 2
    rc, _ = run(path, args.hours, end, args.budget_min, args.json)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
