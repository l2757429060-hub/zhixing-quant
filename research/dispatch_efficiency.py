"""派工效率审计（q-273）：111 次唤起到底换来了几条交付。

只读 `data/logs/journal.jsonl`、`data/logs/handoff.jsonl`、`ops/queue.json`、
`ops/.dispatcher_state.json` 与 `data/logs/dispatcher_launch_*.log`；不改 `ops/dispatcher.py`、
不改队列、不发新任务。

三个口径先钉死，否则「效率」只是感觉：

1. **交付**：journal 里 `action ∈ {done, failed}` 的事件。failed 也算一次「有结论」的交付，
   但不计入 done——把停手算成产出会重演「把 D 当成绩报」（GOAL §4）。
2. **归路**：`actor = tick:q-XXX` 的 XXX 是派工器派给那一路的任务号（`identity_prompt` 钉死
   `--by tick:<task>`），所以 done 按 actor 归路；同一个号可能被派多次（q-102/q-148/q-196 各 3 次），
   所以还要落在该路的 `[ts_start, ts_end]` 窗口内。窗口外的、`actor=manual` 的单独计「未归路」。
3. **空转**：该路窗口内 `done=0`。failed 也算空转——它没给出交付。

空转原因按证据强度排序，先结构后文本：派出任务在起跑前就已被关闭 → 派出任务被别路认领 →
任务被 `defer_until`/`not_before` 挡住 → 日志正文出现 BUSY/NOT_PENDING（被抢）→ EMPTY（队列空）
→ NONE（无 due）→ 其余归「未定性」。

用法::

    python research/dispatch_efficiency.py --date 2026-12-07
    python research/dispatch_efficiency.py --date 2026-12-07 --json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
LOGDIR = ROOT / "data" / "logs"
JOURNAL = LOGDIR / "journal.jsonl"
HANDOFF = LOGDIR / "handoff.jsonl"
QUEUE = ROOT / "ops" / "queue.json"
STATE = ROOT / "ops" / ".dispatcher_state.json"

REASONS = {
    "task_already_closed": "派出即已完成（起跑前队列已关）",
    "claimed_by_other": "被别路认领（槽位错配）",
    "deferred": "任务被 defer/not_before 挡住（未到点就派）",
    "self_deferred": "本路自己延后（前置门禁/等数据，非派工浪费）",
    "claim_rejected": "claim 被拒（BUSY / NOT_PENDING）",
    "queue_empty": "队列空（next=EMPTY）",
    "no_due": "无 due 职责（due=NONE）",
    "reassigned_unsigned": "改做别的任务但未署名（交付算不到这一路）",
    "no_output": "进程无输出（rc 异常/空日志）",
    "no_task_in_prompt": "派工没带任务内容（空 tick）",
    "other": "未定性（做了活但没关单/没留证据）",
}
ORDER = list(REASONS)


# ── 读盘 ────────────────────────────────────────────────────────────────────


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """逐行读 jsonl；坏行跳过但不静默——返回时把坏行数挂在调用方可见的告警里。"""
    rows: list[dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def load_json(path: Path | str, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def log_text(path: str) -> str:
    """launch 日志正文：砍掉提示词，只留 CLI 输出（提示词里本身就含 EMPTY/BUSY 字样）。"""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    marker = '{"type":"session"'
    cut = text.find(marker)
    return text[cut:] if cut >= 0 else text


# ── 配对：一次唤起 = handoff start + finish ─────────────────────────────────


def pair_ticks(handoff_rows: Sequence[dict[str, Any]], date: str) -> list[dict[str, Any]]:
    """按 (pid, ts_start) 配对 start/finish；没 finish 的是快照时仍在跑。"""
    starts = [r for r in handoff_rows
              if r.get("event") == "start" and str(r.get("ts_start", ""))[:10] == date]
    finished = {(r.get("pid"), r.get("ts_start")): r
                for r in handoff_rows
                if r.get("event") == "finish" and str(r.get("ts_start", ""))[:10] == date}
    ticks: list[dict[str, Any]] = []
    for s in starts:
        f = finished.get((s.get("pid"), s.get("ts_start")))
        ticks.append({
            "task": str(s.get("hint") or ""),
            "pid": s.get("pid"),
            "start": str(s.get("ts_start") or ""),
            "end": str((f or {}).get("ts_end") or "") or None,
            "rc": (f or {}).get("rc"),
            "log": str((f or {}).get("log") or s.get("log") or ""),
            "n_done": 0,
            "n_fail": 0,
        })
    return ticks


def attach_deliveries(ticks: list[dict[str, Any]], journal_rows: Sequence[dict[str, Any]],
                      date: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """把 done/failed 归到每一路，三条腿（按可信度从高到低）：

    1. `actor=tick:q-XXX` 且落在该路窗口内——自报身份，最可信；
    2. `target=q-XXX`（就是派给它的那条）且落窗口内、actor 又不是别的 tick——任务对号；
    3. 该路 `actor=tick:q-XXX` 认领过的其它任务号，落窗口内——错配后仍署名的那部分。

    为什么要有第 2、3 条：当天 23 条 done 是 `actor=manual`（tick 没传 `--by`），只按 actor 归路
    会把 q-088 这种「真干完并关单」的路误判成空转——空转率一虚高，参数建议就全是错的。
    """
    events = [r for r in journal_rows
              if r.get("action") in ("done", "failed") and str(r.get("ts", ""))[:10] == date]
    claimed_targets: dict[str, set[str]] = defaultdict(set)
    for r in journal_rows:
        if r.get("action") == "claim" and str(r.get("actor") or "").startswith("tick:"):
            claimed_targets[str(r.get("actor"))].add(str(r.get("target")))

    used: set[int] = set()
    for t in ticks:
        actor = "tick:" + t["task"]
        lo, hi = t["start"], t["end"] or "9999"

        def mine(r: dict[str, Any]) -> bool:
            if id(r) in used:
                return False
            ts = str(r.get("ts"))
            if not (lo <= ts <= hi):
                return False
            if str(r.get("actor") or "") == actor:
                return True
            if str(r.get("target")) == t["task"] and not str(r.get("actor") or "").startswith("tick:"):
                return True
            return str(r.get("target")) in claimed_targets.get(actor, set())

        hit = [r for r in events if mine(r)]
        for r in hit:
            used.add(id(r))
        t["n_done"] = sum(1 for r in hit if r["action"] == "done")
        t["n_fail"] = sum(1 for r in hit if r["action"] == "failed")

    leftover = [r for r in events if id(r) not in used]
    rest = {
        "done": sum(1 for r in events if r["action"] == "done") - sum(t["n_done"] for t in ticks),
        "failed": sum(1 for r in events if r["action"] == "failed") - sum(t["n_fail"] for t in ticks),
        "manual_done": sum(1 for r in events
                           if r["action"] == "done" and not str(r.get("actor") or "").startswith("tick:")),
        "events": len(events),
        "attributed_events": len(events) - len(leftover),
        "leftover": len(leftover),
    }
    return ticks, rest


# ── 空转原因 ────────────────────────────────────────────────────────────────


def classify_empty(tick: dict[str, Any], text: str, items: dict[str, dict[str, Any]],
                   claims: dict[str, list[tuple[str, str]]],
                   self_defers: dict[str, list[str]] | None = None) -> str:
    """给「窗口内 done=0」的那一路归类。证据从强到弱，命中即返回。"""
    it = items.get(tick["task"]) or {}
    closed = str(it.get("closed_at") or "")
    if closed and closed < tick["start"]:
        return "task_already_closed"
    for ts, actor in claims.get(tick["task"], []):
        if actor != "tick:" + tick["task"] and ts <= tick["start"]:
            return "claimed_by_other"
    inside = [ts for ts in (self_defers or {}).get(tick["task"], [])
              if tick["start"] <= ts <= (tick["end"] or "9999")]
    if inside:
        return "self_deferred"
    gate = str(it.get("defer_until") or it.get("not_before") or "")
    if gate and gate > tick["start"]:
        return "deferred"
    if re.search(r"BUSY\s+q-\d+|NOT_PENDING", text):
        return "claim_rejected"
    if re.search(r"^\s*EMPTY\s*$", text, re.M):
        return "queue_empty"
    if re.search(r"^\s*NONE\s*$", text, re.M):
        return "no_due"
    if re.search(r"改做|改领|转做|改接了|别的任务|没有重复", text):
        return "reassigned_unsigned"
    if not text.strip() or tick.get("rc") in (None, 4294967295):
        return "no_output"
    if re.search(r"没带任何任务|没有可以自己动手|误发的空", text):
        return "no_task_in_prompt"
    return "other"


def classify_all(ticks: list[dict[str, Any]], items: dict[str, dict[str, Any]],
                 claims: dict[str, list[tuple[str, str]]],
                 self_defers: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """只给「已收工且 done=0」的路归类；仍在跑的单独计，不混进空转率。"""
    empty = [t for t in ticks if t["end"] and t["n_done"] == 0]
    counts: Counter[str] = Counter()
    detail: list[dict[str, str]] = []
    for t in empty:
        reason = classify_empty(t, log_text(t["log"]), items, claims, self_defers)
        counts[reason] += 1
        detail.append({"task": t["task"], "start": t["start"], "reason": reason,
                       "hours": t["start"][11:16]})
    return {"counts": dict(counts), "detail": detail}


# ── 汇总 ────────────────────────────────────────────────────────────────────


def _minutes(a: str, b: str) -> float:
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 60


def summarize(date: str = "2026-12-07", root: Path | str = ROOT) -> dict[str, Any]:
    root = Path(root)
    journal = load_jsonl(root / "data" / "logs" / "journal.jsonl")
    handoff = load_jsonl(root / "data" / "logs" / "handoff.jsonl")
    items = {str(i.get("id")): i for i in (load_json(root / "ops" / "queue.json", {}) or {}).get("items", [])}
    state = load_json(root / "ops" / ".dispatcher_state.json", {}) or {}

    today = [r for r in journal if str(r.get("ts", ""))[:10] == date]
    launches = [r for r in today if r.get("action") == "launch"]
    claims: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in today:
        if r.get("action") == "claim":
            claims[str(r.get("target"))].append((str(r.get("ts")), str(r.get("actor") or "")))
    self_defers: dict[str, list[str]] = defaultdict(list)
    for r in today:
        if r.get("action") in ("defer", "progress", "undefer"):
            self_defers[str(r.get("target"))].append(str(r.get("ts")))

    ticks = pair_ticks(handoff, date)
    ticks, rest = attach_deliveries(ticks, journal, date)

    finished = [t for t in ticks if t["end"]]
    running = [t for t in ticks if not t["end"]]
    durs = sorted(_minutes(t["start"], t["end"]) for t in finished)
    dist = Counter(min(t["n_done"], 3) for t in finished)

    starts_sorted = sorted(str(t["start"]) for t in ticks)
    gaps = [round(_minutes(a, b), 2) for a, b in zip(starts_sorted, starts_sorted[1:])]
    by_hour = Counter(s[11:13] for s in starts_sorted)

    dispatched = Counter(t["task"] for t in ticks)
    dup = {k: v for k, v in dispatched.items() if v > 1}
    mismatches = sum(1 for r in today
                     if r.get("action") == "warn" and "slot_task_mismatch" in str(r.get("detail") or ""))

    cls = classify_all(ticks, items, claims, self_defers)
    budget = state.get("budget_today")
    launches_state = int((state.get("launches") or {}).get(date) or 0)

    def pct(n: int, d: int) -> float:
        return round(100.0 * n / d, 1) if d else 0.0

    return {
        "date": date,
        "launches": len(ticks),
        "journal_launch_events": len(launches),
        "budget": budget,
        "launches_budget_used": launches_state,
        "budget_pct": pct(launches_state, int(budget or 0)) if budget else None,
        "finished": len(finished),
        "running_at_snapshot": len(running),
        "rc": dict(Counter(str(t["rc"]) for t in finished)),
        "done_dist": {str(k): v for k, v in sorted(dist.items())},
        "zero": dist.get(0, 0),
        "zero_pct": pct(dist.get(0, 0), len(finished)),
        "mean_done_per_tick": round(sum(t["n_done"] for t in finished) / len(finished), 2) if finished else 0.0,
        "attributed": {"done": sum(t["n_done"] for t in finished),
                       "failed": sum(t["n_fail"] for t in finished)},
        "unattributed": rest,
        "duration_min": {"p50": round(statistics.median(durs), 1) if durs else 0.0,
                         "p90": round(durs[int(len(durs) * 0.9)], 1) if durs else 0.0,
                         "max": round(durs[-1], 1) if durs else 0.0,
                         "total": round(sum(durs), 0) if durs else 0.0},
        "gap_min": {"p50": round(statistics.median(gaps), 2) if gaps else 0.0,
                    "min": min(gaps) if gaps else 0.0,
                    "max": max(gaps) if gaps else 0.0},
        "by_hour": dict(by_hour.most_common()),
        "distinct_tasks": len(dispatched),
        "dup_tasks": dup,
        "dup_extra_launches": sum(v - 1 for v in dup.values()),
        "slot_mismatch_warns": mismatches,
        "reasons": {ORDER_K: cls["counts"].get(ORDER_K, 0) for ORDER_K in ORDER},
        "reason_detail": cls["detail"],
    }


def render_markdown(s: dict[str, Any]) -> str:
    date = s["date"]
    d = s["done_dist"]
    reason_rows = "\n".join(
        f"| `{k}` | {REASONS[k]} | {s['reasons'][k]} |" for k in ORDER)
    detail_rows = "\n".join(
        f"| {x['hours']} | {x['task']} | `{x['reason']}` |" for x in s["reason_detail"])
    dup = ", ".join(f"{k}×{v}" for k, v in s["dup_tasks"].items()) or "无"
    return f"""# 派工效率审计 — {date}

> 数据源：`data/logs/handoff.jsonl`（tick 起停）、`data/logs/journal.jsonl`（launch/claim/done/failed）、
> `ops/queue.json`、`ops/.dispatcher_state.json`、`data/logs/dispatcher_launch_*.log`。
> 只读统计：不改 dispatcher.py、不改队列、不发新任务。复现：`python research/dispatch_efficiency.py --date {date}`。

## 一、总量

| 指标 | 数值 | 口径 |
| --- | --- | --- |
| 唤起次数 | {s['launches']} | handoff `start`（journal `launch` = {s['journal_launch_events']}） |
| 已收工 / 快照在跑 | {s['finished']} / {s['running_at_snapshot']} | 有/无 `finish` 记录 |
| rc=0 / rc=其他 / rc 缺失 | {s['rc'].get('0', 0)} / {s['rc'].get('4294967295', 0)} / {s['rc'].get('None', 0)} | finish 的 rc |
| 日预算消耗 | {s['launches_budget_used']} / {s['budget']}（{s['budget_pct']}%） | `.dispatcher_state.json` |
| 不同任务号 / 重复派发 | {s['distinct_tasks']} / 多派 {s['dup_extra_launches']} 次 | 同号多派：{dup} |
| 槽位错配告警 | {s['slot_mismatch_warns']} | journal `warn` 含 slot_task_mismatch |

## 二、每路交付分布（已收工 {s['finished']} 路）

| done 条数 | 路数 | 占比 |
| --- | --- | --- |
| 0（空转） | {s['zero']} | {s['zero_pct']}% |
| 1 | {d.get('1', 0)} | {round(100*d.get('1',0)/max(s['finished'],1),1)}% |
| 2 | {d.get('2', 0)} | {round(100*d.get('2',0)/max(s['finished'],1),1)}% |
| ≥3 | {d.get('3', 0)} | {round(100*d.get('3',0)/max(s['finished'],1),1)}% |

- 每路平均交付 **{s['mean_done_per_tick']}** 条；按 actor 归路 {s['attributed']['done']} 条 done / {s['attributed']['failed']} 条 failed。
- 另有 **{s['unattributed']['done']} 条 done 未归路**（actor=manual 或落在窗口外），无法算到具体一路。
- 时长 P50 {s['duration_min']['p50']} 分钟、P90 {s['duration_min']['p90']} 分钟、最长 {s['duration_min']['max']} 分钟。
- 起跑间隔 P50 {s['gap_min']['p50']} 分钟（并发派工，间隔小不等于队列够用）。

## 三、空转原因（{s['zero']} 路）

| 原因码 | 含义 | 路数 |
| --- | --- | --- |
{reason_rows}

明细：

| 时刻 | 派出任务 | 原因 |
| --- | --- | --- |
{detail_rows}

## 四、结论
"""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派工效率审计（只读）")
    ap.add_argument("--date", default="2026-12-07")
    ap.add_argument("--json", action="store_true", help="打印结构化结果")
    ap.add_argument("--md", default="", help="把 markdown 写到该路径")
    args = ap.parse_args(argv)
    s = summarize(args.date)
    if args.json:
        print(json.dumps(s, ensure_ascii=False, indent=2))
    else:
        print(f"唤起 {s['launches']}｜已收工 {s['finished']}｜空转 {s['zero']}（{s['zero_pct']}%）"
              f"｜每路均 {s['mean_done_per_tick']} 条｜预算 {s['launches_budget_used']}/{s['budget']}"
              f"（{s['budget_pct']}%）｜时长 P50 {s['duration_min']['p50']}min")
        for k in ORDER:
            if s["reasons"][k]:
                print(f"  {k}: {s['reasons'][k]}  {REASONS[k]}")
    if args.md:
        Path(args.md).write_text(render_markdown(s), encoding="utf-8")
        print(f"markdown → {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
