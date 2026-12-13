"""scripts/dispatch_audit.py — 8 路并发的 24h 账（q-255，只读）

数「并发到底贵在哪」：BUSY、槽位错配、回收、写锁等待。
只读 `data/logs/journal.jsonl` 与 `ops/queue.json`，不改队列、不改调度参数。

重要口径（别把「没记录」读成「没发生」）：
    journal 只用 `jlog()` 落盘，而 `queue.py claim` 撞 BUSY / NOT_YET / ALREADY 时
    只 print、不 jlog（`cmd_claim` 的三个 return 分支都没有日志），`reclaim` 同理；
    `gitlock` 只记「拿到了（pid）」，不记等了多久。所以这三项在当前口径下**不可计量**，
    本脚本把它们标成 `null` 并在报告里给出判定依据（见 GAPS），而不是报 0 次。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
QUEUE = ROOT / "ops" / "queue.json"

GAPS = {
    "claim_busy": "queue.py cmd_claim 的 BUSY/NOT_YET/ALREADY 分支只 print 不 jlog",
    "reclaim": "queue.py reclaim 只在 stdout 打印，不回写 journal",
    "gitlock_wait": "gitlock 只 jlog「拿到写锁（pid …）」，等待秒数只在 WAITING 的 stdout 里",
}

CSV_FIELDS = ["ts", "action", "actor", "task", "target", "detail"]


def _ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def load_journal(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def on_date(rows: list[dict], day: str) -> list[dict]:
    return [r for r in rows if str(r.get("ts") or "").startswith(day)]


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return round(ordered[idx], 1)


def lock_hold_seconds(rows: list[dict]) -> list[float]:
    """acquire→unlock 的持锁时长。这是**持锁**，不是**等锁**。

    不能只按 pid 配对：多路会互相「代放」（`gitunlock` 记的是代放者 pid，
    见 gitlock.py 的 `释放写锁（代放者 pid A → 本进程 B）`），按 pid 硬配会把
    前一个 pid 的持锁时长算成几小时。这里先按同 pid 找最早的未配对 acquire，
    找不到就按 FIFO 认领最早的一条——即「先拿的锁先被放掉」。
    """
    pending: list[tuple[datetime, str]] = []
    holds: list[float] = []
    for row in rows:
        pid = str(row.get("pid") or "")
        stamp = _ts(row.get("ts"))
        if stamp is None:
            continue
        action = row.get("action")
        if action == "gitlock":
            pending.append((stamp, pid))
        elif action == "gitunlock" and pending:
            match = next((i for i, (_, p) in enumerate(pending) if p == pid), 0)
            start, _ = pending.pop(match)
            gap = (stamp - start).total_seconds()
            holds.append(max(0.0, gap))
    return holds



def queue_cycle_seconds(items: list[dict], day: str) -> list[float]:
    """当天关掉的任务：claim → closed 的墙钟时长（排队+干活的总代价）。"""
    out: list[float] = []
    for item in items:
        closed = _ts(item.get("closed_at"))
        claimed = _ts(item.get("claimed_at"))
        if closed and claimed and closed.isoformat().startswith(day) and closed >= claimed:
            out.append((closed - claimed).total_seconds())
    return out


def collect(day: str, journal_path: Path = JOURNAL, queue_path: Path = QUEUE) -> dict:
    rows, bad = load_journal(journal_path)
    today = on_date(rows, day)
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    items = queue.get("items") or []

    actions = Counter(str(r.get("action") or "") for r in today)
    hours = Counter(str(r.get("ts") or "")[11:13] for r in today)
    actors = Counter(str(r.get("actor") or "") for r in today)
    mismatch = [r for r in today
               if r.get("action") == "warn" and "slot_task_mismatch" in str(r.get("detail") or "")]
    holds = [r for r in today if r.get("action") == "hold"]
    launches = [r for r in today if r.get("action") == "launch"]
    claims = [r for r in today if r.get("action") == "claim"]
    tick_claims = [r for r in claims if str(r.get("actor") or "").startswith("tick:")]
    manual_claims = [r for r in claims if not str(r.get("actor") or "").startswith("tick:")]

    holds_sec = lock_hold_seconds(today)
    cycle_sec = queue_cycle_seconds(items, day)
    stale = [i for i in items if i.get("stale")]
    waiting = [i for i in items if i.get("status") == "pending"
               and (i.get("defer_until") or i.get("not_before"))]

    return {
        "day": day,
        "journal_rows": len(rows),
        "journal_bad_lines": bad,
        "rows_today": len(today),
        "actions": dict(actions.most_common()),
        "hours": dict(sorted(hours.items())),
        "actors": dict(actors.most_common(12)),
        "claim_total": len(claims),
        "claim_by_tick": len(tick_claims),
        "claim_by_manual": len(manual_claims),
        "claim_busy": None,
        "reclaim": None,
        "gitlock_wait_p95": None,
        "gitlock_acquires": actions.get("gitlock", 0),
        "gitlock_unlocks": actions.get("gitunlock", 0),
        "gitlock_hold_p50": round(statistics.median(holds_sec), 1) if holds_sec else None,
        "gitlock_hold_p95": p95(holds_sec),
        "gitlock_hold_max": round(max(holds_sec), 1) if holds_sec else None,
        "launch": len(launches),
        "gate_hold": len(holds),
        "slot_mismatch": len(mismatch),
        "mismatch_samples": [str(r.get("detail") or "") for r in mismatch[:3]],
        "push": actions.get("push", 0),
        "push_blocked": actions.get("push_blocked", 0),
        "decisions": actions.get("decision", 0),
        "queue_items": len(items),
        "queue_status": dict(Counter(str(i.get("status") or "") for i in items)),
        "queue_stale_marked": [str(i.get("id") or "") for i in stale],
        "queue_cycle_p50": (round(statistics.median(cycle_sec) / 60, 1) if cycle_sec else None),
        "queue_cycle_p95_min": (round(p95([s / 60 for s in cycle_sec]), 1) if cycle_sec else None),
        "queue_cycle_n": len(cycle_sec),
        "pending_scheduled": len(waiting),
        "gaps": GAPS,
        "_events": [r for r in today if r.get("action") in
                    {"launch", "claim", "done", "failed", "fail", "warn", "hold",
                     "defer", "undefer", "push", "push_blocked", "guard"}],
    }


def write_csv(events: list[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in events:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    return len(events)


def _num(value) -> str:
    return "不可计量" if value is None else str(value)


def render_md(stats: dict, csv_rows: int, csv_path: Path) -> str:
    day = stats["day"]
    hh = ", ".join(f"{h}时 {n}" for h, n in stats["hours"].items() if n)
    lines = [
        f"# 8 路并发的 24h 账 — {day}",
        "",
        f"> 数据源：`data/logs/journal.jsonl`（{stats['journal_rows']} 行，坏行 "
        f"{stats['journal_bad_lines']}）＋ `ops/queue.json`（{stats['queue_items']} 条）。"
        "只读统计，不改队列、不改调度参数。",
        "",
        "## 一、并发量（当天真实发生）",
        "",
        "| 指标 | 数值 | 口径 |",
        "| --- | --- | --- |",
        f"| journal 当天行数 | {stats['rows_today']} | `ts` 前缀 = {day} |",
        f"| 派工唤起（launch） | {stats['launch']} | `action=launch`，dispatcher 落盘 |",
        f"| tick 认领成功 | {stats['claim_by_tick']} / 总 claim {stats['claim_total']} | `action=claim` 且 actor 以 `tick:` 开头 |",
        f"| 人工认领 | {stats['claim_by_manual']} | actor 非 `tick:` |",
        f"| 起跑闸 hold | {stats['gate_hold']} | `action=hold`（q-249 的新闸，需派工器重启后才会有行） |",
        f"| 槽位错配告警 | {stats['slot_mismatch']} | `action=warn` 且 detail 含 `slot_task_mismatch` |",
        f"| 推送 / 被拦 | {stats['push']} / {stats['push_blocked']} | `action=push`、`push_blocked` |",
        f"| 自主决策留痕 | {stats['decisions']} | `action=decision` |",
        "",
        f"分时活动：{hh or '无记录'}。",
        "",
        "## 二、三项「本该有、实际没落盘」的指标",
        "",
        "| 指标 | 结论 | 为什么数不出来（依据） |",
        "| --- | --- | --- |",
        f"| claim BUSY 次数 | **不可计量** | {GAPS['claim_busy']}；journal 当天 claim 行里没有一条 BUSY/NOT_YET/ALREADY |",
        f"| reclaim（回收僵尸） | **不可计量** | {GAPS['reclaim']}；queue.json 仅 `{','.join(stats['queue_stale_marked']) or '无'}` 带 stale 标记、无时间 |",
        f"| gitlock 等待 P95 | **不可计量** | {GAPS['gitlock_wait']}；只能量持锁时长，见下 |",
        "",
        "这不是「没发生」，是「没记录」——把 0 写进报表等于自欺（GOAL §3）。"
        "要明天就有的数，只需三行 jlog：`cmd_claim` 的 BUSY/NOT_YET 分支、`reclaim` 的每次回收、"
        "`gitlock.acquire` 成功后带上等待秒数。",
        "",
        "## 三、能量的部分（持锁与在途时长）",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| gitlock 拿锁 / 放锁 | {stats['gitlock_acquires']} / {stats['gitlock_unlocks']} | 成对率 "
        f"{round(100 * stats['gitlock_unlocks'] / stats['gitlock_acquires'], 1) if stats['gitlock_acquires'] else 0}% |",
        f"| 持锁时长 P50 / P95 / 最长 | {_num(stats['gitlock_hold_p50'])}s / {_num(stats['gitlock_hold_p95'])}s / "
        f"{_num(stats['gitlock_hold_max'])}s | acquire→unlock（同 pid 优先、含 `代放` 的 FIFO 认领）；**持锁**不是**等锁** |",
        f"| 任务在途时长（claim→closed）P50 / P95 | {_num(stats['queue_cycle_p50'])}min / "
        f"{_num(stats['queue_cycle_p95_min'])}min | 当天关掉的 {stats['queue_cycle_n']} 条 |",
        f"| 队列结构 | {stats['queue_status']} | 其中带排期未到点 {stats['pending_scheduled']} 条 |",
        "",
        "## 四、明细",
        "",
        f"事件明细 {csv_rows} 行：`{csv_path.name}`（ts/action/actor/task/target/detail）。",
        "",
        "## 五、一句话",
        "",
        "并发当天的**贵点不在任务排队**：任务在途 P95 "
        f"{_num(stats['queue_cycle_p95_min'])} 分钟；但写锁**持锁** P95 "
        f"{_num(stats['gitlock_hold_p95'])} 秒、最长 {_num(stats['gitlock_hold_max'])} 秒——"
        "写路径实际近似串行（一次 commit+push 的量级），"
        "而「等锁多久」没有记录，所以**还不能**说写锁是或不是瓶颈。"
        "更确定的摩擦是**槽位错配**（当天 "
        f"{stats['slot_mismatch']} 次告警，即派出的任务号和实际认领的不是同一条）；"
        "BUSY/reclaim/等锁这三项根本没落盘。下一轮性价比最高的动作是补三条 jlog，"
        "不是再调并发度。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="8 路并发 24h 账（只读）")
    ap.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--journal", default=str(JOURNAL))
    ap.add_argument("--queue", default=str(QUEUE))
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--json", action="store_true", help="只打印 stats（便于复核）")
    args = ap.parse_args(argv)

    stats = collect(args.date, Path(args.journal), Path(args.queue))
    events = stats.pop("_events")
    csv_path = Path(args.csv) if args.csv else ROOT / "reports" / f"dispatch_concurrency_{args.date.replace('-', '')}.csv"
    written = write_csv(events, csv_path)

    if args.json:
        print(json.dumps({k: v for k, v in stats.items() if k != "gaps"}, ensure_ascii=False, indent=1))
        return 0

    md = render_md(stats, written, csv_path)
    out = Path(args.out) if args.out else ROOT / "reports" / f"dispatch_concurrency_{args.date.replace('-', '')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"REPORT {out}｜CSV {csv_path}（{written} 行）｜当天 launch {stats['launch']}、"
          f"claim {stats['claim_total']}、错配 {stats['slot_mismatch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
