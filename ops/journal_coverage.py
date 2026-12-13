"""留痕覆盖率审计（q-344）：claim 有没有配上 done/fail，缺口在哪、是谁留下的。

为什么需要它：并发 8 路之后，`ops/queue.py` 的 status 只说明「现在」，说明不了「过程」。
一条任务被 A 认领、B 顺手关掉，队列上看是 done，`journal.jsonl` 里却是一个
claim 永不开、另一个 done 没有 claim——两边都"正常"，合起来才是缺口。
本脚本只读两份落盘件，不跑 pytest、不改任何写入路径：

- `data/logs/journal.jsonl`：机器日志（claim/done/fail 三类事件）
- `ops/queue.json`：队列当前状态（用来区分「在跑」与「真的漏了」）

三个口径（写死在 `audit()` 里，报告与单测共用）：

1. **配对**：同一 task 的 claim 之后出现 done/fail 即收口；重复 claim 记一次重复。
2. **未收口**按队列状态分两类：队列仍是 `in_progress` 的算「在跑」（不判缺口）；
   队列里没有/已 pending/done 而 journal 没收口的，算「缺口」，`rc=1`。
   之所以不把在跑的一律判红：8 路并行时任何时刻都有几条 claim 还没收口，
   一律判红等于每天恒红，红就成了装饰。
3. **task/target 错位**：journal 里 `target` 是队列号、`task` 是写日志那一路的任务号，
   两者不一致说明「这一路关了别人的任务」（2026-12-07 实测 q-316 关 q-335）。
用法：
    python ops/journal_coverage.py                      # 今天，写 reports/journal_coverage_2026.md
    python ops/journal_coverage.py --date 2026-12-06    # 指定日期
    python ops/journal_coverage.py --json               # 只为程序读
    python ops/journal_coverage.py --no-report          # 不写报告
退出码：0 = 无缺口；1 = 有未收口缺口（或队列已关但 journal 无收口）；2 = 读不到 journal。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import date as Date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JOURNAL_PATH = REPO_ROOT / "data" / "logs" / "journal.jsonl"
QUEUE_PATH = REPO_ROOT / "ops" / "queue.json"
REPORT_PATH = REPO_ROOT / "reports" / "journal_coverage_2026.md"

ACTIONS = ("claim", "done", "fail")
CLOSERS = ("done", "fail")
# queue.py 现在的落盘口径里同时存在 done / task_done、fail / failed 两套写法，
# 不归一化就会把 3 条失败事件算成「done 无 claim」。
ACTION_ALIASES = {"task_done": "done", "failed": "fail"}
# 「把认领放回去」的动作：defer/hold/release 说明这条被主动让出，不算留痕缺口，
# 但也不能算收口（任务没做完），所以单独计数。
RELEASE_ACTIONS = ("defer", "hold", "release")
_QID = re.compile(r"^q-\d+$")


def _read_jsonl(path: Path) -> tuple[list[dict], int]:
    """读 journal：坏行只计数不抛。并发追加实测把一行劈成两半（第 2147 行只剩尾部），
    审计的目标是「留痕缺了多少」，不是「文件完不完美」，所以坏行单独报。"""
    events: list[dict] = []
    bad = 0
    if not path.is_file():
        return events, bad
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            events.append(row)
        else:
            bad += 1
    return events, bad


def _read_queue(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    return [it for it in items or [] if isinstance(it, dict)]


def _task_id(row: dict) -> str:
    """队列号以 target 为准（queue.py 写 claim/done/fail 时 target 才是被操作的那条），
    老行没有 target 才退回 task。"""
    for key in ("target", "task"):
        value = row.get(key)
        if isinstance(value, str) and _QID.match(value.strip()):
            return value.strip()
    return ""


def _day(row: dict) -> str:
    ts = str(row.get("ts") or "")
    return ts[:10]


def audit(events: list[dict], *, queue_items: list[dict] | None = None,
          day: str | None = None, bad_lines: int = 0) -> dict:
    """按 task 号配对 claim→done/fail，出三张清单 + 每 actor 计数 + 配对率。

    配对跑**全历史**，报数只报当天的：跨零点的 claim（12-06 认领、12-07 收口）
    如果只在当天里配对，就会被算成「done 无 claim」，那是口径造成的假缺口。
    """
    items = {it.get("id"): it for it in (queue_items or []) if it.get("id")}
    all_events = [e for e in events
                  if str(e.get("action")) in ACTIONS
                  or str(e.get("action")) in ACTION_ALIASES
                  or str(e.get("action")) in RELEASE_ACTIONS]

    def norm(e: dict) -> str:
        action = str(e.get("action"))
        return ACTION_ALIASES.get(action, action)

    in_day = [e for e in all_events
              if norm(e) in ACTIONS and (day is None or _day(e) == day)]

    actors: dict[str, dict[str, int]] = defaultdict(
        lambda: {"claim": 0, "done": 0, "fail": 0})
    for e in in_day:
        if norm(e) in ACTIONS:
            actors[str(e.get("actor") or "?")][norm(e)] += 1

    open_claims: dict[str, dict] = {}
    claim_closed: dict[int, bool] = {}
    duplicates: list[dict] = []
    orphan_closes: list[dict] = []
    mismatches: list[dict] = []
    released = 0

    for e in all_events:
        action = norm(e)
        actor = str(e.get("actor") or "?")
        tid = _task_id(e)
        if not tid:
            continue
        lane = e.get("task")
        if (isinstance(lane, str) and _QID.match(lane.strip())
                and lane.strip() != tid and (day is None or _day(e) == day)):
            mismatches.append({"ts": e.get("ts"), "actor": actor, "lane": lane.strip(),
                               "target": tid, "action": action})
        if action == "claim":
            claim_closed[id(e)] = False
            if tid in open_claims and (day is None or _day(e) == day):
                duplicates.append({"ts": e.get("ts"), "task": tid, "actor": actor,
                                   "first": open_claims[tid].get("actor"),
                                   "first_at": open_claims[tid].get("ts")})
            open_claims[tid] = e
        elif action in CLOSERS:
            first = open_claims.pop(tid, None)
            if first is None:
                if day is None or _day(e) == day:
                    orphan_closes.append({"ts": e.get("ts"), "task": tid, "action": action,
                                          "actor": actor})
            else:
                claim_closed[id(first)] = True
        elif str(e.get("action")) in RELEASE_ACTIONS:
            if open_claims.pop(tid, None) is not None:
                released += 1

    day_claims = [e for e in all_events
                  if e.get("action") == "claim" and (day is None or _day(e) == day)]
    closed = sum(1 for e in day_claims if claim_closed.get(id(e)))

    active: list[dict] = []
    stale: list[dict] = []
    for tid, ev in open_claims.items():
        if day is not None and _day(ev) != day:
            continue  # 更早的认领留给「缺口」历史，不塞进当天清单
        item = items.get(tid) or {}
        entry = {"task": tid, "claim_at": ev.get("ts"), "actor": ev.get("actor"),
                 "queue_status": item.get("status"),
                 "title": (item.get("title") or "")[:40]}
        if item.get("status") == "in_progress":
            active.append(entry)
        else:
            stale.append(entry)

    queue_gaps: list[dict] = []
    closed_ids = {_task_id(e) for e in all_events if norm(e) in CLOSERS}
    for tid, item in items.items():
        if item.get("status") not in CLOSERS:
            continue
        closed_at = str(item.get("closed_at") or "")
        if day and closed_at[:10] != day:
            continue
        if tid not in closed_ids:
            queue_gaps.append({"task": tid, "queue_status": item.get("status"),
                               "closed_at": closed_at, "title": (item.get("title") or "")[:40]})

    return {
        "day": day,
        "events": len(in_day),
        "bad_lines": bad_lines,
        "claims": len(day_claims),
        "closed": closed,
        "released": released,
        "pairing_rate": round(closed / len(day_claims), 3) if day_claims else None,
        "actors": {k: dict(v) for k, v in sorted(actors.items())},
        "duplicate_claims": duplicates,
        "orphan_closes": orphan_closes,
        "unclosed_active": active,
        "unclosed_stale": stale,
        "task_target_mismatch": mismatches,
        "queue_gaps": queue_gaps,
    }


def format_text(result: dict) -> str:
    parts = [f"留痕覆盖 {result['day'] or '全部'}：事件 {result['events']}"
             + (f"（坏行 {result['bad_lines']}）" if result["bad_lines"] else "")]
    rate = result["pairing_rate"]
    parts.append(f"claim {result['claims']} / 收口 {result['closed']}"
                 + (f" → 配对率 {rate:.1%}" if rate is not None else "（无 claim）"))
    parts.append(f"未收口：在跑 {len(result['unclosed_active'])}、缺口 {len(result['unclosed_stale'])}"
                 f"（另有主动让出 {result.get('released', 0)} 条，不算缺口）")
    parts.append(f"done 无 claim {len(result['orphan_closes'])}"
                 f"｜重复 claim {len(result['duplicate_claims'])}"
                 f"｜task/target 错位 {len(result['task_target_mismatch'])}"
                 f"｜队列已关无收口 {len(result['queue_gaps'])}")
    for row in result["unclosed_stale"]:
        parts.append(f"  缺口 {row['task']}｜{row['queue_status']}｜claim {row['claim_at']}"
                     f" by {row['actor']}｜{row['title']}")
    for row in result["queue_gaps"]:
        parts.append(f"  队列已关但 journal 无收口 {row['task']}｜{row['queue_status']}"
                     f" {row['closed_at']}｜{row['title']}")
    return "\n".join(parts)


def _table(rows: list[dict], columns: list[tuple[str, str]], limit: int = 25) -> list[str]:
    if not rows:
        return ["（无）", ""]
    out = ["| " + " | ".join(h for h, _ in columns) + " |",
           "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows[:limit]:
        out.append("| " + " | ".join(str(row.get(k, "")) for _, k in columns) + " |")
    if len(rows) > limit:
        out.append(f"\n…另有 {len(rows) - limit} 条，见 `--json` 全量输出")
    return out + [""]


def render_report(result: dict) -> str:
    rate = result["pairing_rate"]
    lines = [f"# 留痕覆盖率审计 {result['day'] or '（全部）'}", "",
             "> 只读 `data/logs/journal.jsonl` 与 `ops/queue.json`，不跑 pytest、不改写入路径。",
             "> 口径：task 号取 journal 的 `target`（queue.py 写 claim/done/fail 时被操作的那条），"
             "队列仍 `in_progress` 的 claim 算「在跑」不判红；队列已无在跑状态却没收口的算「缺口」。",
             ""]
    if rate is not None:
        lines.append(f"- 配对率：**{rate:.1%}**（claim {result['claims']} / 收口 {result['closed']}）")
    else:
        lines.append("- 配对率：无 claim 事件")
    lines.append(f"- 事件 {result['events']} 条｜坏行 {result['bad_lines']}"
                 f"｜未收口 在跑 {len(result['unclosed_active'])} / 缺口 {len(result['unclosed_stale'])}")
    lines.append(f"- 队列已关但 journal 无收口：{len(result['queue_gaps'])}"
                 f"｜done 无 claim：{len(result['orphan_closes'])}"
                 f"｜重复 claim：{len(result['duplicate_claims'])}"
                 f"｜task/target 错位：{len(result['task_target_mismatch'])}")
    lines.append("")
    lines.append("## 每 actor 计数")
    lines.append("")
    lines += _table([{"actor": a, **v} for a, v in result["actors"].items()],
                    [("actor", "actor"), ("claim", "claim"), ("done", "done"), ("fail", "fail")])
    lines.append("## 缺口：claim 未收口（队列已不在跑）")
    lines.append("")
    lines += _table(result["unclosed_stale"],
                    [("task", "task"), ("queue_status", "队列"), ("claim_at", "claim 时间"),
                     ("actor", "actor"), ("title", "标题")])
    lines.append("## 队列已关但 journal 无收口")
    lines.append("")
    lines += _table(result["queue_gaps"],
                    [("task", "task"), ("queue_status", "队列"), ("closed_at", "关闭时间"),
                     ("title", "标题")])
    lines.append("## done/fail 无 claim")
    lines.append("")
    lines += _table(result["orphan_closes"],
                    [("task", "task"), ("action", "动作"), ("ts", "时间"), ("actor", "actor")])
    lines.append("## 重复 claim")
    lines.append("")
    lines += _table(result["duplicate_claims"],
                    [("task", "task"), ("ts", "第二次 claim"), ("actor", "第二次 actor"),
                     ("first", "首次 actor"), ("first_at", "首次时间")])
    lines.append("## task/target 错位（这一路关了别人的任务）")
    lines.append("")
    lines += _table(result["task_target_mismatch"],
                    [("ts", "时间"), ("actor", "actor"), ("lane", "这一路"),
                     ("target", "被操作任务"), ("action", "动作")])
    if result["unclosed_active"]:
        lines.append("## 在跑（不算缺口）")
        lines.append("")
        lines += _table(result["unclosed_active"],
                        [("task", "task"), ("claim_at", "claim 时间"), ("actor", "actor"),
                         ("title", "标题")])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="留痕覆盖率审计（claim↔done/fail 配对）")
    parser.add_argument("--journal", type=Path, default=JOURNAL_PATH)
    parser.add_argument("--queue", type=Path, default=QUEUE_PATH)
    parser.add_argument("--date", default=None, help="只审计某一天，默认今天")
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    day = args.date or Date.today().isoformat()
    if not Path(args.journal).is_file():
        print(f"[NONE] 读不到 journal：{args.journal}")
        return 2
    events, bad = _read_jsonl(Path(args.journal))
    result = audit(events, queue_items=_read_queue(Path(args.queue)), day=day, bad_lines=bad)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_text(result))

    if not args.no_report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_report(result), encoding="utf-8")
        if not args.json:
            print(f"报告已写：{args.report}")

    return 1 if (result["unclosed_stale"] or result["queue_gaps"]) else 0


if __name__ == "__main__":
    sys.exit(main())
