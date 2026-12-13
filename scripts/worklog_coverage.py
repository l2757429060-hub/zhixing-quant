"""worklog 接手缺口巡检（q-804）：近 N 天 done 的任务里，有多少条没有任何 checkpoint。

为什么要它：`ops/worklog.py` 的跨平台接手账只有「真写过 checkpoint」才算能接手。
派工器自动 `open_task` 会留下一条 open 段（`segments` 里有记录、`state.last_checkpoint_at` 为空），
看目录像是「有账」，但下一位读 capsule 时只有目标、没有上一棒做了什么、下一步接哪件——
这正是交接断链。把「done 但只有 open」和「连账都没有」分开数，才知道缺口有多大、该先补谁。

只读口径：本脚本只读 `ops/queue.json` 与 `data/worklog/*.json`，不写、不改、不删 worklog；
唯一写盘是生成 `reports/worklog_coverage_2026.md`（可用 --no-report 关掉）。

判据（写死在 classify_task 里，报告与单测共用）：
1. **covered**：worklog 里出现过 checkpoint。规范信号是 `state.last_checkpoint_at`（只有
   `checkpoint()` 会写它）；同时接受「任一段 segment 带非空 phase」作为等价证据
   （2026-12-08 实测 133 个账两种判据完全一致，不一致的会单独计 signal_mismatch 报出来）。
2. **gap / open_only**：有 worklog，但只有 open 段（无 last_checkpoint_at、也无 phase 段）。
3. **gap / no_worklog**：data/worklog 里连 <task>.json 都没有。

「最后时间」：有账取账里最晚的时间（末段 at / last_checkpoint_at / opened_at）；没账取队列 closed_at，
并在清单里标明来源，避免把「队列收口时间」误读成「上一棒接手时间」。

用法：
    python scripts/worklog_coverage.py                    # 近 7 天，写 reports/worklog_coverage_2026.md
    python scripts/worklog_coverage.py --days 7 --no-report
    python scripts/worklog_coverage.py --json             # 只输出程序可读 JSON
    python scripts/worklog_coverage.py --now 2026-12-08T05:10:00 --queue <tmp> --worklog-dir <tmp>

退出码（默认只认上线后真缺口）：
0 = 上线后 done 全部 covered 且 worklog JSON 无坏行；机制前的 no_worklog 仍进清单但不算红；
1 = 上线后有真缺口，或 worklog JSON 有坏行（--strict-post 时机制前缺口也一起判红）；
2 = 读不到 / 读不懂 queue.json。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = REPO_ROOT / "ops" / "queue.json"
WORKLOG_DIR = REPO_ROOT / "data" / "worklog"
REPORT_PATH = REPO_ROOT / "reports" / "worklog_coverage_2026.md"
DEFAULT_DAYS = 7
CST = timezone(timedelta(hours=8))


def _now() -> datetime:
    return datetime.now(CST).replace(tzinfo=None)


def parse_ts(raw: Any) -> datetime | None:
    """宽松解析仓库里的本地时间（naive，按 UTC+8 口径对齐）。"""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("/", "-"))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(CST).replace(tzinfo=None)
    return dt


def load_queue(path: Path = QUEUE_PATH) -> list[dict]:
    """读 queue.json；坏了直接抛 ValueError，由 main 转 rc=2。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("queue.json 缺 items 列表")
    return [row for row in items if isinstance(row, dict)]


def load_worklogs(directory: Path = WORKLOG_DIR) -> tuple[dict[str, dict], list[dict]]:
    """读 data/worklog/*.json：返回 ({task: data}, 坏文件清单)。"""
    worklogs: dict[str, dict] = {}
    bad: list[dict] = []
    directory = Path(directory)
    if not directory.is_dir():
        return worklogs, bad
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
        except (OSError, ValueError) as exc:
            bad.append({"file": path.name, "error": str(exc)[:120]})
            continue
        if not isinstance(data, dict):
            bad.append({"file": path.name, "error": "顶层不是对象"})
            continue
        task = str(data.get("task") or path.stem)
        worklogs[task] = data
    return worklogs, bad


def has_checkpoint(worklog: dict | None) -> bool:
    if not worklog:
        return False
    state = worklog.get("state") or {}
    if str(state.get("last_checkpoint_at") or "").strip():
        return True
    return any(str(seg.get("phase") or "").strip()
               for seg in (worklog.get("segments") or []) if isinstance(seg, dict))


def signal_mismatch(worklog: dict | None) -> bool:
    """两种判据不一致时返回 True，供报告单列（不改变 covered 结论）。"""
    if not worklog:
        return False
    by_state = bool(str((worklog.get("state") or {}).get("last_checkpoint_at") or "").strip())
    by_phase = any(str(seg.get("phase") or "").strip()
                   for seg in (worklog.get("segments") or []) if isinstance(seg, dict))
    return by_state != by_phase


def last_seen(worklog: dict | None) -> tuple[str, str]:
    """账里最晚时间：返回 (ISO 文本, 来源标签)。"""
    if not worklog:
        return "", ""
    # 同一秒多处打点（checkpoint() 会同时写 state 与 segment），state 口径优先：
    # 它才是接手契约的规范信号，segment.at 只作兜底。
    stamps: list[tuple[datetime, int, str]] = []
    state = worklog.get("state") or {}
    for rank, key in enumerate(("opened_at", "closed_at", "last_seen_at", "last_checkpoint_at"), 1):
        dt = parse_ts(state.get(key))
        if dt:
            stamps.append((dt, rank, f"state.{key}"))
    for seg in worklog.get("segments") or []:
        if isinstance(seg, dict):
            dt = parse_ts(seg.get("at"))
            if dt:
                stamps.append((dt, 0, "segment.at"))
    if not stamps:
        return "", ""
    stamps.sort(key=lambda triple: (triple[0], triple[1]))
    dt, _, src = stamps[-1]
    return dt.isoformat(timespec="seconds"), src


def classify_task(item: dict, worklog: dict | None) -> dict:
    """给一条 done 任务定性：covered / gap(open_only) / gap(no_worklog)。"""
    task = str(item.get("id") or "")
    closed_at = str(item.get("closed_at") or "")
    covered = has_checkpoint(worklog)
    if worklog is None:
        reason = "no_worklog"
    else:
        reason = "checkpoint" if covered else "open_only"
    last_at, last_src = last_seen(worklog)
    if not last_at and closed_at:
        last_at, last_src = closed_at, "queue.closed_at"
    return {
        "task": task,
        "title": str(item.get("title") or ""),
        "priority": item.get("priority"),
        "closed_at": closed_at,
        "covered": covered,
        "reason": reason,
        "gap": not covered,
        "last_at": last_at,
        "last_source": last_src,
        "checkpoint_at": str((worklog or {}).get("state", {}).get("last_checkpoint_at") or ""),
        "segments": len((worklog or {}).get("segments") or []),
    }


def worklog_started_at(worklogs: dict[str, dict]) -> datetime | None:
    """worklog 机制的上线时间：所有账里最早的 opened_at。之前的任务「没账」是机制问题，不是漏记。"""
    stamps = [parse_ts(w.get("opened_at")) for w in worklogs.values()]
    known = [dt for dt in stamps if dt]
    return min(known) if known else None


def scan(queue_items: list[dict], worklogs: dict[str, dict], *,
         now: datetime, days: int = DEFAULT_DAYS) -> dict:
    cutoff = now - timedelta(days=days)
    window: list[dict] = []
    no_closed_at: list[str] = []
    for item in queue_items:
        if str(item.get("status") or "") != "done":
            continue
        closed = parse_ts(item.get("closed_at"))
        if closed is None:
            no_closed_at.append(str(item.get("id") or "?"))
            continue
        if closed >= cutoff:
            window.append(item)
    rows = [classify_task(item, worklogs.get(str(item.get("id") or ""))) for item in window]
    since = worklog_started_at(worklogs)
    for row in rows:
        closed = parse_ts(row["closed_at"])
        row["pre_worklog"] = bool(since and closed and closed < since)
    gaps = [r for r in rows if r["gap"]]
    gaps.sort(key=lambda r: (r["last_at"] or r["closed_at"] or "~", r["task"]))
    covered = len(rows) - len(gaps)
    mismatched = [r["task"] for r in rows
                  if signal_mismatch(worklogs.get(r["task"]))]
    after = [r for r in rows if not r["pre_worklog"]]
    after_gaps = [r for r in after if r["gap"]]
    return {
        "days": days,
        "now": now.isoformat(timespec="seconds"),
        "cutoff": cutoff.isoformat(timespec="seconds"),
        "worklog_since": since.isoformat(timespec="seconds") if since else "",
        "window_done": len(rows),
        "covered": covered,
        "coverage": (covered / len(rows)) if rows else 1.0,
        "gaps": len(gaps),
        "gap_no_worklog": sum(1 for r in gaps if r["reason"] == "no_worklog"),
        "gap_open_only": sum(1 for r in gaps if r["reason"] == "open_only"),
        "gap_pre_worklog": sum(1 for r in gaps if r["pre_worklog"]),
        "gap_post_worklog": sum(1 for r in gaps if not r["pre_worklog"]),
        "post_since_done": len(after),
        "post_since_covered": len(after) - len(after_gaps),
        "post_since_coverage": ((len(after) - len(after_gaps)) / len(after)) if after else 1.0,
        "post_since_gaps": after_gaps,
        "no_closed_at": no_closed_at,
        "signal_mismatch": mismatched,
        "bad_worklogs": [],
        "gap_list": gaps,
        "rows": rows,
    }


def exit_code(result: dict, bad: list[dict], *, strict_post: bool) -> int:
    """rc 口径（q-821）：默认只由「上线后真缺口」与坏 JSON 决定。

    - 默认：机制前的 no_worklog 只进 gap 清单，不判红。这样机制上线前那批历史账不会再让
      每天巡检常红（2026-12-08 实测 632 条机制前缺口把 rc 压在 1，而上线后覆盖率其实是 100%）。
    - `--strict-post`：显式要求时才连机制前一起判红，给「必须全窗口清零」的场景用。
    没有 worklog 机制（since 为空）时 gap_post_worklog 等于全部 gap，仍按真缺口判红。
    """
    red_gaps = result["gaps"] if strict_post else result["gap_post_worklog"]
    return 0 if red_gaps == 0 and not bad else 1


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_report(result: dict) -> str:
    gap_list = result["gap_list"]
    lines = [
        "# worklog 接手缺口巡检（q-804）",
        "",
        f"- 生成时间：{result['now']}（本地 UTC+8）",
        f"- 窗口：近 {result['days']} 天 done（closed_at ≥ {result['cutoff']}）",
        f"- 数据源：`ops/queue.json`、`data/worklog/*.json`（只读，不改任何 worklog）",
        "- 数字是生成时快照：其他 tick 继续收工会让 done 增长，复跑或对比请认「生成时间」。",
        "",
        "## 口径",
        "",
        "1. **covered**：worklog 有 checkpoint —— `state.last_checkpoint_at` 非空，"
        "或任一段 `segment.phase` 非空（两判据今日完全一致，不一致会单列在下方）。",
        "2. **gap / open_only**：有 worklog，但只有 open 段（派工自动开账，下一棒读不到做了什么）。",
        "3. **gap / no_worklog**：`data/worklog/<task>.json` 不存在。",
        "4. **最后时间**：有账取账内最晚时间（末段 `at`/`last_checkpoint_at`/`opened_at`）；"
        "无账取队列 `closed_at`，清单里标 `queue.closed_at`，别当成上一棒接手时间。",
        "5. **退出码**：默认只由「上线后真缺口」与 worklog JSON 坏行决定；机制前的 "
        "`no_worklog` 仍进清单但不判红。`--strict-post` 才把机制前一起判红。",
        "",
        "## 读数",
        "",
        f"- 窗口内 done：**{result['window_done']}** 条",
        f"- 有 checkpoint（covered）：**{result['covered']}** 条，覆盖率 **{_fmt_pct(result['coverage'])}**",
        f"- 接手缺口（gap）：**{result['gaps']}** 条，其中 "
        f"open_only **{result['gap_open_only']}** 条、no_worklog **{result['gap_no_worklog']}** 条",
    ]
    if result["no_closed_at"]:
        lines.append(f"- done 但缺 closed_at（无法入窗口）：{len(result['no_closed_at'])} 条："
                     + "、".join(result["no_closed_at"][:20]))
    if result["bad_worklogs"]:
        lines.append(f"- worklog JSON 读不动：{len(result['bad_worklogs'])} 个："
                     + "、".join(b["file"] for b in result["bad_worklogs"][:20]))
    if result["signal_mismatch"]:
        lines.append(f"- 两种 checkpoint 判据不一致：{len(result['signal_mismatch'])} 条："
                     + "、".join(result["signal_mismatch"][:20]))
    else:
        lines.append("- 两种 checkpoint 判据（last_checkpoint_at / phase 段）本窗口内无分歧。")

    since = result.get("worklog_since") or ""
    lines += ["", "## 解读（真正要补的是哪一段）", ""]
    if since:
        lines += [
            f"- worklog 机制上线（最早 opened_at）= **{since}**。此前 done 的任务本来就没有账，"
            "属于「机制前」缺口，补账只能拿队列 `closed_at` 回填，不代表有人漏记。",
            f"- 上线后 done：**{result['post_since_done']}** 条，covered "
            f"**{result['post_since_covered']}** 条，覆盖率 **{_fmt_pct(result['post_since_coverage'])}**；"
            f"其中真缺口 **{result['gap_post_worklog']}** 条（应优先补）。",
            f"- 机制前缺口 **{result['gap_pre_worklog']}** 条（历史账，只能回填、不能算事故）。",
        ]
    else:
        lines.append("- 没读到任何 worklog 的 opened_at，无法区分机制前后；以下数字按全窗口算。")

    open_only = [r for r in gap_list if r["reason"] == "open_only"]
    lines += ["", "## gap 清单（按最后时间升序，最久没接手的在前）", ""]
    if not gap_list:
        lines += ["无缺口。", ""]
    else:
        lines += ["| # | 任务 | 原因 | 时期 | 最后时间 | 时间来源 | 段数 | 标题 |",
                  "|---|---|---|---|---|---|---|---|"]
        for idx, row in enumerate(gap_list, 1):
            title = row["title"].replace("|", "／")
            if len(title) > 40:
                title = title[:39] + "…"
            era = "机制前" if row.get("pre_worklog") else "上线后"
            lines.append(
                f"| {idx} | {row['task']} | {row['reason']} | {era} | {row['last_at'] or '—'} "
                f"| {row['last_source'] or '—'} | {row['segments']} | {title} |")
        lines.append("")

    if open_only:
        lines += ["## 只有 open、没有 checkpoint 的账（可直接补 checkpoint）", ""]
        lines += ["| 任务 | 最后时间 | 段数 | 标题 |", "|---|---|---|---|"]
        for row in open_only:
            title = row["title"].replace("|", "／")
            if len(title) > 50:
                title = title[:49] + "…"
            lines.append(f"| {row['task']} | {row['last_at'] or '—'} | {row['segments']} | {title} |")
        lines.append("")

    lines += [
        "## 复现",
        "",
        "```",
        "python scripts/worklog_coverage.py                 # 默认：只看上线后真缺口，rc=0/1",
        "python scripts/worklog_coverage.py --strict-post   # 连机制前缺口一起判红",
        "```",
        "",
        "只读：脚本不写 `data/worklog/`，本文件是唯一产物（`--no-report` 可关）。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="worklog 接手缺口巡检（近 N 天 done 任务）")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--now", default="", help="基准时间（ISO，默认当前本地时间），测试用")
    parser.add_argument("--queue", default=str(QUEUE_PATH))
    parser.add_argument("--worklog-dir", default=str(WORKLOG_DIR))
    parser.add_argument("--report", default=str(REPORT_PATH))
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--json", action="store_true", help="只输出程序可读 JSON")
    parser.add_argument("--strict-post", action="store_true",
                        help="rc 连机制前缺口一起判红（缺省只看上线后真缺口）")
    args = parser.parse_args(argv)

    now = parse_ts(args.now) or _now()
    try:
        items = load_queue(Path(args.queue))
    except (OSError, ValueError) as exc:
        print(f"读不到 queue.json：{exc}", file=sys.stderr)
        return 2
    worklogs, bad = load_worklogs(Path(args.worklog_dir))
    result = scan(items, worklogs, now=now, days=max(1, args.days))
    result["bad_worklogs"] = bad

    if args.json:
        slim = {k: v for k, v in result.items() if k != "rows"}
        print(json.dumps(slim, ensure_ascii=False, indent=2))
        return exit_code(result, bad, strict_post=args.strict_post)

    print(f"窗口 {result['days']} 天 done {result['window_done']} 条｜covered {result['covered']} "
          f"（{_fmt_pct(result['coverage'])}）｜gap {result['gaps']} "
          f"（open_only {result['gap_open_only']} / no_worklog {result['gap_no_worklog']}）")
    if result["worklog_since"]:
        print(f"worklog 上线 {result['worklog_since']} 后 done {result['post_since_done']} 条｜"
              f"覆盖率 {_fmt_pct(result['post_since_coverage'])}｜真缺口 {result['gap_post_worklog']} 条"
              f"（机制前 {result['gap_pre_worklog']} 条另计）")
    if bad:
        print(f"worklog JSON 坏文件 {len(bad)} 个：{', '.join(b['file'] for b in bad[:10])}",
              file=sys.stderr)
    if result["signal_mismatch"]:
        print(f"checkpoint 判据分歧 {len(result['signal_mismatch'])} 条："
              f"{', '.join(result['signal_mismatch'][:10])}", file=sys.stderr)
    if result["gap_list"]:
        print("最久未接手的 5 条：")
        for row in result["gap_list"][:5]:
            print(f"  {row['task']}｜{row['reason']}｜最后 {row['last_at'] or '—'}"
                  f"（{row['last_source'] or '—'}）")

    if not args.no_report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_report(result), encoding="utf-8")
        print(f"报告：{report}")

    return exit_code(result, bad, strict_post=args.strict_post)


if __name__ == "__main__":
    raise SystemExit(main())
