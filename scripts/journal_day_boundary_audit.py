#!/usr/bin/env python
"""scripts/journal_day_boundary_audit.py — journal 跨零点统计边界审计（只读，q-596）

背景：`data/logs/journal.jsonl` 的 `ts` 全部是**无时区的本地墙钟**（`2026-12-07T15:35:15`），
而日报/审计里的「今天多少条」几乎都写成 `date(ts) == today`。夜间窗口
（21:00 → 次日 02:00）一整段运行因此被切到两个自然日：前半截记在昨晚，后半截记在今天。
本脚本不改任何统计，只把这件事量出来：

  1. 每条记录按**本地时区**（默认 +08:00，CST 无夏令时，等价 Asia/Shanghai）落到自然日；
     带时区偏移/`Z` 的记录先换算成本地钟再落桶——按 UTC 日分桶会把 16:00Z 之后整段错到前一天。
  2. 夜间窗口：21:00 起算的一「夜」按会话日（跨零点的 00:00–02:00 归到前一日）归属，
     与自然日归属逐条对比，量出「被自然日切开」的记录数。
  3. 跨零点拆段：同一 actor 相邻两条记录跨过本地零点且间隔 ≤ `--gap-min`（默认 45 分钟，
     约等于一次 tick 的运行上限），算一个断点；同一 actor 的连续活动按同一阈值切成 run，
     跨零点的 run 记「被拆 run」。输出跨日拆段 actor 数、夜间窗口记录数、被拆最狠的 3 个 actor。

口径要点：
  - 窗口与阈值都是参数，不依赖当前钟点；数字只由文件里的 ts 与参数决定，可复跑。
  - `EVT=...` 认领协议线与坏 JSON 行单独计数，不并入夜间窗口/拆段（它们与 JSON 行是同一事件的两份记录）。
  - 只读：只读文件，不写、不改 journal。

用法：
  python scripts/journal_day_boundary_audit.py                  # 摘要
  python scripts/journal_day_boundary_audit.py --json           # 机器可读
  python scripts/journal_day_boundary_audit.py --path <file>    # 审别的流水
  python scripts/journal_day_boundary_audit.py --gap-min 20     # 换 run 切分阈值
  python scripts/journal_day_boundary_audit.py --utc-offset 0   # 按 UTC 落桶（对照用）

退出码：
  0  有可解析记录，审计完成
  1  文件可读但没有任何可解析的 JSON 记录（无从审计）
  2  文件缺失/不可读
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = "data/logs/journal.jsonl"

WINDOW_START_HOUR = 21   # 夜间窗口起点（含）
WINDOW_END_HOUR = 2      # 夜间窗口终点（不含）
DEFAULT_GAP_MIN = 45     # 同一 actor 连续活动的切分阈值：一次 tick 上限 40 分钟
TOP_N = 3


def parse_ts(raw, tz: timezone):
    """ts 文本 → 本地 aware datetime。无偏移按本地墙钟，带偏移/Z 先换算成本地钟。

    解析失败返回 None（调用方计 bad_ts，不吞异常、不猜时间）。
    """
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def in_night_window(dt: datetime, start_hour: int = WINDOW_START_HOUR,
                    end_hour: int = WINDOW_END_HOUR) -> bool:
    """21:00（含）→ 次日 02:00（不含）。start_hour==end_hour 视为无窗口。"""
    if start_hour == end_hour:
        return False
    if start_hour > end_hour:          # 跨零点窗口
        return dt.hour >= start_hour or dt.hour < end_hour
    return start_hour <= dt.hour < end_hour


def session_day(dt: datetime, start_hour: int = WINDOW_START_HOUR,
                end_hour: int = WINDOW_END_HOUR) -> date:
    """交易夜归属：21:00–23:59 归当日；00:00–01:59 归前一日；窗口外按自然日。"""
    if in_night_window(dt, start_hour, end_hour):
        if start_hour > end_hour and dt.hour < end_hour:
            return (dt - timedelta(days=1)).date()
    return dt.date()


def load_records(path: Path, tz: timezone):
    """按物理行解析。返回 (records, counts, samples)。

    records: [{ts, actor, action, kind}]（kind='json'，ts 为本地 aware datetime）
    counts: 行级计数（total/blank/evt/bad_json/missing_ts/bad_ts/json_ok）
    """
    counts = Counter()
    samples = defaultdict(list)
    records = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        text = line.strip()
        if not text:
            counts["blank"] += 1
            continue
        counts["total"] += 1
        if text.startswith("EVT="):
            counts["evt"] += 1
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            counts["bad_json"] += 1
            if len(samples["bad_json"]) < 3:
                samples["bad_json"].append(f"L{lineno}: {text[:80]}")
            continue
        if not isinstance(payload, dict):
            counts["bad_json"] += 1
            continue
        raw_ts = payload.get("ts")
        if not raw_ts:
            counts["missing_ts"] += 1
            continue
        dt = parse_ts(raw_ts, tz)
        if dt is None:
            counts["bad_ts"] += 1
            if len(samples["bad_ts"]) < 3:
                samples["bad_ts"].append(f"L{lineno}: {raw_ts!r}")
            continue
        counts["json_ok"] += 1
        records.append({
            "ts": dt,
            "actor": str(payload.get("actor") or "-"),
            "action": str(payload.get("action") or "-"),
            "kind": "json",
        })
    return records, counts, samples


def segment_runs(actor_rows, gap_minutes: int):
    """同一 actor 的记录按时间排序后，间隔 > gap 处断开成 run。"""
    runs = []
    cur = []
    for row in sorted(actor_rows, key=lambda r: r["ts"]):
        if cur and (row["ts"] - cur[-1]["ts"]) > timedelta(minutes=gap_minutes):
            runs.append(cur)
            cur = []
        cur.append(row)
    if cur:
        runs.append(cur)
    return runs


def analyse(records, gap_minutes: int = DEFAULT_GAP_MIN,
            start_hour: int = WINDOW_START_HOUR, end_hour: int = WINDOW_END_HOUR,
            top_n: int = TOP_N):
    """核心口径：自然日分桶、夜间窗口归属、跨零点拆段。纯函数，便于单测注入。"""
    by_local_day = Counter()
    by_hour = Counter()
    night_records = 0
    night_by_natural_day = Counter()
    night_by_session_day = Counter()
    moved_by_session_day = 0

    for row in records:
        dt = row["ts"]
        nat = dt.date().isoformat()
        by_local_day[nat] += 1
        by_hour[dt.hour] += 1
        row["local_day"] = nat
        row["session_day"] = session_day(dt, start_hour, end_hour).isoformat()
        if in_night_window(dt, start_hour, end_hour):
            night_records += 1
            night_by_natural_day[nat] += 1
            night_by_session_day[row["session_day"]] += 1
            if nat != row["session_day"]:
                moved_by_session_day += 1

    # 跨零点断点 + run 级拆分
    by_actor = defaultdict(list)
    for row in records:
        by_actor[row["actor"]].append(row)

    boundaries = []
    actor_stats = {}
    for actor, rows in by_actor.items():
        runs = segment_runs(rows, gap_minutes)
        split_runs = []
        for run in runs:
            if run[0]["ts"].date() == run[-1]["ts"].date():
                continue
            before = sum(1 for r in run if r["ts"].date() == run[0]["ts"].date())
            after = len(run) - before
            gap = max((b["ts"] - a["ts"]) for a, b in zip(run, run[1:])) if len(run) > 1 else timedelta(0)
            split_runs.append({
                "start": run[0]["ts"].isoformat(timespec="seconds"),
                "end": run[-1]["ts"].isoformat(timespec="seconds"),
                "records": len(run),
                "before": before,
                "after": after,
                "max_gap_min": round(gap.total_seconds() / 60, 1),
                "days": sorted({r["ts"].date().isoformat() for r in run}),
            })
        # 相邻两条跨零点的断点（与 run 切分独立，用于「拆段次数」）
        ordered = sorted(rows, key=lambda r: r["ts"])
        midnight_crossings = 0
        for prev, cur in zip(ordered, ordered[1:]):
            if prev["ts"].date() == cur["ts"].date():
                continue
            if (cur["ts"] - prev["ts"]) <= timedelta(minutes=gap_minutes):
                midnight_crossings += 1
                boundaries.append({
                    "actor": actor,
                    "before": prev["ts"].isoformat(timespec="seconds"),
                    "after": cur["ts"].isoformat(timespec="seconds"),
                    "gap_min": round((cur["ts"] - prev["ts"]).total_seconds() / 60, 1),
                })
        if split_runs:
            actor_stats[actor] = {
                "actor": actor,
                "records": len(rows),
                "split_runs": len(split_runs),
                "split_records": sum(r["records"] for r in split_runs),
                "split_before": sum(r["before"] for r in split_runs),
                "split_after": sum(r["after"] for r in split_runs),
                "midnight_crossings": midnight_crossings,
                "worst_run": max(split_runs, key=lambda r: r["records"]),
            }

    top_actors = sorted(
        actor_stats.values(),
        key=lambda s: (-s["split_records"], -s["midnight_crossings"], s["actor"]),
    )[:max(0, top_n)]

    return {
        "records": len(records),
        "span": {
            "first": min((r["ts"] for r in records), default=None),
            "last": max((r["ts"] for r in records), default=None),
        },
        "by_local_day": dict(sorted(by_local_day.items())),
        "by_hour": {h: by_hour.get(h, 0) for h in range(24)},
        "night_window": {
            "start_hour": start_hour,
            "end_hour": end_hour,
            "records": night_records,
            "by_natural_day": dict(sorted(night_by_natural_day.items())),
            "by_session_day": dict(sorted(night_by_session_day.items())),
            "moved_by_session_day": moved_by_session_day,
            "single_session": len(night_by_session_day) == 1 and night_records > 0,
        },
        "midnight": {
            "gap_min": gap_minutes,
            "boundaries": len(boundaries),
            "split_actors": len({b["actor"] for b in boundaries}),
            "split_run_actors": len(actor_stats),
            "split_run_records": sum(s["split_records"] for s in actor_stats.values()),
            "examples": sorted(boundaries, key=lambda b: b["gap_min"])[:3],
        },
        "top_actors": [
            {
                "actor": s["actor"],
                "records": s["records"],
                "split_runs": s["split_runs"],
                "split_records": s["split_records"],
                "before": s["split_before"],
                "after": s["split_after"],
                "midnight_crossings": s["midnight_crossings"],
                "worst_run": s["worst_run"],
            }
            for s in top_actors
        ],
    }


def _fmt_dt(dt):
    return dt.isoformat(timespec="seconds") if dt else "-"


def _pct(part: int, whole: int) -> str:
    return f"{part / whole * 100:.1f}%" if whole else "-"


def render_text(summary, path_label: str, counts: Counter, samples) -> str:
    span = summary["span"]
    night = summary["night_window"]
    midnight = summary["midnight"]
    lines = [
        f"journal 跨零点分桶审计（只读）｜{path_label}",
        f"  行 {counts['total']}｜JSON {counts['json_ok']}｜EVT 协议线 {counts['evt']}｜"
        f"坏 JSON {counts['bad_json']}｜缺 ts {counts['missing_ts']}｜坏 ts {counts['bad_ts']}",
        f"  时间跨度 {_fmt_dt(span['first'])} → {_fmt_dt(span['last'])}（本地钟，落桶时区 {summary['tz_offset']}）",
        f"  自然日记录数：{summary['by_local_day']}",
        "",
        f"夜间窗口 {night['start_hour']:02d}:00 → 次日 {night['end_hour']:02d}:00",
        f"  窗口内记录 {night['records']} 条｜按自然日：{night['by_natural_day']}",
        f"  按交易夜归属：{night['by_session_day']}（单夜={'是' if night['single_session'] else '否'}）",
        f"  被自然日切开 {night['moved_by_session_day']} 条"
        f"（{_pct(night['moved_by_session_day'], night['records'])} 在「按 date(ts) 统计」的日报里记到了后一天）",
        "",
        f"跨零点拆段（同 actor 相邻记录跨零点且间隔 ≤ {midnight['gap_min']} 分钟）",
        f"  断点 {midnight['boundaries']} 个｜跨日拆段 actor {midnight['split_actors']} 个｜"
        f"跨零点 run {midnight['split_run_records']} 条记录",
        f"  被拆最狠 {len(summary['top_actors'])} 个 actor：",
    ]
    for item in summary["top_actors"]:
        worst = item["worst_run"]
        lines.append(
            f"    {item['actor']}：run {item['split_runs']} 段、拆开 {item['split_records']} 条"
            f"（零点前 {item['before']} / 后 {item['after']}）；最狠一段 "
            f"{worst['start']} → {worst['end']} 共 {worst['records']} 条"
            f"（{worst['before']}/{worst['after']}，最大间隔 {worst['max_gap_min']} 分钟）"
        )
    if midnight["examples"]:
        lines.append("  最小间隔断点：")
        for ex in midnight["examples"]:
            lines.append(f"    {ex['actor']} {ex['before']} → {ex['after']}（+{ex['gap_min']} 分钟）")
    if samples.get("bad_ts") or samples.get("bad_json"):
        lines.append("")
        lines.append("异常样本（前 3 条）：")
        for s in samples.get("bad_ts", []):
            lines.append(f"  bad_ts {s}")
        for s in samples.get("bad_json", []):
            lines.append(f"  bad_json {s}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="journal 跨零点统计边界审计（只读）")
    parser.add_argument("--path", default=DEFAULT_PATH, help=f"journal 路径（默认 {DEFAULT_PATH}）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--gap-min", type=int, default=DEFAULT_GAP_MIN,
                        help=f"同一 actor 连续活动的切分阈值（分钟，默认 {DEFAULT_GAP_MIN}）")
    parser.add_argument("--start-hour", type=int, default=WINDOW_START_HOUR, help="夜间窗口起点小时（含）")
    parser.add_argument("--end-hour", type=int, default=WINDOW_END_HOUR, help="夜间窗口终点小时（不含）")
    parser.add_argument("--utc-offset", type=float, default=8.0,
                        help="本地时区 UTC 偏移（默认 8.0 = CST，无夏令时）")
    parser.add_argument("--top", type=int, default=TOP_N, help=f"输出前 N 个被拆 actor（默认 {TOP_N}）")
    args = parser.parse_args(argv)

    path = Path(args.path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        print(f"[rc=2] 文件不存在：{path}", file=sys.stderr)
        return 2
    try:
        tz = timezone(timedelta(hours=args.utc_offset))
        if args.gap_min < 0:
            print("[rc=2] --gap-min 不能为负", file=sys.stderr)
            return 2
        records, counts, samples = load_records(path, tz)
    except OSError as exc:
        print(f"[rc=2] 读不了 {path}：{exc}", file=sys.stderr)
        return 2
    if not records:
        print(f"[rc=1] 没有可解析的 JSON 记录：{path}（行 {counts['total']}）", file=sys.stderr)
        return 1

    summary = analyse(records, gap_minutes=args.gap_min,
                      start_hour=args.start_hour, end_hour=args.end_hour,
                      top_n=args.top)
    summary["tz_offset"] = f"UTC{args.utc_offset:+g}"
    summary["file"] = str(path)
    summary["line_counts"] = dict(counts)

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        print(render_text(summary, str(path), counts, samples))
    return 0


if __name__ == "__main__":
    sys.exit(main())
