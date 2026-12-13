#!/usr/bin/env python3
"""claim_refused 白干账：按 tick 统计被拒次数、重试链与每小时墙钟上界（只读）。

与 q-667（`scripts/claim_refusal_audit.py`）的分工：
- q-667 回答「为什么被拒」——REFUSE/TAKEN_BY/NOT_CLAIMABLE 的占比与样本；
- 本脚本回答「被拒把哪一路的墙钟切成了多少段、每段多长」——按 (路, 任务) 分桶，
  给出被拒次数、连续被拒的最长序列、首末时间、相邻重试间隔求和得到的墙钟上界，
  并按小时/10 分钟窗定位并发饱和时段。两者共用同一套 journal 解析
  （`scripts/claim_refusal_audit.py` 的 load_journal / build_events / normalize_actor）。

口径：
- 重试链：同一 (路, 任务) 的被拒事件按时间排序；相邻两条间隔 > --gap-minutes（默认
  10 分钟，视为这一路已放弃或去做别的活）或两条之间同一 (路, 任务) 有过 rc=0 的
  claim/fallback 成功事件，则断链，另一条链重新计数。
- 墙钟上界 = 链内相邻重试间隔求和（等价于末次−首次）。不猜单次 claim 调用耗时，
  也不含最后一次失败之后的退避与收工时间；因此它是「至多白等了这么久」，不是精确浪费。
- 按小时：把每条链的 [首次, 末次] 区间按整点切开，分别计入各小时，所以跨小时的链
  不会被整段记到起始小时。
- 饱和窗：按 --window-minutes（默认 10）对齐整点切窗，列出被拒 >= --min-window-events
  （默认 8）的窗口，每窗分列 rc=7（并发已满）/ rc=5（TAKEN_BY）/ 其他。
- 数据源只有 journal；journal 为空或读不出时返回 rc=4 并说明「读不出」，
  不输出一份全 0 的报告冒充「今天没有白干」。

只读：不写 queue.json、不写黑板、不碰 journal；唯一的写盘是 --out / --update-md。

用法::

    python scripts/claim_refusal_ledger.py --format md --out reports/claim_refusal_ledger_2026.md
    python scripts/claim_refusal_ledger.py --update-md reports/claim_refusal_2026.md
    python scripts/claim_refusal_ledger.py --last-minutes 30 --as-of 2026-12-08T06:02:00
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from claim_refusal_audit import (  # noqa: E402
    build_events,
    is_noise,
    load_journal,
    normalize_actor,
)

JOURNAL_DEFAULT = ROOT / "data" / "logs" / "journal.jsonl"
SECTION_BEGIN = "<!-- claim-refusal-ledger:begin -->"
SECTION_END = "<!-- claim-refusal-ledger:end -->"

GAP_MINUTES_DEFAULT = 10
WINDOW_MINUTES_DEFAULT = 10
MIN_WINDOW_EVENTS_DEFAULT = 8


class NoData(Exception):
    """journal 读不出 / 为空 / 指定范围内没有事件 —— 不能当成 0。"""


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _fmt_minutes(seconds: float) -> str:
    return f"{seconds / 60.0:.1f}"


def _win(start: str) -> str:
    """12-07 12:40：跨日的窗口列表不能只给时分。"""
    return f"{start[5:10]} {start[11:16]}"


# ---------------------------------------------------------------- 读取


def read_refusals(
    journal: Path, *, include_noise: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读 journal → claim_refused 事件（复用 claim_refusal_audit 的解析与回声去重）。"""
    if not journal.exists():
        raise NoData(f"journal 不存在：{journal}")
    rows, plain, stats = load_journal(journal)
    if not rows and not plain:
        raise NoData(f"journal 为空或没有可解析行：{journal}")
    events, dedup = build_events(rows, plain)
    noise = [e for e in events if is_noise(e)]
    kept = [e for e in events if include_noise or not is_noise(e)]
    kept = [e for e in kept if str(e.get("ts") or "")]
    meta = {
        "journal": str(journal),
        "journal_lines": dict(stats),
        "dedup": dict(dedup),
        "noise_excluded": 0 if include_noise else len(noise),
        "refusals": len(kept),
    }
    return kept, meta


def collect_successes(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """rc=0 的 claim / fallback：用来判断某条链中间是不是已经认领成功。"""
    import re

    pat = re.compile(r"EVT=claim(?:[ _a-z]*)? by=(?P<by>\S*) id=(?P<id>\S*) rc=(?P<rc>-?\d+) at=(?P<at>\S*)")
    out: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("action") or "") not in {"claim", "fallback"}:
            continue
        m = pat.search(str(row.get("detail") or ""))
        if not m or m["rc"] != "0":
            continue
        at = m["at"].split("｜")[0].split("|")[0].strip()
        if not at:
            continue
        try:
            _ts(at)
        except ValueError:
            continue
        out.append({"actor": normalize_actor(m["by"]), "target": m["id"], "ts": at})
    return out


def load_successes(journal: Path) -> list[dict[str, Any]]:
    if not journal.exists():
        return []
    rows, _plain, _stats = load_journal(journal)
    return collect_successes(rows)


# ---------------------------------------------------------------- 分桶与重试链


def build_runs(
    events: list[dict[str, Any]],
    success_times: list[datetime],
    gap_minutes: float,
) -> list[dict[str, Any]]:
    """把同一桶的被拒事件排成重试链。链在「间隔过大」或「中间认领成功」处断开。"""
    gap_seconds = gap_minutes * 60.0
    runs: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    prev: datetime | None = None
    for e in sorted(events, key=lambda x: _ts(x["ts"])):
        t = _ts(e["ts"])
        if prev is not None:
            broke = (t - prev).total_seconds() > gap_seconds
            if not broke:
                broke = any(prev < s < t for s in success_times)
            if broke:
                runs.append(current)
                current = []
        current.append(e)
        prev = t
    if current:
        runs.append(current)

    out: list[dict[str, Any]] = []
    for group in runs:
        start, end = group[0]["ts"], group[-1]["ts"]
        seconds = max(0.0, (_ts(end) - _ts(start)).total_seconds())
        out.append({
            "start": start,
            "end": end,
            "count": len(group),
            "seconds": seconds,
            "families": dict(Counter(e["family"] for e in group)),
        })
    return out


def build_buckets(
    events: list[dict[str, Any]],
    successes: list[dict[str, Any]],
    gap_minutes: float = GAP_MINUTES_DEFAULT,
) -> list[dict[str, Any]]:
    succ_index: dict[tuple[str, str], list[datetime]] = defaultdict(list)
    for s in successes:
        succ_index[(normalize_actor(s["actor"]), s["target"])].append(_ts(s["ts"]))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        groups[(normalize_actor(e["caller"]), e["target"])].append(e)

    buckets: list[dict[str, Any]] = []
    for (actor, target), items in groups.items():
        runs = build_runs(items, succ_index.get((actor, target), []), gap_minutes)
        by_family = Counter(e["family"] for e in items)
        by_rc = Counter("rc%s" % e["rc"] for e in items)
        wall = sum(r["seconds"] for r in runs)
        buckets.append({
            "actor": actor,
            "target": target,
            "count": len(items),
            "first": min(e["ts"] for e in items),
            "last": max(e["ts"] for e in items),
            "span_minutes": round((_ts(max(e["ts"] for e in items))
                                   - _ts(min(e["ts"] for e in items))).total_seconds() / 60.0, 1),
            "chains": len(runs),
            "longest_chain": max((r["count"] for r in runs), default=0),
            "wall_seconds": round(wall, 1),
            "rc7": int(by_rc.get("rc7", 0)),
            "rc5": int(by_rc.get("rc5", 0)),
            "other": len(items) - int(by_rc.get("rc7", 0)) - int(by_rc.get("rc5", 0)),
            "families": dict(by_family),
            "runs": runs,
        })
    buckets.sort(key=lambda b: (-b["count"], b["actor"], b["target"]))
    return buckets


def actor_totals(buckets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按路（tick）汇总：被拒次数、碰过的任务数、最长链、墙钟上界。"""
    agg: dict[str, dict[str, Any]] = {}
    for b in buckets:
        a = agg.setdefault(b["actor"], {"actor": b["actor"], "count": 0, "tasks": 0,
                                        "longest_chain": 0, "wall_seconds": 0.0,
                                        "rc7": 0, "rc5": 0})
        a["count"] += b["count"]
        a["tasks"] += 1
        a["longest_chain"] = max(a["longest_chain"], b["longest_chain"])
        a["wall_seconds"] += b["wall_seconds"]
        a["rc7"] += b["rc7"]
        a["rc5"] += b["rc5"]
    out = list(agg.values())
    out.sort(key=lambda x: (-x["count"], x["actor"]))
    return out


# ---------------------------------------------------------------- 时间切片


def _hour_key(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H")


def split_by_hour(start: datetime, end: datetime) -> list[tuple[str, float]]:
    """把 [start, end) 按整点切开；跨小时的重试链不会整段记到起始小时。"""
    out: list[tuple[str, float]] = []
    cur = start
    while cur < end:
        nxt = cur.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        seg_end = min(nxt, end)
        out.append((_hour_key(cur), (seg_end - cur).total_seconds()))
        cur = seg_end
    return out


def hourly_from_events(
    events: list[dict[str, Any]], buckets: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for e in events:
        counts[_hour_key(_ts(e["ts"]))]["count"] += 1
        if e["rc"] == 7:
            counts[_hour_key(_ts(e["ts"]))]["rc7"] += 1
        elif e["rc"] == 5:
            counts[_hour_key(_ts(e["ts"]))]["rc5"] += 1
        else:
            counts[_hour_key(_ts(e["ts"]))]["other"] += 1

    walls: dict[str, float] = defaultdict(float)
    chains: dict[str, int] = defaultdict(int)
    for b in buckets:
        for r in b["runs"]:
            for hour, secs in split_by_hour(_ts(r["start"]), _ts(r["end"])):
                walls[hour] += secs
                chains[hour] += 1

    rows = []
    for hour in sorted(counts):
        c = counts[hour]
        rows.append({
            "hour": hour,
            "count": c["count"],
            "rc7": c["rc7"],
            "rc5": c["rc5"],
            "other": c["other"],
            "wall_seconds": round(walls.get(hour, 0.0), 1),
            "chains": chains.get(hour, 0),
        })
    return rows


def saturation_windows(
    events: list[dict[str, Any]],
    window_minutes: int = WINDOW_MINUTES_DEFAULT,
    min_events: int = MIN_WINDOW_EVENTS_DEFAULT,
) -> dict[str, Any]:
    """按固定窗长（对齐整点）切窗，列出饱和窗 + 全窗峰值。"""
    per_window: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "rc7": 0, "rc5": 0, "other": 0, "actors": set()}
    )
    for e in events:
        t = _ts(e["ts"])
        minute = (t.minute // window_minutes) * window_minutes
        start = t.replace(minute=minute, second=0, microsecond=0)
        w = per_window[start.strftime("%Y-%m-%dT%H:%M")]
        w["count"] += 1
        if e["rc"] == 7:
            w["rc7"] += 1
        elif e["rc"] == 5:
            w["rc5"] += 1
        else:
            w["other"] += 1
        w["actors"].add(normalize_actor(e["caller"]))

    windows = []
    for start, w in sorted(per_window.items()):
        windows.append({
            "start": start,
            "end": (_ts(start) + timedelta(minutes=window_minutes)).strftime("%Y-%m-%dT%H:%M"),
            "count": w["count"],
            "rc7": w["rc7"],
            "rc5": w["rc5"],
            "other": w["other"],
            "actors": sorted(w["actors"]),
        })
    flagged = [w for w in windows if w["count"] >= min_events]
    peak = max(windows, key=lambda w: w["count"]) if windows else None
    return {
        "window_minutes": window_minutes,
        "min_events": min_events,
        "flagged": flagged,
        "peak": peak,
        "all_count": len(windows),
    }


# ---------------------------------------------------------------- 汇总


def summarize(
    events: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    gap_minutes: float = GAP_MINUTES_DEFAULT,
    window_minutes: int = WINDOW_MINUTES_DEFAULT,
    min_events: int = MIN_WINDOW_EVENTS_DEFAULT,
    top: int = 15,
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not events:
        raise NoData("统计范围内没有 claim_refused 事件")
    successes: list[dict[str, Any]] = meta.pop("_successes", [])
    buckets = build_buckets(events, successes, gap_minutes)
    hourly = hourly_from_events(events, buckets)
    windows = saturation_windows(events, window_minutes, min_events)
    by_family = Counter(e["family"] for e in events)
    by_day = Counter(e["day"] for e in events)
    total_wall = sum(b["wall_seconds"] for b in buckets)
    return {
        "schema": 1,
        "generated_at": datetime.now().replace(microsecond=0).isoformat(),
        "scope": scope or {},
        "gap_minutes": gap_minutes,
        "journal": meta,
        "totals": {
            "refusals": len(events),
            "days": dict(sorted(by_day.items())),
            "by_family": dict(by_family),
            "rc7_slot_full": sum(1 for e in events if e["rc"] == 7),
            "rc5_taken_by": sum(1 for e in events if e["rc"] == 5),
            "actors": len({normalize_actor(e["caller"]) for e in events}),
            "buckets": len(buckets),
            "chains": sum(b["chains"] for b in buckets),
            "longest_chain": max((b["longest_chain"] for b in buckets), default=0),
            "wall_seconds": round(total_wall, 1),
            "wall_minutes": round(total_wall / 60.0, 1),
        },
        "actors": actor_totals(buckets)[:top],
        "buckets": buckets[:top],
        "hourly": hourly,
        "windows": {
            "window_minutes": windows["window_minutes"],
            "min_events": windows["min_events"],
            "flagged": windows["flagged"],
            "peak": windows["peak"],
            "all_count": windows["all_count"],
        },
    }


def _scope_label(scope: dict[str, Any]) -> str:
    if not scope:
        return "全部历史"
    if scope.get("last_minutes") and scope.get("as_of"):
        return f"{scope['as_of']} 前 {scope['last_minutes']} 分钟"
    if scope.get("day"):
        return f"{scope['day']} 全天"
    return "全部历史"


def render_markdown(report: dict[str, Any]) -> str:
    t = report["totals"]
    j = report["journal"]
    lines = [
        SECTION_BEGIN,
        "",
        "## 七、白干账：按 tick 的被拒次数、重试链与墙钟上界（q-835 续 q-667）",
        "",
        f"> 只读增量。生成于 {report['generated_at']}；范围：{_scope_label(report['scope'])}；"
        f"数据源 `{j['journal']}`。与 q-667 的分工：§1–§6 答「为什么被拒」，本节答"
        "「被拒把哪一路的墙钟切成多少段、每段多长」——两者共用同一份 journal 解析"
        "（`scripts/claim_refusal_audit.load_journal/build_events`），不另造口径。",
        "",
        "### 7.1 总览",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 被拒事件 | **{t['refusals']}** 条（按日 {t['days']}） |",
        f"| rc=7 并发已满 | {t['rc7_slot_full']} |",
        f"| rc=5 TAKEN_BY | {t['rc5_taken_by']} |",
        f"| 其他族 | {t['refusals'] - t['rc7_slot_full'] - t['rc5_taken_by']} |",
        f"| 涉及的 tick | {t['actors']} 路 |",
        f"| (路, 任务) 桶 | {t['buckets']} 个 |",
        f"| 重试链 | {t['chains']} 条（断链口径：相邻间隔 > {report['gap_minutes']} 分钟或中间认领成功） |",
        f"| 最长连续被拒 | **{t['longest_chain']} 次** |",
        f"| 墙钟上界合计 | **{t['wall_minutes']} 分钟**（链内相邻重试间隔求和，不含单次调用耗时与末次失败后的退避） |",
        f"| journal 坏行 / 非 JSON 文本行 | {j['journal_lines'].get('bad_json', 0)} / {j['journal_lines'].get('other_text', 0)} |",
        f"| plaintext EVT 回声去重 / 孤儿补录 | {j['dedup'].get('dup_plaintext', 0)} / {j['dedup'].get('orphan_plaintext', 0)} |",
        f"| self-test 噪声剔除 | {j['noise_excluded']} |",
        "",
        "### 7.2 被拒最多的 tick（按路汇总）",
        "",
        "| 路 | 被拒 | 碰过的任务 | 最长连续被拒 | 墙钟上界(分钟) | rc=7 | rc=5 |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in report["actors"]:
        lines.append(f"| `{a['actor']}` | {a['count']} | {a['tasks']} | {a['longest_chain']} "
                     f"| {_fmt_minutes(a['wall_seconds'])} | {a['rc7']} | {a['rc5']} |")

    lines += [
        "",
        "### 7.3 (路, 任务) 桶明细",
        "",
        "| 路 | 任务 | 被拒 | 首次 | 末次 | 跨度(分) | 链数 | 最长连续 | 墙钟上界(分) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for b in report["buckets"]:
        lines.append(
            f"| `{b['actor']}` | `{b['target']}` | {b['count']} | {b['first'][5:10]} {b['first'][11:19]} | "
            f"{b['last'][11:19]} | {b['span_minutes']} | {b['chains']} | "
            f"{b['longest_chain']} | {_fmt_minutes(b['wall_seconds'])} |"
        )

    lines += [
        "",
        "### 7.4 按小时：被拒与墙钟上界",
        "",
        "| 小时 | 被拒 | rc=7 | rc=5 | 其他 | 活跃链 | 墙钟上界(分) |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in report["hourly"]:
        lines.append(
            f"| {h['hour'].replace('T', ' ')} | {h['count']} | {h['rc7']} | {h['rc5']} | "
            f"{h['other']} | {h['chains']} | {_fmt_minutes(h['wall_seconds'])} |"
        )

    w = report["windows"]
    lines += [
        "",
        f"### 7.5 并发饱和时段（{w['window_minutes']} 分钟窗，阈值 ≥{w['min_events']} 条）",
        "",
    ]
    if w["flagged"]:
        lines += [
            "| 窗口 | 被拒 | rc=7 | rc=5 | 其他 | 参与的路 |",
            "|---|---|---|---|---|---|",
        ]
        for x in w["flagged"]:
            lines.append(
                f"| {_win(x['start'])}–{x['end'][11:16]} | {x['count']} | {x['rc7']} | "
                f"{x['rc5']} | {x['other']} | {len(x['actors'])} 路 |"
            )
    else:
        lines.append(f"无窗口达到 {w['min_events']} 条。")
    if w["peak"]:
        lines.append(
            f"\n峰值窗：{_win(w['peak']['start'])}–{w['peak']['end'][11:16]} "
            f"{w['peak']['count']} 条（rc=7 {w['peak']['rc7']}、rc=5 {w['peak']['rc5']}、"
            f"其他 {w['peak']['other']}，{len(w['peak']['actors'])} 路）。"
        )

    lines += [
        "",
        "### 7.6 口径与局限",
        "",
        "1. 墙钟上界是「相邻重试间隔求和」，把两次尝试之间的等待也算进去，**不猜**单次 "
        "`queue.claim` 的执行耗时；因此真实白干时长 ≤ 本数字的界，而不是等号。",
        "2. 断链默认 10 分钟：超过即认为这一路已经放弃或去做别的活，另起一条链；这个阈值是本脚本"
        "选的，不是 journal 里的事实，改 `--gap-minutes` 会改所有链数与上界。",
        "3. 只有 journal 一份数据源：被拒事件有 plaintext 回声与被合并的 warn，"
        "已按 (by, id, rc, at) 去重；坏行只计数不冒充事件。",
        "4. journal 是活的，重跑数字会变；报告里的数字是生成时刻的回放值。",
        "",
        SECTION_END,
        "",
    ]
    return "\n".join(lines)


def splice_section(existing: str, block: str) -> str:
    """把带标记的块替换进已有报告；没有标记就追加到末尾（幂等）。"""
    if SECTION_BEGIN in existing and SECTION_END in existing:
        pre = existing[: existing.index(SECTION_BEGIN)]
        post = existing[existing.index(SECTION_END) + len(SECTION_END):]
        return pre.rstrip("\n") + "\n\n" + block.rstrip("\n") + "\n" + post
    return existing.rstrip("\n") + "\n\n" + block.strip("\n") + "\n"


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="claim_refused 白干账（只读）")
    p.add_argument("--journal", default=str(JOURNAL_DEFAULT))
    p.add_argument("--day", help="只算某一天（YYYY-MM-DD）")
    p.add_argument("--last-minutes", type=int, help="只看最近 N 分钟（需配合 --as-of 或取当前时间）")
    p.add_argument("--as-of", help="窗口终点（ISO 时间）；缺省取 journal 末条事件时间")
    p.add_argument("--gap-minutes", type=float, default=GAP_MINUTES_DEFAULT,
                   help="断链阈值，默认 10 分钟")
    p.add_argument("--window-minutes", type=int, default=WINDOW_MINUTES_DEFAULT,
                   help="饱和窗长度，默认 10 分钟")
    p.add_argument("--min-window-events", type=int, default=MIN_WINDOW_EVENTS_DEFAULT,
                   help="饱和窗条数阈值，默认 8")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--include-noise", action="store_true", help="保留 smoke/self-test 噪声")
    p.add_argument("--format", choices=["md", "json"], default="md")
    p.add_argument("--out", help="写报告文件")
    p.add_argument("--update-md", help="把带标记的 §7 块替换/追加进既有 md 报告")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    journal = Path(args.journal)
    try:
        events, meta = read_refusals(journal, include_noise=args.include_noise)
        scope: dict[str, Any] = {}
        if args.last_minutes:
            as_of = _ts(args.as_of) if args.as_of else max(_ts(e["ts"]) for e in events)
            start = as_of - timedelta(minutes=args.last_minutes)
            events = [e for e in events if start < _ts(e["ts"]) <= as_of]
            scope = {"last_minutes": args.last_minutes, "as_of": as_of.isoformat()}
        elif args.day:
            events = [e for e in events if e["day"] == args.day]
            scope = {"day": args.day}
        if not events:
            raise NoData(f"统计范围内没有 claim_refused 事件（{_scope_label(scope)}）")
        meta["_successes"] = load_successes(journal)
        report = summarize(
            events, meta,
            gap_minutes=args.gap_minutes,
            window_minutes=args.window_minutes,
            min_events=args.min_window_events,
            top=args.top,
            scope=scope,
        )
    except NoData as exc:
        print(f"READ_FAILED: {exc}")
        return 4

    text = (json.dumps(report, ensure_ascii=False, indent=2)
            if args.format == "json" else render_markdown(report))
    if args.out:
        Path(args.out).write_text(text + ("\n" if not text.endswith("\n") else ""), encoding="utf-8")
        print(f"WROTE {args.out}")
    if args.update_md:
        path = Path(args.update_md)
        block = render_markdown(report)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        path.write_text(splice_section(existing, block), encoding="utf-8")
        print(f"UPDATED {path}")
    if not args.out and not args.update_md:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
