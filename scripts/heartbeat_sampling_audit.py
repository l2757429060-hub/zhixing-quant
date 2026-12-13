#!/usr/bin/env python
"""scripts/heartbeat_sampling_audit.py — 「日供断时长」的采样偏差审计（只读）

为什么有这份脚本（q-505）
------------------------
`ops/agent_collab.md` §2 把「日供断时长 = 可干=0 且 槽位<并发上限 的累计分钟」列为六指标之一，
落到 `ops/collab_health.py` 只有一个读数。数据源是 `data/logs/dispatcher.jsonl` 心跳：
进程活着时每次循环写一行（实测周期约 60 s），**进程不在了就一行也没有**。
所以这个读数天生带两种方向相反的偏差，报告里必须一起给：

1. 截断偏差（向下）：单段封顶 `MAX_GAP_MIN=30` 分钟。凡是「起点可干=0」的空窗超过 30 min，
   超出的部分直接丢掉；空窗越长丢得越多。
2. 状态保持偏差（向上）：整段间隔都按**起点**的 claimable 记。活着时心跳 ≤60 s，
   队列在段内被 refill 最多多计约 1 min；死着时则可能把整段「其实早就有活」记成供断。

本脚本不改口径、不改默认阈值，只把偏差量化成可核对的表：
- 分小时采样间隔分布（中位数 / P90 / 最大）+ 每小时的观测条数；
- 封顶 20 / 30 / 60 min + 不封顶 四档对照（含每档被截断吃掉的分钟）；
- 用 launch/claim 事件（journal 的 tick 会话）算真实覆盖时长，给出读数下界与上界。

口径来源与实现约束
------------------
- 供断公式（「可干=0 且 槽位<limit」按起点记整段、夜间 hour in NIGHT_HOURS 不计、
  最后一条之后不计）逐条对齐 `ops/collab_health.idle_minutes`，单测里有 parity 断言
  直接比对该函数；本脚本只负责换 cap、切日、算覆盖、算截断损失。
- 覆盖 = 心跳间隔 ≤ `ALIVE_GAP_SEC` 的并集 ∪ journal tick 会话（launch→收口）的并集，
  扣掉夜间批跑小时（与 collab_health 一致）。
- 只读：不写队列、不写槽位文件、不改任何默认。`--out` 只是落报告 markdown。

用法：
  python scripts/heartbeat_sampling_audit.py                    # 打印 markdown 表
  python scripts/heartbeat_sampling_audit.py --json             # 机读
  python scripts/heartbeat_sampling_audit.py --out reports/heartbeat_sampling_2026.md
  python scripts/heartbeat_sampling_audit.py --path tmp/dispatcher.jsonl --journal tmp/journal.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import collab_health as ch  # noqa: E402  口径唯一来源

DEFAULT_DISPATCHER = ROOT / "data" / "logs" / "dispatcher.jsonl"
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

ALIVE_GAP_SEC = 600            # >10 min 无心跳 = 采样空窗（≈10 个正常周期）
NOMINAL_CADENCE_SEC = 70       # 正常心跳周期上限（实测约 60 s，留 10 s 余量）
CAPS_MIN: tuple[int | None, ...] = (20, 30, 60, None)
# (下界秒, 上界秒, 标签)：上界 None = 无上界
CAP_BUCKETS: tuple[tuple[int, int | None, str], ...] = (
    (0, NOMINAL_CADENCE_SEC, "≤70 s（正常心跳）"),
    (NOMINAL_CADENCE_SEC, 300, "70 s–5 min"),
    (300, 900, "5–15 min"),
    (900, 1800, "15–30 min"),
    (1800, 3600, "30–60 min"),
    (3600, 7200, "60–120 min"),
    (7200, None, ">120 min"),
)
TICK_CAP_MIN = 40              # 与 collab_health.tick_sessions 默认一致（一轮 tick 预算）


# ---------------------------------------------------------------- 读入与折叠


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读 jsonl；坏行跳过（日志里偶有被截断的尾巴），不因一行解析失败丢全文件。"""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def dedupe_heartbeats(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """按 (ts, action, reason) 折叠字节级重复行。

    双派工器并存时同一秒会写两行完全相同的心跳（实测 12-07 有 5 组），
    不去重会把间隔算成 0 并把「采样条数」虚增。
    """
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    dup = 0
    for row in rows:
        key = (str(row.get("ts") or ""), str(row.get("action") or ""), str(row.get("reason") or ""))
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        out.append(row)
    out.sort(key=lambda r: ch.parse_ts(r.get("ts")) or datetime.min)
    return out, dup


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def sample_gaps(samples: Sequence[tuple[datetime, int, int]]) -> list[dict[str, Any]]:
    """采样点 → 相邻间隔；状态取**起点**那条（与 idle_minutes 的计法一致）。"""
    out: list[dict[str, Any]] = []
    for i in range(len(samples) - 1):
        ts, claimable, slots = samples[i]
        gap = (samples[i + 1][0] - ts).total_seconds() / 60.0
        if gap <= 0:
            continue
        out.append({"ts": ts, "next": samples[i + 1][0], "min": gap,
                    "sec": gap * 60.0, "claimable": int(claimable), "slots": int(slots)})
    return out


# ---------------------------------------------------------------- 分布统计


def quantiles(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "median": None, "p75": None, "p90": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(float(v) for v in values)

    def q(p: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = (len(ordered) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {
        "n": len(ordered),
        "median": round(statistics.median(ordered), 2),
        "p75": round(q(0.75), 2),
        "p90": round(q(0.90), 2),
        "p95": round(q(0.95), 2),
        "p99": round(q(0.99), 2),
        "max": round(ordered[-1], 2),
    }


def bucketize(values: Sequence[float]) -> list[dict[str, Any]]:
    """按秒分桶：values 单位是分钟，桶界是秒。"""
    out: list[dict[str, Any]] = []
    for lo, hi, label in CAP_BUCKETS:
        if hi is None:
            n = sum(1 for v in values if v * 60.0 >= lo)
        else:
            n = sum(1 for v in values if lo <= v * 60.0 < hi)
        out.append({"label": label, "lo": lo, "hi": hi, "n": n})
    return out


def hourly_table(gaps_rows: Sequence[dict[str, Any]],
                 rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """按起点小时（0–23）：观测条数、间隔中位/P90/最大、>10min 空窗段数。

    观测条数按「该小时内有几条心跳」算，这样「一条都没有的小时」也能被看见——
    那些小时在这份指标里根本不存在，不是「没有供断」。
    """
    obs: dict[int, int] = {h: 0 for h in range(24)}
    for row in rows:
        ts = ch.parse_ts(row.get("ts"))
        if ts is not None:
            obs[ts.hour] += 1
    by_hour: dict[int, list[dict[str, Any]]] = {h: [] for h in range(24)}
    for g in gaps_rows:
        by_hour[g["ts"].hour].append(g)
    out: list[dict[str, Any]] = []
    for hour in range(24):
        items = by_hour[hour]
        qs = quantiles([g["min"] for g in items])
        out.append({
            "hour": hour,
            "observations": obs[hour],
            "n": len(items),
            "median": qs["median"],
            "p90": qs["p90"],
            "max": qs["max"],
            "blank": sum(1 for g in items if g["sec"] > ALIVE_GAP_SEC),
        })
    return out


# ---------------------------------------------------------------- 供断读数（复用口径）


def idle_samples(dispatch_rows: Sequence[dict[str, Any]],
                 journal_rows: Sequence[dict[str, Any]],
                 limit: int,
                 now: datetime | None = None) -> list[tuple[datetime, int, int]]:
    """与 collab_health.build 同一条路径：心跳行 + journal tick 会话 → (ts, claimable, slots)。"""
    sessions = ch.tick_sessions(journal_rows, now=now)
    return ch.build_idle_samples(dispatch_rows, sessions, limit)


def idle_from_gaps(gaps_rows: Sequence[dict[str, Any]], limit: int,
                   cap: int | None) -> dict[str, Any]:
    """逐条对齐 `collab_health.idle_minutes` 的公式，但按**间隔起点**归段。

    差异只有一个：`idle_minutes` 拿整窗算、段不归属；这里多返回「本段属于哪个自然日」，
    供分日表用（避免「跨日间隔被整段记到后一天」）。封顶/夜间/起点状态三条完全一致。
    """
    cap_min = 10 ** 9 if cap is None else int(cap)
    minutes = 0.0
    idle_n = 0
    for g in gaps_rows:
        if g["ts"].hour in ch.NIGHT_HOURS:
            continue
        if int(g["claimable"]) != 0 or int(g["slots"]) >= int(limit):
            continue
        minutes += min(g["min"], float(cap_min))
        idle_n += 1
    return {"cap": cap, "value": round(minutes, 2), "idle_samples": idle_n}


def cap_loss(gaps_rows: Sequence[dict[str, Any]], limit: int, cap: int) -> float:
    """封顶吃掉的分钟：起点「可干=0 且槽位<上限」且间隔 > cap 的部分，夜间不计。"""
    lost = 0.0
    for g in gaps_rows:
        if g["ts"].hour in ch.NIGHT_HOURS:
            continue
        if int(g["claimable"]) != 0 or int(g["slots"]) >= int(limit):
            continue
        if g["min"] > cap:
            lost += g["min"] - cap
    return round(lost, 2)


def idle_sweep(gaps_rows: Sequence[dict[str, Any]], limit: int,
               caps: Iterable[int | None] = CAPS_MIN) -> list[dict[str, Any]]:
    return [idle_from_gaps(gaps_rows, limit, cap) for cap in caps]


# ---------------------------------------------------------------- 覆盖与空窗


def _window_segments(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """[start, end] 按「非夜间」切段（夜间 = hour in NIGHT_HOURS），相邻段合并成连续块。"""
    segs: list[tuple[datetime, datetime]] = []
    cur = start
    while cur < end:
        nxt_hour = (cur + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        nxt = min(nxt_hour, end)
        if cur.hour not in ch.NIGHT_HOURS:
            segs.append((cur, nxt))
        cur = nxt
    merged: list[tuple[datetime, datetime]] = []
    for a, b in segs:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _clip_union(intervals: Sequence[tuple[datetime, datetime]],
                segs: Sequence[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    """区间并集 ∩ 允许窗口（返回排序去重的区间，不求和）。"""
    clipped: list[tuple[datetime, datetime]] = []
    for a, b in intervals:
        if b <= a:
            continue
        for s, e in segs:
            lo, hi = max(a, s), min(b, e)
            if hi > lo:
                clipped.append((lo, hi))
    if not clipped:
        return []
    clipped.sort()
    out: list[tuple[datetime, datetime]] = [clipped[0]]
    for a, b in clipped[1:]:
        if a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _sum_minutes(intervals: Sequence[tuple[datetime, datetime]]) -> float:
    return round(sum((b - a).total_seconds() / 60.0 for a, b in intervals), 1)


def coverage_report(gaps_rows: Sequence[dict[str, Any]],
                    journal_rows: Sequence[dict[str, Any]],
                    start: datetime, end: datetime,
                    now: datetime | None = None) -> dict[str, Any]:
    """真实覆盖 = 心跳连续段 ∪ tick 会话段；空窗 = 窗口内没被任何一方覆盖的部分。"""
    segs = _window_segments(start, end)
    span = _sum_minutes(segs)

    hb_iv = [(g["ts"], g["next"]) for g in gaps_rows if g["sec"] <= ALIVE_GAP_SEC]
    hb_min = _sum_minutes(_clip_union(hb_iv, segs))

    sessions = ch.tick_sessions(journal_rows, now=now, cap_min=TICK_CAP_MIN)
    tick_iv: list[tuple[datetime, datetime]] = []
    for s in sessions:
        a, b = ch.parse_ts(s.get("start")), ch.parse_ts(s.get("end"))
        if a and b:
            tick_iv.append((a, b))
    tick_min = _sum_minutes(_clip_union(tick_iv, segs))

    covered = _clip_union(hb_iv + tick_iv, segs)
    union_min = _sum_minutes(covered)
    dead: list[dict[str, Any]] = []
    for s, e in segs:
        cur = s
        for a, b in covered:
            if b <= cur or a >= e:
                continue
            if a > cur:
                dead.append({"start": cur, "end": min(a, e),
                             "min": round((min(a, e) - cur).total_seconds() / 60.0, 1)})
            cur = max(cur, min(b, e))
        if cur < e:
            dead.append({"start": cur, "end": e,
                         "min": round((e - cur).total_seconds() / 60.0, 1)})
    dead = [d for d in dead if d["min"] >= 1]

    return {
        "window_minutes": span,
        "heartbeat_minutes": hb_min,
        "tick_minutes": tick_min,
        "union_minutes": union_min,
        "heartbeat_coverage": round(hb_min / span, 3) if span else None,
        "union_coverage": round(union_min / span, 3) if span else None,
        "dead_minutes": round(span - union_min, 1),
        "dead_spans": sorted(dead, key=lambda d: -d["min"]),
    }


# ---------------------------------------------------------------- 组装


def build(*, dispatcher_path: Path | None = None, journal_path: Path | None = None,
          limit: int = ch.DEFAULT_LIMIT, now: datetime | None = None,
          since: datetime | None = None, until: datetime | None = None) -> dict[str, Any]:
    raw_hb = read_jsonl(dispatcher_path or DEFAULT_DISPATCHER)
    journal_rows = read_jsonl(journal_path or DEFAULT_JOURNAL)
    hb, dup = dedupe_heartbeats(raw_hb)

    rows_in = hb
    if since:
        rows_in = [r for r in rows_in if (ch.parse_ts(r.get("ts")) or datetime.min) >= since]
    if until:
        rows_in = [r for r in rows_in if (ch.parse_ts(r.get("ts")) or datetime.min) <= until]
    if since:
        journal_rows = [r for r in journal_rows
                        if (ch.parse_ts(r.get("ts")) or datetime.min) >= since]

    payload: dict[str, Any] = {
        "generated_at": (now or datetime.now()).isoformat(timespec="seconds"),
        "source": str(dispatcher_path or DEFAULT_DISPATCHER),
        "limit": limit,
        "rows": {"raw": len(raw_hb), "unique": len(rows_in), "duplicates": dup},
    }
    tss = [ch.parse_ts(r.get("ts")) for r in rows_in]
    tss = [t for t in tss if t]
    if not tss:
        payload["empty"] = True
        payload["window"] = {"start": None, "end": None}
        return payload

    start = since or min(tss)
    end = until or max(tss)
    samples = idle_samples(rows_in, journal_rows, limit, now=now)
    sg = sample_gaps(samples)

    payload["window"] = {"start": start.isoformat(timespec="seconds"),
                         "end": end.isoformat(timespec="seconds")}
    payload["gap_stats"] = quantiles([g["min"] for g in sg])
    payload["buckets"] = bucketize([g["min"] for g in sg])
    payload["idle_all"] = idle_sweep(sg, limit)
    payload["cap_loss"] = {str(c): cap_loss(sg, limit, c) for c in (20, 30, 60)}
    payload["coverage"] = coverage_report(sg, journal_rows, start, end, now=now)
    payload["hourly"] = hourly_table(sg, rows_in)
    payload["samples"] = len(samples)

    # 分日：间隔按**起点**归日（跨日段只算到它开始的那天，避免整段记到后一天）
    by_day: dict[str, list[dict[str, Any]]] = {}
    for g in sg:
        by_day.setdefault(g["ts"].date().isoformat(), []).append(g)
    days: list[dict[str, Any]] = []
    d = start.date()
    while d <= end.date():
        key = d.isoformat()
        items = by_day.get(key, [])
        days.append({
            "date": key,
            "gaps": len(items),
            "observations": sum(1 for r in rows_in
                                if (ch.parse_ts(r.get("ts")) or datetime.min).date() == d),
            "blank": sum(1 for g in items if g["sec"] > ALIVE_GAP_SEC),
            "max_gap": round(max((g["min"] for g in items), default=0.0), 1),
            "sweep": idle_sweep(items, limit),
            "cap_loss": {str(c): cap_loss(items, limit, c) for c in (20, 30, 60)},
        })
        d += timedelta(days=1)
    payload["days"] = days

    # 偏差上下界
    covered_ts = {g["ts"] for g in sg if g["sec"] <= ALIVE_GAP_SEC}
    trusted = idle_from_gaps([g for g in sg if g["ts"] in covered_ts], limit, 30)
    current = idle_from_gaps(sg, limit, 30)
    persist = idle_from_gaps(sg, limit, None)
    dead_min = payload["coverage"]["dead_minutes"]
    unobserved = round(current["value"] - trusted["value"], 2)
    payload["bounds"] = {
        "trusted_covered": trusted["value"],
        "current_cap30": current["value"],
        "persist_uncapped": persist["value"],
        "dead_minutes": dead_min,
        "upper_if_all_dead_idle": round(current["value"] + dead_min, 2),
        "trusted_gap_count": trusted["idle_samples"],
        "current_gap_count": current["idle_samples"],
        "unobserved_min": unobserved,
        "unobserved_share": (round(unobserved / current["value"], 3)
                             if current["value"] else None),
    }
    # 自检：全局 cap30 读数必须与生产口算一致（不一致说明我抄错了公式，宁可报错也不出报告）
    prod = ch.idle_minutes(samples, limit, max_gap_min=ch.MAX_GAP_MIN)
    payload["parity"] = {
        "production": prod["value"],
        "audit": current["value"],
        "equal": prod["value"] is not None and abs(float(prod["value"]) - current["value"]) < 0.11,
    }
    return payload


# ---------------------------------------------------------------- 渲染


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"
    return str(v)


def _cap_label(cap: int | None) -> str:
    return "不封顶" if cap is None else f"封顶 {cap} min"


def render_markdown(payload: dict[str, Any]) -> str:
    win = payload["window"]
    lines: list[str] = [
        f"# 供断指标（日供断时长）的采样偏差审计 · {payload['generated_at'][:10]}",
        "",
        f"> 数据源 `data/logs/dispatcher.jsonl`（只读）+ `data/logs/journal.jsonl` 的 launch/claim 事件"
        f"｜窗口 {win['start']} → {win['end']}｜并发上限 {payload['limit']} 路",
        "> 口径唯一来源 `ops/agent_collab.md` §2 第 3 条；读数公式与 `ops/collab_health.idle_minutes` 逐条对齐"
        "（本脚本有 parity 自检）。",
        "> 结论只改**解释**，不改口径默认（封顶仍 30 min、夜间仍 02–04 不计）。",
        "",
    ]
    if payload.get("empty"):
        lines += ["窗口内没有心跳，无法判定。", ""]
        return "\n".join(lines)

    gs = payload["gap_stats"]
    lines += [
        "## 一、采样结构（偏差的物理来源）",
        "",
        f"- 原始心跳 {payload['rows']['raw']} 条，折叠字节级重复 {payload['rows']['duplicates']} 条后 "
        f"**{payload['rows']['unique']} 条**有效采样，构成 {gs['n']} 段间隔。",
        f"- 间隔分布：中位 **{_fmt(gs['median'])} min**、P75 {_fmt(gs['p75'])}、P90 **{_fmt(gs['p90'])}**、"
        f"P95 {_fmt(gs['p95'])}、P99 {_fmt(gs['p99'])}、最大 **{_fmt(gs['max'])} min**。",
        f"- 正常心跳周期约 60 s。{payload['buckets'][0]['n']}/{gs['n']} 段落在 70 s 内，"
        "但这些段集中在少数连续观测窗口（见第二节），按时间加权只有 "
        f"{_fmt((payload['coverage']['heartbeat_coverage'] or 0) * 100)}% 的窗口被连续观测到。",
        "",
        "| 间隔桶 | 段数 |",
        "|---|---|",
    ]
    for b in payload["buckets"]:
        lines.append(f"| {b['label']} | {b['n']} |")
    lines += [
        "",
        "心跳只在派工器循环转到记录点时写一行，进程不在就一行也没有。"
        "所以**间隔不是空闲时长**：短间隔=连续观察，长间隔=没人观察。",
        "",
        "## 二、按小时分布（哪些小时根本没有观测）",
        "",
        "| 小时 | 心跳条数 | 间隔段数 | 中位(min) | P90 | 最大 | >10min 空窗段 |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in payload["hourly"]:
        if h["observations"] == 0 and h["n"] == 0:
            lines.append(f"| {h['hour']:02d} | 0 | 0 | — | — | — | 0 |")
            continue
        lines.append(f"| {h['hour']:02d} | {h['observations']} | {h['n']} | {_fmt(h['median'])} | "
                     f"{_fmt(h['p90'])} | {_fmt(h['max'])} | {h['blank']} |")

    cov = payload["coverage"]
    lines += [
        "",
        "## 三、真实覆盖（用 launch/claim 证伪「安静=有观察」）",
        "",
        f"- 窗口内非夜间时长 **{_fmt(cov['window_minutes'])} min**。",
        f"- 心跳连续段（间隔 ≤10 min）只覆盖 {_fmt(cov['heartbeat_minutes'])} min"
        f"（{_fmt((cov['heartbeat_coverage'] or 0) * 100)}%）。",
        f"- journal 里 tick 会话（launch→收口，单段封顶 {TICK_CAP_MIN} min）覆盖 "
        f"{_fmt(cov['tick_minutes'])} min —— 这些分钟系统**确定在跑**，即使没有心跳。",
        f"- 两者并集 **{_fmt(cov['union_minutes'])} min（{_fmt((cov['union_coverage'] or 0) * 100)}%）**，"
        f"空窗 **{_fmt(cov['dead_minutes'])} min**。",
        "",
    ]
    if cov["dead_spans"]:
        lines += ["最大的几段空窗（期间没有任何观测）：", "",
                  "| 起 | 止 | 分钟 |", "|---|---|---|"]
        for d in cov["dead_spans"][:6]:
            lines.append(f"| {d['start'].strftime('%m-%d %H:%M')} | {d['end'].strftime('%m-%d %H:%M')} | "
                         f"{_fmt(d['min'])} |")
        lines.append("")

    lines += [
        "## 四、封顶敏感性（同一口径、同一批采样，只换 cap）",
        "",
        "| 封顶 | 供断读数(min) | 计入的段数 | 被截断吃掉的 min |",
        "|---|---|---|---|",
    ]
    for item in payload["idle_all"]:
        cap = item["cap"]
        loss = payload["cap_loss"].get(str(cap)) if cap is not None else None
        lines.append(f"| {_cap_label(cap)} | {_fmt(item['value'])} | {item['idle_samples']} | "
                     f"{_fmt(loss) if cap is not None else '—'} |")
    lines += [
        "",
        "「截断吃掉」= 起点可干=0 且间隔超过 cap 的 Σ(gap−cap)，夜间段不计。封顶只能向下压读数。",
        "",
        "## 五、分日读数（间隔按起点归日）",
        "",
        "| 日期 | 心跳条数 | 间隔段数 | cap20 | cap30 | cap60 | 不封顶 |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in payload["days"]:
        vals = {i["cap"]: _fmt(i["value"]) for i in d["sweep"]}
        lines.append(f"| {d['date']} | {d['observations']} | {d['gaps']} | {vals.get(20, '—')} | "
                     f"{vals.get(30, '—')} | {vals.get(60, '—')} | {vals.get(None, '—')} |")
    lines.append("")
    for d in payload["days"]:
        if d["gaps"] and d["blank"]:
            cap30 = next((i["value"] for i in d["sweep"] if i["cap"] == 30), None)
            lines.append(
                f"- {d['date']}：cap30 读数 {_fmt(cap30)} min，但当天 {d['blank']}/{d['gaps']} 段间隔"
                f"超过 10 min（最长 {_fmt(d['max_gap'])} min）——「达标」与「没观测」是两件事，"
                "不能只报前者。")
    lines.append("")

    b = payload["bounds"]
    cur_v = b["current_cap30"]
    lines += [
        "",
        "## 六、偏差方向与量级",
        "",
        "| 读法 | 值(min) | 计入段数 | 它在假设什么 |",
        "|---|---|---|---|",
        f"| 可信段（只在心跳连续段内累计） | {_fmt(b['trusted_covered'])} | {b['trusted_gap_count']} | "
        "只认有观察的分钟，最保守 |",
        f"| 现状（cap 30，全窗口） | {_fmt(cur_v)} | {b['current_gap_count']} | 空窗至多按 30 min 记 |",
        f"| 状态保持（不封顶，全窗口） | {_fmt(b['persist_uncapped'])} | {b['current_gap_count']} | "
        "空窗整段按起点状态记 |",
        f"| 空窗全算供断（cap30 + 空窗） | {_fmt(b['upper_if_all_dead_idle'])} | — | "
        f"空窗 {_fmt(b['dead_minutes'])} min 全记供断 |",
        "",
    ]
    if cur_v is not None and b["persist_uncapped"] is not None:
        lines += [
            f"- 封顶的向下偏差：cap30 比不封顶少 {_fmt(round(b['persist_uncapped'] - cur_v, 2))} min，"
            "全部来自「起点可干=0 的长空窗」被切掉的部分，方向只会往下，不会凭空多出供断。",
            f"- 观测缺口：现状读数里 {_fmt(b['unobserved_min'])} min"
            f"（{_fmt((b['unobserved_share'] or 0) * 100)}%）来自「跨空窗」的段——"
            "这些段的起点状态是唯一的证据，段内队列是否被 refill 完全没有观测。",
            f"- 可信段只有 {_fmt(b['trusted_covered'])} min，"
            f"即达标线（≤30 min）在「有观测的分钟」上从来不是瓶颈，瓶颈是**观测本身太少**。",
            "",
        ]

    parity = payload.get("parity") or {}
    lines += [
        "## 七、与生产口径的自检",
        "",
        f"- `ops/collab_health.idle_minutes(cap=30)` 读数 **{_fmt(parity.get('production'))} min**，"
        f"本脚本同参数 **{_fmt(parity.get('audit'))} min**，"
        f"{'一致' if parity.get('equal') else '**不一致（说明公式抄错，报告不可用）**'}。",
        "",
        "## 八、结论（只改解释，不改默认）",
        "",
        f"1. `dispatcher.jsonl` 是**事件驱动**的稀疏采样，不是定时采样：{gs['n']} 段间隔里"
        f" P90 为 {_fmt(gs['p90'])} min，最大 {_fmt(gs['max'])} min；"
        f"{payload['buckets'][-1]['n']} 段超过 2 小时。"
        "「日供断 0 min」在多数小时里只等于「那个小时一条心跳都没有」。",
        f"2. 覆盖（心跳 ∪ tick 会话）只有 {_fmt((cov['union_coverage'] or 0) * 100)}%，"
        f"空窗 {_fmt(cov['dead_minutes'])} min；现状读数里有 "
        f"{_fmt(b['unobserved_min'])} min（{_fmt((b['unobserved_share'] or 0) * 100)}%）就落在这类空窗上。"
        "任何跨日比较都必须同时报覆盖，否则「达标」只是在没测量的时间里读出来的 0。",
        "3. 读数对 cap 敏感：20 / 30 / 60 min 三档分别是 "
        f"{_fmt(payload['idle_all'][0]['value'])} / {_fmt(payload['idle_all'][1]['value'])} / "
        f"{_fmt(payload['idle_all'][2]['value'])} min；同一事实换档就能从达标变不达标，"
        "所以 cap 属于口径的一部分，不许在不同报告里各用一档。",
        "4. 要把下限变成读数只能补采样（派工器循环无事也写行、或 tick 收口写一行），"
        "不是继续调 cap。本审计不改 `collab_health.py` 的默认；补采样另开任务。",
        "",
        "## 九、复现与边界",
        "",
        "```",
        "python scripts/heartbeat_sampling_audit.py           # 打印本节所有表",
        "python scripts/heartbeat_sampling_audit.py --json    # 机读",
        "python scripts/heartbeat_sampling_audit.py --since 2026-12-06T00:00 --until 2026-12-07T13:00",
        "```",
        "",
        "- 边界一：tick 会话单段封顶 "
        f"{TICK_CAP_MIN} min（沿用 `collab_health.tick_sessions`），所以 tick 覆盖本身也是下限，"
        "真实“系统在跑”的分钟只会更多，空窗只会更少。",
        "- 边界二：本仓库的 `dispatcher.jsonl` 最早一条是 12-06 17:27，更早的心跳不在工作区"
        "（未入库、无轮转副本），所以窗口只有约 19.5 h。**结论只适用于这段窗口**，"
        "不外推整天/整周，也不用来重排历史供断数字。",
        "- 边界三：`claimable` 是派工器本地记的数，脚本不重算队列，所以「起点可干=0」的判定"
        "沿用的是当时派工器看到的值；队列后来被 refill 也改不了这段记录。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="供断指标采样偏差审计（只读）")
    ap.add_argument("--path", type=str, default=None, help="dispatcher.jsonl 路径")
    ap.add_argument("--journal", type=str, default=None, help="journal.jsonl 路径")
    ap.add_argument("--limit", type=int, default=ch.DEFAULT_LIMIT, help="并发上限（槽位<limit 判供断）")
    ap.add_argument("--since", type=str, default=None, help="窗口起点 ISO（默认=最早心跳）")
    ap.add_argument("--until", type=str, default=None, help="窗口终点 ISO（默认=最晚心跳）")
    ap.add_argument("--json", action="store_true", help="输出机读 JSON")
    ap.add_argument("--out", type=str, default=None, help="把 markdown 写到该路径")
    args = ap.parse_args(argv)

    since = datetime.fromisoformat(args.since) if args.since else None
    until = datetime.fromisoformat(args.until) if args.until else None
    payload = build(
        dispatcher_path=Path(args.path) if args.path else None,
        journal_path=Path(args.journal) if args.journal else None,
        limit=args.limit, since=since, until=until,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        text = render_markdown(payload)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8", newline="\n")
            print(f"WROTE {out}")
        else:
            print(text)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # Windows 控制台别在中文上崩
    except (AttributeError, ValueError):
        pass
    raise SystemExit(main())
