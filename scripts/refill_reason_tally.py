"""scripts/refill_reason_tally.py — q-795：watchdog 日志里 REFILL +N/+0 的 24h 供给台账

为什么要这个东西：`ops/queue.py refill` 每 5 分钟被 watchdog 唤起一次，+0 时只打一行
自由文本（q-474 之后才带原因）。要回答「白天为什么没活」，得把这一行行文本按
「结构性无货 / 冷却 / 文件冲突 / 时点闸 / 未知」分桶，否则只能凭印象说「池子空了」。

口径（只读，不写日志、不改 ops、不碰队列）：
- 只认 watchdog 日志里带时间戳的 `refill=REFILL ...` 行；一行 = 一次补货事件。
- `+N`（N>0）= 已补货桶（injected），并合计补进条数。
- `+0` 按下列顺序归因（一条日志可能同时引用多个原因，主桶取「最具体」的那个）：
    1. 时点闸：`时点闸「…」未过` / `not_before … 未到`
    2. 文件冲突：`files 与在跑/在排任务相交`
    3. 冷却/同题：`队列已有同题` / `冷却` / `候选 N 条未落库（同题/冷却/文件冲突）`
       —— apply_candidates 的落库闸只有「同 key 已在队列」与「冷却期已关过」两条，
          files 冲突在生成候选时就被滤掉，所以这行三合一文本按冷却/同题记，证据级
          仍单列「三合一未细分」条数。
    4. 结构性无货：明细为空（backlog 无 open 条目）/ 只有缺 accept / 已够 floor
    5. 未知：旧格式 `+0（候选 N：…）` 完全没有原因字段，或明细里 `原因算不出来`
- 退出码：0 全部归因 / 1 有未知桶 / 2 日志读不出或窗口内没有 REFILL 行。

用法：
    python scripts/refill_reason_tally.py                      # 近 24h，watchdog.log
    python scripts/refill_reason_tally.py --hours 12 --until 2026-12-08T05:10:00
    python scripts/refill_reason_tally.py --log data/logs/watchdog.log --log other.log
    python scripts/refill_reason_tally.py --json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "data" / "logs" / "watchdog.log"

BUCKETS = ["injected", "no_supply", "cooldown", "dup_queued", "file_conflict", "time_gate", "unknown"]
BUCKET_LABEL = {
    "injected": "+N 已补货",
    "no_supply": "结构性无货",
    "cooldown": "冷却期内",
    "dup_queued": "同题已在队列",
    "file_conflict": "文件冲突",
    "time_gate": "时点闸",
    "unknown": "未知",
}
# 主桶优先级：越具体越先，结构性无货只当兜底（明细为空时才是「真没货」）。
PRIMARY_ORDER = ("time_gate", "file_conflict", "cooldown", "dup_queued", "no_supply")

_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]")
_EVENT_RE = re.compile(r"\brefill=REFILL\s*(.*)$")
_ADDED_RE = re.compile(r"^\+(\d+)")
_LEGACY_CANDS_RE = re.compile(r"^\+0（候选\s*\d+")
_NOT_BEFORE_RE = re.compile(r"not_before\s+\S+\s+未到")
# q-814 新增的候选级字段：`skipped 同题 2/冷却 1`（refill 的 +0 摘要里逐条闸留痕后合计）。
_SKIPPED_RE = re.compile(r"skipped\s*同题\s*(\d+)\s*/\s*冷却\s*(\d+)")


@dataclass
class Event:
    ts: datetime
    added: int
    bucket: str
    evidence: tuple[str, ...]
    payload: str
    skips: tuple[int, int] = (0, 0)   # (同题, 冷却)：候选级跳过条数，只有新字段才非零


@dataclass
class Tally:
    since: datetime
    until: datetime
    sources: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        out = {b: 0 for b in BUCKETS}
        for ev in self.events:
            out[ev.bucket] = out.get(ev.bucket, 0) + 1
        return out

    @property
    def zero_events(self) -> int:
        return sum(1 for ev in self.events if ev.added == 0)

    @property
    def added_total(self) -> int:
        return sum(ev.added for ev in self.events)

    def evidence_counts(self) -> dict[str, int]:
        """证据级计数（一行可引用多个原因，不互斥）。"""
        out: dict[str, int] = {}
        for ev in self.events:
            for tag in ev.evidence:
                out[tag] = out.get(tag, 0) + 1
        return out

    def skip_counts(self) -> dict[str, int]:
        """候选级跳过条数（同题/冷却两桶，按 +0 摘要里的新字段累加）。"""
        queued = sum(ev.skips[0] for ev in self.events)
        cooldown = sum(ev.skips[1] for ev in self.events)
        return {"queued": queued, "cooldown": cooldown}


def _skip_tags(m: re.Match[str] | None) -> list[str]:
    """把 `skipped 同题 a/冷却 b` 变成证据标签（两桶各自按候选级拆开）。"""
    if not m:
        return []
    queued, cool = int(m.group(1)), int(m.group(2))
    tags = ["candidate_skipped"]
    if queued:
        tags.append("skip_queued")
    if cool:
        tags.append("skip_cooldown")
    # 主桶挑「更硬」的那条闸：冷却=刚关过，同题=队列里已有；两者都要压过结构性无货。
    if cool:
        tags.append("cooldown")
    elif queued:
        tags.append("dup_queued")
    return tags


def classify_payload(payload: str) -> tuple[str, tuple[str, ...]]:
    """把一行 REFILL 载荷归到一个主桶 + 证据标签。判据见模块 docstring。"""
    m = _ADDED_RE.match(payload)
    added = int(m.group(1)) if m else 0
    if added > 0:
        return "injected", ("injected",)
    sk_m = _SKIPPED_RE.search(payload)

    if "结构性无货" in payload:
        if "原因算不出来" in payload:
            return "unknown", ("reason_error",)
        # 只看「结构性无货」之后的明细：前半句固定写着「同题/冷却/文件冲突」，
        # 让整行参与匹配会把每条时点闸行都误添一条冷却证据。
        detail = payload.split("结构性无货", 1)[1]
        ev: list[str] = []
        if "时点闸" in detail or _NOT_BEFORE_RE.search(detail):
            ev.append("time_gate")
        if "files 与在跑/在排任务相交" in detail:
            ev.append("file_conflict")
        if "队列已有同题" in detail or "冷却" in detail:
            ev.append("cooldown")
        if "缺 accept" in detail:
            ev.append("missing_accept")
        ev.extend(_skip_tags(sk_m))
        if not ev:
            ev.append("no_open_entry")
        for bucket in PRIMARY_ORDER:
            if bucket in ev:
                return bucket, tuple(ev)
        # 只剩缺 accept：有 open 条目但没验收口径，属于结构性供不上货。
        return "no_supply", tuple(ev)

    if "未落库" in payload:
        # q-814 新字段 `skipped 同题 2/冷却 1`：有它就按候选级拆成两桶；
        # 老日志没这个字段，只能记三合一（candidate_skipped），不假装细分。
        tags = _skip_tags(sk_m)
        if not tags:
            return "cooldown", ("candidate_skipped",)
        for bucket in PRIMARY_ORDER:
            if bucket in tags:
                return bucket, tuple(tags)
        return "cooldown", tuple(tags)

    if "队列已够 floor" in payload:
        return "no_supply", ("queue_at_floor",)

    if _LEGACY_CANDS_RE.match(payload):
        return "unknown", ("legacy_format",)

    return "unknown", ("unparsed",)


def parse_events(text: str, since: datetime, until: datetime) -> list[Event]:
    """按行扫描，只留窗口内带时间戳的 REFILL 事件；没有时间戳的行无法定位，跳过。"""
    out: list[Event] = []
    for line in text.splitlines():
        ts_m = _TS_RE.match(line)
        if not ts_m:
            continue
        try:
            ts = datetime.strptime(ts_m.group(1), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if ts < since or ts > until:
            continue
        ev_m = _EVENT_RE.search(line)
        if not ev_m:
            continue
        payload = ev_m.group(1).strip()
        bucket, evidence = classify_payload(payload)
        added_m = _ADDED_RE.match(payload)
        sk_m = _SKIPPED_RE.search(payload)
        out.append(Event(ts=ts, added=int(added_m.group(1)) if added_m else 0,
                         bucket=bucket, evidence=evidence, payload=payload,
                         skips=(int(sk_m.group(1)), int(sk_m.group(2))) if sk_m else (0, 0)))
    return out


def tally(paths: Iterable[Path], since: datetime, until: datetime) -> Tally:
    res = Tally(since=since, until=until)
    for path in paths:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            res.unreadable.append(str(p))
            continue
        res.sources.append(str(p))
        res.events.extend(parse_events(text, since, until))
    res.events.sort(key=lambda e: e.ts)
    return res


def exit_code(res: Tally) -> int:
    if not res.sources or not res.events:
        return 2
    if res.counts.get("unknown", 0) > 0:
        return 1
    return 0


def _pct(n: int, base: int) -> str:
    return f"{(100.0 * n / base):.1f}%" if base else "—"


def to_dict(res: Tally) -> dict[str, Any]:
    counts = res.counts
    return {
        "since": res.since.isoformat(),
        "until": res.until.isoformat(),
        "sources": res.sources,
        "unreadable": res.unreadable,
        "events": len(res.events),
        "plus_events": len(res.events) - res.zero_events,
        "zero_events": res.zero_events,
        "added_total": res.added_total,
        "counts": counts,
        "share_of_zero": {b: (counts[b] / res.zero_events
                               if res.zero_events and b != "injected" else 0.0)
                          for b in BUCKETS},
        "share_of_all": {b: (counts[b] / len(res.events) if res.events else 0.0)
                         for b in BUCKETS},
        "evidence": res.evidence_counts(),
        "skip_counts": res.skip_counts(),
        "unknown_samples": [ev.payload[:120] for ev in res.events
                            if ev.bucket == "unknown"][:3],
        "rc": exit_code(res),
    }


def render(res: Tally, *, samples: int = 3) -> str:
    counts = res.counts
    zero = res.zero_events
    total = len(res.events)
    lines = [
        f"REFILL_TALLY 窗口 {res.since.isoformat(sep=' ')} → {res.until.isoformat(sep=' ')}"
        f"（{(res.until - res.since).total_seconds() / 3600:.1f}h）",
        f"源：{'、'.join(res.sources) or '（无可读日志）'}"
        f"｜不可读 {len(res.unreadable)}：{'、'.join(res.unreadable) or '无'}",
        f"事件 {total}｜+N {total - zero}（合计补进 {res.added_total} 条）｜+0 {zero}",
        "",
        f"{'桶':<16}{'条数':>6}{'占+0':>8}{'占全部':>9}",
    ]
    for b in BUCKETS:
        share_zero = "—" if b == "injected" else _pct(counts[b], zero)
        lines.append(f"{BUCKET_LABEL[b] + '（' + b + '）':<16}{counts[b]:>6}"
                     f"{share_zero:>8}{_pct(counts[b], total):>9}")
    lines.append(f"{'合计':<16}{total:>6}{'100.0%':>8}{'100.0%':>9}")
    ev = res.evidence_counts()
    ev_order = ("time_gate", "file_conflict", "cooldown", "candidate_skipped",
                "skip_queued", "skip_cooldown",
                "no_open_entry", "missing_accept", "queue_at_floor",
                "legacy_format", "reason_error", "unparsed")
    ev_txt = "｜".join(f"{k} {ev[k]}" for k in ev_order if ev.get(k))
    lines.append("")
    lines.append(f"证据级（一行可引用多条，不互斥）：{ev_txt or '无'}")
    skip = res.skip_counts()
    if skip["queued"] or skip["cooldown"]:
        lines.append(f"候选级跳过（按 q-814 新字段拆开）：同题 {skip['queued']} 条｜"
                     f"冷却 {skip['cooldown']} 条")
    if counts.get("unknown"):
        lines.append("未知样本：")
        for ev_obj in [e for e in res.events if e.bucket == "unknown"][:samples]:
            lines.append(f"  - {ev_obj.ts:%Y-%m-%d %H:%M} {ev_obj.payload[:100]}")
    lines.append(f"判定：{'全归因' if not counts.get('unknown') else '有未知桶'}（rc={exit_code(res)}）")
    return "\n".join(lines)


def _parse_dt(raw: str) -> datetime:
    return datetime.fromisoformat(raw.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="watchdog REFILL +N/+0 原因分桶（只读）")
    ap.add_argument("--log", action="append", default=None,
                    help="日志路径，可重复；缺省 data/logs/watchdog.log")
    ap.add_argument("--hours", type=float, default=24.0, help="窗口长度，默认 24h")
    ap.add_argument("--since", default=None,
                    help="窗口左端（ISO 时间）；给了就以它为准，忽略 --hours")
    ap.add_argument("--until", default=None,
                    help="窗口右端（ISO 时间）；缺省取当前系统时间")
    ap.add_argument("--samples", type=int, default=3, help="未知桶样本条数")
    ap.add_argument("--json", action="store_true", help="输出 JSON 而不是表格")
    args = ap.parse_args(argv)

    until = _parse_dt(args.until) if args.until else datetime.now()
    since = _parse_dt(args.since) if args.since else until - timedelta(hours=args.hours)
    paths = [Path(p) for p in (args.log or [str(DEFAULT_LOG)])]
    res = tally(paths, since, until)
    if args.json:
        print(json.dumps(to_dict(res), ensure_ascii=False, indent=2))
    else:
        print(render(res, samples=args.samples))
    return exit_code(res)


if __name__ == "__main__":
    sys.exit(main())
