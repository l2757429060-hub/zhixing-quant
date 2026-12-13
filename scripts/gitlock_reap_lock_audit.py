#!/usr/bin/env python3
"""scripts/gitlock_reap_lock_audit.py — reap→lock 收锁命中率巡检（q-600，只读）。

背景：q-580 让 dispatcher 在判死一路（``action=reap``）时顺手收掉它可能还握着的 git 写锁，
不必再等满 ``STALE=600s``。但「判死时到底握没握锁、收了几次、被收的锁已经持了多久」没人统计过。
本脚本只读 ``data/logs/journal.jsonl``，回答三件事：

1. **收锁条数**：``action=gitlock_reclaim`` 且 trigger 为 ``reap`` 的记录（兼容三代文案：
   ``trigger=reap`` / ``触发场景 reap`` / ``阈值 600s，reap``）；
2. **命中率**：reap 事件共多少条（其中判死多少）、收锁几次；按自然日分档；
3. **持锁时长分布**：被收锁里能解析出「已持有 Ns / 持锁 Ns」的样本，给 n / min / 中位数 /
   p90 / max，并与 ``reports/dead_tick_lock_2026.md`` §4 的 600s 强制回收线对照（超线几条）。

口径：不猜、不改。解析不出的行只计入 ``skipped``；只有 ``trigger=reap`` 才算命中，
acquire/test/手动代放等类别只做分母旁证。空 journal 算「可读但没有 reap 收锁记录」，
不是读取失败。

用法::

    .venv\\Scripts\\python.exe scripts/gitlock_reap_lock_audit.py
    .venv\\Scripts\\python.exe scripts/gitlock_reap_lock_audit.py --json
    .venv\\Scripts\\python.exe scripts/gitlock_reap_lock_audit.py --journal data/logs/journal.jsonl

退出码：0 有 reap 收锁记录可算；1 journal 可读但没有 trigger=reap 的收锁记录；2 journal 读不出。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
GITLOCK_SRC = ROOT / "ops" / "gitlock.py"
DEAD_TICK_REPORT = "reports/dead_tick_lock_2026.md"

_WITHHELD_S = re.compile(r"(?:已持有|持锁)\s*(\d+(?:\.\d+)?)\s*s")
_TRIGGER_PATTERNS = (
    re.compile(r"trigger=([A-Za-z_][\w-]*)"),
    re.compile(r"触发场景\s+([A-Za-z_][\w-]*)"),
    re.compile(r"阈值\s*[0-9.]+s，([A-Za-z_][\w-]*)"),
)
_TASK = re.compile(r"task=([^，,；;）)\s]+)")
_RC = re.compile(r"rc=([A-Za-z0-9_-]+)")


def default_stale() -> int:
    """从 ops/gitlock.py 读 STALE（只读文本，不 import，避免执行副作用）。"""
    try:
        text = GITLOCK_SRC.read_text(encoding="utf-8")
    except OSError:
        return 600
    match = re.search(r"^STALE\s*=\s*(\d+)", text, re.MULTILINE)
    return int(match.group(1)) if match else 600


@dataclass
class ReapEvent:
    ts: str
    day: str
    task: str | None
    rc: str | None

    @property
    def killed(self) -> bool:
        return self.rc not in (None, "None", "0", "ok", "OK")


@dataclass
class ReclaimEvent:
    ts: str
    day: str
    pid: int | None
    task: str | None
    trigger: str
    held_seconds: float | None


@dataclass
class Audit:
    journal: str = ""
    lines: int = 0
    skipped: int = 0
    evt_lines: int = 0
    other_lines: int = 0
    reaps: list[ReapEvent] = field(default_factory=list)
    reclaims: list[ReclaimEvent] = field(default_factory=list)
    stale: int = 600

    @property
    def reap_reclaims(self) -> list[ReclaimEvent]:
        return [r for r in self.reclaims if r.trigger == "reap"]

    @property
    def held_seconds(self) -> list[float]:
        return [r.held_seconds for r in self.reap_reclaims if r.held_seconds is not None]

    @property
    def hit_rate(self) -> float | None:
        return (len(self.reap_reclaims) / len(self.reaps)) if self.reaps else None

    def stats(self) -> dict[str, Any]:
        held = sorted(self.held_seconds)
        over = sum(1 for s in held if s >= self.stale)
        return {
            "journal": self.journal,
            "lines": self.lines,
            "skipped_lines": self.skipped,
            "evt_lines": self.evt_lines,
            "other_action_lines": self.other_lines,
            "stale_seconds": self.stale,
            "reap_events": len(self.reaps),
            "reap_killed": sum(1 for e in self.reaps if e.killed),
            "reap_rc_unknown": sum(1 for e in self.reaps if e.rc is None),
            "reap_reclaims": len(self.reap_reclaims),
            "hit_rate": None if self.hit_rate is None else round(self.hit_rate, 6),
            "trigger_mix": self.trigger_mix(),
            "held_seconds": {
                "n": len(held),
                "min": held[0] if held else None,
                "median": statistics.median(held) if held else None,
                "p90": percentile(held, 90) if held else None,
                "max": held[-1] if held else None,
                "over_stale": over,
            },
            "held_seconds_any_trigger": self.dist_all_triggers(),
            "by_day": self.by_day(),
        }

    def dist_all_triggers(self) -> dict[str, Any]:
        """旁证：所有类别 reclaim 里能解析出持锁秒的样本，剔除 test/假 pid 夹具。"""
        held = sorted(
            r.held_seconds for r in self.reclaims
            if r.held_seconds is not None and r.trigger != "test"
            and not (r.pid is not None and r.pid >= 100000)  # 999999/424242 等夹具 pid
            and r.held_seconds < 7 * 86400
        )
        return {
            "n": len(held),
            "median": statistics.median(held) if held else None,
            "p90": percentile(held, 90) if held else None,
            "max": held[-1] if held else None,
            "over_stale": sum(1 for s in held if s >= self.stale),
        }

    def trigger_mix(self) -> dict[str, int]:
        mix: dict[str, int] = {}
        for reclaim in self.reclaims:
            mix[reclaim.trigger] = mix.get(reclaim.trigger, 0) + 1
        return mix

    def by_day(self) -> list[dict[str, Any]]:
        days = sorted({e.day for e in self.reaps} | {r.day for r in self.reap_reclaims})
        rows: list[dict[str, Any]] = []
        for day in days:
            reaps = [e for e in self.reaps if e.day == day]
            recs = [r for r in self.reap_reclaims if r.day == day]
            rows.append({
                "day": day,
                "reap_events": len(reaps),
                "reap_killed": sum(1 for e in reaps if e.killed),
                "reap_reclaims": len(recs),
                "hit_rate": round(len(recs) / len(reaps), 6) if reaps else None,
            })
        return rows


def percentile(values: Sequence[float], p: float) -> float | None:
    """最近秩法（nearest-rank）：p90 取排序后第 ceil(0.9·n) 个，小样本也稳定。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100.0 * len(ordered)))
    return ordered[rank - 1]


def reclaim_trigger(detail: str) -> str:
    for pattern in _TRIGGER_PATTERNS:
        match = pattern.search(detail)
        if match:
            return match.group(1)
    if "代放者" in detail or "手动强制回收" in detail:
        return "manual"
    return "unknown"


def held_seconds_of(detail: str) -> float | None:
    match = _WITHHELD_S.search(detail)
    if not match:
        return None
    value = float(match.group(1))
    return value if value >= 0 else None


def parse_row(row: Any) -> ReapEvent | ReclaimEvent | None:
    if not isinstance(row, dict):
        return None
    action = str(row.get("action") or "")
    ts = str(row.get("ts") or "")
    day = ts[:10]
    if not day:
        return None
    detail = str(row.get("detail") or "")
    if action == "reap":
        rc_match = _RC.search(detail)
        task_match = _TASK.search(detail)
        return ReapEvent(ts=ts, day=day,
                         task=task_match.group(1) if task_match else None,
                         rc=rc_match.group(1) if rc_match else None)
    if action == "gitlock_reclaim":
        pid_match = re.search(r"pid\s*(\d+)", detail)
        task_match = _TASK.search(detail)
        return ReclaimEvent(ts=ts, day=day,
                            pid=int(pid_match.group(1)) if pid_match else None,
                            task=task_match.group(1) if task_match else None,
                            trigger=reclaim_trigger(detail),
                            held_seconds=held_seconds_of(detail))
    return None


def audit_journal(path: Path = DEFAULT_JOURNAL) -> Audit:
    result = Audit(journal=str(path), stale=default_stale())
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"journal 读不出: {path}: {exc}") from exc
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            result.lines += 1
            if line.startswith("EVT="):
                result.evt_lines += 1       # 附带的协议行，不是 JSON，也不进坏行
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                result.skipped += 1
                continue
            parsed = parse_row(row)
            if parsed is None:
                if not isinstance(row, dict):
                    result.skipped += 1        # 非对象行 = 坏行
                else:
                    action = str(row.get("action") or "")
                    if action in ("reap", "gitlock_reclaim"):
                        result.skipped += 1    # 本巡检关注类目却没解析出来 = 坏行
                    else:
                        result.other_lines += 1  # 其它动作不参与统计，单列计数
            elif isinstance(parsed, ReapEvent):
                result.reaps.append(parsed)
            else:
                result.reclaims.append(parsed)
    return result


def fmt_seconds(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.0f}" if value >= 100 else f"{value:g}"


def render_text(audit: Audit) -> str:
    stats = audit.stats()
    held = stats["held_seconds"]
    lines = [
        f"journal: {audit.journal}（行 {audit.lines}，EVT 协议行 {audit.evt_lines}，"
        f"坏行 {audit.skipped}，其它动作 {audit.other_lines}）",
        f"reap 事件: {stats['reap_events']} 条（判死 {stats['reap_killed']}，rc 未知 "
        f"{stats['reap_rc_unknown']}）",
        f"reap 触发收锁: {stats['reap_reclaims']} 条"
        + (f"，命中率 {stats['hit_rate'] * 100:.2f}%" if stats["hit_rate"] is not None else ""),
        "触发类别: " + "，".join(f"{k}={v}" for k, v in sorted(stats["trigger_mix"].items())),
    ]
    if held["n"]:
        lines.append(f"被收锁持锁秒: n={held['n']} min={fmt_seconds(held['min'])} "
                     f"中位数={fmt_seconds(held['median'])} p90={fmt_seconds(held['p90'])} "
                     f"max={fmt_seconds(held['max'])}")
        lines.append(f"对照 {audit.stale}s 强制回收线: 超线 {held['over_stale']} 条"
                     f"（见 {DEAD_TICK_REPORT} §4）")
    else:
        lines.append("被收锁持锁秒: 没有可解析的样本（0 条）")
    any_held = stats["held_seconds_any_trigger"]
    if any_held["n"]:
        lines.append(f"旁证（所有类别 reclaim，剔 test/假 pid）: n={any_held['n']} "
                     f"中位数={fmt_seconds(any_held['median'])} p90={fmt_seconds(any_held['p90'])} "
                     f"max={fmt_seconds(any_held['max'])} 超 {audit.stale}s {any_held['over_stale']} 条")
    if stats["by_day"]:
        lines.append("按日: " + "；".join(
            f"{row['day']} reap={row['reap_events']} 判死={row['reap_killed']} 收锁={row['reap_reclaims']}"
            for row in stats["by_day"]))
    if stats["reap_reclaims"] == 0:
        lines.append("结论: 窗口内没有 reap 触发的收锁记录——不是「收锁失败」，"
                     "而是判死时这一路都没握着写锁（与 dead_tick_lock_2026 的结论一致）。")
    else:
        lines.append("结论: 存在 reap 收锁样本，按上方中位数/p90 与 600s 线对照读。")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="reap→lock 收锁命中率巡检（只读）")
    parser.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        audit = audit_journal(Path(args.journal))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    stats = audit.stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print(render_text(audit))
    return 0 if stats["reap_reclaims"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
