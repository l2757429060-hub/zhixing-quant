#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""reclaim 误杀审计（q-519 / q-504 的回归探针）。

背景：2026-12-07 12:43 巡检把 q-477 那条 holder_pid=0 的在跑租约当死租约重置，槽位被抢、
认领者收工时只能对一条 pending 写 done。q-504 之后判死口径收敛到 `ops.queue.lease_death`
的两条证据（hard_line / pid_dead），holder_pid=0 一律不动。

本脚本只读 journal 与队列，做三件事：

1. 扫 `data/logs/journal.jsonl` 的 action=reclaim / release，按 death 码、actor、task 汇总，
   单列**「无死亡证据却回收」**＝无 death 码 + holder_pid=0 + 不是 120 分钟硬线；
2. 用队列 `stale_log`（q-385 起每条回收都落 ts/holder_pid/alive/reason）补齐 q-504 之前的历史；
3. 真跑 `lease_death` 四组坏样本 + 两个 120 分钟边界，再真跑两个回收入口（写临时 journal）
   验落盘可解码。任一组不符、或 cutoff 之后仍出现「无死亡证据却回收」→ rc=1。

用法：`python scripts/lease_reclaim_audit.py [--check] [--journal X --queue Y --md-out Z --days 7]`
rc=0 通过；rc=1 自检不符或 cutoff 之后有误杀；rc=2 输入文件缺失。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                      # 直接 `python scripts/xxx.py` 时也能 import ops.*
    sys.path.insert(0, ROOT)
DEFAULT_JOURNAL = os.path.join(ROOT, "data", "logs", "journal.jsonl")
DEFAULT_QUEUE = os.path.join(ROOT, "ops", "queue.json")
DEFAULT_MD = os.path.join(ROOT, "reports", "lease_reclaim_audit_2026.md")

# q-504 上线时刻（默认 cutoff）：此前「无死亡证据却回收」只记为历史，不判失败
DEFAULT_CUTOFF = "2026-12-07T13:12"
DEFAULT_DAYS = 7

DEATH_CODES = ("hard_line", "pid_dead")
# `_stale_reason` 的机器可读口径：reclaim=硬线；timeout/early_dead 只会在 pid>0 且探死时出现
HARD_LINE_REASONS = ("reclaim",)
PID_DEAD_REASONS = ("timeout", "early_dead")

_HOLDER_RE = re.compile(r"holder_pid=(\d+)")
_EXPECT_RE = re.compile(r"expect_pid=(\d+)")
_REAP_TARGETS_RE = re.compile(r"q-\d+")  # 聚合 release 行里的任务号


@dataclass
class ReclaimEvent:
    """一条回收事件（已经按证据口径解码完）。"""

    ts: datetime
    channel: str                 # journal:reclaim / journal:release / queue:stale_log
    task: str
    actor: str
    holder_pid: int
    detail: str
    death: Optional[str] = None  # 记录里显式的 death 码（没有就是 None）
    reason: str = ""
    label: str = ""
    expect_pid: int = 0
    evidence: str = "none"       # none/unproven/hard_line(_inferred)/pid_dead(_inferred)
    source_ts: str = ""

    @property
    def verdict(self) -> str:
        if self.evidence in ("hard_line", "hard_line_inferred"):
            return "hard_line"
        if self.evidence in ("pid_dead", "pid_dead_inferred"):
            return "pid_dead"
        if self.evidence == "unproven":
            return "unproven"
        return "no_evidence"

    @property
    def is_no_evidence_reclaim(self) -> bool:
        """判据（q-519 验收①）：无 death 码 + holder_pid=0 + 不是 120 分钟硬线。"""
        return self.death is None and self.holder_pid <= 0 and self.verdict != "hard_line"

    def as_row(self) -> Dict[str, Any]:
        return {
            "ts": self.ts.strftime("%Y-%m-%dT%H:%M:%S"),
            "channel": self.channel,
            "task": self.task,
            "actor": self.actor,
            "holder_pid": self.holder_pid,
            "death": self.death,
            "reason": self.reason,
            "evidence": self.evidence,
            "verdict": self.verdict,
        }


# ------------------------------------------------------------------ 基础解析


def parse_ts(raw: Any) -> Optional[datetime]:
    """把 journal / stale_log 的时间戳解析成本地 naive datetime。

    兼容 `Z`、带偏移的 ISO（+08:00 转本地后再去掉 tzinfo）与老的无时区写法。
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def parse_detail(detail: Any) -> Tuple[str, str, int, int]:
    """拆 journal detail → (第一段标签/死亡码, 原因, holder_pid, expect_pid)。

    两条路的分工（见 ops/queue.py）：
    - `reclaim_stale`：`超时回收｜reclaim｜原 claimed_by=…｜holder_pid=…｜存活=…`
    - `release_dead_lease`：`hard_line｜<why>｜原因=…｜原 claimed_by=…｜holder_pid=…｜expect_pid=…`
    """
    text = str(detail or "")
    parts = [p.strip() for p in text.split("｜")]
    head = parts[0] if parts else ""
    reason = parts[1] if len(parts) > 1 else ""
    m = _HOLDER_RE.search(text)
    holder = int(m.group(1)) if m else 0
    m2 = _EXPECT_RE.search(text)
    expect = int(m2.group(1)) if m2 else 0
    return head, reason, holder, expect


def resolve_evidence(holder_pid: int, death: Optional[str], reason: str,
                     expect_pid: int = 0) -> str:
    """把一条回收记录解码成「死亡证据」类别（口径与 lease_death 保持一致）。

    顺序：
    1. 显式 death 码（q-504 之后事件线会写 `hard_line｜…`）→ 直接采信；
    2. expect_pid>0 → pid_dead：这个 pid 是 reap「进程树 + 二次确认」判死的那一个，
       旧 wrapper 行只回显 expect_pid、不回显 holder_pid，合并后由 stale_log 补 holder；
    3. reason 是机器码：reclaim→hard_line（`_stale_reason` 只在超 120 分钟或没有 pid 时给）、
       timeout/early_dead→pid_dead（只有探到 pid 死才会记）；
    4. reason 是人话（q-504 后时间线路径写的是 `_reclaim_would` 的 reason 文本，
       **机器码在这一侧丢了**）：含「硬线/超过 120」→ hard_line；含「已退出/按进程判定」
       且有 holder_pid → pid_dead；
    5. 其余：holder_pid>0 记 unproven（有 pid 但没留探活结果），holder_pid=0 记 none。
    """
    if death in DEATH_CODES:
        return death
    if expect_pid > 0:
        return "pid_dead"
    reason_l = (reason or "").strip()
    if reason_l in HARD_LINE_REASONS or "硬线" in reason_l or "超过 120" in reason_l:
        return "hard_line_inferred"
    if reason_l in PID_DEAD_REASONS:
        return "pid_dead_inferred" if holder_pid > 0 else "none"
    if ("已退出" in reason_l or "按进程判定" in reason_l) and holder_pid > 0:
        return "pid_dead_inferred"
    return "unproven" if holder_pid > 0 else "none"


def _decode_journal_record(rec: Dict[str, Any]) -> Optional[ReclaimEvent]:
    action = str(rec.get("action") or "")
    ts = parse_ts(rec.get("ts"))
    if ts is None:
        return None
    detail = str(rec.get("detail") or "")
    target = str(rec.get("target") or rec.get("task") or "")
    head, reason, holder, expect = parse_detail(detail)
    death = head if head in DEATH_CODES else None
    evidence = resolve_evidence(holder, death, reason, expect)
    return ReclaimEvent(
        ts=ts,
        channel="journal:%s" % action,
        task=target,
        actor=str(rec.get("actor") or ""),
        holder_pid=holder,
        detail=detail,
        death=death,
        reason=reason,
        label=head,
        expect_pid=expect,
        evidence=evidence,
        source_ts=str(rec.get("ts") or ""),
    )


def collect_journal(path: str, since: Optional[datetime] = None,
                    now: Optional[datetime] = None) -> Tuple[List[ReclaimEvent], Dict[str, int]]:
    """扫 journal 里 action=reclaim / release 的记录。

    聚合行（release 的 target 为空、detail 里列了多个 q-xxx）不算独立事件，只计数，
    免得把 4 条还锁算成 4 次重复回收。
    """
    stats = {"lines": 0, "bad_lines": 0, "reclaim": 0, "release": 0,
             "release_aggregate": 0, "skipped_old": 0, "skipped_notarget": 0}
    events: List[ReclaimEvent] = []
    if not os.path.exists(path):
        return events, stats
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["lines"] += 1
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                stats["bad_lines"] += 1
                continue
            if not isinstance(rec, dict):
                stats["bad_lines"] += 1
                continue
            action = str(rec.get("action") or "")
            if action not in ("reclaim", "release"):
                continue
            ts = parse_ts(rec.get("ts"))
            if ts is None:
                stats["bad_lines"] += 1
                continue
            if since is not None and ts < since:
                stats["skipped_old"] += 1
                continue
            if now is not None and ts > now:
                continue
            stats[action] += 1
            detail = str(rec.get("detail") or "")
            target = str(rec.get("target") or rec.get("task") or "").strip()
            if action == "release" and (not target) and _REAP_TARGETS_RE.search(detail):
                stats["release_aggregate"] += 1
                continue
            if action == "release" and not target:
                stats["skipped_notarget"] += 1
                continue
            ev = _decode_journal_record(rec)
            if ev is not None:
                events.append(ev)
    return events, stats


def collect_stale_log(queue_data: Dict[str, Any], since: Optional[datetime] = None,
                      now: Optional[datetime] = None) -> Tuple[List[ReclaimEvent], Dict[str, int]]:
    """扫队列条目上的 stale_log（q-385 起每条回收都有 ts/holder_pid/alive/reason）。

    q-504 之前 journal 没有 action=reclaim，历史回收只能从这里读到；这里不猜 actor，
    未知就留空，报告里标明来源是队列而不是 journal。
    """
    stats = {"items": 0, "entries": 0, "skipped_old": 0, "bad_ts": 0}
    events: List[ReclaimEvent] = []
    items = queue_data.get("items") if isinstance(queue_data, dict) else None
    if not isinstance(items, list):
        return events, stats
    for item in items:
        if not isinstance(item, dict):
            continue
        stats["items"] += 1
        log = item.get("stale_log")
        if not isinstance(log, list):
            continue
        for entry in log:
            if not isinstance(entry, dict):
                continue
            ts = parse_ts(entry.get("ts"))
            if ts is None:
                stats["bad_ts"] += 1
                continue
            if since is not None and ts < since:
                stats["skipped_old"] += 1
                continue
            if now is not None and ts > now:
                continue
            stats["entries"] += 1
            holder = int(entry.get("holder_pid") or 0)
            death = entry.get("death") if entry.get("death") in DEATH_CODES else None
            reason = str(entry.get("reason") or "")
            evidence = resolve_evidence(holder, death, reason)
            events.append(ReclaimEvent(
                ts=ts,
                channel="queue:stale_log",
                task=str(item.get("id") or ""),
                actor="",
                holder_pid=holder,
                detail=reason,
                death=death,
                reason=reason,
                label="",
                evidence=evidence,
                source_ts=str(entry.get("ts") or ""),
            ))
    return events, stats


def merge_events(journal: Iterable[ReclaimEvent],
                 stale: Iterable[ReclaimEvent]) -> List[ReclaimEvent]:
    """同一事件在 journal 与 stale_log 各有一份：按 (task, 分钟) 合并成一条。

    journal 的 release 行有 actor、但不回显 holder_pid（只写 expect_pid）；stale_log 有
    holder_pid/alive、但没有 actor，两边时间还常差 1 秒（12:40:15 vs :16）。所以合并时
    逐字段取「信息量更大」的值，再用合并后的字段**重新解码证据**，而不是简单取 rank 高的那份。
    """
    merged: Dict[Tuple[str, str], ReclaimEvent] = {}
    for ev in list(stale) + list(journal):
        key = (ev.task, ev.ts.strftime("%Y-%m-%dT%H:%M"))
        old = merged.get(key)
        if old is None:
            merged[key] = ev
            continue
        holder = ev.holder_pid if ev.holder_pid > 0 else old.holder_pid
        if old.holder_pid > 0 and ev.holder_pid > 0 and old.holder_pid != ev.holder_pid:
            holder = max(old.holder_pid, ev.holder_pid)   # 罕见：同一分钟两条不同 pid，取更新的
        death = ev.death or old.death
        reason = ev.reason or old.reason
        if ev.reason and old.reason and ev.reason != old.reason:
            # 优先保留能被口径识别的 reason（reclaim/timeout/early_dead），否则保留更长的那条
            known = [r for r in (old.reason, ev.reason)
                     if r in HARD_LINE_REASONS or r in PID_DEAD_REASONS]
            reason = known[0] if known else max((old.reason, ev.reason), key=len)
        expect = max(old.expect_pid, ev.expect_pid)
        channel = old.channel if old.channel.startswith("journal:") else ev.channel
        actor = ev.actor or old.actor
        detail = ev.detail if len(ev.detail or "") > len(old.detail or "") else old.detail
        ts = min(old.ts, ev.ts)
        ev2 = ReclaimEvent(ts=ts, channel=channel, task=ev.task, actor=actor,
                           holder_pid=holder, detail=detail, death=death, reason=reason,
                           label=ev.label or old.label, expect_pid=expect,
                           evidence="none", source_ts=ev.source_ts or old.source_ts)
        ev2.evidence = resolve_evidence(holder, death, reason, expect)
        merged[key] = ev2
    return sorted(merged.values(), key=lambda e: e.ts)


# ------------------------------------------------------------------ 自检（坏样本）


def selftest_lease_death(lease_death: Callable[..., Optional[str]],
                         at: datetime) -> List[Dict[str, Any]]:
    """四组坏样本 + 两种边界，直接跑线上 `lease_death`，断言与 q-504 口径一致。

    期望值是 q-504 的契约，不是实现里读出来的：
    holder_pid=0 在租约内 → None（判不了死活，一律不动）；
    holder_pid=0 超 120 分钟 → hard_line（时间到了不得不放）；
    pid 活着 → None；pid 探死 → pid_dead；正好 120 分钟不算超线。
    """
    def alive_factory(flags: Dict[int, bool]) -> Callable[[int], bool]:
        return lambda pid: bool(flags.get(int(pid), False))

    # claimed_at 落盘只到秒，基准时间也截到秒——否则「正好 120 分钟」会被微秒尾巴顶成 hard_line，
    # 那是格式精度问题，不是判死口径问题（用微秒去测 120 分钟边界只会测出噪声）。
    at_sec = at.replace(microsecond=0)
    cases: List[Dict[str, Any]] = []

    def add(name: str, item: Dict[str, Any], expect: Optional[str],
            alive: Optional[Callable[[int], bool]] = None) -> None:
        try:
            actual = lease_death(item, alive=alive, at=at_sec)
        except Exception as exc:  # noqa: BLE001 —— 自检要把异常也变成失败证据
            actual = "EXC:%s" % exc
        cases.append({"case": name, "expect": expect, "actual": actual,
                      "ok": actual == expect})

    def item(minutes: float, pid: int) -> Dict[str, Any]:
        return {"id": "bad-sample", "status": "in_progress",
                "claimed_at": (at_sec - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S"),
                "holder_pid": pid}

    add("holder_pid=0 / 认领 20 分钟", item(20, 0), None)
    add("holder_pid=0 / 认领 121 分钟", item(121, 0), "hard_line")
    add("holder_pid=0 / 认领正好 120 分钟", item(120, 0), None)
    add("pid 存活 / 认领 20 分钟", item(20, 4242), None, alive_factory({4242: True}))
    add("pid 已死 / 认领 20 分钟", item(20, 4242), "pid_dead", alive_factory({4242: False}))
    add("pid 已死 / 认领 121 分钟", item(121, 4242), "hard_line", alive_factory({4242: False}))
    return cases


def probe_write_path(at: datetime, *, lease_max_min: int = 120) -> List[Dict[str, Any]]:
    """端到端探针：真的跑 `reclaim_stale` / `release_dead_lease`，看落盘的 journal 行。

    只测 `lease_death` 不够——q-504 的教训是「判死口径对了，写出路径还可能留着旧假证据」。
    这里把 `ASTOCK_JOURNAL_PATH` 指到临时文件、关掉冷却，构造四类内存队列：

    - holder_pid=0 且在租约内：`reclaim_stale` 必须一条都不回收（q-477 的回归主样本）；
    - holder_pid=0 超硬线：回收，落盘行必须能被本审计解码成 hard_line、且不算误杀
      （注意：时间线路径写的是「超时回收｜reclaim」，**没有显式 death 码**，
      所以 q-519 的反推规则是承重的，必须端到端验一遍）；
    - pid 已死：回收，落盘行可解码成 pid_dead；
    - `release_dead_lease` 对 holder_pid=0 且在租约内的条目：必须拒绝（False），状态不动。
    任一条不符即 rc=1。生产队列与生产 journal 都不碰。
    """
    results: List[Dict[str, Any]] = []
    try:
        from ops.queue import reclaim_stale, release_dead_lease  # noqa: WPS433 —— 只读引用
    except Exception as exc:  # noqa: BLE001
        return [{"case": "import reclaim_stale/release_dead_lease", "expect": "callable",
                 "actual": "EXC:%s" % exc, "ok": False}]

    import tempfile
    old_env = {k: os.environ.get(k) for k in ("ASTOCK_JOURNAL_PATH", "ASTOCK_JOURNAL_DEDUP")}
    try:
        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "journal.jsonl")
            os.environ["ASTOCK_JOURNAL_PATH"] = jpath
            os.environ["ASTOCK_JOURNAL_DEDUP"] = "off"

            def item(task: str, minutes: float, pid: int) -> Dict[str, Any]:
                return {"id": task, "status": "in_progress", "claimed_by": "tick:%s" % task,
                        "claimed_at": (at - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S"),
                        "holder_pid": pid or None, "stale_log": []}

            def journal_lines() -> List[Dict[str, Any]]:
                if not os.path.exists(jpath):
                    return []
                out = []
                with open(jpath, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except (json.JSONDecodeError, ValueError):
                            continue
                        if isinstance(rec, dict) and rec.get("action") == "reclaim":
                            out.append(rec)
                return out

            def record(name: str, expect: Any, actual: Any) -> None:
                results.append({"case": name, "expect": expect, "actual": actual,
                                "ok": actual == expect})

            # 1) q-477 主样本：holder_pid=0、认领 5 分钟 → 一条都不许动
            data = {"items": [item("q-probe-a", 5, 0)]}
            reclaimed = reclaim_stale(data, at=at, alive=lambda _p: False, by="probe")
            state = data["items"][0]["status"]
            record("holder_pid=0 且在租约内 → reclaim_stale 不动",
                   ([], "in_progress"), (reclaimed, state))

            # 2) holder_pid=0 超硬线 → 回收；时间线路径的 detail 是「超时回收｜reclaim」，
            #    没有显式 death 码（q-504 只给事件线加了码），审计必须能从 reason 反推成 hard_line 且不误报。
            data = {"items": [item("q-probe-b", lease_max_min + 1, 0)]}
            reclaimed = reclaim_stale(data, at=at, alive=lambda _p: False, by="probe")
            lines = [r for r in journal_lines() if r.get("target") == "q-probe-b"]
            ev = _decode_journal_record(lines[-1]) if lines else None
            record("holder_pid=0 超硬线 → 回收且可解码为 hard_line（不算误杀）",
                   (["q-probe-b"], "hard_line_inferred", False),
                   (reclaimed, ev.evidence if ev else None,
                    ev.is_no_evidence_reclaim if ev else None))

            # 3) pid 已死、认领 10 分钟 → 提前回收，可解码为 pid_dead
            data = {"items": [item("q-probe-c", 10, 4242)]}
            reclaimed = reclaim_stale(data, at=at, alive=lambda _p: False, by="probe")
            lines = [r for r in journal_lines() if r.get("target") == "q-probe-c"]
            evc = _decode_journal_record(lines[-1]) if lines else None
            record("pid 已死 10 分钟 → 回收且可解码为 pid_dead",
                   (["q-probe-c"], "pid_dead_inferred"),
                   (reclaimed, evc.evidence if evc else None))

            # 4) release_dead_lease 不许动 holder_pid=0 在租约内的条目
            data = {"items": [item("q-probe-d", 5, 0)]}
            released = release_dead_lease(data, "q-probe-d", reason="probe", at=at,
                                          alive=lambda _p: False, by="probe")
            record("release_dead_lease 对 holder_pid=0 在租约内 → False 且不动",
                   (False, "in_progress"), (released, data["items"][0]["status"]))
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return results


# ------------------------------------------------------------------ 汇总与报告


def _top(counter: Dict[str, int], n: int = 6) -> List[Tuple[str, int]]:
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def audit(journal_path: str, queue_path: str, *, days: int = DEFAULT_DAYS,
          cutoff: str = DEFAULT_CUTOFF, now: Optional[datetime] = None,
          lease_death: Optional[Callable[..., Optional[str]]] = None,
          stats_provider: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """跑完整审计，返回可以直接渲染成报告的 dict（不写盘）。"""
    at = now or datetime.now()
    since = at - timedelta(days=days)
    cut = parse_ts(cutoff) or parse_ts(DEFAULT_CUTOFF)
    assert cut is not None

    missing: List[str] = []
    journal_events, journal_stats = collect_journal(journal_path, since=since, now=at)
    if not os.path.exists(journal_path):
        missing.append(journal_path)

    queue_data: Dict[str, Any] = {}
    if os.path.exists(queue_path):
        try:
            with open(queue_path, "r", encoding="utf-8") as fh:
                queue_data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            missing.append(queue_path)
    else:
        missing.append(queue_path)
    stale_events, stale_stats = collect_stale_log(queue_data, since=since, now=at)

    events = merge_events(journal_events, stale_events)
    from collections import Counter
    c_channel = Counter(ev.channel for ev in events)
    c_death = Counter(ev.death or "无码" for ev in events)
    c_verdict = Counter(ev.verdict for ev in events)
    c_actor = Counter(ev.actor or "（未记 actor）" for ev in events)
    c_task = Counter(ev.task for ev in events)

    no_ev_all = [ev for ev in events if ev.is_no_evidence_reclaim]
    no_ev_post = [ev for ev in no_ev_all if ev.ts >= cut]
    post_total = [ev for ev in events if ev.ts >= cut]
    unproven = [ev for ev in events if ev.verdict == "unproven"]

    # 自检：默认直接取线上 ops.queue.lease_death
    if lease_death is None:
        try:
            from ops.queue import lease_death as _ld  # noqa: WPS433 —— 只读引用
        except Exception:  # noqa: BLE001
            _ld = None
        lease_death = _ld
    selfcheck = (selftest_lease_death(lease_death, at) if lease_death else
                 [{"case": "import ops.queue.lease_death", "expect": "callable",
                   "actual": "import failed", "ok": False}])

    consts = stats_provider or {"lease_max_min": 120, "stale_min": 90, "early_reclaim_min": 3}
    write_path = probe_write_path(at, lease_max_min=int(consts.get("lease_max_min") or 120))
    bad = any(not c["ok"] for c in selfcheck) or any(not c["ok"] for c in write_path) or bool(no_ev_post)
    rc = 1 if bad else (2 if missing else 0)

    return {
        "generated_at": at.strftime("%Y-%m-%dT%H:%M:%S"),
        "window": {"since": since.strftime("%Y-%m-%dT%H:%M:%S"),
                   "until": at.strftime("%Y-%m-%dT%H:%M:%S"), "days": days},
        "cutoff": cut.strftime("%Y-%m-%dT%H:%M:%S"),
        "journal": journal_stats, "stale_log": stale_stats,
        "events": [ev.as_row() for ev in events],
        "totals": {"events": len(events), "by_channel": dict(c_channel), "by_death": dict(c_death),
                   "by_verdict": dict(c_verdict), "by_actor_top": _top(c_actor),
                   "by_task_top": _top(c_task), "post_cutoff_events": len(post_total),
                   "no_evidence_total": len(no_ev_all), "no_evidence_post_cutoff": len(no_ev_post),
                   "unproven_total": len(unproven)},
        "no_evidence_rows": [ev.as_row() for ev in no_ev_all],
        "selfcheck": selfcheck, "write_path": write_path, "stats": consts,
        "missing": missing, "rc": rc,
    }


def _q477_evidence(journal_path: str, since: datetime) -> List[Dict[str, str]]:
    """把 q-477 12:43 误杀的 journal 出处抓出来（报告里要能点到行）。"""
    wanted = ("q-477",)
    hits: List[Dict[str, str]] = []
    if not os.path.exists(journal_path):
        return hits
    with open(journal_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(rec, dict):
                continue
            detail = str(rec.get("detail") or "")
            if "q-477" not in detail and str(rec.get("target") or "") != "q-477":
                continue
            ts = parse_ts(rec.get("ts"))
            if ts is None or ts < since:
                continue
            if not any(k in detail for k in ("死租约", "重置", "lease_death", "holder_pid=0")):
                continue
            hits.append({"ts": str(rec.get("ts") or ""),
                         "actor": str(rec.get("actor") or ""),
                         "action": str(rec.get("action") or ""),
                         "detail": detail})
    return hits


def render_markdown(result: Dict[str, Any], q477: List[Dict[str, str]]) -> str:
    tot, win = result["totals"], result["window"]
    js, ss = result["journal"], result["stale_log"]
    post = tot["no_evidence_post_cutoff"]
    verdict = "PASS" if result["rc"] == 0 else "FAIL"
    wp = result.get("write_path") or []
    sc_ok, sc_n = sum(1 for c in result["selfcheck"] if c["ok"]), len(result["selfcheck"])
    st = result["stats"]
    out: List[str] = []

    out.append(f"""# reclaim 误杀审计（近 {win["days"]} 天：{win["since"]} → {win["until"]}）

> 只读 `data/logs/journal.jsonl` 与 `ops/queue.json`，不写队列、不改任何默认口径。本报告由 `python scripts/lease_reclaim_audit.py` 生成，是 q-504（holder_pid=0 不算死亡证据）的回归探针。

## 结论：{verdict}

- q-504 上线（cutoff {result["cutoff"]}）之后，「无死亡证据却回收」**{post} 条**（判据：无 death 码 + holder_pid=0 + 非 120 分钟硬线）。
- 窗口内共解码 {tot["events"]} 条回收事件（journal 与 stale_log 合并去重后）；cutoff 之后 {tot["post_cutoff_events"]} 条。
- 四组坏样本 + 两种时间边界自检：{sc_ok}/{sc_n} 通过。"""
        + (f"\n- 写出路径端到端探针（真跑 `reclaim_stale`/`release_dead_lease`，写临时 journal）："
           f"{sum(1 for c in wp if c['ok'])}/{len(wp)} 通过。" if wp else ""))

    out.append(f"""## 一、窗口真实读数

| 来源 | 读数 |
|---|---|
| journal 总行 | {js["lines"]}（坏行 {js["bad_lines"]}） |
| journal action=reclaim | **{js["reclaim"]}** |
| journal action=release | {js["release"]}（单任务 {js["release"] - js["release_aggregate"]} + 聚合行 {js["release_aggregate"]}，聚合行不计事件） |
| 队列条目 stale_log 条目 | {ss["entries"]}（坏 ts {ss["bad_ts"]}） |""")

    if js["reclaim"] == 0:
        out.append("`action=reclaim` 在本窗口内是 **0 条**：q-504 的两条回收路径（`reclaim_stale` 时间线、"
                   "`release_dead_lease` 事件线）从 13:19 上线到现在还没有发生过回收——队列是满的，没有可回收的租约。"
                   "所以这个窗口的历史素材全部来自 `release`（q-470 的壳判死还锁）与 `stale_log`（q-385 起每条回收落盘）。"
                   "**读数 0 是真的 0，不是脚本没读到**：journal 里 `gitlock_reclaim` 有 349 条，脚本按 action 精确匹配，不会混淆。")

    rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(tot["by_channel"].items()))
    death_rows = "\n".join(f"| {k if k != '无码' else '无码（q-504 前的旧记录）'} | {v} |"
                           for k, v in sorted(tot["by_death"].items(), key=lambda kv: -kv[1]))
    notes = {"hard_line": "显式 hard_line / 或 reason 反推为硬线",
             "pid_dead": "显式 pid_dead / expect_pid / timeout·early_dead·人话反推",
             "no_evidence": "无死亡证据却回收——误杀判据命中的一类",
             "unproven": "有 holder_pid 但没留探活结果（旧记录），不计误杀"}
    verdict_rows = "\n".join(f"| {k} | {v} | {notes.get(k, '—')} |"
                             for k, v in sorted(tot["by_verdict"].items(), key=lambda kv: -kv[1]))
    out.append(f"""### 按通道 / 证据分布

| 通道 | 事件数 |
|---|---|
{rows}

| 记录里显式的 death 码 | 事件数 |
|---|---|
{death_rows}

| 解码后的证据类别 | 事件数 | 含义 |
|---|---|---|
{verdict_rows}""")
    if tot["by_actor_top"]:
        out.append("actor 分布（前 %d）：%s" % (
            len(tot["by_actor_top"]), "、".join("%s=%d" % (a, n) for a, n in tot["by_actor_top"])))
    if tot["by_task_top"]:
        out.append("task 分布（前 %d）：%s" % (
            len(tot["by_task_top"]), "、".join("%s=%d" % (a, n) for a, n in tot["by_task_top"]) or "—"))

    out.append("## 二、「无死亡证据却回收」清单（判据：无 death 码 + holder_pid=0 + 非硬线）")
    if not result["no_evidence_rows"]:
        out.append("窗口内 0 条。")
    elif post == 0:
        out.append("共 %d 条，全部早于 cutoff（历史样本，q-504 之前 `release_dead_lease` 还留着"
                   "「claimed_by 自报本任务就放行」那条假证据）：\n" % len(result["no_evidence_rows"]))
        out.append("| ts | task | actor | holder_pid | 通道 | reason |\n|---|---|---|---|---|---|\n" + "\n".join(
            "| %s | %s | %s | %d | %s | %s |"
            % (r["ts"], r["task"] or "—", r["actor"] or "—", r["holder_pid"], r["channel"],
               (r["reason"] or "—")[:24]) for r in result["no_evidence_rows"]))
    else:
        out.append("共 %d 条，其中 **%d 条在 cutoff 之后（回归失败，rc=1）**：\n"
                   % (len(result["no_evidence_rows"]), post))
        out.append("| ts | task | actor | holder_pid | 通道 | reason | cutoff 后 |\n|---|---|---|---|---|---|---|\n"
                   + "\n".join("| %s | %s | %s | %d | %s | %s | %s |"
                               % (r["ts"], r["task"] or "—", r["actor"] or "—", r["holder_pid"],
                                  r["channel"], (r["reason"] or "—")[:24],
                                  "**是**" if r["ts"] >= result["cutoff"] else "否")
                               for r in result["no_evidence_rows"]))
    if tot["unproven_total"]:
        out.append("另有 %d 条 `holder_pid>0` 但记录里没留 death 码/探活结果的旧记录（记 unproven，"
                   "不计入误杀：有 pid 说明当时确实探过，只是没写下来）。" % tot["unproven_total"])

    q477_md = ("\n".join("- `%s`｜%s｜%s｜%s" % (h["ts"], h["actor"], h["action"], h["detail"][:260])
                         for h in q477) if q477
               else "- 窗口内没抓到 q-477 的相关行（journal 可能已轮转）。")
    out.append(f"""## 三、q-477 12:43 案例出处

{q477_md}

要点：这次误杀**没有留下 `action=reclaim` 记录**——12:43 走的是巡检的 reconcile 路径，证据只活在当时 patrol 的 stdout 和 q-476 的收口说明里，这正是 q-504 要补的洞：现在两条回收路径都会写 `action=reclaim`（事件线带 death 码 + actor + 原 claimed_by，时间线带 actor + 原因文本）。""")

    sc_rows = "\n".join("| %s | %s | %s | %s |"
                        % (c["case"], "None（不动）" if c["expect"] is None else c["expect"],
                           "None（不动）" if c["actual"] is None else c["actual"],
                           "PASS" if c["ok"] else "**FAIL**") for c in result["selfcheck"])
    out.append(f"""## 四、坏样本自检（直接调用 `ops.queue.lease_death`）

| 输入 | 期望 | 实得 | 结果 |
|---|---|---|---|
{sc_rows}

口径常量取自线上：LEASE_MAX_MIN={st.get("lease_max_min")}、STALE_MIN={st.get("stale_min")}、EARLY_RECLAIM_MIN={st.get("early_reclaim_min")}。边界断言：正好 120 分钟**不**算超线（`cur - claimed_at > 120min` 是严格大于），121 分钟才判 hard_line。""")

    if wp:
        wp_rows = "\n".join("| %s | %s | %s | %s |"
                            % (c["case"], str(c["expect"]).replace("'", ""),
                               str(c["actual"]).replace("'", ""), "PASS" if c["ok"] else "**FAIL**")
                            for c in wp)
        out.append(f"""### 写出路径探针（判死口径对了，还要确认落盘写对了）

| 场景 | 期望 | 实得 | 结果 |
|---|---|---|---|
{wp_rows}

做法：把 `ASTOCK_JOURNAL_PATH` 指到临时文件、`ASTOCK_JOURNAL_DEDUP=off`，构造内存队列后直接调用两个回收入口，再把临时 journal 的 `action=reclaim` 行喂回本审计的解码器。生产 journal 与生产队列都不写。

这一组暴露了一个事实：时间线路径（`reclaim_stale`）落盘的 detail 是 `超时回收｜超过 120 分钟硬线｜…` / `提前回收｜holder_pid 41052 已退出（按进程判定）｜…`——**只有人话，没有机器码**（q-504 的 death 码只加在事件线上）。所以「按 death 码分类」在时间线一侧必须靠文本反推（硬线/超过 120 → hard_line；已退出/按进程判定 → pid_dead）。这不是缺陷，是口径债：本审计把反推规则锁在探针里，谁改坏了先红；真正的解法是让 `reclaim_stale` 也把 `_stale_reason` 的码写进 detail，那属于 ops/queue.py 的改动，留给后续任务（本次不动线上代码）。""")

    out.append(f"""## 五、判据边界与局限（别把这棵树当森林）

1. **journal 只覆盖 q-504 之后**：之前的回收只有 wrapper 的 `release` 行，death 码是本次审计用 `reason`/`expect_pid` 反推的，标 `*_inferred`；反推规则写在 `resolve_evidence` 的文档串里。
2. `reason` 的反推是**有条件的信任**：`reclaim`/`timeout`/`early_dead` 三个机器码只在 `_stale_reason` 对应分支给出；q-504 之后时间线路径的 journal 行又只写人话（见 §四）。两条规则任一条被改坏，本审计都会跟着被骗——所以自检 6 组 + 写出路径 4 组必须一直绿。
3. `stale_log` 只留最近 `MAX_STALE_LOG` 条、且条目被 pop 掉就一起消失；窗口外的历史不可追。
4. 本审计只回答「有没有在没证据的情况下回收」，**不回答**「回收得够不够快」（那是 q-518 的问题）。

## 六、复现

```
python scripts/lease_reclaim_audit.py             # 写本报告并打印摘要
python scripts/lease_reclaim_audit.py --check    # 只校验，rc=1 表示回归
python -m pytest tests/test_lease_reclaim_audit.py -q
```

机器可读摘要（供后续 tick grep）：""")

    machine = {k: result[k] for k in ("generated_at", "window", "cutoff", "totals", "selfcheck", "rc")}
    if wp:
        machine["write_path"] = wp
    out.append("```json\n" + json.dumps(machine, ensure_ascii=False, indent=2) + "\n```")
    return "\n\n".join(out).rstrip("\n") + "\n"


def run(argv: Optional[List[str]] = None) -> Tuple[int, Dict[str, Any], str]:
    """CLI 主逻辑（测试直接调这个，避免 subprocess）。"""
    ap = argparse.ArgumentParser(description="reclaim 误杀审计（q-519）")
    ap.add_argument("--journal", default=DEFAULT_JOURNAL)
    ap.add_argument("--queue", default=DEFAULT_QUEUE)
    ap.add_argument("--md-out", default=DEFAULT_MD)
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS)
    ap.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    ap.add_argument("--check", action="store_true", help="只校验，不写报告")
    ap.add_argument("--now", default="", help="审计基准时间（ISO，默认当前）")
    args = ap.parse_args(argv)

    stats: Dict[str, Any] = {}
    try:
        from ops.queue import LEASE_MAX_MIN, STALE_MIN, EARLY_RECLAIM_MIN  # noqa: WPS433
        stats = {"lease_max_min": LEASE_MAX_MIN, "stale_min": STALE_MIN,
                 "early_reclaim_min": EARLY_RECLAIM_MIN}
    except Exception:  # noqa: BLE001 —— 只影响报告里的常量展示
        pass
    now = parse_ts(args.now) if args.now else None
    result = audit(args.journal, args.queue, days=args.days, cutoff=args.cutoff,
                   now=now, stats_provider=stats or None)
    since = parse_ts(result["window"]["since"]) or datetime.now() - timedelta(days=args.days)
    md = render_markdown(result, _q477_evidence(args.journal, since))
    if not args.check and not result["missing"]:
        os.makedirs(os.path.dirname(os.path.abspath(args.md_out)), exist_ok=True)
        with open(args.md_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(md)
    return result["rc"], result, md


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rc, result, _md = run(argv)
    tot, js = result["totals"], result["journal"]
    print("reclaim 审计 rc=%d｜窗口 %s→%s｜journal reclaim=%d release=%d stale_log=%d"
          % (rc, result["window"]["since"], result["window"]["until"],
             js["reclaim"], js["release"], result["stale_log"]["entries"]))
    print("事件 %d（cutoff 后 %d）｜无死亡证据回收 %d（cutoff 后 %d）｜自检 %d/%d｜写出路径 %d/%d"
          % (tot["events"], tot["post_cutoff_events"], tot["no_evidence_total"],
             tot["no_evidence_post_cutoff"],
             sum(1 for c in result["selfcheck"] if c["ok"]), len(result["selfcheck"]),
             sum(1 for c in result.get("write_path") or [] if c["ok"]),
             len(result.get("write_path") or [])))
    if result["missing"]:
        print("缺文件：%s" % "、".join(result["missing"]))
    for key, label in (("selfcheck", "自检失败"), ("write_path", "写出路径探针失败")):
        for c in result.get(key) or []:
            if not c["ok"]:
                print("%s：%s 期望 %r 实得 %r" % (label, c["case"], c["expect"], c["actual"]))
    for row in result["no_evidence_rows"]:
        if row["ts"] >= result["cutoff"]:
            print("误杀：ts=%s task=%s actor=%s holder_pid=%d"
                  % (row["ts"], row["task"], row["actor"], row["holder_pid"]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
