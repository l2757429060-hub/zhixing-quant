#!/usr/bin/env python3
"""槽位三方对账（只读体检）：slots 文件 × 队列 in_progress × journal claim。

为什么要有这个脚本——2026-12-07 一天里出现过两类**反向**的账目失灵：

1. **q-392 型（槽位虚高）**：`.dispatcher_slots.json` 里挂着一条槽位，
   队列里却没有任何 in_progress，journal 也没有活着的 claim。派工器按槽位算
   「这一路在跑」，实际没人干，空槽被占满、该派的活派不出去。
2. **缺槽（槽位虚低）**：队列 in_progress 有这条，槽位里没有。派工器按队列补登，
   但补出来的槽位 `pid=null / source=queue`，进程一崩就无从判活，只能等 120 分钟硬线。

两类在「路数对不上」这一个现象上完全同形，处置却相反（一个摘槽、一个补槽）。
所以这里不做计数对比，而是把三个来源**逐任务**摊开，每条差异都带
「文件 + 行号 + 关键字段」证据，让人和下一路 tick 在几十秒内判断谁在真跑。

写盘口径：**本脚本只读**。不写 slots、不改队列状态、不动 journal，
报告是某一刻的截面（8 路并发下前后 10 秒就可能变），因此每条差异都保留
证据行号，便于按同一时刻复核。

判读口径（与 ops/dispatcher.py 的 reconcile_slots / queue.py 的 lease_death 对齐）：

- **一致**：槽位、队列 in_progress、journal claim 三方都在，且 claimed_by=tick:<任务>、
  槽位 pid 与队列 holder_pid 不冲突。
- **待认领（不算差异）**：槽位派出未超过 CLAIM_GRACE_SEC(240s)——包括 reconcile
  还没来得及打 `pending_claim` 标记的刚起槽位（dispatcher.py 的 q-476 注释）。
- **虚拟槽（q-392 型，差异）**：槽位在，队列不在跑，且不存在宽限期内的活认领。
  若任务已 done/failed 则归为「陈旧槽」，处置是等 reconcile 摘除，不算事故。
- **缺槽（差异）**：队列 in_progress 有、槽位没有。
- **串号（差异）**：claimed_by 不是 tick:<本任务>；槽位 pid 与队列 holder_pid 不同；
  journal 最新 claim 的 actor 不是 tick:<本任务>；同一任务多条槽位；多个槽位共用同一 pid。
- **幽灵 claim（差异）**：journal 有 claim，但队列已回 pending 且 claim 之后既无
  done/fail 也无 reap/reclaim/release 记录；或 claim 晚于任务的 closed_at
  （认领了一条已关闭的任务）。
- **弱账目（提示，不算差异）**：队列 in_progress 但 holder_pid 为空（认领时探不到宿主，
  只能等 120 分钟硬线），单列出来供巡检参考。

退出码：0 = 三方一致；2 = 有差异行；3 = 关键来源读不出（那一刻不要下结论）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLOTS = PROJECT_ROOT / "ops" / ".dispatcher_slots.json"
DEFAULT_QUEUE = PROJECT_ROOT / "ops" / "queue.json"
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = PROJECT_ROOT / "reports" / "slot_truth_2026.md"

# 与 ops/dispatcher.py 的 CLAIM_GRACE_SEC 保持一致：派出后等 claim 的宽限
CLAIM_GRACE_SEC = 240
READ_RETRY = 4
READ_RETRY_SLEEP = 0.05
JOURNAL_WINDOW_MIN = 240

# 差异类型（报告里按这个顺序排）
KIND_ORDER = {
    "虚拟槽": 0,
    "缺槽": 1,
    "串号:claimed_by": 2,
    "串号:pid": 3,
    "串号:journal": 4,
    "重复槽": 5,
    "串号:共用pid": 6,
    "陈旧槽": 7,
    "幽灵 claim": 8,
}
KIND_SOFT = "提示:holder_pid 为空"
KIND_SOFT_CLAIM = "提示:跨路认领"
SOFT_KINDS = {KIND_SOFT, KIND_SOFT_CLAIM}

_SLOT_TASK_RE = re.compile(r'"task"\s*:\s*"(?P<tid>[^"]+)"')
_QUEUE_ID_RE = re.compile(r'^\s+"id"\s*:\s*"(?P<tid>q-[^"]+)"')
_LANE_RE = re.compile(r"q-[0-9A-Za-z_-]+")


# ------------------------------------------------------------------ 读盘（容忍并发写）
def read_text_tolerant(path: Path, retries: int = READ_RETRY) -> tuple[str, str]:
    """读文本；并发写盘时 Windows 会短暂抛 OSError，重试几次而不是崩。"""
    err = ""
    for _ in range(max(1, retries)):
        try:
            return path.read_text(encoding="utf-8", errors="replace"), ""
        except FileNotFoundError:
            return "", "文件不存在"
        except OSError as exc:
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(READ_RETRY_SLEEP)
    return "", err


def read_json_tolerant(path: Path, retries: int = READ_RETRY) -> tuple[Any, str]:
    """读 JSON；半截写入的 slots 文件曾出现过 4 bytes 翻转，解析失败先重试。"""
    err = ""
    for _ in range(max(1, retries)):
        text, terr = read_text_tolerant(path, retries=1)
        if terr:
            err = terr
            time.sleep(READ_RETRY_SLEEP)
            continue
        try:
            return json.loads(text), ""
        except ValueError as exc:  # JSONDecodeError 是 ValueError 子类
            err = f"JSON 解析失败: {exc}"
            time.sleep(READ_RETRY_SLEEP)
    return None, err


def parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


# ------------------------------------------------------------------ 三个来源的视图
@dataclass
class SlotView:
    index: int
    line: int | None
    raw: dict[str, Any]

    @property
    def task(self) -> str:
        return str(self.raw.get("task") or "").strip()

    @property
    def pid(self) -> int | None:
        try:
            pid = int(self.raw.get("pid") or 0)
        except (TypeError, ValueError):
            return None
        return pid or None

    def evidence(self) -> str:
        where = f"slots[{self.index}]" + (f" L{self.line}" if self.line else "")
        flags = ""
        if self.raw.get("pending_claim"):
            flags += " pending_claim"
        if self.raw.get("stale"):
            flags += " stale"
        return (f"{where} task={self.task or '?'} pid={self.pid or 'null'} "
                f"source={self.raw.get('source') or '?'}{flags}")


def load_slots(text: str) -> tuple[list[SlotView], str]:
    """解析槽位数组，并把第 k 个条目的 `"task"` 字段钉到物理行号。

    行号映射带自校验：若文本行序与数组序对不上（格式变了/条目缺 task），
    宁可不给行号，也不给错误的行号。
    """
    err = ""
    try:
        data = json.loads(text) if text.strip() else []
    except ValueError as exc:
        return [], f"slots JSON 解析失败: {exc}"
    if not isinstance(data, list):
        return [], "slots 不是数组（派工器写坏了？）"
    entries = [s for s in data if isinstance(s, dict)]
    matches = [(no, m.group("tid")) for no, line in enumerate(text.splitlines(), 1)
               for m in [_SLOT_TASK_RE.search(line)] if m]
    lines: list[int | None] = [None] * len(entries)
    if len(matches) == len(entries) and all(
            matches[i][1] == str(entries[i].get("task") or "") for i in range(len(entries))):
        lines = [no for no, _ in matches]
    elif len(matches) != len(entries):
        err = f"行号映射跳过：task 行 {len(matches)} 条 ≠ 槽位 {len(entries)} 条"
    views = [SlotView(index=i, line=lines[i], raw=s) for i, s in enumerate(entries)]
    return views, err


def load_queue(data: Any) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """队列条目（id → item）与 id 字段的行号（尽量给，给不出就不给）。"""
    if not isinstance(data, dict):
        return {}, {}
    items = [i for i in (data.get("items") or []) if isinstance(i, dict)]
    by_id = {str(i.get("id")): i for i in items}
    return by_id, {}


def queue_id_lines(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for no, line in enumerate(text.splitlines(), 1):
        m = _QUEUE_ID_RE.match(line)
        if m:
            out.setdefault(m.group("tid"), no)
    return out


@dataclass
class JournalView:
    claims: dict[str, dict[str, Any]] = field(default_factory=dict)   # 被认领的任务 → 最新 claim
    events: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    error: str = ""
    n_lines: int = 0
    n_claims_in_window: int = 0

    def evidence(self, task: str) -> str:
        ev = self.claims.get(task)
        if not ev:
            return "journal 窗口内无 claim"
        lane = f" lane={ev['lane']}" if ev.get("lane") and ev["lane"] != task else ""
        return (f"journal:L{ev['line']} {ev['ts']} {ev['actor']} claim "
                f"task={ev['task']}{lane} pid={ev.get('pid') or '-'}")


CLAIM_ACTIONS = {"claim"}
TERMINAL_ACTIONS = {"done", "fail"}
RECOVERY_ACTIONS = {"reap", "reclaim", "release", "drop", "dropped", "close"}


def load_journal(text: str, *, since: datetime | None = None) -> JournalView:
    view = JournalView()
    lines = text.splitlines()
    view.n_lines = len(lines)
    for no, raw in enumerate(lines, 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        ts = str(rec.get("ts") or "")
        if since and ts and ts < since.isoformat(timespec="seconds"):
            continue
        task = str(rec.get("task") or "").strip()
        target = str(rec.get("target") or "").strip()
        action = str(rec.get("action") or "")
        keys = {k for k in (task, target) if k.startswith("q-")}
        if not keys:
            continue
        row = {
            "line": no, "ts": ts, "actor": str(rec.get("actor") or ""),
            "action": action, "task": task, "target": target,
            "pid": rec.get("pid"), "detail": str(rec.get("detail") or ""),
        }
        for key in keys:
            view.events.setdefault(key, []).append(row)
        if action in CLAIM_ACTIONS and task:
            # 跨任务号认领是既有机制（见 queue.py resolve_holder_pid 的 q-375 注释）：
            # task 是认领者自己那一路，target 才是实际被认领的任务。
            claimed = target if target.startswith("q-") else task
            row["claimed"] = claimed
            row["lane"] = task
            prev = view.claims.get(claimed)
            if prev is None or (row["ts"], row["line"]) >= (prev["ts"], prev["line"]):
                view.claims[claimed] = row
            view.n_claims_in_window += 1
    return view


# ------------------------------------------------------------------ 对账
@dataclass
class Finding:
    task: str
    kind: str
    detail: str
    slot_ev: str = "槽位无（slots 索引未命中）"
    queue_ev: str = "队列无（in_progress 未命中）"
    journal_ev: str = "journal 窗口内无 claim"

    def to_dict(self) -> dict[str, Any]:
        return {"task": self.task, "kind": self.kind, "detail": self.detail,
                "slot": self.slot_ev, "queue": self.queue_ev, "journal": self.journal_ev}


def _age_sec(ts: Any, now: datetime) -> float | None:
    dt = parse_ts(ts)
    if dt is None:
        return None
    return (now - dt).total_seconds()


def _queue_evidence(item: dict[str, Any] | None, task: str,
                    lines: dict[str, int]) -> str:
    if item is None:
        return "队列无（in_progress 未命中）"
    where = f"queue.json L{lines[task]}" if task in lines else "queue.json"
    return (f"{where} status={item.get('status')} claimed_by={item.get('claimed_by') or 'null'} "
            f"holder_pid={item.get('holder_pid') or 'null'} closed_at={item.get('closed_at') or '-'}")


def reconcile(
    slots: Sequence[SlotView],
    items: dict[str, dict[str, Any]],
    journal: JournalView,
    queue_lines: dict[str, int],
    *,
    now: datetime,
    grace_sec: int = CLAIM_GRACE_SEC,
) -> tuple[list[Finding], list[str], list[str]]:
    """逐任务比对三方，返回 (差异行, 待认领宽限内的任务, 三方一致任务)。"""
    findings: list[Finding] = []
    pending_window: list[str] = []
    ok_tasks: list[str] = []

    slot_by_task: dict[str, list[SlotView]] = {}
    for s in slots:
        if s.task:
            slot_by_task.setdefault(s.task, []).append(s)

    # 对账范围只取「此刻相关的三条线」：槽位里挂着的、队列在跑的、journal 还在认领的。
    # 不把 500+ 条历史任务摊进来——那不是对账，是翻旧账。
    running_ids = {t for t, i in items.items() if str(i.get("status")) == "in_progress"}
    tasks = sorted(set(slot_by_task) | running_ids | set(journal.claims))

    # 同一 pid 被多条槽位共用：串号的一个独立信号（同一路记了两条账）
    pid_tasks: dict[int, list[str]] = {}
    for s in slots:
        if s.pid:
            pid_tasks.setdefault(s.pid, []).append(s.task)

    pid_conflicts: dict[str, list[str]] = {}
    for pid, owners in pid_tasks.items():
        uniq = sorted({t for t in owners if t})
        if len(uniq) > 1:
            for t in uniq[1:]:
                pid_conflicts.setdefault(t, []).append(
                    f"pid {pid} 同时记在 {'/'.join(uniq)} 上")

    for task in tasks:
        entries = slot_by_task.get(task, [])
        item = items.get(task)
        claim = journal.claims.get(task)
        status = str((item or {}).get("status") or "")
        running = status == "in_progress"

        slot_ev = "；".join(e.evidence() for e in entries) or "槽位无（slots 索引未命中）"
        queue_ev = _queue_evidence(item, task, queue_lines)
        journal_ev = journal.evidence(task)

        def add(kind: str, detail: str) -> None:
            findings.append(Finding(task=task, kind=kind, detail=detail,
                                    slot_ev=slot_ev, queue_ev=queue_ev,
                                    journal_ev=journal_ev))

        # --- 槽位侧：有槽、队列不在跑
        if entries and not running:
            age = min((a for a in (_age_sec(e.raw.get("ts_start"), now) for e in entries)
                       if a is not None), default=None)
            if status in {"done", "failed", "dropped"}:
                add("陈旧槽", f"任务已 {status}（closed_at={item.get('closed_at') or '-'}），"
                              f"槽位仍在（pid {','.join(str(e.pid or 'null') for e in entries)} 多为启动外壳）")
            elif age is not None and age <= grace_sec:
                # 正常认领窗口：派工器刚派出、tick 还没 claim 落盘。
                # 不要求槽位已带 pending_claim——那是 reconcile 下一轮才补的标记
                # （dispatcher.py _slot_holds_claim 的 q-476 注释），刚起的槽位此刻必然没有。
                pending_window.append(task)
            else:
                why = f"派出 {int(age)}s" if age is not None else "ts_start 缺失"
                if any(bool(e.raw.get("pending_claim")) for e in entries):
                    why += f" > 宽限 {grace_sec}s 仍未认领"
                has_claim_note = ""
                if claim:
                    has_claim_note = "；journal 有 claim 但队列未落 in_progress"
                add("虚拟槽", f"槽位在、队列不在跑（{why}）{has_claim_note}——"
                              "派工器会把这路算成在跑，属 q-392 型虚高")
        # --- 队列侧：在跑但槽位没有
        if running and not entries:
            add("缺槽", "队列 in_progress 有这条、槽位没有；补登槽位会是 pid=null，"
                       "进程崩了只能等 120 分钟硬线")
        # --- 任务号串号
        if running:
            claimed_by = str((item or {}).get("claimed_by") or "")
            lane = claimed_by[len("tick:"):] if claimed_by.startswith("tick:") else claimed_by
            if lane and lane != task:
                # 跨任务号认领本身是既有机制（next 回落、替别人收口），单列提示；
                # 只有「同一路同时压着两条 in_progress」或 claimed_by 根本不是任务号时才升为串号。
                if lane in running_ids - {task}:
                    add("串号:claimed_by", f"claimed_by={claimed_by}，但 {lane} 自己也有一条 "
                                           f"in_progress——一路被拆成两路记账")
                elif not _LANE_RE.fullmatch(lane):
                    add("串号:claimed_by", f"claimed_by={claimed_by} 不是合法任务号")
                else:
                    findings.append(Finding(
                        task=task, kind=KIND_SOFT_CLAIM,
                        detail=f"claimed_by={claimed_by}，本任务号是 {task}（跨路认领，"
                               "回落/替别人收口时会出现，留痕供核对）",
                        slot_ev=slot_ev, queue_ev=queue_ev, journal_ev=journal_ev))
            holder = (item or {}).get("holder_pid")
            for e in entries:
                if e.pid and holder and int(holder) != int(e.pid):
                    add("串号:pid", f"槽位 pid={e.pid} ≠ 队列 holder_pid={holder}"
                                    "（槽位被重建过，认领时的句柄已不是现在这条）")
        # --- journal 侧
        if claim:
            actor = str(claim.get("actor") or "")
            lane = str(claim.get("lane") or claim.get("task") or "")
            if actor and lane and actor != f"tick:{lane}":
                add("串号:journal", f"最新 claim 的 actor={actor}，但记的是 {lane} 这一路"
                                    f"（实际认领 {claim.get('claimed') or task}；"
                                    "actor 与任务号对不上）")
            closed = parse_ts((item or {}).get("closed_at"))
            claimed = parse_ts(claim.get("ts"))
            if item is None:
                age = _age_sec(claim["ts"], now)
                if age is not None and age > grace_sec:
                    hint = str(claim.get("detail") or "")[:24]
                    add("幽灵 claim", f"journal 认领了 {task}，但队列里没有这条任务"
                                      f"（claim@{claim['ts']}，{int(age)}s 前"
                                      f"{'；detail=' + hint if hint else ''}）")
            elif closed and claimed and claimed > closed:
                add("幽灵 claim", f"claim@{claim['ts']} 晚于任务 closed_at="
                                  f"{(item or {}).get('closed_at')}——认领了一条已关闭的任务")
            elif not running and status in {"", "pending"}:
                later = [e for e in journal.events.get(task, [])
                         if e["ts"] > claim["ts"]
                         and e["action"] in TERMINAL_ACTIONS | RECOVERY_ACTIONS]
                if not later:
                    age = _age_sec(claim["ts"], now)
                    if age is not None and age > grace_sec:
                        add("幽灵 claim", f"claim@{claim['ts']} 之后队列已回 {status or 'pending'}，"
                                          f"却没有任何 done/fail/reap/reclaim 记录"
                                          f"（{int(age)}s 前，超宽限 {grace_sec}s）")
        # --- 槽位重复 / 共用 pid
        if len(entries) > 1:
            add("重复槽", f"同一任务 {len(entries)} 条槽位："
                          f"{', '.join(f'slots[{e.index}]' for e in entries)}")
        for note in pid_conflicts.get(task, []):
            add("串号:共用pid", note)
        # --- 弱账目（只提示）
        if running and not (item or {}).get("holder_pid"):
            findings.append(Finding(task=task, kind=KIND_SOFT,
                                    detail="claimed_by 有值但 holder_pid 为空：认领时探不到宿主，"
                                           "lease_death 只能等 120 分钟硬线",
                                    slot_ev=slot_ev, queue_ev=queue_ev, journal_ev=journal_ev))

        if (entries or running) and not any(
                f.task == task and f.kind in KIND_ORDER for f in findings):
            ok_tasks.append(task)

    findings.sort(key=lambda f: (KIND_ORDER.get(f.kind, 90), f.task))
    return findings, pending_window, ok_tasks


def archived_claims(slots: Sequence[SlotView], items: dict[str, dict[str, Any]],
                    journal: JournalView) -> list[str]:
    """journal 里有 claim、槽位和队列都已不在的收口任务（只在统计里占一行，不逐条列）。"""
    busy = {s.task for s in slots if s.task}
    running = {t for t, i in items.items() if str(i.get("status")) == "in_progress"}
    return sorted(t for t in journal.claims if t not in busy and t not in running)


# ------------------------------------------------------------------ 报告
def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    counts = payload["counts"]
    lines: list[str] = []
    lines.append("# 槽位三方对账（只读体检）")
    lines.append("")
    lines.append(f"> 快照时间 {meta['snapshot_at']}｜命令 `{meta['command']}`")
    lines.append("> **只读**：不写 slots 文件、不改队列状态、不动 journal。"
                 "8 路并发下这份截面 10 秒后就会变，差异行都带证据行号，按同一时刻复核。")
    lines.append("")
    lines.append("## 一、读数")
    lines.append("")
    lines.append("| 来源 | 文件 | 读数 | 读取 |")
    lines.append("|---|---|---|---|")
    for row in payload["sources"]:
        lines.append(f"| {row['name']} | `{row['path']}` | {row['count']} | {row['status']} |")
    lines.append("")
    lines.append(f"对账范围 {counts['tasks']} 个任务号：一致 {counts['ok']} / "
                 f"待认领（宽限内）{counts['pending_window']} / 差异 {counts['diffs']} "
                 f"/ 提示 {counts['soft']}；其余 {counts['archived']} 条只剩 journal claim，"
                 "已收口，只计数不逐条列。")
    lines.append("")
    if payload["errors"]:
        lines.append("**读数告警**：" + "；".join(payload["errors"]) + "——这一刻不要下结论。")
        lines.append("")

    lines.append("## 二、差异表")
    lines.append("")
    if not payload["findings"]:
        lines.append("无差异行：三个来源逐任务对得上。")
    else:
        lines.append("| # | 任务 | 类型 | 槽位证据 | 队列证据 | journal 证据 | 判读 |")
        lines.append("|---|---|---|---|---|---|---|")
        for i, f in enumerate(payload["findings"], 1):
            kind = f["kind"] if f["kind"] in KIND_ORDER else f["kind"]
            lines.append(f"| {i} | {f['task']} | {kind} | {f['slot']} | {f['queue']} | "
                         f"{f['journal']} | {f['detail']} |")
    lines.append("")

    lines.append("## 三、一致与待认领（复核用）")
    lines.append("")
    if payload["ok_rows"]:
        lines.append("三方一致：")
        for row in payload["ok_rows"]:
            lines.append(f"- {row['task']}：{row['slot']}；{row['queue']}；{row['journal']}")
        lines.append("")
    if payload["pending_rows"]:
        lines.append("待认领（派出未超 240s，不算差异）：")
        for row in payload["pending_rows"]:
            lines.append(f"- {row['task']}：{row['slot']}；{row['queue']}")
        lines.append("")

    lines.append("## 四、判读口径")
    lines.append("")
    lines.append("- **虚拟槽（q-392 型）**：槽位在、队列不在跑、且没有宽限期内的活认领。"
                 "派工器按槽位算路数，等于白占一个并发位；处置是等 reconcile 摘槽，"
                 "别手动删文件（reconcile 每轮以队列为准重建）。")
    lines.append("- **缺槽**：队列 in_progress 有、槽位没有。派工器会补一条 `pid=null / source=queue`，"
                 "补完也判不了死活，只能等 120 分钟租约线——要盯的是为什么槽位会丢（多为启动外壳早退）。")
    lines.append("- **串号**：一路同时压着两条 `in_progress`、`claimed_by` 不是合法任务号、"
                 "槽位 pid 与队列 `holder_pid` 不同、journal 最新 claim 的 actor 与它记的那一路对不上、"
                 "同任务多条槽、多个任务共用一个 pid。")
    lines.append("- **提示：跨路认领**：`claimed_by` 是别的一路（本任务号与它不同），但那一路上没有别的"
                 "in_progress。这是 next 回落 / 替别人收口的既有形态，不算差异，留痕供核对。")
    lines.append("- **陈旧槽**：任务已 done/failed，槽位还挂着启动外壳——外壳存活不算在跑，"
                 "reconcile 会摘，不计事故。")
    lines.append("- **幽灵 claim**：journal 认领过、队列里却没有这条任务（或认领晚于 closed_at），"
                 "又没有任何 done/fail/reap/reclaim 记录，留痕链断了。")
    lines.append(f"- **{KIND_SOFT}**：在跑但 `holder_pid` 为空，回收只能走 120 分钟硬线，不进差异表。")
    lines.append("")
    lines.append("## 五、怎么复核")
    lines.append("")
    lines.append("```")
    lines.append("python scripts/check_slot_truth.py            # 人读，rc=2 表示有差异")
    lines.append("python scripts/check_slot_truth.py --json     # 机器读")
    lines.append("git show :ops/.dispatcher_slots.json | nl -ba | sed -n '<L-2>,<L+2>p'")
    lines.append("sed -n '<journal L>p' data/logs/journal.jsonl")
    lines.append("```")
    lines.append("")
    lines.append("要复现**同一份**截面：先把当时三个文件各拷一份副本，再用 "
                 "`--slots/--queue/--journal` 指向副本、`--now` 传快照时间重跑——"
                 "现场文件一直在被派工器和 tick 改写，直接重跑只会得到新截面。")
    lines.append("")
    return "\n".join(lines)


def build_payload(
    *,
    slots_path: Path,
    queue_path: Path,
    journal_path: Path,
    now: datetime,
    grace_sec: int = CLAIM_GRACE_SEC,
    window_min: int = JOURNAL_WINDOW_MIN,
) -> dict[str, Any]:
    errors: list[str] = []
    sources: list[dict[str, Any]] = []

    slots_text, slots_err = read_text_tolerant(slots_path)
    slots, slots_parse_err = load_slots(slots_text) if slots_text else ([], "文件不存在")
    if slots_err or slots_parse_err:
        errors.append(f"slots：{slots_err or slots_parse_err}")
    src_slot = sum(1 for s in slots if str(s.raw.get("source")) == "queue")
    handle = len(slots) - src_slot
    sources.append({
        "name": "槽位", "path": str(slots_path), "count": len(slots),
        "status": (f"handle {handle} / queue {src_slot}" if slots else "空"),
    })

    queue_text, queue_err = read_text_tolerant(queue_path)
    queue_data = None
    if queue_text:
        try:
            queue_data = json.loads(queue_text)
        except ValueError as exc:
            queue_err = f"JSON 解析失败: {exc}"
    items, _ = load_queue(queue_data)
    qlines = queue_id_lines(queue_text)
    running_ids = [t for t, i in items.items() if str(i.get("status")) == "in_progress"]
    if queue_err:
        errors.append(f"queue：{queue_err}")
    sources.append({
        "name": "队列 in_progress", "path": str(queue_path), "count": len(running_ids),
        "status": "OK" if not queue_err else queue_err,
    })

    since = now - timedelta(minutes=max(1, window_min))
    journal_text, journal_err = read_text_tolerant(journal_path)
    journal = load_journal(journal_text, since=since) if journal_text else JournalView()
    if journal_err:
        errors.append(f"journal：{journal_err}")
    sources.append({
        "name": "journal claim", "path": str(journal_path),
        "count": journal.n_claims_in_window,
        "status": f"OK（窗口 {window_min} 分钟，读 {journal.n_lines} 行）"
        if not journal_err else journal_err,
    })

    if errors:
        # 关键来源读不出就标 rc=3，别拿半套账下结论
        rc = 3
    findings, pending_window, ok_tasks = reconcile(
        slots, items, journal, qlines, now=now, grace_sec=grace_sec)
    real = [f for f in findings if f.kind in KIND_ORDER]
    soft = [f for f in findings if f.kind in SOFT_KINDS]
    archived = archived_claims(slots, items, journal)
    if not errors:
        rc = 2 if real else 0

    slot_ev = {f.task: f.slot_ev for f in findings}
    queue_ev = {f.task: f.queue_ev for f in findings}
    journal_ev = {f.task: f.journal_ev for f in findings}

    def row_of(task: str, *, with_journal: bool = True) -> dict[str, str]:
        slot = slot_ev.get(task) or "；".join(
            s.evidence() for s in slots if s.task == task) or "槽位无"
        queue = queue_ev.get(task) or _queue_evidence(items.get(task), task, qlines)
        row = {"task": task, "slot": slot, "queue": queue}
        if with_journal:
            row["journal"] = journal_ev.get(task) or journal.evidence(task)
        return row

    payload = {
        "meta": {
            "snapshot_at": now.astimezone().isoformat(timespec="seconds"),
            "command": "python scripts/check_slot_truth.py",
            "grace_sec": grace_sec,
            "window_min": window_min,
            "rc": rc,
        },
        "sources": sources,
        "errors": errors,
        "counts": {
            "tasks": len({s.task for s in slots if s.task} | set(running_ids)
                         | set(journal.claims)),
            "slots": len(slots), "queue_in_progress": len(running_ids),
            "journal_claims": journal.n_claims_in_window,
            "ok": len(ok_tasks), "pending_window": len(pending_window),
            "diffs": len(real), "soft": len(soft), "archived": len(archived),
        },
        "findings": [f.to_dict() for f in findings],
        "ok_rows": [row_of(t) for t in ok_tasks],
        "pending_rows": [row_of(t, with_journal=False) for t in pending_window],
        "archived_claims": archived,
        "rc": rc,
    }
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="slots × 队列 in_progress × journal claim 三方对账（只读）")
    ap.add_argument("--slots", default=str(DEFAULT_SLOTS))
    ap.add_argument("--queue", default=str(DEFAULT_QUEUE))
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--md-out", default="", help="把报告写到这个路径（默认只打印到 stdout）")
    ap.add_argument("--json-out", default="", help="把结构化结果写到这个路径")
    ap.add_argument("--json", action="store_true", help="stdout 输出 JSON 而不是人读报告")
    ap.add_argument("--grace", type=int, default=CLAIM_GRACE_SEC, help="派出后等 claim 的宽限秒数")
    ap.add_argument("--window-min", type=int, default=JOURNAL_WINDOW_MIN,
                    help="journal 回溯窗口（分钟）")
    ap.add_argument("--now", default="", help="固定快照时间（ISO，单测/复盘用）")
    args = ap.parse_args(argv)

    now = parse_ts(args.now) if args.now else datetime.now().astimezone().replace(tzinfo=None)
    if now is None:
        print(f"--now 解析失败: {args.now}", file=sys.stderr)
        return 3
    payload = build_payload(
        slots_path=Path(args.slots), queue_path=Path(args.queue),
        journal_path=Path(args.journal), now=now,
        grace_sec=max(0, args.grace), window_min=max(1, args.window_min),
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    text = json.dumps(payload, ensure_ascii=False, indent=2) if args.json else render(payload)
    if args.md_out:
        Path(args.md_out).write_text(render(payload), encoding="utf-8")
        print(f"报告 → {args.md_out}")
    else:
        print(text)
    c = payload["counts"]
    print(f"slots {c['slots']} / 队列 {c['queue_in_progress']} / journal claim "
          f"{c['journal_claims']}｜一致 {c['ok']}｜待认领 {c['pending_window']}｜"
          f"差异 {c['diffs']}｜提示 {c['soft']}｜rc={payload['rc']}", file=sys.stderr)
    return int(payload["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
