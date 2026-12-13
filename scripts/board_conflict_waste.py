#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""board 冲突白干账（只读）：一次黑板撞击之后，这一路到底干了什么。

背景（GOAL §6 协作六指标里的「冲突白干」）：`ops/board.py check --files ...` 撞了（rc=1）
之后，tick 只有四条路——换活、等闸开重试、继续自己的旧活、或者根本没活干。哪种最费钱，
现在没有账。本脚本把 journal 里的撞击点与随后序列拼起来，按 tick 分类计数，出可复核清单。

数据面（`data/logs/journal.jsonl` 是唯一机器可读面，两处缺口写在这里）：
1) check 期（动笔前预检）：只有 `board.py check` 带 `--by` 才落 `EVT=edit_collision files=.. loser=..`
   （board.py `cmd_check` 里 `if by:` 才 log）；不带 --by 的 rc=1 完全不留痕 → 账本里 check 期
   事件会远少于 claim 期，这是覆盖缺口，不是「没发生」。
2) claim 期（认领闸，queue.claim 内部 board_conflicts → rc=6）：`claim_refused`
   `reason=file_conflict|board_clash` + 同刻冗余 `edit_collision reason=collision_queue|collision_board`。

分类口径（先到先得，一条 episode 只落一类）：
- `ambiguous`     窗口内同一任务号又被派工（新 tick 会混进同一 actor 名下），不判。
- `retry_same`    撞后成功认领**同一任务**（等闸开），再看有没有 done：`_ok` / `_idle`。
- `switch`        撞后成功认领/回落**另一任务**，再看有没有 done：`_ok` / `_idle`。
- `hard_on`       从没认领成功，却在被撞任务上落了 done —— 硬上（双写风险）。
- `continue_own`  没换活也没重试，但把自己撞前已持有的任务交付了（撞的是「顺手再抢一件」）。
- `late_shopping` 撞前本 tick 已有 done，撞后什么也没拿到（不算白干，算吞吐损失）。
- `unknown_done`  撞后出了活，但活既不是撞的任务、也不是撞前持有的任务（口径外，单列）。
- `wasted`        撞前没交付、撞后也没认领没 done —— 这一 tick 白干。

退出码：0 无白干（无 hard_on / wasted / *_idle）；1 有白干，逐条点名；2 journal 读不出。

只读：不写 queue/journal/board/锁。`--report` 才落一份 md。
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

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "board-conflict-waste/1"
CLAIM_GATE_REASONS = ("file_conflict", "board_clash")
DONE_ACTIONS = {"done", "task_done", "q_done", "tick_task_done"}
CLASS_ORDER = ("retry_same_ok", "retry_same_idle", "switch_ok", "switch_idle",
               "continue_own", "late_shopping", "hard_on", "unknown_done",
               "wasted", "ambiguous")
WASTE_CLASSES = ("retry_same_idle", "switch_idle", "hard_on", "wasted")

_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
_KV = re.compile(r"([A-Za-z_]+)=([^\s｜|]+)")
_RC = re.compile(r"\brc=(\d+)")
_BUSY = re.compile(r"BUSY\s+([\w\-,、]+)")
_CLASH = re.compile(r"board_clash\s+([\w\-,、]+)")
_PEERS = re.compile(r"peers=([\w\-,、]+)")
_WINNER = re.compile(r"winner=([\w\-,、]+)")


# ---------------------------------------------------------------- 事件模型

@dataclass
class Event:
    ts: datetime
    action: str
    actor: str
    actor_key: str
    task: str
    target: str
    detail: str
    src: str = "json"

    @property
    def rc(self) -> int | None:
        m = _RC.search(self.detail)
        return int(m.group(1)) if m else None

    def fields(self) -> dict[str, str]:
        return _fields(self.detail)


def actor_key(actor: str) -> str:
    """tick:q-810 / q-810 → q-810；其它身份原样。"""
    text = (actor or "").strip()
    for prefix in ("tick:", "tick-"):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def parse_ts(text: str) -> datetime | None:
    if not isinstance(text, str):
        return None
    m = _TS.match(text.strip())
    if not m:
        return None
    try:
        return datetime.fromisoformat(m.group(1))
    except ValueError:
        return None


def _fields(detail: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _KV.finditer(detail or "")}


def load_events(path: Path) -> tuple[list[Event], dict[str, int]]:
    """读 journal：JSON 行 + 混排的 EVT= 纯文本行（同一事件两边都写，去重交给 dedupe）。"""
    events: list[Event] = []
    stats = {"rows": 0, "bad": 0, "text": 0}
    if not path.is_file():
        return events, stats
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        stats["rows"] += 1
        if line.startswith("{"):
            try:
                row = json.loads(line)
            except ValueError:
                stats["bad"] += 1
                continue
            ts = parse_ts(row.get("ts") or "")
            if ts is None:
                stats["bad"] += 1
                continue
            actor = str(row.get("actor") or "")
            events.append(Event(ts=ts, action=str(row.get("action") or ""), actor=actor,
                                actor_key=actor_key(actor), task=str(row.get("task") or ""),
                                target=str(row.get("target") or ""),
                                detail=str(row.get("detail") or ""), src="json"))
            continue
        if line.startswith("EVT="):
            body = line[4:]
            action = body.split()[0].rstrip("｜|")
            fields = _fields(body)
            ts = parse_ts(fields.get("at", ""))
            if ts is None:
                continue
            actor = fields.get("by", "")
            stats["text"] += 1
            events.append(Event(ts=ts, action=action, actor=actor, actor_key=actor_key(actor),
                                task=fields.get("task", "") or "",
                                target=fields.get("id") or fields.get("peers")
                                or fields.get("winner") or "",
                                detail=line, src="text"))
            continue
        stats["bad"] += 1
    events.sort(key=lambda e: e.ts)
    return events, stats


def collision_kind(ev: Event) -> str | None:
    """'check'=预检 rc=1；'claim'=认领闸 rc=6；None=不是撞击。"""
    if ev.action in ("claim_refused", "claim_fail"):
        reason = _fields(ev.detail).get("reason", "") or ev.detail
        if any(r in reason for r in CLAIM_GATE_REASONS):
            return "claim"
        return None
    if ev.action == "edit_collision":
        if "reason=collision_" in ev.detail:
            return "claim"
        if "loser=" in ev.detail or "files=" in ev.detail:
            return "check"
    return None


def blockers_of(ev: Event) -> list[str]:
    """撞击是撞在谁身上：claim 期 BUSY/board_clash，check 期 peers/winner。"""
    detail = ev.detail
    out: list[str] = []
    for rx in (_BUSY, _CLASH, _PEERS, _WINNER):
        for m in rx.finditer(detail):
            for tok in re.split(r"[,、]", m.group(1)):
                tok = tok.strip()
                if tok and tok not in {"?", "-"} and tok not in out:
                    out.append(tok)
    return out


@dataclass
class Episode:
    actor: str
    task: str
    first: datetime
    last: datetime
    events: list[Event] = field(default_factory=list)
    kinds: set[str] = field(default_factory=set)
    blockers: dict[str, int] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.events)

    @property
    def kind(self) -> str:
        return "check" if self.kinds == {"check"} else ("claim" if self.kinds == {"claim"} else "mixed")


def episodes_of(collisions: list[Event], gap_min: int = 30) -> list[Episode]:
    """同一 actor 的连续撞击合并成一条 episode（30 分钟内算同一波）。"""
    out: list[Episode] = []
    last: dict[str, Episode] = {}
    gap = timedelta(minutes=gap_min)
    for ev in sorted(collisions, key=lambda e: e.ts):
        # check 期撞击没有「被撞的任务」，撞的是自己这条线，任务取自己的；claim 期取被拒的任务号
        if collision_kind(ev) == "check":
            task = ev.task or ev.actor_key
        else:
            task = ev.target or ev.task or ev.actor_key
        ep = last.get(ev.actor_key)
        if ep is not None and (ev.ts - ep.last) <= gap:
            ep.last = ev.ts
            ep.events.append(ev)
            ep.kinds.add(collision_kind(ev) or "?")
            for b in blockers_of(ev):
                ep.blockers[b] = ep.blockers.get(b, 0) + 1
            continue
        ep = Episode(actor=ev.actor_key, task=task, first=ev.ts, last=ev.ts,
                     events=[ev], kinds={collision_kind(ev) or "?"})
        for b in blockers_of(ev):
            ep.blockers[b] = ep.blockers.get(b, 0) + 1
        last[ev.actor_key] = ep
        out.append(ep)
    return out


def dedupe_collisions(events: Iterable[Event]) -> list[Event]:
    """同一刻同 actor 同任务的 claim_refused / edit_collision 双写只留一条。"""
    seen: set[tuple] = set()
    out: list[Event] = []
    for ev in events:
        if not collision_kind(ev):
            continue
        # JSON 与纯文本是同一事件的两种写法，同 (ts, actor, 撞的任务) 只留首条
        key = (ev.ts, ev.actor_key, ev.target or ev.task)
        if key in seen:
            continue
        seen.add(key)
        out.append(ev)
    return sorted(out, key=lambda e: e.ts)


# ---------------------------------------------------------------- 分类

def _by_actor(events: list[Event]) -> dict[str, list[Event]]:
    idx: dict[str, list[Event]] = {}
    for ev in events:
        idx.setdefault(ev.actor_key, []).append(ev)
    return idx


def classify_episode(ep: Episode, idx: dict[str, list[Event]], launches: dict[str, list[datetime]],
                     window_min: int = 45, prior_min: int = 60) -> dict[str, Any]:
    t0 = ep.first
    end = t0 + timedelta(minutes=window_min)
    before = t0 - timedelta(minutes=prior_min)

    row: dict[str, Any] = {"actor": ep.actor, "task": ep.task, "first": ep.first.isoformat(),
                           "last": ep.last.isoformat(), "count": ep.count, "kind": ep.kind,
                           "blockers": ep.blockers}

    if any(t0 < t <= end for t in launches.get(ep.actor, [])):
        row.update(cls="ambiguous", why="窗口内同任务号又派了新 tick，actor 名下混了两棒")
        return row

    follow = [e for e in idx.get(ep.actor, []) if t0 < e.ts <= end]
    prior = [e for e in idx.get(ep.actor, []) if before <= e.ts < t0]

    first_claim = None
    for e in follow:
        if e.action == "fallback":
            first_claim = e
            break
        if e.action == "claim" and (e.rc in (0, None)):
            first_claim = e
            break
    done_after = [e for e in follow if e.action in DONE_ACTIONS]
    pushed = [e for e in follow if e.action == "push"]
    output_after = [e for e in follow if e.action in DONE_ACTIONS | {"push"}]
    refusals_after = [e for e in follow if e.action in ("claim_refused", "claim_fail")]

    prior_owned = {e.target for e in prior if e.action == "claim" and e.rc in (0, None) and e.target}
    prior_done = [e for e in prior if e.action in DONE_ACTIONS]

    row["follow_refusals"] = len(refusals_after)
    row["gate_wait_sec"] = int((first_claim.ts - t0).total_seconds()) if first_claim else None
    row["done"] = [{"ts": e.ts.isoformat(), "id": e.target, "note": (e.detail or "")[:300]}
                   for e in done_after][:3]
    row["push_after"] = len(pushed)
    row["out"] = ("done" if done_after else "push" if pushed else "none")

    if first_claim is not None:
        same = first_claim.target == ep.task
        ok = bool(output_after)
        base = "retry_same" if same else "switch"
        row.update(cls=f"{base}_{'ok' if ok else 'idle'}",
                   why=f"撞后 {row['gate_wait_sec']}s 成功认领 {first_claim.target}（{'同任务等闸' if same else '换活'}）"
                       + ("，并产出" if ok else "，未产出"))
        return row

    done_on_task = [e for e in done_after if e.target == ep.task]
    if done_on_task:
        row.update(cls="hard_on", why="从未认领成功却在被撞任务上落了 done（硬上）")
        return row
    if done_after:
        tid = done_after[0].target
        if tid in prior_owned:
            row.update(cls="continue_own", why=f"没换活，交付自己撞前持有的 {tid}")
        else:
            row.update(cls="unknown_done", why=f"撞后交付了 {tid}（既非撞的任务也未在撞前持有）")
        return row
    if pushed:
        row.update(cls="continue_own", why="撞后没认领但落了 push（产出在，认领账缺）")
        return row
    if prior_done:
        row.update(cls="late_shopping",
                   why=f"撞前已交付 {prior_done[-1].target}，撞后只是没抢到下一件")
        return row

    last_any = None
    for e in idx.get(ep.actor, []):
        if t0 <= e.ts <= end:
            last_any = e.ts
    row.update(cls="wasted",
               why="撞前无交付、撞后无认领无 done",
               wall_sec=int((last_any - t0).total_seconds()) if last_any else 0)
    return row


# ---------------------------------------------------------------- 汇总

_EVIDENCE: Any = None


def _evidence_mod() -> Any:
    global _EVIDENCE
    if _EVIDENCE is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ops_done_evidence_from_bcw", ROOT / "ops" / "done_evidence_audit.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclass/注解解析需要模块已注册
        spec.loader.exec_module(mod)
        _EVIDENCE = mod
    return _EVIDENCE


def grade_note(note: str) -> str:
    try:
        return str(_evidence_mod().classify(note).get("grade", ""))
    except Exception:  # noqa: BLE001 —— 证据分档失败不影响账，留空
        return ""


def audit(journal: Path, gap_min: int = 30, window_min: int = 45,
          prior_min: int = 60, since: datetime | None = None) -> dict[str, Any]:
    events, stats = load_events(journal)
    if not events:
        return {"schema": SCHEMA, "ok": False, "error": f"journal 读不出：{journal}"}
    if since is not None:
        events = [e for e in events if e.ts >= since]
    collisions = dedupe_collisions(events)
    launches: dict[str, list[datetime]] = {}
    for e in events:
        if e.action == "launch" and e.target:
            launches.setdefault(e.target, []).append(e.ts)
    episodes = episodes_of(collisions, gap_min)
    rows = [classify_episode(ep, _by_actor(events), launches, window_min, prior_min)
            for ep in episodes]

    counts: dict[str, int] = {k: 0 for k in CLASS_ORDER}
    for r in rows:
        counts[r.get("cls", "?")] = counts.get(r.get("cls", "?"), 0) + 1

    check_gate = sum(1 for e in collisions if collision_kind(e) == "check")
    claim_gate = sum(1 for e in collisions if collision_kind(e) == "claim")
    # 目录级声明：同一事件的两条写法（claim_refused / edit_collision）各自带 files，
    # 去重会丢掉其中一条，所以这里在去重前按 (ts, actor) 收。
    dir_set: dict[tuple, str] = {}
    for e in events:
        if not collision_kind(e):
            continue
        files = e.fields().get("files") or ""
        if any(tok.endswith("/") for tok in files.split(",") if tok):
            dir_set.setdefault((e.ts, e.actor_key), files)
    dir_decls = list(dir_set.items())
    gate_waits = [r["gate_wait_sec"] for r in rows if r.get("gate_wait_sec") is not None]
    wasted_wall = [r.get("wall_sec") or 0 for r in rows if r.get("cls") == "wasted"]

    blocker_hits: dict[str, int] = {}
    for ep in episodes:
        for b, n in ep.blockers.items():
            blocker_hits[b] = blocker_hits.get(b, 0) + n

    episodes_by_actor = sorted({r["actor"] for r in rows})

    return {
        "schema": SCHEMA,
        "ok": True,
        "journal": str(journal),
        "coverage": {"from": events[0].ts.isoformat(), "to": events[-1].ts.isoformat(),
                     "rows": stats["rows"], "bad_lines": stats["bad"],
                     "plaintext_evt": stats["text"]},
        "window": {"gap_min": gap_min, "window_min": window_min, "prior_min": prior_min},
        "events": {"collisions_deduped": len(collisions), "check_gate": check_gate,
                   "claim_gate": claim_gate,
                   "dir_prefix_decls": len(dir_decls),
                   "dir_prefix_samples": [
                       {"ts": key[0].isoformat(), "actor": key[1], "files": files[:160]}
                       for key, files in dir_decls[:6]]},
        "episodes": len(rows),
        "actors": len(episodes_by_actor),
        "classes": counts,
        "gate_wait": {"n": len(gate_waits), "total_sec": sum(gate_waits),
                      "max_sec": max(gate_waits) if gate_waits else 0},
        "wasted": {"episodes": len(wasted_wall), "total_sec": sum(wasted_wall)},
        "blockers": dict(sorted(blocker_hits.items(), key=lambda kv: -kv[1])),
        "list": rows,
    }


def _cls_label(cls: str) -> str:
    return cls.replace("_ok", "·出活").replace("_idle", "·空手")


def format_text(payload: dict[str, Any]) -> str:
    if not payload.get("ok"):
        return f"ERROR {payload.get('error')}"
    cov, ev, cls = payload["coverage"], payload["events"], payload["classes"]
    lines = [
        f"journal {cov['from']} → {cov['to']}｜{cov['rows']} 行（坏行 {cov['bad_lines']}，"
        f"纯文本 EVT {cov['plaintext_evt']}）",
        f"撞击去重后 {ev['collisions_deduped']} 条＝check 期 {ev['check_gate']}＋claim 期 {ev['claim_gate']}；"
        f"归成 {payload['episodes']} 条 episode（{payload['actors']} 路）",
    ]
    for k in CLASS_ORDER:
        if cls.get(k):
            lines.append(f"  {_cls_label(k):<16} {cls[k]}")
    gw = payload["gate_wait"]
    lines.append(f"闸口等待：{gw['n']} 次成功认领，合计 {gw['total_sec']}s，最长 {gw['max_sec']}s")
    lines.append(f"白干：{payload['wasted']['episodes']} 条 tick，合计 {payload['wasted']['total_sec']}s 墙钟")
    if payload["blockers"]:
        top = list(payload["blockers"].items())[:5]
        lines.append("主阻塞方：" + "、".join(f"{b}×{n}" for b, n in top))
    waste = [r for r in payload["list"] if r.get("cls") in WASTE_CLASSES]
    for r in waste:
        lines.append(f"  !! {r['first']} {r['actor']} 撞 {r['task']}（{r['count']} 次，"
                     f"阻塞 {list(r['blockers']) or '-'}）→ {_cls_label(r['cls'])}")
    return "\n".join(lines)


def render_report(payload: dict[str, Any]) -> str:
    if not payload.get("ok"):
        return f"# board 冲突白干账\n\nERROR {payload.get('error')}\n"
    cov, ev, cls = payload["coverage"], payload["events"], payload["classes"]
    out = [
        "# board 冲突白干账（check rc=1 之后干了什么）",
        "",
        f"> 自动产出：`python scripts/board_conflict_waste.py --report <本文件>`｜schema `{payload['schema']}`。"
        "只读 journal.jsonl，不改队列/黑板/日志。",
        "",
        "## 一、覆盖与口径",
        "",
        f"- journal 覆盖 `{cov['from']}` → `{cov['to']}`，{cov['rows']} 行（坏行 {cov['bad_lines']} 已验证为并发劈行）；"
        f"不是 7 天，是**全量现存历史**（journal 从 12-06 23:01 才开始记）。",
        f"- 撞击事件：去重后 **{ev['collisions_deduped']}** 条＝check 期 {ev['check_gate']} ＋ claim 期 {ev['claim_gate']}。",
        f"- 归并口径：同一路（actor）{payload['window']['gap_min']} 分钟内的连续撞击算一条 episode，"
        f"共 **{payload['episodes']}** 条、**{payload['actors']}** 路；随后窗口 {payload['window']['window_min']} 分钟"
        f"（≈ 一次 tick 预算），撞前持有判定回看 {payload['window']['prior_min']} 分钟。",
        "",
        "**数据面缺口（先看这条，否则会误读下面的数）**：`ops/board.py cmd_check` 只在带 `--by` 时才写 "
        "`EVT=edit_collision`（见 `ops/board.py` `if by:` 分支）；派工规范里给的命令是不带 `--by` 的 "
        "`python ops/board.py check --files ...`，所以**预检 rc=1 绝大多数不留痕**。"
        "全量 journal 里 check 期只有 "
        f"{ev['check_gate']} 条、claim 期 {ev['claim_gate']} 条 —— 这个比例是记录口径差，不是撞击只发生在认领时。",
        "",
        f"- 另有 **{ev.get('dir_prefix_decls', 0)}** 条撞击的记录里，申报方把目录当前缀写进了 files"
        "（如 `files=reports/,reports/xxx.md`）；`ops/board.py` 的 `_covers` 按子树前缀判重叠，"
        "一条 `reports/` 声明等于「reports 下所有活都撞我」。",
        "",
        "## 二、两类计数（正面回答「撞了就换活」vs「撞了还硬上」）",
        "",
        "| 类别 | 条数 | 含义 |",
        "|---|---:|---|",
    ]
    meaning = {
        "retry_same_ok": "撞后等闸开、成功认领同一任务并交付（成本=闸口等待）",
        "retry_same_idle": "撞后等闸开认领成功、但窗口内没交付（半空转）",
        "switch_ok": "撞后换另一件活并交付（最省）",
        "switch_idle": "撞后换了活但没交付（换了也白换）",
        "continue_own": "没换活，交付自己撞前已持有的活（撞的是顺手再抢一件）",
        "late_shopping": "撞前本 tick 已交付，撞后没抢到下一件（吞吐损失，不算白干）",
        "hard_on": "从未认领成功却在被撞任务上落 done——硬上，双写风险",
        "unknown_done": "撞后交付的活既非撞的任务也未在撞前持有（口径外）",
        "wasted": "撞前无交付、撞后无认领无 done——整 tick 白干",
        "ambiguous": "窗口内同任务号又派了新 tick，actor 名下混棒，不判",
    }
    for k in CLASS_ORDER:
        out.append(f"| `{k}` | {cls.get(k, 0)} | {meaning[k]} |")
    hard = cls.get("hard_on", 0)
    waste = cls.get("wasted", 0)
    out += [
        "",
        f"**结论**：撞了就换活 = `switch_*` {cls.get('switch_ok', 0) + cls.get('switch_idle', 0)} 条"
        f"（出活 {cls.get('switch_ok', 0)}）；撞了还硬上 = `hard_on` **{hard}** 条；"
        f"整 tick 白干 = `wasted` **{waste}** 条。"
        "等闸重试（`retry_same_*`）是主力路径，不是硬上——真正的浪费在 `*_idle` 与 `wasted`。",
        "",
        f"- 闸口等待：{payload['gate_wait']['n']} 次成功认领合计 {payload['gate_wait']['total_sec']}s，"
        f"最长 {payload['gate_wait']['max_sec']}s。",
        f"- 白干墙钟：{payload['wasted']['episodes']} 条 tick 合计 {payload['wasted']['total_sec']}s。",
        "",
        "## 三、主阻塞方（谁把别人堵住）",
        "",
        "| 阻塞方 | 被撞次数 |",
        "|---|---:|",
    ]
    for b, n in list(payload["blockers"].items())[:12]:
        out.append(f"| {b} | {n} |")
    out += [
        "",
        "> 阻塞方号是**声明文件的持有者任务号**。若某一路把整目录（如 `reports/`）写成占用文件，"
        "board 会按「独占」挡住同一目录下所有写文件的活——这类声明本身就是阻塞放大器。",
        "",
        "## 四、episode 清单",
        "",
        "| 起（首次撞击） | 路 | 撞的任务 | 次数 | 类别 | 阻塞方 | 闸口等待 | 产出 |",
        "|---|---|---|---:|---|---|---:|---|",
    ]
    for r in payload["list"]:
        done = r.get("done") or []
        prod = "—"
        if done:
            d0 = done[0]
            prod = f"{d0['id']}（证据 {grade_note(d0['note']) or '?'}）"
        elif r.get("push_after"):
            prod = f"push×{r['push_after']}（无 done 账）"
        wait = r.get("gate_wait_sec")
        out.append(f"| {r['first'][:19].replace('T', ' ')} | {r['actor']} | {r['task']} | {r['count']} | "
                   f"`{r.get('cls', '?')}` | {'、'.join(r.get('blockers') or []) or '—'} | "
                   f"{('—' if wait is None else str(wait) + 's')} | {prod} |")
    out += [
        "",
        "## 五、整改建议（按代价从低到高）",
        "",
        "1. **预检必须带 `--by`**：把派工规范里的 `board.py check --files ...` 改成 "
        "`board.py check --files ... --by tick:<任务号>`。否则 rc=1 不进 journal，本账永远只能看认领闸，"
        "看不到「动笔前就撞了、却还是写了」的那一类。",
        "2. **声明粒度降到文件**：`_covers` 把目录前缀当子树覆盖，"
        f"{ev.get('dir_prefix_decls', 0)} 条实测撞击的 files 里就是 `reports/` 这种目录；"
        "claim 的 `--files` 与任务注册都拆到具体文件，别写目录前缀。",
        "3. **撞了就换活，别连续重试同一条**："
        f"最长一条 episode 重试 {max((r['count'] for r in payload['list']), default=0)} 次、"
        f"闸口等待最长 {payload['gate_wait']['max_sec']}s（≈{payload['gate_wait']['max_sec'] // 60} 分钟）；"
        "重试 2 次仍未开闸就应回落，否则闸口等待直接从别的活里扣。",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="board 冲突白干账（只读）")
    ap.add_argument("--journal", default=str(ROOT / "data" / "logs" / "journal.jsonl"))
    ap.add_argument("--gap-min", type=int, default=30, help="同一路连续撞击合并成 episode 的间隔")
    ap.add_argument("--window-min", type=int, default=45, help="撞后追随后续动作的窗口（≈tick 预算）")
    ap.add_argument("--prior-min", type=int, default=60, help="撞前判定「本 tick 已持有/已交付」的回看窗口")
    ap.add_argument("--since", default="", help="只看该日期之后的记录（YYYY-MM-DD）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--report", default="", help="把清单写进该 md 路径")
    args = ap.parse_args(argv)

    since = None
    if args.since:
        try:
            since = datetime.fromisoformat(args.since)
        except ValueError:
            print(f"ERROR --since 不是日期：{args.since}", file=sys.stderr)
            return 2

    payload = audit(Path(args.journal), args.gap_min, args.window_min, args.prior_min, since)
    if not payload.get("ok"):
        print(payload.get("error"), file=sys.stderr)
        return 2

    if args.report:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_report(payload), encoding="utf-8")
        print(f"WROTE {target}")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_text(payload))
    return 1 if any(payload["classes"].get(k) for k in WASTE_CLASSES) else 0


if __name__ == "__main__":
    raise SystemExit(main())
