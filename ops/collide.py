#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本轮互斥审计器（ROUND_PROTOCOL §12.1 唯一事实来源）。

采集本轮窗口内五类数据源，按六种互斥判据输出可直接塞进
``handoff.conflict_audit`` 的结构化报告。只读 journal/黑板/队列/槽位账/git log，
绝不写队列、日志、黑板、锁文件，也不启停派工器。退出码：0 成功；2 参数/轮次失败。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "collide-audit/1"


def _root() -> Path:
    return Path(os.environ.get("AQS_COLLIDE_ROOT") or ROOT)


_KNOWN_DIRS = (
    "ops", "scripts", "research", "tests", "reports", "strategy", "swarm",
    "orchestration", "pipeline", "utils", "ai_selector", "backtest", "config",
    "data_sources", "diagnostics", "factor_discovery", "knowledge_base",
    "oos_eval", "simulation", "webui", "strategy_lab", "research_lab",
)
_FILE_RE = re.compile(
    r"(?<![\w/])((?:" + "|".join(_KNOWN_DIRS) + r")/[\w.\-]+(?:/[\w.\-]+)*)"
)
_LOCK_RE = re.compile(
    r"(ops/[\w.\-]+\.lock|ops/\.dispatcher_\w+\.json|data/logs/[\w.\-]+\.log)"
)
_PORT_RE = re.compile(r"port[=:\s]+(\d{2,5})", re.I)

# 强耦合模块组（判据示例：dispatcher.py 与 orchestrator.py 同时改）。
COUPLING_GROUPS: list[frozenset[str]] = [
    frozenset({"ops/dispatcher.py", "ops/orchestrator.py", "ops/cycle.py",
               "ops/watchdog.py"}),
    frozenset({"ops/queue.py", "ops/plan.py", "ops/refill.py", "ops/submit.py"}),
    frozenset({"ops/round.py", "ops/handoff.py", "ops/cycle.py"}),
    frozenset({"ops/board.py", "ops/queue.py"}),
]

KIND_SOURCES: dict[str, tuple[str, ...]] = {
    "file_overlap": ("journal", "board", "queue", "git"),
    "claim_race": ("journal",),
    "slot_drift": ("dispatcher", "journal"),
    "double_launch": ("journal", "dispatcher"),
    "resource_share": ("journal",),
    "module_coupling": ("journal", "board", "queue", "git"),
}

ALL_KINDS = (
    "file_overlap", "claim_race", "slot_drift", "double_launch",
    "resource_share", "module_coupling",
)

_CLAIM_OK_ACTIONS = {"claim"}
_FALLBACK_ACTIONS = {"fallback"}
# 视为「写入了某文件」的 journal 动作；流水/告警/锁不算写。
_WRITE_ACTIONS = {
    "done", "claim", "decision", "note", "enroll", "progress",
    "fail", "failed", "repair", "review",
}
_RESOURCE_ACQUIRE_ACTIONS = {"gitlock", "gitlock_reclaim", "reclaim"}
_RESOURCE_CONTENTION_S = 90


@dataclass
class JRec:
    """归一化 journal 记录（JSON 行与 legacy ``EVT=`` 行同构）。"""

    line_no: int
    ts: str
    by: str
    action: str
    target: str
    detail: str
    pid: Any = None
    raw: str = ""


@dataclass
class Sources:
    """五类数据源装载结果与可用性标记。"""

    journal: list[JRec] = field(default_factory=list)
    board: list[dict[str, Any]] = field(default_factory=list)
    queue: list[dict[str, Any]] = field(default_factory=list)
    dispatcher: dict[str, Any] = field(default_factory=dict)
    git: list[dict[str, Any]] = field(default_factory=list)
    ok: dict[str, bool] = field(
        default_factory=lambda: {
            "journal": False, "board": False, "queue": False,
            "dispatcher": False, "git": False,
        }
    )


def _parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _in_window(ts: str, since: datetime | None, until: datetime | None) -> bool:
    t = _parse_ts(ts)
    if t is None:
        return False
    return (since is None or t >= since) and (until is None or t <= until)


def _iso(dt_obj: datetime | None) -> str | None:
    return dt_obj.isoformat(timespec="seconds") if dt_obj else None


def _parse_evt_line(line_no: int, raw: str) -> JRec:
    body = raw.strip()[len("EVT="):]
    parts = body.split(None, 1)
    action = parts[0] if parts else "evt"
    rest = parts[1] if len(parts) > 1 else ""
    fields: dict[str, str] = {m.group(1): m.group(2)
                              for m in re.finditer(r"(\w+)=([^\s]*)", rest)}
    reason = rest.split("reason=", 1)[1] if "reason=" in rest else ""
    return JRec(line_no, fields.get("at", ""), fields.get("by", ""), action,
                fields.get("id", ""), reason or rest, fields.get("pid"),
                raw.strip())


def load_journal(path: Path) -> tuple[list[JRec], bool]:
    """读 journal.jsonl；损坏行跳过并保留原文，不让审计器崩。"""

    rows: list[JRec] = []
    if not path.exists():
        return rows, False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows, False
    for i, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        s = raw.lstrip()
        if s.startswith("EVT="):
            rows.append(_parse_evt_line(i, raw))
        elif s.startswith("{"):
            try:
                o = json.loads(raw)
                rows.append(JRec(
                    i, str(o.get("ts", "")), str(o.get("actor") or o.get("by") or ""),
                    str(o.get("action", "")), str(o.get("target") or o.get("task") or ""),
                    str(o.get("detail", "")), o.get("pid"), raw.strip()))
            except json.JSONDecodeError:
                rows.append(JRec(i, "", "", "unparsed", "", "", None, raw.strip()))
        else:
            rows.append(JRec(i, "", "", "unparsed", "", "", None, raw.strip()))
    return rows, True


def load_board(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """直读黑板状态文件（board.py live/list 的数据源，避免派生写操作）。"""

    if not path.exists():
        return [], False
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return [], False
    agents = obj.get("agents", obj) if isinstance(obj, dict) else {}
    if not isinstance(agents, dict):
        return [], False
    out: list[dict[str, Any]] = []
    for key, entry in agents.items():
        if not isinstance(entry, dict):
            continue
        files = entry.get("files") or []
        if isinstance(files, str):
            files = [f for f in files.split() if f]
        out.append({
            "task": str(entry.get("task") or key),
            "owner": str(entry.get("owner") or entry.get("task") or key),
            "files": [str(f) for f in files],
            "since": str(entry.get("since", "")),
            "last_seen": str(entry.get("last_seen", "")),
            "note": str(entry.get("note", "")),
        })
    return out, True


def load_queue(path: Path) -> tuple[list[dict[str, Any]], bool]:
    if not path.exists():
        return [], False
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return [], False
    items = obj.get("items", obj) if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        return [], False
    return [dict(i) for i in items if isinstance(i, dict)], True


def load_dispatcher(root: Path) -> tuple[dict[str, Any], bool]:
    """只读槽位账与状态账；文件缺失标 dispatcher=False，不崩。"""

    info: dict[str, Any] = {"slots": [], "state": None}
    available = False
    slots_path = root / "ops" / ".dispatcher_slots.json"
    state_path = root / "ops" / ".dispatcher_state.json"
    if slots_path.exists():
        try:
            info["slots"] = json.loads(
                slots_path.read_text(encoding="utf-8", errors="replace"))
            available = True
        except (OSError, json.JSONDecodeError):
            info["slots"] = []
    if state_path.exists():
        try:
            info["state"] = json.loads(
                state_path.read_text(encoding="utf-8", errors="replace"))
            available = True
        except (OSError, json.JSONDecodeError):
            info["state"] = None
    return info, available


def load_git(root: Path, since: datetime | None,
             until: datetime | None) -> tuple[list[dict[str, Any]], bool]:
    """读窗口内 git log --name-only；非仓库或调用失败标 git=False。"""

    if not (root / ".git").exists():
        return [], False
    cmd = [
        "git", "log",
        f"--since={_iso(since) or '1970-01-01T00:00:00'}",
        f"--until={_iso(until) or '2999-12-31T23:59:59'}",
        "--pretty=format:%h|%ad|%an", "--date=iso", "--name-only",
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return [], False
    if proc.returncode != 0:
        return [], False
    records: list[dict[str, Any]] = []
    header: dict[str, str] = {}
    files: list[str] = []
    ext = (".py", ".md", ".json", ".ps1", ".sh", ".csv", ".yaml", ".yml")
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        if "|" in line and not line.endswith(ext):
            if header:
                records.append({"commit": header.get("commit", ""),
                                "ts": header.get("ts", ""),
                                "author": header.get("author", ""),
                                "files": files})
            parts = line.split("|")
            header = {"commit": parts[0].strip(),
                      "ts": parts[1].strip() if len(parts) > 1 else "",
                      "author": parts[2].strip() if len(parts) > 2 else ""}
            files = []
        else:
            files.append(line.strip())
    if header:
        records.append({"commit": header.get("commit", ""),
                        "ts": header.get("ts", ""),
                        "author": header.get("author", ""), "files": files})
    return records, True


def _evidence(source: str, line_no: int | None, raw: str) -> dict[str, Any]:
    return {"source": source, "line_no": line_no, "raw": raw.strip()}


def _dedup_sorted(values: Iterable[str]) -> list[str]:
    return sorted({v for v in values if v})


def _window_label(evidences: list[dict[str, Any]]) -> str:
    ts = [e["_ts"] for e in evidences if e.get("_ts")]
    if not ts:
        return ""
    ts.sort()
    lo = ts[0][11:16] if len(ts[0]) >= 16 else ts[0]
    hi = ts[-1][11:16] if len(ts[-1]) >= 16 else ts[-1]
    return f"{lo}~{hi}"


def _make_conflict(kind: str, files: Iterable[str], parties: Iterable[str],
                   severity: str, evidences: list[dict[str, Any]]) -> dict[str, Any]:
    evidences = sorted(evidences, key=lambda e: (e["source"],
                                                 e.get("line_no") or 0, e["raw"]))
    return {
        "kind": kind,
        "files": _dedup_sorted(files),
        "parties": _dedup_sorted(parties),
        "severity": severity,
        "window": _window_label(evidences),
        "evidence": [{k: v for k, v in e.items() if k != "_ts"} for e in evidences],
    }


def _is_resource_path(path: str) -> bool:
    """锁/状态账/共享日志归 resource_share，不算代码文件重叠。"""

    return (path.endswith(".lock") or re.match(r"ops/\.dispatcher_", path)
            or path.startswith("data/logs/"))


def _files_in_text(text: str) -> list[str]:
    return [f for f in _FILE_RE.findall(text or "") if not _is_resource_path(f)]


def _party_id(by: str) -> str:
    """归一化线路身份：tick:q-601 与 q-601 视为同一路。"""

    b = (by or "").strip()
    for prefix in ("tick:", "dispatcher:"):
        if b.startswith(prefix):
            b = b[len(prefix):]
    return b


# ---- 六类判据 -------------------------------------------------------------


def _detect_file_overlap(src: Sources) -> tuple[list[dict[str, Any]], list[str]]:
    conflicts: list[dict[str, Any]] = []

    # 队列快照：两条 in_progress 声明文件相交。
    active_q = [q for q in src.queue if q.get("status") == "in_progress"]
    for i, a in enumerate(active_q):
        for b in active_q[i + 1:]:
            fa, fb = {str(x) for x in (a.get("files") or [])}, \
                     {str(x) for x in (b.get("files") or [])}
            common = fa & fb
            if common:
                ev = [_evidence("queue", None, f"{a.get('id')} files={sorted(fa)}"),
                      _evidence("queue", None, f"{b.get('id')} files={sorted(fb)}")]
                conflicts.append(_make_conflict(
                    "file_overlap", common,
                    [str(a.get("claimed_by") or a.get("id") or ""),
                     str(b.get("claimed_by") or b.get("id") or "")], "high", ev))

    # 黑板：两条在登线路声明文件相交。
    for i, a in enumerate(src.board):
        for b in src.board[i + 1:]:
            fa, fb = set(a.get("files") or []), set(b.get("files") or [])
            common = fa & fb
            if common:
                ev = [_evidence("board", None, f"{a['owner']} files={sorted(fa)}"),
                      _evidence("board", None, f"{b['owner']} files={sorted(fb)}")]
                conflicts.append(_make_conflict(
                    "file_overlap", common, [a["owner"], b["owner"]], "high", ev))

    # journal：同一文件被两个不同 by 写入（身份命名空间只在 journal 内比）。
    file_by: dict[str, dict[str, list[JRec]]] = {}
    for rec in src.journal:
        if rec.action not in _WRITE_ACTIONS or not rec.by:
            continue
        for f in _files_in_text(f"{rec.detail} {rec.raw}"):
            file_by.setdefault(f, {}).setdefault(rec.by, []).append(rec)

    # git：同一文件被不同作者提交（身份命名空间只在 git 内比）。
    git_file_by: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rec in src.git:
        for f in rec.get("files", []):
            git_file_by.setdefault(f, {}).setdefault(rec.get("author", ""), []).append(rec)

    for f, by_map in sorted(file_by.items()):
        if len(by_map) < 2:
            continue
        ev: list[dict[str, Any]] = []
        for recs in by_map.values():
            for r in recs[:3]:
                ev.append({**_evidence("journal", r.line_no, r.raw), "_ts": r.ts})
        conflicts.append(_make_conflict("file_overlap", [f], sorted(by_map),
                                        "high", ev))

    for f, by_map in sorted(git_file_by.items()):
        if len(by_map) < 2:
            continue
        ev = []
        for recs in by_map.values():
            for g in recs[:2]:
                ev.append({**_evidence(
                    "git", None,
                    f"{g['commit']} {g['author']} {','.join(g['files'])}"),
                    "_ts": g.get("ts", "")})
        conflicts.append(_make_conflict("file_overlap", [f], sorted(by_map),
                                        "high", ev))

    unknown = [] if (src.ok["journal"] or src.ok["board"] or src.ok["queue"]
                     or src.ok["git"]) else ["file_overlap"]
    return conflicts, unknown


def _rc_ok(rec: JRec) -> bool:
    m = re.search(r"rc=(\d+)", rec.raw)
    return True if not m else m.group(1) == "0"


def _primary_target(detail: str) -> str:
    m = re.search(r"primary=(\S+?)(?:\s|$)", detail or "")
    return m.group(1) if m else ""


def _detect_claim_race(src: Sources) -> tuple[list[dict[str, Any]], list[str]]:
    conflicts: list[dict[str, Any]] = []
    if not src.ok["journal"]:
        return conflicts, ["claim_race"]

    # 同一 id 两次认领成功（同一路不同署名不算两路）。
    wins: dict[str, list[JRec]] = {}
    for rec in src.journal:
        if rec.action in _CLAIM_OK_ACTIONS and _rc_ok(rec):
            wins.setdefault(rec.target, []).append(rec)
    for tid, recs in wins.items():
        distinct = {_party_id(r.by) for r in recs}
        if len(recs) >= 2 and len(distinct) >= 2:
            ev = [{**_evidence("journal", r.line_no, r.raw), "_ts": r.ts}
                  for r in recs]
            conflicts.append(_make_conflict(
                "claim_race", [], _dedup_sorted(r.by for r in recs), "high", ev))

    # claim_fail 后紧跟 fallback，原任务被他人认领/完成。
    by_target: dict[str, list[JRec]] = {}
    for rec in src.journal:
        by_target.setdefault(rec.target, []).append(rec)
    for rec in src.journal:
        if rec.action not in _FALLBACK_ACTIONS:
            continue
        primary = _primary_target(rec.detail) or rec.target
        others = [r for r in by_target.get(primary, [])
                  if r.by and _party_id(r.by) != _party_id(rec.by)
                  and r.action in ("claim", "done")]
        if others:
            ev = [{**_evidence("journal", rec.line_no, rec.raw), "_ts": rec.ts}]
            for r in others[:2]:
                ev.append({**_evidence("journal", r.line_no, r.raw), "_ts": r.ts})
            conflicts.append(_make_conflict(
                "claim_race", [], [rec.by, *[r.by for r in others]], "high", ev))
    return conflicts, []


def _detect_slot_drift(src: Sources) -> tuple[list[dict[str, Any]], list[str]]:
    conflicts: list[dict[str, Any]] = []
    samples: list[tuple[str, bool, dict[str, Any]]] = []
    slots = src.dispatcher.get("slots") or []
    in_prog = [q for q in src.queue if q.get("status") == "in_progress"]
    if src.ok["dispatcher"]:
        state = src.dispatcher.get("state") or {}
        samples.append((state.get("updated_at", ""), len(slots) != len(in_prog),
                        {"slots": len(slots), "in_progress": len(in_prog)}))

    # 只认 warn/reconcile 自检行；launch/claim/done 流水不算漂移点。
    marks = ("slot_task_mismatch", "口径差", "陈旧槽位", "reconcile")
    for rec in src.journal:
        if rec.action in ("warn", "reconcile") and \
                any(m in f"{rec.detail} {rec.raw}" for m in marks):
            samples.append((rec.ts, True, {"action": rec.action}))

    if not samples:
        return conflicts, [] if src.ok["dispatcher"] else ["slot_drift"]

    samples.sort(key=lambda s: s[0])
    run = max_run = 0
    for _, mismatch, _ in samples:
        run = run + 1 if mismatch else 0
        max_run = max(max_run, run)
    if max_run < 1:
        return conflicts, []

    severity = "high" if max_run >= 2 else "medium"
    ev: list[dict[str, Any]] = []
    if src.ok["dispatcher"]:
        ev.append(_evidence("dispatcher", None,
                            f"slots={len(slots)} in_progress={len(in_prog)}"))
    for rec in src.journal:
        if rec.action in ("warn", "reconcile") and \
                any(m in f"{rec.detail} {rec.raw}" for m in marks):
            ev.append({**_evidence("journal", rec.line_no, rec.raw), "_ts": rec.ts})
    conflicts.append(_make_conflict("slot_drift", [], [], severity, ev))
    return conflicts, []


def _detect_double_launch(src: Sources) -> tuple[list[dict[str, Any]], list[str]]:
    conflicts: list[dict[str, Any]] = []
    if not src.ok["journal"] and not src.ok["dispatcher"]:
        return conflicts, ["double_launch"]
    launches: dict[str, list[JRec]] = {}
    for rec in src.journal:
        if rec.action == "launch" and rec.target:
            launches.setdefault(rec.target, []).append(rec)
    for tid, recs in launches.items():
        if len(recs) >= 2:
            ev = [{**_evidence("journal", r.line_no, r.raw), "_ts": r.ts}
                  for r in recs]
            conflicts.append(_make_conflict(
                "double_launch", [], _dedup_sorted(r.by for r in recs), "high", ev))
    return conflicts, []


def _detect_resource_share(src: Sources) -> tuple[list[dict[str, Any]], list[str]]:
    conflicts: list[dict[str, Any]] = []
    if not src.ok["journal"]:
        return conflicts, ["resource_share"]
    res_rows: dict[str, list[JRec]] = {}
    for rec in src.journal:
        if rec.action not in _RESOURCE_ACQUIRE_ACTIONS or not rec.by:
            continue
        resources = _LOCK_RE.findall(f"{rec.target} {rec.detail} {rec.raw}")
        resources += [f"port:{p}" for p in _PORT_RE.findall(f"{rec.detail} {rec.raw}")]
        for res in resources:
            res_rows.setdefault(res, []).append(rec)

    for res, recs in res_rows.items():
        if len({r.by for r in recs}) < 2:
            continue
        recs_sorted = sorted(recs, key=lambda r: r.ts)
        close: list[JRec] = []
        for i, a in enumerate(recs_sorted):
            for b in recs_sorted[i + 1:]:
                ta, tb = _parse_ts(a.ts), _parse_ts(b.ts)
                if ta and tb and a.by != b.by and \
                        abs((tb - ta).total_seconds()) <= _RESOURCE_CONTENTION_S:
                    close = [a, b]
                    break
            if close:
                break
        if not close:
            continue
        ev = [{**_evidence("journal", r.line_no, r.raw), "_ts": r.ts} for r in close]
        conflicts.append(_make_conflict(
            "resource_share", [], [close[0].by, close[1].by], "medium", ev))
    return conflicts, []


def _coupling_group_of(files: set[str]) -> set[frozenset[str]]:
    return {g for g in COUPLING_GROUPS if files & g}


def _detect_module_coupling(src: Sources) -> tuple[list[dict[str, Any]], list[str]]:
    conflicts: list[dict[str, Any]] = []
    party_files: dict[str, set[str]] = {}
    for b in src.board:
        party_files.setdefault(b["owner"], set()).update(b.get("files") or [])
    for q in src.queue:
        if q.get("status") == "in_progress":
            party = str(q.get("claimed_by") or q.get("id") or "")
            party_files.setdefault(party, set()).update(q.get("files") or [])
    for g in src.git:
        party_files.setdefault(g.get("author", ""), set()).update(g.get("files", []))
    for rec in src.journal:
        if rec.by and rec.action in _WRITE_ACTIONS:
            party_files.setdefault(rec.by, set()).update(
                _files_in_text(f"{rec.detail} {rec.raw}"))

    parties = [p for p, fs in party_files.items() if p and fs]
    for i, a in enumerate(parties):
        for b in parties[i + 1:]:
            fa, fb = party_files[a], party_files[b]
            if fa & fb:
                continue  # 文件直接相交归 file_overlap，不重复报。
            if not (_coupling_group_of(fa) & _coupling_group_of(fb)):
                continue
            ev = [_evidence("journal", None, f"{a} files={sorted(fa)}"),
                  _evidence("journal", None, f"{b} files={sorted(fb)}")]
            conflicts.append(_make_conflict(
                "module_coupling", sorted(fa | fb), [a, b], "suspect", ev))

    unknown = [] if (src.ok["journal"] or src.ok["board"] or src.ok["queue"]
                     or src.ok["git"]) else ["module_coupling"]
    return conflicts, unknown


DETECTORS = {
    "file_overlap": _detect_file_overlap,
    "claim_race": _detect_claim_race,
    "slot_drift": _detect_slot_drift,
    "double_launch": _detect_double_launch,
    "resource_share": _detect_resource_share,
    "module_coupling": _detect_module_coupling,
}


def _dedupe_journal(rows: list[JRec]) -> list[JRec]:
    """JSON 包装行与 legacy EVT 行常记同一事件，按 (ts,by,action,target) 去重。"""

    picked: dict[tuple[str, str, str, str], JRec] = {}
    for rec in rows:
        key = (rec.ts, rec.by, rec.action, rec.target)
        old = picked.get(key)
        if old is None:
            picked[key] = rec
        elif not old.raw.startswith("{") and rec.raw.startswith("{"):
            picked[key] = rec
    return list(picked.values())


def load_sources(root: Path, since: datetime | None,
                 until: datetime | None) -> Sources:
    src = Sources()
    journal_rows, src.ok["journal"] = load_journal(
        root / "data" / "logs" / "journal.jsonl")
    journal_rows = [r for r in journal_rows
                    if not r.ts or _in_window(r.ts, since, until)]
    src.journal = _dedupe_journal(journal_rows)
    src.board, src.ok["board"] = load_board(root / "ops" / ".agents_board.json")
    src.queue, src.ok["queue"] = load_queue(root / "ops" / "queue.json")
    src.dispatcher, src.ok["dispatcher"] = load_dispatcher(root)
    src.git, src.ok["git"] = load_git(root, since, until)
    return src


def build_report(src: Sources, since: datetime | None,
                 until: datetime | None) -> dict[str, Any]:
    conflicts: list[dict[str, Any]] = []
    unknown: list[str] = []
    for kind in ALL_KINDS:
        found, kind_unknown = DETECTORS[kind](src)
        conflicts.extend(found)
        unknown.extend(kind_unknown)

    by_kind: dict[str, int] = {k: 0 for k in ALL_KINDS}
    for c in conflicts:
        by_kind[c["kind"]] += 1

    verdict = "found" if conflicts else ("unknown" if unknown else "clean")
    return {
        "schema": SCHEMA,
        "window": {"since": _iso(since), "until": _iso(until)},
        "verdict": verdict,
        "evidence_file": None,
        "conflicts": conflicts,
        "scheduling_changes": [],
        "summary": {"by_kind": by_kind, "total": len(conflicts)},
        "sources_ok": dict(src.ok),
        "unknown_kinds": sorted(set(unknown)),
    }


def audit(root: Path, since: datetime | None,
          until: datetime | None) -> dict[str, Any]:
    return build_report(load_sources(root, since, until), since, until)


def _resolve_window(args: argparse.Namespace) -> tuple[datetime | None,
                                                       datetime | None, int]:
    root = _root()
    since = _parse_ts(args.since) if args.since else None
    until = _parse_ts(args.until) if args.until else None
    if getattr(args, "round", None) is not None:
        round_path = root / "data" / "rounds" / f"round-{args.round:03d}" / "round.json"
        if not round_path.exists():
            print(f"ERROR: 轮次文件不存在：{round_path}\n"
                  f"请改用 --since <ISO> 手动指定窗口起点。", file=sys.stderr)
            return None, None, 2
        try:
            obj = json.loads(round_path.read_text(encoding="utf-8"))
            since = _parse_ts(str(obj.get("opened_at", ""))) or since
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: round.json 解析失败：{exc}\n"
                  f"请改用 --since <ISO> 手动指定窗口起点。", file=sys.stderr)
            return None, None, 2
    return since, until, 0


def _print_human(report: dict[str, Any]) -> None:
    print(f"verdict: {report['verdict']}  conflicts={report['summary']['total']}  "
          f"window={report['window']['since']} ~ {report['window']['until']}")
    print(f"sources_ok: {json.dumps(report['sources_ok'], ensure_ascii=False)}")
    if report.get("unknown_kinds"):
        print(f"unknown_kinds: {', '.join(report['unknown_kinds'])}")
    for c in report["conflicts"]:
        print(f"- [{c['severity']}] {c['kind']} files={c['files']} "
              f"parties={c['parties']} window={c['window']}")
        for ev in c["evidence"]:
            loc = f"L{ev['line_no']}" if ev["line_no"] else ev["source"]
            print(f"    · [{ev['source']} {loc}] {ev['raw'][:160]}")


def _cmd_scan(args: argparse.Namespace) -> int:
    since, until, rc = _resolve_window(args)
    if rc:
        return rc
    report = audit(_root(), since, until)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8", newline="\n")
    if args.json or args.out:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    if args.kind not in ALL_KINDS:
        print(f"ERROR: 未知判据类型：{args.kind}；可选：{', '.join(ALL_KINDS)}",
              file=sys.stderr)
        return 2
    since, until, rc = _resolve_window(args)
    if rc:
        return rc
    report = audit(_root(), since, until)
    hits = [c for c in report["conflicts"] if c["kind"] == args.kind]
    if not hits:
        print(f"（窗口内无 {args.kind} 命中；"
              f"sources_ok={json.dumps(report['sources_ok'], ensure_ascii=False)}）")
        return 0
    for c in hits:
        print(f"== {c['kind']} severity={c['severity']} "
              f"parties={c['parties']} window={c['window']}")
        for ev in c["evidence"]:
            loc = f"L{ev['line_no']}" if ev["line_no"] else ev["source"]
            print(f"[{ev['source']} {loc}] {ev['raw']}")
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本轮互斥审计器（§12.1）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="采集窗口内五类数据源并输出互斥报告")
    p_scan.add_argument("--since", default="", help="窗口起点 ISO 时间")
    p_scan.add_argument("--until", default="", help="窗口终点 ISO 时间")
    p_scan.add_argument("--round", type=int, default=None,
                         help="从 data/rounds/round-<N>/round.json 取 opened_at")
    p_scan.add_argument("--json", action="store_true", help="输出 JSON")
    p_scan.add_argument("--out", default="", help="JSON 报告落盘路径")
    p_scan.set_defaults(func=_cmd_scan)

    p_explain = sub.add_parser("explain", help="只看某一类判据的原始证据行")
    p_explain.add_argument("kind", help=f"判据类型：{', '.join(ALL_KINDS)}")
    p_explain.add_argument("--since", default="")
    p_explain.add_argument("--until", default="")
    p_explain.set_defaults(func=_cmd_explain)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
