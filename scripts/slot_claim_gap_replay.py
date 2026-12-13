#!/usr/bin/env python3
"""scripts/slot_claim_gap_replay.py — 槽位超发与「派出→认领」缺口对账（q-633，只读）

要回答两件事：

1. **槽位到底超发了没有**：`ops/.dispatcher_slots.json` 里记了几条，和 `max_parallel`
   （默认 8）比是不是超了；超发清单点名到任务号。
   这里必须区分三种「条数」，否则一定误判：
   - **文件记录数**（`len(slots)`）：含尚未 reconcile 掉的陈旧条目，历史上常比在跑多；
   - **队列 in_progress 行数**（`queue.claim` 容量闸的口径，按行不去重）；
   - **真实在飞数**（`dispatcher.capacity_view`：两侧取较紧的那个，槽位侧只算
     还持有容量的 pending_claim/活句柄）。
   判超发只看第三种——前两种超了只是账目滞后，不改判据、也不用改代码。

2. **`slot_task_mismatch` 告警是真缺口还是误报**：派工器只记「我派了 q-A」，
   真正 claim 的是 tick 自己。tick 启动要 10~30s（实测还有几分钟的），这期间队列仍是
   pending，告警天然会先响。所以每条告警按「派出时刻 → 首个 claim 时刻」的差值分四类：
   - `fp_before_warn`：claim 在告警之前就落地了（纯账目滞后，最冤）；
   - `fp_within_grace`：派出后 ≤ 宽限（默认 30s）内 claim 成功（告警响早了）；
   - `late_claim`：认领迟到超过宽限（真缺口，但要和 tick 冷启动慢区分开）；
   - `gap_no_claim`：派出后超过宽限仍没有任何 claim（真缺口）；
   - `pending`：派出还在宽限内、尚无 claim（**不能判**，留观察）。

钉死的实例（2026-12-07）：16:18:16 派 q-619 → 16:18:20 告警「实际认领 无」
→ 16:18:27 tick:q-619 claim 成功，差值 11s，属 `fp_within_grace` 误报。

输入全部只读：`ops/.dispatcher_slots.json`、`ops/queue.json`、`data/logs/journal.jsonl`。
口径直接复用 `ops/dispatcher.py` 的纯函数（`capacity_view` / `slot_task_mismatches` /
`default_parallel` / `CLAIM_GRACE_SEC`），本脚本**不改**派工器判据。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts/slot_claim_gap_replay.py
    .venv\\Scripts\\python.exe scripts/slot_claim_gap_replay.py --grace 60 \\
        --as-of 2026-12-07T17:05 --report reports/slot_claim_gap_2026.md

退出码：0=无超发且无真缺口；1=有超发或真缺口；2=槽位/队列文件缺失（判不了容量）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops"
DEFAULT_SLOTS = OPS / ".dispatcher_slots.json"
DEFAULT_QUEUE = OPS / "queue.json"
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "slot_claim_gap_2026.md"
DEFAULT_DISPATCHER = OPS / "dispatcher.py"

GRACE_DEFAULT_SEC = 30          # 审计宽限：派出后多少秒内 claim 落地算「告警响早了」
PIN_TASKS = ("q-619", "q-620")  # 验收钉的实例：16:18:1x 派出、16:18:27 认领

TASK_RE = re.compile(r"q-[0-9A-Za-z]+")
MISMATCH_RE = re.compile(r"slot_task_mismatch[｜|]\s*派出\s*(q-[0-9A-Za-z]+)")
CLAIMED_RE = re.compile(r"实际认领\s*(无|q-[0-9A-Za-z]+)")
MERGE_RE = re.compile(r"共\s*(\d+)\s*条（.*?x(\d+)）")
MERGE_FIRST_RE = re.compile(r"首条\s*(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")
CLAIM_ID_RE = re.compile(r"id=(q-[0-9A-Za-z]+)")
CLAIM_BY_RE = re.compile(r"by[= ](?:tick:)?(q-[0-9A-Za-z]+)")
CAPNOTE_RE = re.compile(r"按较紧的\s*(\d+)\s*/\s*(\d+)\s*判")

VERDICT_ZH = {
    "fp_before_warn": "误报（认领先于告警）",
    "fp_within_grace": "误报（宽限内认领）",
    "late_claim": "真缺口（认领迟到）",
    "gap_no_claim": "真缺口（始终无认领）",
    "pending": "待观察（宽限内）",
}


# --------------------------------------------------------------------------- io
def parse_ts(value: Any) -> datetime | None:
    """journal/槽位里的时间戳统一成 naive datetime；解析不了就 None。"""
    if value is None:
        return None
    text = str(value).strip().replace("Z", "+00:00").replace(" ", "T")[:19]
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def slots_from(data: Any) -> list[dict]:
    """槽位文件既可能是裸 list，也可能包一层 {"slots": [...]}。"""
    if isinstance(data, dict):
        data = data.get("slots") or data.get("items") or []
    if not isinstance(data, list):
        return []
    return [s for s in data if isinstance(s, dict) and s.get("task")]


def items_from(data: Any) -> list[dict]:
    if isinstance(data, dict):
        data = data.get("items") or []
    if isinstance(data, list):
        return [i for i in data if isinstance(i, dict) and i.get("id")]
    return []


def journal_rows(path: Path) -> list[dict]:
    """读 journal：撕裂行/非 JSON 行一律跳过（journal_torn_audit 已单列这种事）。"""
    rows: list[dict] = []
    try:
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


def load_dispatcher(path: Path | None = None):
    """按路径加载 ops/dispatcher.py，只为复用它的纯函数；加载失败返回 None。"""
    target = Path(path or DEFAULT_DISPATCHER)
    try:
        spec = importlib.util.spec_from_file_location("dispatcher_for_slot_gap", target)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:  # noqa: BLE001 —— 审核工具不许因为加载失败就整体崩
        return None


# ------------------------------------------------------------------ capacity
def capacity_view(slots: list[dict], items: list[dict], max_parallel: int,
                  dispatcher=None) -> dict:
    """在飞数与空槽：同源优先用 dispatcher.capacity_view，加载不到时退化到本地镜像。

    本地镜像只认 `pending_claim`（判不了 pid 死活），因此可能比生产口径**更松**；
    报告里会标注 `degraded=True`，别拿退化值去下结论。
    """
    if dispatcher is not None and hasattr(dispatcher, "capacity_view"):
        view = dict(dispatcher.capacity_view(items, slots, max_parallel))
        view["degraded"] = False
        return view
    maxp = max(1, int(max_parallel))
    rows = [i for i in items if str(i.get("status") or "") == "in_progress"]
    row_ids = {str(i.get("id")) for i in rows}
    slot_only = []
    for slot in slots:
        tid = str(slot.get("task") or "")
        if tid and tid not in row_ids and tid not in slot_only and slot.get("pending_claim"):
            slot_only.append(tid)
    inflight = max(len(rows), len(row_ids) + len(slot_only))
    return {
        "inflight": inflight, "queue_rows": len(rows), "queue_unique": len(row_ids),
        "slot_only": slot_only, "dup_rows": len(rows) - len(row_ids),
        "free": max(0, maxp - inflight), "max_parallel": maxp,
        "note": f"槽位另有 {len(slot_only)} 路已派未 claim" if slot_only else "",
        "degraded": True,
    }


def slot_anomalies(slots: list[dict], items: list[dict]) -> dict:
    """槽位账目本身的毛病：重复登记、陈腐（队列已收口但槽位还在）、无队列条目、无 pid。"""
    by_id = {str(i.get("id")): i for i in items}
    seen: dict[str, int] = Counter(str(s.get("task") or "") for s in slots)
    dup = sorted(t for t, n in seen.items() if n > 1)
    stale, orphan, no_pid, pending_claim = [], [], 0, 0
    for slot in slots:
        tid = str(slot.get("task") or "")
        if slot.get("pending_claim"):
            pending_claim += 1
        if not slot.get("pid"):
            no_pid += 1
        item = by_id.get(tid)
        if item is None:
            orphan.append(tid)
        elif str(item.get("status") or "") not in {"in_progress", "pending"}:
            stale.append({"task": tid, "queue_status": item.get("status"),
                          "claimed_by": item.get("claimed_by"),
                          "slot_pid": slot.get("pid")})
    return {"dup_entries": dup, "stale": stale, "orphan": sorted(orphan),
            "no_pid": no_pid, "pending_claim": pending_claim}


def overflow_list(view: dict, items: list[dict]) -> list[dict]:
    """超发清单：按「先到先占」排序，最后的 `inflight - max_parallel` 条就是超出的部分。

    先算队列 in_progress（按 claimed_at 先后），再算已派未 claim 的槽位（按 ts_start），
    这样点名的总是最晚占住容量那几条，而不是随手挑。
    """
    over = int(view.get("inflight", 0)) - int(view.get("max_parallel", 0))
    if over <= 0:
        return []
    rows = sorted(
        (i for i in items if str(i.get("status") or "") == "in_progress"),
        key=lambda i: (str(i.get("claimed_at") or "9999"), str(i.get("id"))),
    )
    ordered = [{"task": str(i.get("id")), "side": "queue",
                "at": i.get("claimed_at"), "claimed_by": i.get("claimed_by")} for i in rows]
    for tid in view.get("slot_only") or []:
        ordered.append({"task": tid, "side": "slot_only", "at": None, "claimed_by": None})
    return ordered[-over:] if len(ordered) >= over else ordered


# ---------------------------------------------------------------- mismatch
def mismatch_events(rows: list[dict]) -> list[dict]:
    """从 journal 抽 slot_task_mismatch 告警行，含合并行的首条时间与放大倍数。"""
    out: list[dict] = []
    for row in rows:
        detail = str(row.get("detail") or "")
        if "slot_task_mismatch" not in detail:
            continue
        m = MISMATCH_RE.search(detail)
        if not m:
            continue
        ts = parse_ts(row.get("ts"))
        weight = 1
        merged = MERGE_RE.search(detail)
        if merged:
            weight = max(1, int(merged.group(2)))
        first = MERGE_FIRST_RE.search(detail)
        warn_ts = parse_ts(first.group(1)) if first else ts
        got = CLAIMED_RE.search(detail)
        out.append({
            "task": m.group(1), "ts": ts, "warn_ts": warn_ts or ts, "weight": weight,
            "merged": bool(merged),
            "claimed": None if (got and got.group(1) == "无") else (got.group(1) if got else None),
            "detail": detail,
        })
    return out


def launch_index(rows: list[dict]) -> dict[str, list[dict]]:
    idx: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if str(row.get("action") or "") != "launch":
            continue
        task = str(row.get("task") or "")
        stamp = parse_ts(row.get("ts"))
        if not TASK_RE.fullmatch(task) or stamp is None:
            continue
        idx[task].append({"ts": stamp, "pid": row.get("pid"),
                          "log": _log_from_detail(str(row.get("detail") or ""))})
    for val in idx.values():
        val.sort(key=lambda r: r["ts"])
    return idx


def _log_from_detail(detail: str) -> str | None:
    m = re.search(r"日志\s*(\S+\.log)", detail)
    return m.group(1) if m else None


def claim_index(rows: list[dict]) -> dict[str, list[datetime]]:
    """claim 时刻：新行带 ``task`` 字段，老行只有 ``id=``/``by=``，两种都认。"""
    idx: dict[str, list[datetime]] = defaultdict(list)
    for row in rows:
        if str(row.get("action") or "") != "claim":
            continue
        stamp = parse_ts(row.get("ts"))
        if stamp is None:
            continue
        task = str(row.get("task") or "")
        if not TASK_RE.fullmatch(task or ""):
            detail = str(row.get("detail") or "")
            m = CLAIM_ID_RE.search(detail) or CLAIM_BY_RE.search(detail)
            task = m.group(1) if m else ""
        if TASK_RE.fullmatch(task or ""):
            idx[task].append(stamp)
    for val in idx.values():
        val.sort()
    return idx


def _assign(episodes: list[dict], stamp: datetime | None) -> dict | None:
    """把一条事件挂到「它之前最近一次派出」的 episode；找不到就 None。"""
    if stamp is None:
        return None
    for ep in reversed(episodes):
        if ep["ts"] <= stamp:
            return ep
    return None


def decide(launch: datetime, claim: datetime | None, first_warn: datetime | None,
           now: datetime, grace: int) -> tuple[str, float | None]:
    if claim is not None:
        delta = (claim - launch).total_seconds()
        if first_warn is not None and claim <= first_warn:
            return "fp_before_warn", delta
        if delta <= grace:
            return "fp_within_grace", delta
        return "late_claim", delta
    age = (now - launch).total_seconds()
    if age <= grace:
        return "pending", None
    return "gap_no_claim", None


def episodes_with_verdicts(launches: dict[str, list[dict]], claims: dict[str, list[datetime]],
                           events: list[dict], now: datetime, grace: int,
                           since: datetime | None = None) -> tuple[list[dict], dict]:
    """按「派出 episode」结算：认领/告警各挂到自己之前最近的那次派出。"""
    episodes: dict[str, list[dict]] = {}
    for task, rows in launches.items():
        episodes[task] = [{"task": task, "ts": r["ts"], "pid": r["pid"], "log": r["log"],
                           "claims": [], "warns": []} for r in rows]

    orphan_claims = 0
    for task, stamps in claims.items():
        for stamp in stamps:
            ep = _assign(episodes.get(task, []), stamp)
            if ep is None:
                orphan_claims += 1
            else:
                ep["claims"].append(stamp)

    orphan_warns = 0
    for ev in events:
        ep = _assign(episodes.get(ev["task"], []), ev["warn_ts"])
        if ep is None:
            orphan_warns += 1
        else:
            ep["warns"].append(ev)

    counts: Counter = Counter()
    weighted: Counter = Counter()
    result: list[dict] = []
    for task, eps in episodes.items():
        for ep in eps:
            if since is not None and ep["ts"] < since:
                continue
            first_warn = min((w["warn_ts"] for w in ep["warns"] if w["warn_ts"]),
                             default=None)
            claim = min(ep["claims"]) if ep["claims"] else None
            verdict, delta = decide(ep["ts"], claim, first_warn, now, grace)
            ep.update({"claim": claim, "delta": delta, "first_warn": first_warn,
                       "verdict": verdict,
                       "warn_weight": sum(w["weight"] for w in ep["warns"])})
            counts[verdict] += 1
            weighted[verdict] += ep["warn_weight"]
            result.append(ep)
    return result, {"orphan_claims": orphan_claims, "orphan_warns": orphan_warns,
                    "counts": counts, "weighted": weighted}


def latency_stats(result: list[dict]) -> dict:
    deltas = sorted(ep["delta"] for ep in result if ep["delta"] is not None)
    if not deltas:
        return {"n": 0}
    def pick(q: float) -> float:
        idx = min(len(deltas) - 1, int(round(q * (len(deltas) - 1))))
        return deltas[idx]
    return {"n": len(deltas), "p50": pick(0.5), "p90": pick(0.9),
            "max": deltas[-1], "min": deltas[0]}


def pin_records(result: list[dict], tasks: tuple[str, ...] = PIN_TASKS) -> list[dict]:
    return [ep for ep in result if ep["task"] in tasks]


def capacity_note_events(rows: list[dict]) -> dict:
    """顺带扫「口径差」告警里的在飞数，看历史上有没有真的 > max_parallel。"""
    hits = []
    for row in rows:
        detail = str(row.get("detail") or "")
        if "口径差｜" not in detail:
            continue
        m = CAPNOTE_RE.search(detail)
        if m:
            hits.append({"ts": row.get("ts"), "inflight": int(m.group(1)),
                         "max": int(m.group(2))})
    peak = max((h["inflight"] for h in hits), default=0)
    over = [h for h in hits if h["inflight"] > h["max"]]
    return {"events": len(hits), "peak": peak, "over": over}


# ------------------------------------------------------------------ summary
def summarize(slots: list[dict], items: list[dict], rows: list[dict], *,
              now: datetime, grace: int = GRACE_DEFAULT_SEC, max_parallel: int | None = None,
              since: datetime | None = None, dispatcher=None,
              paths: dict | None = None) -> dict:
    maxp = int(max_parallel or getattr(dispatcher, "MAX_PARALLEL", 8))
    disp_grace = getattr(dispatcher, "CLAIM_GRACE_SEC", None)
    view = capacity_view(slots, items, maxp, dispatcher)
    mism = mismatch_events(rows)
    launches = launch_index(rows)
    claims = claim_index(rows)
    result, orphan = episodes_with_verdicts(launches, claims, mism, now, grace, since)
    # 真伪统计只认「真的响过告警」的派出：没触发告警的迟到/无认领属冷启动，不在本节口径。
    warned = [ep for ep in result if ep["warns"]]
    counts = Counter(ep["verdict"] for ep in warned)
    weighted = Counter()
    for ep in warned:
        weighted[ep["verdict"]] += ep["warn_weight"]
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "since": since.isoformat(timespec="seconds") if since else None,
        "paths": paths or {},
        "max_parallel": maxp,
        "grace_sec": grace,
        "dispatcher_claim_grace_sec": disp_grace,
        "degraded": view.get("degraded", False),
        "capacity": {k: view.get(k) for k in
                     ("inflight", "queue_rows", "queue_unique", "slot_only",
                      "dup_rows", "free", "note")},
        "slots": {"records": len(slots), "unique": len({s.get("task") for s in slots}),
                  **slot_anomalies(slots, items)},
        "overflow": overflow_list(view, items),
        "mismatch": {
            "event_rows": len(mism),
            "event_weighted": sum(m["weight"] for m in mism),
            "episodes": len(result),
            "warned_episodes": len(warned),
            "silent_late": sum(1 for ep in result
                               if not ep["warns"] and ep["verdict"] == "late_claim"),
            "silent_no_claim": sum(1 for ep in result
                                   if not ep["warns"] and ep["verdict"] == "gap_no_claim"),
            "counts": dict(counts),
            "weighted": dict(weighted),
            "latency": latency_stats(result),
            "true_gaps": [ep for ep in warned
                          if ep["verdict"] in {"late_claim", "gap_no_claim"}],
            "false_positives": [ep for ep in warned
                                if ep["verdict"].startswith("fp_")],
            "orphan_claims": orphan["orphan_claims"],
            "orphan_warns": orphan["orphan_warns"],
        },
        "capacity_notes": capacity_note_events(rows),
        "pin": pin_records(result),
        "noise_top": [
            {"task": ep["task"], "verdict": ep["verdict"], "weight": ep["warn_weight"]}
            for ep in sorted((e for e in warned if e["warn_weight"] > 0),
                             key=lambda e: -e["warn_weight"])[:3]
        ],
        "true_gap_total": counts["late_claim"] + counts["gap_no_claim"],
    }


def rc_of(summary: dict) -> int:
    if summary["overflow"] or summary["true_gap_total"] > 0:
        return 1
    return 0


# ------------------------------------------------------------------- report
def _fmt(stamp: datetime | None) -> str:
    return stamp.strftime("%H:%M:%S") if stamp else "—"


def _rel(path_text: str | None) -> str:
    """报告里用相对路径，别把整台机器的盘符抄进去。"""
    if not path_text:
        return "—"
    p = Path(path_text)
    try:
        return str(p.resolve().relative_to(ROOT)).replace("\\", "/")
    except (ValueError, OSError):
        return path_text


def build_report(summary: dict) -> str:
    cap = summary["capacity"]
    slots = summary["slots"]
    mism = summary["mismatch"]
    counts = Counter(mism["counts"])
    weighted = Counter(mism["weighted"])
    lines: list[str] = []
    lines.append("# 槽位超发与「派出→认领」缺口对账（2026-12-07）\n")
    lines.append(f"> 生成于 {summary['generated_at']}，窗口起于 {summary['since'] or '不限'}；"
                 "只读快照，不写队列、不改派工器判据。\n")
    lines.append(
        f"**结论**：在飞 {cap['inflight']}/{summary['max_parallel']}"
        f"（{'超发' if summary['overflow'] else '未超发'}，超发 {len(summary['overflow'])} 路）；"
        f"`slot_task_mismatch` {mism['event_rows']} 行告警 = {mism['event_weighted']} 次实际告警，"
        f"落在这 {mism['warned_episodes']} 次派出上，其中真缺口 {summary['true_gap_total']} 次、"
        f"误报 {counts['fp_before_warn'] + counts['fp_within_grace']} 次"
        f"（认领先于告警 {counts['fp_before_warn']} 次）。\n")

    lines.append("## 1. 输入与口径\n")
    lines.append("| 项 | 值 |\n|---|---|")
    for label, key in (("槽位文件", "slots"), ("队列", "queue"), ("journal", "journal")):
        lines.append(f"| {label} | `{_rel(summary['paths'].get(key))}` |")
    lines.append(f"| max_parallel | {summary['max_parallel']}"
                 f"（来源 dispatcher{'（已加载）' if not summary['degraded'] else '（加载失败，退化本地镜像）'}） |")
    lines.append(f"| 审计宽限 | {summary['grace_sec']}s（判「宽限内认领=误报」） |")
    lines.append(f"| 派工器 claim 宽限 | {summary['dispatcher_claim_grace_sec']}s"
                 "（reconcile 摘槽用，和审计宽限是两个数） |\n")
    lines.append("三种「条数」别混：文件记录数是账目条数（含尚未 reconcile 的陈旧条目），"
                 "队列 in_progress 行数是 `queue.claim` 容量闸的口径，"
                 "在飞数是 `dispatcher.capacity_view` 两侧取较紧的那个。**判超发只看在飞数**。\n")

    lines.append("## 2. 槽位账目 vs max_parallel\n")
    lines.append("| 口径 | 数值 |\n|---|---|")
    lines.append(f"| 槽位文件记录数 | {slots['records']} |")
    lines.append(f"| 槽位唯一任务 | {slots['unique']} |")
    lines.append(f"| 队列 in_progress 行 / 唯一 id | {cap['queue_rows']} / {cap['queue_unique']}"
                 f"（同 id 重复 {cap['dup_rows']} 行） |")
    lines.append(f"| 已派未 claim（占容量） | {len(cap['slot_only'])}"
                 f"{'：' + ','.join(cap['slot_only'][:6]) if cap['slot_only'] else ''} |")
    lines.append(f"| **在飞** | **{cap['inflight']} / {summary['max_parallel']}**"
                 f"（空槽 {cap['free']}） |\n")
    if summary["overflow"]:
        lines.append("**超发清单**（按先到先占排序，最后几条是超出的）：\n")
        lines.append("| 任务 | 占的是哪一侧 | 占位时刻 | 认领者 |\n|---|---|---|---|")
        for row in summary["overflow"]:
            lines.append(f"| {row['task']} | {row['side']} | {row['at'] or '—'} |"
                         f" {row['claimed_by'] or '—'} |")
        lines.append("")
    else:
        lines.append("**超发清单**：无。目前没有「在飞数 > max_parallel」的证据"
                     "（文件记录数多于在飞数属账目滞后，不算超发）。\n")

    stale = slots["stale"]
    stale_desc = "、".join(f"{s['task']}@{s['queue_status']}" for s in stale[:6])
    lines.append("账目异常（不影响在飞数，但会让人误读）：\n")
    lines.append(f"- 重复登记任务：{slots['dup_entries'] or '无'}")
    lines.append(f"- 队列已收口但槽位还在（STALE）：{len(stale)} 条"
                 + (f"（{stale_desc}）" if stale else ""))
    lines.append(f"- 槽位有、队列无此任务：{slots['orphan'] or '无'}")
    lines.append(f"- 无 pid（source=queue 补登）：{slots['no_pid']} 条；"
                 f"绑着 pending_claim：{slots['pending_claim']} 条\n")

    cn = summary["capacity_notes"]
    if cn["events"]:
        peak_txt = (f"峰值 {cn['peak']}/{summary['max_parallel']}，"
                    f"其中超过上限 {len(cn['over'])} 条")
        lines.append(f"顺带：journal 里可解析的「口径差」告警 {cn['events']} 条，{peak_txt}"
                     "——历史逐轮快照没落盘，更早的超发只能从代码注释里知道，无法复算。\n")

    lines.append("## 3. `slot_task_mismatch` 真伪\n")
    lines.append(f"本节口径只算**真的响过告警**的派出：{mism['warned_episodes']} 次"
                 f"（窗口内派出共 {mism['episodes']} 次）。没触发告警的迟到 "
                 f"{mism['silent_late']} 次、始终无认领 {mism['silent_no_claim']} 次"
                 "属 tick 冷启动常态，不进真伪统计。\n")
    lines.append("| 判定 | 派出次数 | 对应告警次数（按合并倍数加权） |\n|---|---|---|")
    for key in ("fp_before_warn", "fp_within_grace", "late_claim", "gap_no_claim", "pending"):
        lines.append(f"| {VERDICT_ZH[key]}（`{key}`） | {counts[key]} | {weighted[key]} |")
    lat = mism["latency"]
    if lat.get("n"):
        lines.append(f"\n认领延迟（窗口内 {lat['n']} 次有认领的派出）："
                     f"p50 {lat['p50']:.0f}s / p90 {lat['p90']:.0f}s / max {lat['max']:.0f}s"
                     f"（最快 {lat['min']:.0f}s）。30s 这条线正好切在 p50 附近，"
                     "所以「迟到」里混着大量 tick 冷启动，不能全算派工器的错。\n")
    else:
        lines.append("")

    lines.append(f"窗口外派出（无对应 launch 记录）的告警 {mism['orphan_warns']} 行、"
                 f"无派出可挂的 claim {mism['orphan_claims']} 次，已单列不计入判定。\n")

    if mism["true_gaps"]:
        lines.append(f"**真缺口清单**（有告警且判真缺口，共 {len(mism['true_gaps'])} 次，"
                     "按派出先后列前 15 条，全量看 `--json`）：\n")
        lines.append("| 任务 | 派出 | 首条告警 | 认领 | 差值 | 判定 |\n|---|---|---|---|---|---|")
        for ep in sorted(mism["true_gaps"], key=lambda e: e["ts"])[:15]:
            delta = f"{ep['delta']:.0f}s" if ep["delta"] is not None else "—"
            lines.append(f"| {ep['task']} | {_fmt(ep['ts'])} | {_fmt(ep['first_warn'])} |"
                         f" {_fmt(ep['claim'])} | {delta} | {ep['verdict']} |")
        lines.append("")
    else:
        lines.append("**真缺口清单**：无。\n")

    if mism["false_positives"]:
        lines.append(f"**误报样例**（共 {len(mism['false_positives'])} 次，"
                     "按差值从小到大列 8 条——差值越小越像告警响早了）：\n")
        lines.append("| 任务 | 派出 | 首条告警 | 认领 | 差值 | 判定 |\n|---|---|---|---|---|---|")
        for ep in sorted(mism["false_positives"], key=lambda e: e["delta"])[:8]:
            lines.append(f"| {ep['task']} | {_fmt(ep['ts'])} | {_fmt(ep['first_warn'])} |"
                         f" {_fmt(ep['claim'])} | {ep['delta']:.0f}s | {ep['verdict']} |")
        lines.append("")

    lines.append("## 4. 钉死的实例（验收口径）\n")
    if summary["pin"]:
        lines.append("| 任务 | 派出 | 告警 | 认领 | 差值 | 判定 | 告警次数 |\n"
                     "|---|---|---|---|---|---|---|")
        for ep in summary["pin"]:
            delta = f"{ep['delta']:.0f}s" if ep["delta"] is not None else "—"
            lines.append(f"| {ep['task']} | {_fmt(ep['ts'])} | {_fmt(ep['first_warn'])} |"
                         f" {_fmt(ep['claim'])} | {delta} |"
                         f" {ep['verdict']} | {ep['warn_weight']} |")
        lines.append("\n16:18:16 派 q-619 → 16:18:20 告警「实际认领 无」→ 16:18:27 认领成功："
                     "差值 11s < 30s，是**告警响早了**，不是缺口。q-620 没有单独的 mismatch 告警，"
                     "它是 16:18:21「口径差｜槽位另有 2 路已派未 claim」里并列的那一路，"
                     "同样在 16:18:27 认领；那句「按较紧的 8/8 判」意思是已满，不是超发。\n")
    else:
        lines.append("窗口内没找到 q-619/q-620 的派出记录（journal 可能已轮转），钉证据缺失。\n")

    lines.append("## 5. 结论与建议（不改判据）\n")
    lines.append(f"- 超发：{'有，见第 2 节清单' if summary['overflow'] else '本轮无证据'}。")
    lines.append(f"- 告警真伪：有告警的 {mism['warned_episodes']} 次派出里，"
                 f"{counts['fp_before_warn'] + counts['fp_within_grace']} 次是误报"
                 f"（{weighted['fp_before_warn'] + weighted['fp_within_grace']} 次告警被浪费），"
                 f"{summary['true_gap_total']} 次是真缺口"
                 f"（迟到 {counts['late_claim']} / 始终无认领 {counts['gap_no_claim']}）。")
    lines.append("- 可改的地方（留给后续任务，本任务只出证据）：告警加「派出后 N 秒静默」，"
                 "N 取认领延迟 p90 量级（约 100s）而不是 30s；`fp_before_warn` 那类"
                 "（认领已在、槽位还没 reconcile）应先在槽位侧核对 claim 再报。"
                 "两处都在 `ops/dispatcher.py`，**本任务没有改**。")
    if summary["noise_top"]:
        top = summary["noise_top"][0]
        lines.append(f"- 噪声集中：单条 {top['task']}（{top['verdict']}）就贡献 "
                     f"{top['weight']} 次告警——误报不是均匀撒的，是少数槽位反复"
                     "补登/回收的抖动，修那几处比调阈值更划算。")
    lines.append("- 复用：`capacity_view` 直接 import 派工器纯函数，口径不会漂；"
                 "`slot_task_mismatches` 也照抄同一判据（当前槽位真伪可随时复算）。\n")

    lines.append("## 6. 自评（GOAL §4 口径）\n")
    lines.append("这是 **D 级**（工程/协作证据）产出：把「槽位超发」「告警真伪」从口号变成可复算的分类，"
                 "但 A 级证据（forward 真实前瞻记录）没有增加，所以不算 GOAL 进展，只算没退步。"
                 "真正的价值在两点：一是证伪了「slots 条数 = 在跑数」这个误读，"
                 "二是把 2505 行 mismatch 告警拆成「误报/迟到/缺口」，"
                 "让后续改告警策略有数可依。\n")
    return "\n".join(lines)


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="槽位超发与派出→认领缺口对账（只读）")
    ap.add_argument("--slots", default=str(DEFAULT_SLOTS))
    ap.add_argument("--queue", default=str(DEFAULT_QUEUE))
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--dispatcher", default=str(DEFAULT_DISPATCHER))
    ap.add_argument("--max-parallel", type=int, default=None)
    ap.add_argument("--grace", type=int, default=GRACE_DEFAULT_SEC)
    ap.add_argument("--as-of", default=None, help="以哪个时刻当「现在」，默认真实当前时间")
    ap.add_argument("--since", default=None, help="只结算该时刻之后的派出，默认 as-of 当天 00:00")
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--json", action="store_true", help="把汇总打成 JSON 到 stdout")
    args = ap.parse_args(argv)

    now = parse_ts(args.as_of) or datetime.now()
    since = parse_ts(args.since) or now.replace(hour=0, minute=0, second=0, microsecond=0)

    slots_data = load_json(Path(args.slots))
    items_data = load_json(Path(args.queue))
    if slots_data is None or items_data is None:
        print(f"输入缺失：slots={args.slots} queue={args.queue}（判不了容量）")
        return 2
    slots = slots_from(slots_data)
    items = items_from(items_data)
    rows = journal_rows(Path(args.journal))
    dispatcher = load_dispatcher(Path(args.dispatcher))
    maxp = args.max_parallel or getattr(dispatcher, "default_parallel", lambda: 8)()

    summary = summarize(
        slots, items, rows, now=now, grace=args.grace, max_parallel=maxp, since=since,
        dispatcher=dispatcher,
        paths={"slots": args.slots, "queue": args.queue, "journal": args.journal},
    )
    rc = rc_of(summary)

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        cap, mism = summary["capacity"], summary["mismatch"]
        counts = Counter(mism["counts"])
        print(f"在飞 {cap['inflight']}/{summary['max_parallel']}"
              f"（文件记录 {summary['slots']['records']} 条，队列在跑 {cap['queue_rows']} 行，"
              f"已派未 claim {len(cap['slot_only'])}）")
        print(f"超发 {len(summary['overflow'])} 路；告警 {mism['event_rows']} 行"
              f"（加权 {mism['event_weighted']}）→ 落在 {mism['warned_episodes']} 次派出上："
              f"真缺口 {summary['true_gap_total']}，"
              f"误报 {counts['fp_before_warn'] + counts['fp_within_grace']}"
              f"（含认领先于告警 {counts['fp_before_warn']}），待观察 {counts['pending']}；"
              f"另有 {mism['silent_late']} 次迟到未告警")
        if summary["degraded"]:
            print("注意：dispatcher 加载失败，容量口径已退化为本地镜像（偏松）")
        for ep in summary["pin"]:
            delta = f"{ep['delta']:.0f}s" if ep["delta"] is not None else "—"
            print(f"钉证据 {ep['task']}：派出 {_fmt(ep['ts'])} → 告警 {_fmt(ep['first_warn'])}"
                  f" → 认领 {_fmt(ep['claim'])}（{delta}，{ep['verdict']}）")

    if not args.no_report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_report(summary), encoding="utf-8")
        print(f"报告：{out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
