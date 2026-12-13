#!/usr/bin/env python3
"""claim_refused 白干归因审计（只读）。

数据源只有两个文件：`data/logs/journal.jsonl`（拒绝事件与认领事件）和
`ops/queue.json`（任务收口时间）。不写队列、不改黑板、不碰 journal。

journal 里的 `claim_refused` 有两种历史形态：v2（2026-12-07 12:38 后，q-475）
``EVT=claim_fail by=<caller> id=<task> rc=<n> at=<ts> reason=<reason> …`` 结构可直接取；
旧行 ``并发已满 8/8｜caller=…`` / ``文件冲突 BUSY q-…`` 没有 rc，只能按文本推断
（并发已满=7、文件冲突=6）。

退出码（对齐 backlog b-471 验收口径）：

- 0 当日无白干（没有同一 target 被 ≥2 路抢）
- 1 有白干，但任一 target 最多 2 路
- 2 出现同一 target ≥3 路抢
- 4 输入缺失（journal 读不到 / 指定日期没有数据）

用法::

    python scripts/claim_refused_audit.py [--format json|md] [--date 2026-12-07]
    python scripts/claim_refused_audit.py --write-md reports/claim_refused_audit_2026.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
QUEUE = ROOT / "ops" / "queue.json"

CATEGORY_ORDER = [
    "SLOTFULL", "TAKEN_BY", "OVERLAP", "STALE",
    "NOT_YET", "CLOSED", "NOT_FOUND", "OTHER",
]
CATEGORY_LABEL = {
    "SLOTFULL": "槽满（并发已满）",
    "TAKEN_BY": "被他人预留/持有",
    "OVERLAP": "文件/黑板撞车",
    "STALE": "任务对象已不存在",
    "NOT_YET": "执行时点未到",
    "CLOSED": "任务已关闭",
    "NOT_FOUND": "任务不存在",
    "OTHER": "其他",
}
RC_LABEL = {
    3: "STALE_OBJECT", 4: "NOT_FOUND", 5: "TAKEN_BY",
    6: "NOT_CLAIMABLE", 7: "FULL",
}
SUCCESS_ACTIONS = {"claim", "fallback"}

_RE_EVT = re.compile(
    r"EVT=claim_fail by=(?P<by>\S*) id=(?P<id>\S*) rc=(?P<rc>-?\d+) "
    r"at=(?P<at>\S*)\s+reason=(?P<reason>[^｜\n]*)"
)
_RE_RC = re.compile(r"rc=(?P<rc>-?\d+)")
_RE_CALLER = re.compile(r"caller=(?P<caller>[\w:.\-#]+)")
_RE_PID = re.compile(r"pid=(?P<pid>\d+)")


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """读 JSONL，跳过坏行；返回（记录, 跳过行数）。

    journal 历史里有坏行（12-07 实测 85 条），一页报表不能因此整页崩。
    """
    rows: list[dict[str, Any]] = []
    bad = 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows, bad
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows, bad


def load_queue_items(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def classify(rc: int | None, reason: str) -> str:
    """把 (rc, reason) 归到验收口径的几类。先看文本再看 rc，因为旧行没有 rc。"""
    text = reason or ""
    if rc == 5 or text.startswith(("reserved_by_other", "already_in_progress")):
        return "TAKEN_BY"
    if rc == 7 or "并发已满" in text:
        return "SLOTFULL"
    if rc == 3 or text.startswith("object_missing"):
        return "STALE"
    if text.startswith(("file_conflict", "board_clash")) or "文件冲突" in text or "撞车" in text:
        return "OVERLAP"
    if text.startswith("not_yet") or "not_yet" in text:
        return "NOT_YET"
    if rc == 4 or text == "NOT_FOUND":
        return "NOT_FOUND"
    if text.startswith("closed:"):
        return "CLOSED"
    return "OTHER"


def parse_refusal(row: dict[str, Any]) -> dict[str, Any]:
    """一条 claim_refused 行 → 结构化拒绝记录。"""
    detail = str(row.get("detail") or "")
    actor = str(row.get("actor") or "")
    target = str(row.get("target") or "")
    ts = str(row.get("ts") or "")

    match = _RE_EVT.search(detail)
    if match:
        caller = match["by"] or actor
        target = target or match["id"]
        rc: int | None = int(match["rc"])
        reason = match["reason"].strip()
        structured = True
    else:
        caller = (_RE_CALLER.search(detail) or {})
        caller = caller.group("caller") if hasattr(caller, "group") else actor
        reason = detail.split("｜")[0].strip()
        rc_match = _RE_RC.search(detail)
        rc = int(rc_match.group("rc")) if rc_match else None
        if rc is None and "并发已满" in reason:
            rc = 7
        if rc is None and "文件冲突" in reason:
            rc = 6
        structured = False

    pid_match = _RE_PID.search(match["reason"]) if match else _RE_PID.search(detail)
    pid = int(pid_match.group("pid")) if pid_match else row.get("pid")
    return {
        "ts": ts,
        "hour": ts[11:13] if len(ts) >= 13 else "??",
        "actor": actor,
        "actor_key": normalize_actor(actor),
        "caller": caller,
        "target": target,
        "rc": rc,
        "reason": reason,
        "category": classify(rc, reason),
        "pid": pid,
        "structured": structured,
        "detail": detail,
    }


def normalize_actor(actor: str) -> str:
    """`tick:q-574` 与 `q-574` 是同一路，统计时去掉 tick: 前缀。"""
    actor = (actor or "").strip()
    return actor[5:] if actor.startswith("tick:") else actor


def _minutes_between(start: str, end: str | None) -> float | None:
    if not end:
        return None
    try:
        a = datetime.fromisoformat(start.replace("Z", "+00:00"))
        b = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    except ValueError:
        return None
    delta = (b - a).total_seconds() / 60.0
    return round(delta, 1) if delta >= 0 else None


def build_report(
    rows: Iterable[dict[str, Any]],
    queue_items: list[dict[str, Any]],
    date: str,
    *,
    bad_lines: int = 0,
) -> dict[str, Any]:
    rows = list(rows)
    refusals = [
        parse_refusal(r) for r in rows
        if str(r.get("action") or "") == "claim_refused"
    ]
    refusals = [r for r in refusals if r["ts"][:10] == date]
    noise = [r for r in refusals
             if r["actor"].startswith("smoke") or (r["target"] or "").startswith("q-selftest")]
    refusals = [r for r in refusals if r not in noise]

    successes: Counter[str] = Counter()
    for row in rows:
        if str(row.get("action") or "") in SUCCESS_ACTIONS:
            if str(row.get("ts") or "")[:10] != date:
                continue
            successes[normalize_actor(str(row.get("actor") or ""))] += 1

    closed_at: dict[str, str] = {}
    status_by_id: dict[str, str] = {}
    for item in queue_items:
        tid = str(item.get("id") or "")
        if not tid:
            continue
        status_by_id[tid] = str(item.get("status") or "")
        if status_by_id[tid] == "done" and item.get("closed_at"):
            closed_at[tid] = str(item["closed_at"])

    targets: dict[str, dict[str, Any]] = {}
    for r in refusals:
        tid = r["target"] or "-"
        entry = targets.setdefault(tid, {
            "target": tid, "events": 0, "actors": set(), "categories": Counter(),
            "first_ts": r["ts"], "last_ts": r["ts"], "details": [], "self_refused": 0,
            "pairs": defaultdict(Counter),
        })
        entry["events"] += 1
        entry["actors"].add(r["actor_key"])
        entry["pairs"][r["actor_key"]][r["category"]] += 1
        if r["actor_key"] and r["actor_key"] == tid:
            entry["self_refused"] += 1
        entry["categories"][r["category"]] += 1
        if r["ts"] < entry["first_ts"]:
            entry["first_ts"] = r["ts"]
        if r["ts"] > entry["last_ts"]:
            entry["last_ts"] = r["ts"]
        if len(entry["details"]) < 2:
            entry["details"].append(r["detail"])

    wasted = []
    for entry in targets.values():
        # 「几路抢」只数别的路：任务自己那一路上来被文件冲突挡一次是重试，
        # 不是被抢（q-580 15:14:53 那行就是本路自撞）。
        rivals = sorted(a for a in entry["actors"] if a and a != entry["target"])
        if not rivals:
            continue
        # 「真抢」= 该路在同一个任务上至少吃到一次非槽满的拒绝（TAKEN_BY/OVERLAP/STALE…）。
        # 只吃 rc=7 的，是「系统满了、谁都进不来」，跟这个任务被谁抢没关系，不能混进抢单账。
        contend = sorted(
            a for a in rivals
            if any(cat != "SLOTFULL" and n for cat, n in entry["pairs"][a].items())
        )
        closed = closed_at.get(entry["target"])
        minutes = _minutes_between(entry["first_ts"], closed)
        wasted.append({
            "target": entry["target"],
            "routes": len(rivals),
            "contend_routes": len(contend),
            "contend_actors": contend,
            "only_slotfull": len(contend) == 0,
            "actors": rivals,
            "events": entry["events"],
            "self_refused": entry["self_refused"],
            "categories": dict(entry["categories"]),
            "first_ts": entry["first_ts"],
            "last_ts": entry["last_ts"],
            "closed_at": closed,
            "minutes": minutes,
            "status": status_by_id.get(entry["target"], "unknown"),
            "details": entry["details"],
        })
    wasted.sort(key=lambda w: (-w["contend_routes"], -w["routes"], -w["events"], w["target"]))

    actor_stats = []
    actor_names = {r["actor_key"] for r in refusals} | set(successes)
    for actor in actor_names:
        refused = sum(1 for r in refusals if r["actor_key"] == actor)
        won = successes.get(actor, 0)
        attempts = refused + won
        actor_stats.append({
            "actor": actor,
            "refused": refused,
            "won": won,
            "attempts": attempts,
            "refusal_rate": round(refused / attempts, 3) if attempts else None,
        })
    actor_stats.sort(key=lambda a: (-(a["refusal_rate"] or 0), -a["refused"], a["actor"]))

    by_category = Counter(r["category"] for r in refusals)
    by_rc = Counter(r["rc"] for r in refusals)
    by_hour = sorted(Counter(r["hour"] for r in refusals).items())
    unclosed_waste = [w["target"] for w in wasted if w["minutes"] is None]
    waste_minutes = round(sum(w["minutes"] for w in wasted if w["minutes"] is not None), 1)

    max_routes = max((w["routes"] for w in wasted), default=0)
    if max_routes >= 3:
        exit_code = 2
    elif max_routes >= 2:
        exit_code = 1
    else:
        exit_code = 0

    return {
        "date": date,
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "bad_lines": bad_lines,
        "noise": len(noise),
        "refusals": len(refusals),
        "structured": sum(1 for r in refusals if r["structured"]),
        "legacy": sum(1 for r in refusals if not r["structured"]),
        "unique_targets": len(targets),
        "by_category": {c: by_category.get(c, 0) for c in CATEGORY_ORDER if by_category.get(c)},
        "by_rc": {str(rc): by_rc.get(rc, 0) for rc in sorted(by_rc, key=lambda x: -1 if x is None else x)},
        "by_hour": by_hour,
        "wasted": wasted,
        "wasted_targets": len(wasted),
        "contended_targets": sum(1 for w in wasted if w["contend_routes"] > 0),
        "slotfull_only_targets": sum(1 for w in wasted if w["only_slotfull"]),
        "max_routes": max_routes,
        "max_contend_routes": max((w["contend_routes"] for w in wasted), default=0),
        "waste_minutes": waste_minutes,
        "unclosed_waste": unclosed_waste,
        "actor_stats": actor_stats,
        "exit_code": exit_code,
        "total_claims": sum(successes.values()),
    }


def suggestions(report: dict[str, Any]) -> list[str]:
    """只提不改：按实测占比给 next/dispatcher 的改进建议。"""
    total = report["refusals"] or 1
    cats = report["by_category"]
    out = []
    slot = cats.get("SLOTFULL", 0)
    taken = cats.get("TAKEN_BY", 0)
    if slot / total >= 0.4:
        out.append(
            f"槽满占 {slot}/{total}（{slot/total:.0%}）：多路被唤起时容量闸已 8/8。"
            "派工器起新路前应先数一次 `queue.json` 的 in_progress（而不是只看 slots 表），"
            "已满就 hold 到有人收工，别让这一路从启动到退出都在等闸。"
        )
    if taken / total >= 0.3:
        out.append(
            f"被抢占 {taken}/{total}（{taken/total:.0%}）：`next`/`pick` 目前仍会把"
            "`reserved_by_pid` 命中的 target 当候选。可在 pick 阶段直接剔除「已预留给他路」的任务，"
            "把 TAKEN_BY 挡在派工之前，而不是让 tick 起来后在 claim 里吃到 rc=5。"
        )
    if report["wasted_targets"]:
        top = report["wasted"][0]
        out.append(
            f"白干最重的是 {top['target']}（{top['routes']} 路抢同一任务，"
            f"{top['events']} 次拒绝）：任务粒度派发的幂等键不能只靠任务号，"
            "应把「派给谁（pid/路号）」写进槽位表并在 claim 前比对，与 2026-12-07 的 RESERVED_BY 校验同源。"
        )
    if report["unclosed_waste"]:
        out.append(
            "有 "
            f"{len(report['unclosed_waste'])} 个白干任务至今未收口"
            f"（{', '.join(report['unclosed_waste'][:5])}）：浪费分钟只能计到「最后一次拒绝」，"
            "收口后再跑一次本脚本才能得到完整口径。"
        )
    out.append(
        "口径提醒：白干分钟=首次被拒到该任务 done 的窗口，含正常等待时间，是上界不是净浪费；"
        "对比不同任务时要先看路数与事件数，别只比分钟。"
    )
    return out


def render_text(report: dict[str, Any], top: int = 10) -> str:
    cats = " / ".join(f"{k} {v}" for k, v in report["by_category"].items()) or "无"
    hours = " ".join(f"{h}时{c}" for h, c in report["by_hour"]) or "无"
    lines = [
        f"claim_refused 白干归因 · {report['date']}",
        f"拒绝 {report['refusals']} 次（结构化 {report['structured']} / 旧格式 {report['legacy']}）"
        + (f"，已剔除 smoke 自测 {report['noise']} 条" if report["noise"] else "")
        + f"｜涉及任务 {report['unique_targets']} 个｜白干任务 {report['wasted_targets']} 个"
        f"（其中真抢 {report['contended_targets']}、仅槽满 {report['slotfull_only_targets']}）"
        f"｜最多 {report['max_routes']} 路碰同一任务（真抢最多 {report['max_contend_routes']} 路）",
        f"分类：{cats}",
        f"按小时：{hours}",
        f"近似浪费窗口合计 {report['waste_minutes']} 分钟"
        + (f"（{len(report['unclosed_waste'])} 个未收口未计）" if report["unclosed_waste"] else ""),
        f"退出码 {report['exit_code']}（0 无白干 / 1 最多 2 路 / 2 出现 ≥3 路；按「他路碰同一任务」计）",
        "",
        "top 白干任务（真抢优先）：",
    ]
    for w in report["wasted"][:top]:
        minutes = f"{w['minutes']} 分钟" if w["minutes"] is not None else "未收口"
        self_note = f"，含本路自撞 {w['self_refused']} 次" if w["self_refused"] else ""
        flag = "仅槽满" if w["only_slotfull"] else f"真抢 {w['contend_routes']}"
        who = w["actors"] if w["only_slotfull"] else w["contend_actors"]
        lines.append(
            f"  {w['target']}｜他路 {w['routes']}（{flag}：{', '.join(who)}）"
            f"｜{w['events']} 次拒绝{self_note}｜窗口 {minutes}｜{w['status']}"
        )
    lines.append("")
    lines.append("actor 拒绝率（拒绝/尝试，降序）：")
    for a in report["actor_stats"][:top]:
        rate = f"{a['refusal_rate']:.0%}" if a["refusal_rate"] is not None else "-"
        lines.append(f"  {a['actor']}｜{a['refused']}/{a['attempts']}＝{rate}")
    return "\n".join(lines)


def render_md(report: dict[str, Any], top: int = 10) -> str:
    lines = [
        f"# claim_refused 白干归因 · {report['date']}",
        "",
        f"> 只读审计。生成于 {report['generated_at']}；数据源 `data/logs/journal.jsonl` + "
        f"`ops/queue.json`。journal 坏行跳过 {report['bad_lines']} 条"
        + (f"，smoke 自测事件剔除 {report['noise']} 条" if report["noise"] else "")
        + "。任务登记写「133 条」是 15:19 的快照；journal 是活的，本报告为生成时刻实时数，重跑会变。",
        "",
        "## 一、当日实测",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| claim 被拒次数 | **{report['refusals']}**（结构化 {report['structured']}、旧格式 {report['legacy']} 靠文本推断） |",
        f"| 涉及任务数 | {report['unique_targets']} |",
        f"| 白干任务数（有别的路被拒） | **{report['wasted_targets']}**（真抢 {report['contended_targets']}、仅槽满 {report['slotfull_only_targets']}） |",
        f"| 单任务最多被几路碰 | **{report['max_routes']}**（真抢最多 {report['max_contend_routes']}） |",
        f"| 首次被拒→done 窗口合计 | {report['waste_minutes']} 分钟"
        + (f"（另有 {len(report['unclosed_waste'])} 个未收口未计）" if report["unclosed_waste"] else "") + " |",
        f"| 当日认领成功（claim+fallback） | {report['total_claims']} |",
        f"| 退出码 | **{report['exit_code']}** |",
        "",
        "## 二、按原因分类",
        "",
        "| 类别 | 含义 | 次数 |",
        "|---|---|---|",
    ]
    for cat, count in report["by_category"].items():
        lines.append(f"| {cat} | {CATEGORY_LABEL.get(cat, '')} | {count} |")
    lines += [
        "",
        "rc 分布："
        + ("、".join(f"{rc}={n}（{RC_LABEL.get(int(rc), '?')}）" for rc, n in report["by_rc"].items())
           or "无"),
        "",
        "## 三、按小时分布",
        "",
        "| 小时 | 拒绝次数 |",
        "|---|---|",
    ]
    lines += [f"| {h} 时 | {c} |" for h, c in report["by_hour"]] or ["| - | 0 |"]
    lines += [
        "",
        "## 四、top 白干任务",
        "",
        "「他路」只数**别的路**在同一任务上被拒的次数：任务自己那路上来被文件冲突挡一次是重试，"
        "不是被抢（本路自撞单列一栏）。**真抢**＝该路在同一任务上至少吃到一次非槽满拒绝"
        "（TAKEN_BY / OVERLAP / STALE …）；只吃到「并发已满 8/8」的是容量闸，谁都进不来，"
        "不是互抢，单列在 4.2，别混进抢单账。",
        "",
        f"当天 {report['contended_targets']} 个任务有真抢，只有 "
        f"{sum(1 for w in report['wasted'] if w['contend_routes'] >= 2)} 个任务被 **≥2 路**真抢"
        f"（最多 {report['max_contend_routes']} 路）；其余都是单路被 TAKEN_BY/OVERLAP 挡下后改做别的活。",
        "",
        "### 4.1 真抢（被别的路预留/持有或文件撞车）",
        "",
        "| 任务 | 真抢路数 | 参与的路 | 拒绝次数 | 本路自撞 | 分类 | 首次被拒 | 收口 | 窗口分钟 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    contended = [w for w in report["wasted"] if w["contend_routes"] > 0]
    for w in contended[:top]:
        cats = "、".join(f"{k}{v}" for k, v in w["categories"].items())
        mins = w["minutes"] if w["minutes"] is not None else "未收口"
        lines.append(
            f"| `{w['target']}` | {w['contend_routes']} | {', '.join(w['contend_actors'])} | {w['events']} "
            f"| {w['self_refused']} | {cats} | {w['first_ts']} | {w['closed_at'] or '—'} | {mins} |"
        )
    if not contended:
        lines.append("| 无 | — | — | — | — | — | — | — | — |")
    lines += [
        "",
        "### 4.2 仅槽满（容量闸：8/8，不是互抢）",
        "",
        "| 任务 | 他路 | 参与的路 | 拒绝次数 | 首次被拒 | 收口 | 窗口分钟 |",
        "|---|---|---|---|---|---|---|",
    ]
    slot_only = [w for w in report["wasted"] if w["only_slotfull"]]
    for w in slot_only[:top]:
        mins = w["minutes"] if w["minutes"] is not None else "未收口"
        lines.append(
            f"| `{w['target']}` | {w['routes']} | {', '.join(w['actors'])} | {w['events']} "
            f"| {w['first_ts']} | {w['closed_at'] or '—'} | {mins} |"
        )
    if not slot_only:
        lines.append("| 无 | — | — | — | — | — | — |")
    lines += [
        "",
        "## 五、actor 拒绝率",
        "",
        "| 路 | 被拒 | 认领成功 | 尝试 | 拒绝率 |",
        "|---|---|---|---|---|",
    ]
    for a in report["actor_stats"][:top]:
        rate = f"{a['refusal_rate']:.0%}" if a["refusal_rate"] is not None else "—"
        lines.append(f"| {a['actor']} | {a['refused']} | {a['won']} | {a['attempts']} | {rate} |")
    lines += ["", "## 六、证据回放（journal 原文）", ""]
    for w in report["wasted"][:3]:
        lines.append(f"- `{w['target']}`：")
        for detail in w["details"]:
            lines.append(f"  - `{detail.splitlines()[0][:220]}`")
    lines += ["", "## 七、改进建议（只提不改代码）", ""]
    lines += [f"{i}. {s}" for i, s in enumerate(suggestions(report), 1)]
    lines += [
        "",
        "## 八、口径与局限",
        "",
        "- 旧格式拒绝行（12-07 12:38 之前）没有 rc/reason 字段，按文本前缀推断（并发已满→7、文件冲突→6），"
        "可能与真实 rc 有偏差。",
        "- 「白干分钟」= 该任务首次被拒到 `closed_at` 的窗口，含正常等待；是浪费上界，不是精确工时。",
        "- 只统计当日拒绝事件；跨日任务的收口时间取 queue.json，未收口的不计入分钟合计。",
        "- 同一路（`tick:q-XXX` 与 `q-XXX`）已归并，避免同一路自撞被算成两路。",
        "",
        f"**退出码 {report['exit_code']}**：0=当日无白干，1=有白干但最多 2 路，"
        "2=出现同任务 ≥3 路被拒（阶梯按「他路碰同一任务」计，含槽满；只看真抢看 4.1）。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="claim_refused 白干归因审计（只读）")
    parser.add_argument("--journal", default=str(JOURNAL))
    parser.add_argument("--queue", default=str(QUEUE))
    parser.add_argument("--date", default="", help="YYYY-MM-DD；缺省取日志里最后一条拒绝的日期")
    parser.add_argument("--format", choices=["text", "json", "md"], default="text")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--write-md", default="", help="把 markdown 报告写到该路径")
    args = parser.parse_args(argv)

    journal = Path(args.journal)
    if not journal.exists():
        print(f"INPUT_MISSING journal={journal}", file=sys.stderr)
        return 4
    rows, bad = read_jsonl(journal)
    refusals = [r for r in rows if str(r.get("action") or "") == "claim_refused"]
    date = args.date or (str(refusals[-1].get("ts") or "")[:10] if refusals else "")
    if not date:
        print("NO_DATA journal 里没有 claim_refused 事件", file=sys.stderr)
        return 4
    if args.date and not any(str(r.get("ts") or "")[:10] == date for r in refusals):
        print(f"NO_DATA {date} 没有 claim_refused 事件", file=sys.stderr)
        return 4

    report = build_report(rows, load_queue_items(Path(args.queue)), date, bad_lines=bad)

    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.format == "md":
        print(render_md(report, top=args.top))
    else:
        print(render_text(report, top=args.top))

    if args.write_md:
        target = Path(args.write_md)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_md(report, top=args.top), encoding="utf-8")
        print(f"MD_WRITTEN {target}", file=sys.stderr)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
