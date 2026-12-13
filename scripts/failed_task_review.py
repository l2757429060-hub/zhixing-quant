#!/usr/bin/env python
"""scripts/failed_task_review.py — 失败任务复燃复盘（q-762，只读）。

两条数据源，只读不写：
- `ops/queue.json` 的 `status=failed` 记录（note 字段就是最后一条 fail note 原文）
- `data/logs/journal.jsonl` 的 `action in {fail, failed}` 事件（fail 自动挂点写的那条）

为什么要它：队列里 fail 掉的活既没有统一口径的死因，也没有"能不能重开"的判断，
下次谁想重开只能再读一遍几百字 note 重新猜。这个脚本把死因分成五类
（依赖缺失 / 判据不成立 / 超时 / 被抢 / 未知），给出主因 + 并发因、是否可重开、
重开前置，并对 `同一任务累计 fail ≥ 3 次` 打 STOP（AUTONOMY §4 连续失败停手）。

口径（本模块唯一约定）
- **一次失败**：同一 `target`、同一 `actor`、`MERGE_WINDOW_SEC` 内重复写的 fail 事件合并为 1 次
  （q-089 实测：00:02:41 `failed` + 00:02:51 `fail` 是同一次停手的两次留痕，不合并就会虚报 2 次）。
- **fail note 原文**：优先取 queue.json 的 `note`（收口时写、最长），journal 的 detail 作补充；
  两者都参与分类打分，报告里两段原文都留。
- **分类**：短语级正则打分（每条命中记 weight 一次，不按出现次数放大），主因取最高分；
  同分按 `CATEGORY_PRIORITY` 定序；多于一类命中记"并发因"。
  关键词表是**可复核的单一真值**（`RULES`），改口径就改表、并同步 tests。
- **无 fail 事件不算错**：`journal.jsonl` 起点是 2026-12-06T23:01:21，早于它的收口只有 queue note
  （q-014 就是这种），报告单列"无 fail 事件"缺口，不当成脏数据。
- **journal 坏行**：历史有 498 行不是 JSON（早期 `EVT=...` 纯文本 + 并发撕裂残片），
  解析只吃 `{` 开头的行，坏行计数上报，不为它中断。

用法::

    .venv\\Scripts\\python.exe scripts/failed_task_review.py
    .venv\\Scripts\\python.exe scripts/failed_task_review.py --json
    .venv\\Scripts\\python.exe scripts/failed_task_review.py --out reports/failed_task_review_2026.md

退出码：0 = 跑完；2 = 输入缺失/结构不合法。只读，不改队列、不写 `data/`。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = ROOT / "ops" / "queue.json"
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_OUT = ROOT / "reports" / "failed_task_review_2026.md"

FAIL_ACTIONS = ("fail", "failed")
MERGE_WINDOW_SEC = 120
STOP_THRESHOLD = 3

DEP = "dependency_missing"
CRIT = "criterion_invalid"
TO = "timeout"
PRE = "preempted"
UNKNOWN = "unknown"

CATEGORY_LABELS = {
    DEP: "依赖缺失",
    CRIT: "判据不成立",
    TO: "超时",
    PRE: "被抢",
    UNKNOWN: "未知",
}
CATEGORY_MEANING = {
    DEP: "外部条件没就位（授权/凭证/算力时段/可写路径/依赖包），代码没问题也跑不动",
    CRIT: "验收本身做不到或两条要求互斥——重开等于保证再失败，必须先改判据",
    TO: "时间/预算不够（窗口不够、实测耗时超出 tick 预算），不是做不到",
    PRE: "同一件事被别的路先领走或已并入他路，重开就是重复劳动",
    UNKNOWN: "note 与 journal 都没有可判的短语证据，需人工读原文",
}
CATEGORY_PRIORITY = (CRIT, DEP, TO, PRE, UNKNOWN)

# (category, pattern, weight, label) —— 改口径只改这张表，tests 逐条钉住
RULES = [
    # 依赖缺失：外部条件没就位（授权、凭证、算力、可写路径）
    (DEP, r"提权.{0,12}(被拒|拒绝)", 5, "提权被拒"),
    (DEP, r"未加白|加白", 4, "IP 未加白"),
    (DEP, r"errcode", 3, "渠道 errcode"),
    (DEP, r"缺的是算力|算力时段|无训练时段|算力.{0,8}(不足|缺失)", 5, "算力时段缺失"),
    (DEP, r"凭证|bot_key|push_config 无", 4, "凭证缺失"),
    (DEP, r"目录不存在", 2, "产物目录不存在"),
    (DEP, r"OSError", 2, "句柄/IO 冲突"),
    (DEP, r"clawbot prepare failed", 4, "桥接 prepare 失败"),
    (DEP, r"沙箱|可写根", 2, "写入路径在授权根外"),
    (DEP, r"并发加载第二个大模型", 4, "红线禁止并发加载模型"),
    # 判据不成立：验收本身做不到、或者和别的要求互斥
    (CRIT, r"自相矛盾", 6, "验收自相矛盾"),
    (CRIT, r"咬死", 5, "两条要求互斥"),
    (CRIT, r"判据.{0,8}(不成立|矛盾|做不到)", 5, "判据不成立"),
    (CRIT, r"不该由本路(提交)?", 4, "闭环口径把别人的产物算进来"),
    (CRIT, r"ignore 无效", 3, "运行态已跟踪、ignore 无效"),
    (CRIT, r"重定义验收|改写验收|改验收", 3, "验收需改写"),
    (CRIT, r"不是缺数据", 2, "自述非缺数据"),
    (CRIT, r"说不清", 3, "口径说不清"),
    (CRIT, r"验收\d?\s*未达成", 2, "验收未达成"),
    (CRIT, r"他人\s*orphan", 3, "他人未提交产物混进闭环口径"),
    # 超时：时间/预算不够，不是做不到
    (TO, r"tick 预算|本 tick 预算", 5, "超出 tick 预算"),
    (TO, r"剩余窗口|窗口.{0,8}不够", 4, "剩余窗口不够"),
    (TO, r"跑不完", 4, "跑不完"),
    (TO, r"超时", 5, "超时"),
    (TO, r"(卡|卡住).{0,14}(分钟|小时)", 4, "被卡 60+ 分钟"),
    (TO, r"窗口外不跑", 3, "窗口外不跑"),
    (TO, r"不够", 1, "时间不够"),
    # 被抢：同一件事被别的路先领走 / 已并入
    (PRE, r"两路领走|被两路", 6, "同一件事被两路领走"),
    (PRE, r"并入\s*q-", 5, "已并入他路"),
    (PRE, r"被抢|抢走", 5, "被抢"),
    (PRE, r"TAKEN_BY", 5, "TAKEN_BY"),
]

REOPEN_POLICY: dict[str, tuple[bool, str]] = {
    DEP: (True, "外部条件解除后才能重开：先确认凭证/白名单/算力时段/写权限到位，否则同一位置再死一次"),
    CRIT: (True, "必须先改写或拆细验收（判据不可达时重开等于保证再失败），改完再 claim"),
    TO: (True, "重开前先给足时段：按本次实测耗时 + 冷启动排到完整窗口，或拆成 ≤30 分钟的段"),
    PRE: (False, "已被他路领走或已并入：先确认对方终态，重开就是重复劳动"),
    UNKNOWN: (False, "证据不足，需人工读原文再判"),
}

# note 里"重开前置"的信号词，命中句整句摘出来放进报告
PRECONDITION_MARKERS = (
    "解除条件",
    "前置",
    "必须先",
    "需要先",
    "拆成",
    "跟踪待办",
    "重定义验收",
    "改写验收",
    "已改做",
    "并入",
    "结构问题",
)

_COMPILED = [(cat, re.compile(pat), w, label) for cat, pat, w, label in RULES]


def sha256_of(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def load_queue(path: Path = DEFAULT_QUEUE) -> list[dict[str, Any]]:
    """只读 queue.json，返回 items 列表；结构不合法抛 ValueError。"""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        raise ValueError("queue.json 结构不合法：缺 items 列表")
    return [it for it in doc["items"] if isinstance(it, dict) and it.get("id")]


def load_journal(path: Path = DEFAULT_JOURNAL) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """按行读 journal；非 JSON / 残片行计数跳过，不中断。"""
    stats = {"lines": 0, "parsed": 0, "non_json": 0, "other_action": 0}
    rows: list[dict[str, Any]] = []
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows, stats
    for line in text.splitlines():
        stats["lines"] += 1
        s = line.strip()
        if not s:
            continue
        if not s.startswith("{"):
            stats["non_json"] += 1
            continue
        try:
            item = json.loads(s)
        except json.JSONDecodeError:
            stats["non_json"] += 1
            continue
        if isinstance(item, dict):
            rows.append(item)
            stats["parsed"] += 1
        else:
            stats["non_json"] += 1
    return rows, stats


def _ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def classify(text: str) -> tuple[str, list[str], list[str], dict[str, int]]:
    """短语打分 → (主因, 命中类别序列, 命中标签, 分数表)。空文本判 unknown。"""
    scores = {cat: 0 for cat in (DEP, CRIT, TO, PRE)}
    labels: list[str] = []
    if not text:
        return UNKNOWN, [UNKNOWN], [], {UNKNOWN: 0}
    for cat, pat, weight, label in _COMPILED:
        if pat.search(text):
            scores[cat] += weight
            labels.append(f"{CATEGORY_LABELS[cat]}：{label}")
    ranked = sorted(
        (c for c in scores if scores[c] > 0),
        key=lambda c: (-scores[c], CATEGORY_PRIORITY.index(c)),
    )
    if not ranked:
        return UNKNOWN, [UNKNOWN], [], {UNKNOWN: len(text)}
    primary = ranked[0]
    return primary, ranked, labels, scores


def fail_events_for(events: Iterable[dict[str, Any]], task_id: str) -> list[dict[str, Any]]:
    """取该任务的 fail 事件（target 命中；缺 target 时退回 task 字段）。"""
    out = []
    for ev in events:
        if ev.get("action") not in FAIL_ACTIONS:
            continue
        target = ev.get("target") or ev.get("task") or ""
        if target == task_id:
            out.append(ev)
    return out


def collapse_runs(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一 actor、MERGE_WINDOW_SEC 内的重复 fail 事件合并成 1 次（留第一条）。"""
    ordered = sorted(events, key=lambda e: _ts(e.get("ts")) or datetime.min)
    kept: list[dict[str, Any]] = []
    for ev in ordered:
        ts = _ts(ev.get("ts"))
        if kept:
            prev = kept[-1]
            pts = _ts(prev.get("ts"))
            if (
                ts and pts
                and (ev.get("actor") or "") == (prev.get("actor") or "")
                and abs((ts - pts).total_seconds()) <= MERGE_WINDOW_SEC
            ):
                continue
        kept.append(ev)
    return kept


def extract_preconditions(note: str, limit: int = 3) -> list[str]:
    """从 note 里摘"重开前置"信号句（按中文句读切）。"""
    if not note:
        return []
    parts = [p.strip() for p in re.split(r"[；。\n]", note) if p and p.strip()]
    hits = [p for p in parts if any(m in p for m in PRECONDITION_MARKERS)]
    return hits[:limit]


@dataclass
class TaskReview:
    task_id: str
    title: str
    status: str
    priority: int | None
    fail_count: int
    fail_event_count: int
    last_fail_ts: str
    last_fail_actor: str
    note_queue: str
    note_journal: str
    primary: str
    category_labels: list[str]
    evidence: list[str]
    scores: dict[str, int]
    reopen: bool
    reopen_precondition: str
    stop: bool
    has_fail_event: bool
    closed_at: str = ""

    @property
    def primary_label(self) -> str:
        return CATEGORY_LABELS.get(self.primary, self.primary)


def review_task(item: dict[str, Any], events: list[dict[str, Any]]) -> TaskReview:
    tid = str(item.get("id"))
    raw = fail_events_for(events, tid)
    runs = collapse_runs(raw)
    note_queue = str(item.get("note") or "")
    note_journal = str(runs[-1].get("detail") or "") if runs else ""
    primary, ranked, evidence, scores = classify(f"{note_journal} {note_queue}".strip())

    reopen, base_precond = REOPEN_POLICY[primary]
    stop = len(runs) >= STOP_THRESHOLD
    if stop:
        reopen = False
        base_precond = f"AUTONOMY §4：同一任务累计 fail≥{STOP_THRESHOLD} 次停手，等人工"
    extra = extract_preconditions(note_queue or note_journal)
    precond = base_precond + ("" if not extra else "｜note 原文要求：" + "；".join(extra))

    return TaskReview(
        task_id=tid,
        title=str(item.get("title") or ""),
        status=str(item.get("status") or ""),
        priority=item.get("priority"),
        fail_count=len(runs),
        fail_event_count=len(raw),
        last_fail_ts=str((runs[-1].get("ts") if runs else "") or ""),
        last_fail_actor=str((runs[-1].get("actor") if runs else "") or ""),
        note_queue=note_queue,
        note_journal=note_journal,
        primary=primary,
        category_labels=[CATEGORY_LABELS[c] for c in ranked],
        evidence=evidence,
        scores=scores,
        reopen=reopen,
        reopen_precondition=precond,
        stop=stop,
        has_fail_event=bool(runs),
        closed_at=str(item.get("closed_at") or ""),
    )


def reburned(items: list[dict[str, Any]], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """有 fail 事件但终态 done 的任务：fail→done 间隔、是否有二次 claim。"""
    out = []
    by_id = {str(i.get("id")): i for i in items}
    ids: set[str] = set()
    for ev in events:
        if ev.get("action") in FAIL_ACTIONS:
            t = ev.get("target") or ev.get("task") or ""
            if t:
                ids.add(str(t))
    for tid in sorted(ids):
        item = by_id.get(tid)
        if not item or item.get("status") != "done":
            continue
        runs = collapse_runs(fail_events_for(events, tid))
        if not runs:
            continue
        fail_ts = _ts(runs[-1].get("ts"))
        done_ts = _ts(item.get("closed_at"))
        re_claims = [
            e for e in events
            if e.get("action") == "claim" and (e.get("target") or e.get("task")) == tid
            and (_ts(e.get("ts")) or datetime.min) > (fail_ts or datetime.min)
        ]
        latency = int((done_ts - fail_ts).total_seconds()) if done_ts and fail_ts else None
        out.append(
            {
                "task_id": tid,
                "fails": len(runs),
                "last_fail_ts": runs[-1].get("ts"),
                "last_fail_actor": runs[-1].get("actor"),
                "done_ts": item.get("closed_at"),
                "latency_sec": latency,
                "re_claim_after_fail": len(re_claims),
                "note": str(item.get("note") or ""),
                "primary": classify(
                    f"{runs[-1].get('detail') or ''} {item.get('note') or ''}".strip()
                )[0],
            }
        )
    return out


def build_report(queue_path: Path, journal_path: Path) -> dict[str, Any]:
    items = load_queue(queue_path)
    events, jstats = load_journal(journal_path)
    failed_items = [i for i in items if i.get("status") == "failed"]
    rows = [review_task(i, events) for i in failed_items]
    reb = reburned(items, events)
    fail_targets = {
        str(ev.get("target") or ev.get("task")) for ev in events
        if ev.get("action") in FAIL_ACTIONS and (ev.get("target") or ev.get("task"))
    }
    journal_span = [ev.get("ts") for ev in events if ev.get("ts")]
    by_cat: dict[str, int] = {}
    for r in rows:
        by_cat[r.primary_label] = by_cat.get(r.primary_label, 0) + 1
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "queue": str(queue_path),
            "queue_sha256_16": sha256_of(queue_path),
            "journal": str(journal_path),
            "journal_sha256_16": sha256_of(journal_path),
        },
        "journal_stats": {
            **jstats,
            "fail_events": sum(1 for ev in events if ev.get("action") in FAIL_ACTIONS),
            "fail_targets": len(fail_targets),
            "first_ts": min(journal_span) if journal_span else "",
            "last_ts": max(journal_span) if journal_span else "",
        },
        "queue_stats": {
            "tasks": len(items),
            "failed": len(failed_items),
            "done": sum(1 for i in items if i.get("status") == "done"),
            "pending": sum(1 for i in items if i.get("status") == "pending"),
        },
        "rows": [r.__dict__ | {"primary_label": r.primary_label} for r in rows],
        "reburned": reb,
        "summary": {
            "failed": len(rows),
            "by_category": by_cat,
            "reopenable": sum(1 for r in rows if r.reopen),
            "stop": sum(1 for r in rows if r.stop),
            "no_fail_event": [r.task_id for r in rows if not r.has_fail_event],
            "multicausal": [r.task_id for r in rows if len(r.category_labels) > 1],
            "reburned": len(reb),
        },
    }


def render_markdown(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    j = rep["journal_stats"]
    q = rep["queue_stats"]
    lines: list[str] = []
    add = lines.append

    add("# 失败任务复燃复盘：failed 逐条死因、可重开前置（q-762，只读）\n")
    add(f"> 生成 {rep['generated_at']}｜输入快照 `ops/queue.json` sha {rep['inputs']['queue_sha256_16']}"
        f"、`data/logs/journal.jsonl` sha {rep['inputs']['journal_sha256_16']}｜脚本 `scripts/failed_task_review.py`\n")
    add("## 一、结论（先看这段）\n")
    add(f"- 队列 {q['tasks']} 条里 `failed` **{s['failed']} 条**（任务标题写的「3 条」是 backlog b-626 立题时点，"
        f"此后 q-053/q-693 才 fail；口径按本次只读快照，5 条全覆盖）。")
    add(f"- 死因分布：{('、'.join(f'{k} {v} 条' for k, v in s['by_category'].items()))}。")
    add(f"- 规则判定**可重开 {s['reopenable']}/{s['failed']}**，命中 STOP（fail≥3）**{s['stop']} 条**"
        "（AUTONOMY §4 的连续失败阈值，目前无人触发）。")
    add(f"- **已复燃 {s['reburned']} 条**：fail 之后又被做成了 done（q-089/q-268/q-430），"
        "说明 fail 不是终态、但也没有一条走「改验收再重开」的正规路径——见 §四。")
    if s["no_fail_event"]:
        add(f"- 覆盖缺口：{('、'.join(s['no_fail_event']))} 在 journal 里**没有 fail 事件**"
            f"（journal 起点 {j['first_ts']}，该任务更早收口），死因只能靠 queue note 文本判。")
    add(f"- 解析口径：journal {j['lines']} 行里 {j['parsed']} 行是 JSON、{j['non_json']} 行是历史非 JSON"
        f"（早期 `EVT=...` 纯文本 + 撕裂残片），已跳过并计数，不当脏数据。\n")

    add("## 二、逐条死因（原文 + 分类 + 重开前置）\n")
    for r in rep["rows"]:
        add(f"### {r['task_id']}｜{r['primary_label']}｜"
            f"{'可重开' if r['reopen'] else '不可重开'}{'（STOP）' if r['stop'] else ''}\n")
        add(f"- 任务：{r['title']}")
        add(f"- 终态：`{r['status']}`，收口 {r['closed_at'] or '—'}，priority {r['priority']}；"
            f"fail 次数 {r['fail_count']}（原始事件 {r['fail_event_count']} 条）")
        if r["has_fail_event"]:
            add(f"- 最后一条 fail 事件：{r['last_fail_ts']} by `{r['last_fail_actor']}`")
        else:
            add("- 最后一条 fail 事件：**无**（queue note 是唯一证据）")
        add(f"- 分类：主因 **{r['primary_label']}**；命中类别 {'、'.join(r['category_labels'])}；"
            f"打分 {r['scores']}")
        if r["evidence"]:
            add(f"- 关键词证据：{'；'.join(r['evidence'])}")
        add(f"- 可重开：**{'是' if r['reopen'] else '否'}**｜前置：{r['reopen_precondition']}")
        note = (r["note_queue"] or r["note_journal"]).replace("\n", " ")
        add(f"- fail note 原文（queue）：{note[:420]}{'…' if len(note) > 420 else ''}\n")

    add("## 三、同一任务累计 fail 计数（STOP 口径）\n")
    add("| 任务 | fail 次数 | 原始事件 | STOP | 说明 |")
    add("|---|---|---|---|---|")
    for r in rep["rows"]:
        add(f"| {r['task_id']} | {r['fail_count']} | {r['fail_event_count']} | "
            f"{'**STOP**' if r['stop'] else '—'} | "
            f"{'同一 actor 120 秒内重复留痕已合并' if r['fail_event_count'] > r['fail_count'] else '—'} |")
    add("")

    add("## 四、已复燃的 3 条（fail → done 的真实路径）\n")
    add("| 任务 | 死因（规则判定） | 最后 fail | done | fail→done | fail 后二次 claim |")
    add("|---|---|---|---|---|---|")
    for r in rep["reburned"]:
        cat = CATEGORY_LABELS.get(r["primary"], r["primary"])
        lat = r["latency_sec"]
        lat_s = f"{round(lat / 60)} 分" if isinstance(lat, int) else "—"
        add(f"| {r['task_id']} | {cat} | {r['last_fail_ts']} | {r['done_ts']} | {lat_s} | "
            f"{r['re_claim_after_fail']} 次 |")
    add("")
    add("复燃的三条各自说明了什么（读 note 得出，非规则推断）：\n")
    add("- **q-089**（依赖缺失·提权被拒）：同一任务号 6 分钟后二次 claim，5 分钟做完——"
        "外部条件（用户授权写 `D:\\Tools\\wechat-bridge`）一到位就活了，**这是唯一一条按「解除条件后重开」走对的**。")
    add("- **q-268**（判据不成立·b-219 恒等式）：fail 后未换任务号继续做，15 分 59 秒后 done，"
        "但原判据按原样判 FAIL、改用替代恒等式收口——**本质是「换判据」，不是「修代码」**。")
    add("- **q-430**（被抢·同一件事被 q-471 领走）：fail 由 `m-main` 记（卡「请允许写入」60+ 分钟），"
        "约 33 分钟后并入 q-471 done——**这条是重复劳动后的合并，不是复燃**。\n")

    add("## 五、分类口径（可复核的单一真值）\n")
    add("短语级正则打分，每条规则命中记权重一次；主因取最高分，同分按 "
        + " > ".join(CATEGORY_LABELS[c] for c in CATEGORY_PRIORITY) + " 定序；多类命中记并发因。"
        "规则表在 `scripts/failed_task_review.py` 的 `RULES`，改动必须同步 `tests/test_failed_task_review.py`。\n")
    add("| 类别 | 判定含义 | 重开策略 |")
    add("|---|---|---|")
    for cat in CATEGORY_PRIORITY:
        reopen, why = REOPEN_POLICY[cat]
        add(f"| {CATEGORY_LABELS[cat]} | {CATEGORY_MEANING[cat]} | "
            f"{'可重开' if reopen else '不可重开'}：{why} |")
    add("")

    add("## 六、给下一棒的建议动作（本脚本不执行）\n")
    add("1. **q-693 应当重开但必须先改验收**：它的死因是验收要求 `git status --porcelain` 为空，"
        "而 8 路并发下他人 orphan/运行态必然存在；b-575（只对 orphan/lane_wip 报警）、"
        "b-576（运行态账本 `git rm --cached` + ignore）已 done，新验收应为「本路声明文件之外的脏项归零」。")
    add("2. **q-456 不要原样重开**：『每条 ≤3 次』与『不改 target=2000』互斥（需 ≥667 条唯一提示，现 231 条），"
        "note 已给出 (a) 扩池到 667+ /(b) 采样改 pool_exhausted /(c) 旧 1935 条重复样本去留三条拆法，"
        "其中 (c) 属删/迁历史数据 → 请示区。")
    add("3. **q-053 等外部条件**：跟踪待办 q-679 仍 pending（通道恢复后验证 flush 真清零），"
        "wecom IP 未加白 + 无 bot_key 未解除前重开必再死；代码已交付，重开只需跑一条验证命令。")
    add("4. **q-014 可重开、但只差算力时段**：代码 + 9 单测已交付，缺 2000-5000 条真实教师样本；"
        "前置是「窗口外单开一段无训练时段」或「拆到多日凌晨」，属调度不属代码。")
    add("5. **q-075 已被 b-053→q-099 接手**：判据拆两行、3 轮窗口测；原任务不必重开，"
        "在 q-099 收口时把「41.5min/3 轮」的实测耗时写进排期依据。\n")

    add("## 七、复现\n")
    add("```")
    add(r".venv\Scripts\python.exe scripts/failed_task_review.py --json    # 机器可读")
    add(r".venv\Scripts\python.exe scripts/failed_task_review.py           # 重写本报告")
    add(r".venv\Scripts\python.exe -m pytest tests/test_failed_task_review.py -q")
    add("```")
    add("")
    add("只读声明：本脚本只读 `ops/queue.json` 与 `data/logs/journal.jsonl`，不改队列、不写 `data/`、"
        "不动 `strategy/`；报告由本脚本生成，人工复核段（§四解读、§六建议）不参与任何数字口径。")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="失败任务复燃复盘（只读）")
    ap.add_argument("--queue", default=str(DEFAULT_QUEUE))
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="markdown 输出路径（传空串则不写）")
    ap.add_argument("--json", action="store_true", help="只把结构化结果打到 stdout")
    args = ap.parse_args(argv)

    queue_path, journal_path = Path(args.queue), Path(args.journal)
    for p in (queue_path, journal_path):
        if not p.exists():
            print(f"ERR 输入缺失: {p}", file=sys.stderr)
            return 2
    try:
        rep = build_report(queue_path, journal_path)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"ERR 输入不合法: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0

    md = render_markdown(rep)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"WROTE {args.out}")
    print(
        f"failed={rep['summary']['failed']} reopenable={rep['summary']['reopenable']} "
        f"stop={rep['summary']['stop']} reburned={rep['summary']['reburned']} "
        f"by_category={rep['summary']['by_category']}"
    )
    return 0


if __name__ == "__main__":
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
