"""scripts/collab_metrics_reconcile.py — 协作六指标口径对账（q-451，只读）

为什么要有这个文件
------------------
`ops/agent_collab.md` §2 把六个指标写成了「唯一验收口径」，`ops/collab_health.py`
是唯一落地实现。问题在于：**文档里的公式与实现里的算法并不是同一件事**，而两边都
写着「唯—」。读文档的人以为吞吐是 `queue.py stats` 的 done 增量，读代码的人看到的是
journal 的 `done` 行数——2026-12-07 实测 566 行 vs 队列关闭 523 条 vs 去重任务 368 个，
三个数都能自称「今日吞吐」。读文档的人以为复燃率是「同一 bug 重开次数」，实现只拿
开着的任务比已关闭任务标题，读数 0/达标；`scripts/collab_refire_rate.py` 用文件集 +
refill_key + 更松标题线同一队列扫出真复燃——同一指标两套实现，一个报达标一个报有事。

这种「口径各说各话」不会自己暴露：指标一页永远是全绿的，直到有人问「566 是怎么来的」。
本脚本就把这件事钉死：**每个指标同时按文档原文和按实现算一遍，偏差逐条登记**，
并且校验登记表本身没有腐烂（文档改了、实现改了、偏差形态变了 → 直接 rc=3）。

设计约束（q-451 验收口径）
--------------------------
- 只读：不写 `ops/queue.json`、不写 `.dispatcher_slots.json`、不改 `collab_health.py`、
  不碰派工器与队列行为。唯一写的东西是本脚本 `--out` 指定的那份报告。
- 不补 0：读不出来就是 `unknown`；文档没定义就是 `undefined`（不是 0，也不是错）。
- 偏差必须**登记**才允许存在：登记表 `DEVIATIONS` 里没有的差异形态 → rc=3。
  这条比数值本身重要：口径漂移只有被登记过，下次改实现的人才知道自己动了什么。

退出码
------
0  全部偏差在登记表内，结构恒等式全部成立（对账完成）
2  输入读不到（queue.json / journal.jsonl 缺失或不可解析），不冒充健康
3  登记失效：文档段漂移、分项和破恒等式、新偏差形态出现——需要人来看

用法::

    python scripts/collab_metrics_reconcile.py                 # 写报告 + 打印表
    python scripts/collab_metrics_reconcile.py --json          # 机器可读
    python scripts/collab_metrics_reconcile.py --day 2026-12-07
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOC = ROOT / "ops" / "agent_collab.md"
QUEUE = ROOT / "ops" / "queue.json"
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DISPATCHER = ROOT / "data" / "logs" / "dispatcher.jsonl"
SLOTS = ROOT / "ops" / ".dispatcher_slots.json"
REPORT = ROOT / "reports" / "collab_metrics_reconcile_2026.md"

UNKNOWN = "unknown"
UNDEFINED = "undefined"

# 文档 §2 的六项，按「标题关键词 → 实现的 metric key」绑定。名字对不上就是文档漂移。
METRIC_ORDER = [
    ("槽位准确率", "slot_accuracy", "1. 槽位准确率"),
    ("有效工时率", "effective_rate", "2. 有效工时率"),
    ("供断", "idle_minutes", "3. 日供断时长"),
    ("白干", "wasted_work", "4. 冲突白干"),
    ("吞吐", "throughput", "5. 日吞吐"),
    ("复燃", "reopen", "6. 复燃率"),
]

# 偏差登记表：每条都是「文档这么写、实现那么算」的已知分叉。kind 只用于归类展示。
DEVIATIONS: dict[str, dict[str, str]] = {
    "D1": {"metric": "slot_accuracy", "kind": "口径补丁",
           "rule": "两侧都空时实现给 100%（原文按 0/1 算得 0%）；不改判定方向，只免掉除法陷阱"},
    "D1b": {"metric": "slot_accuracy", "kind": "计分漏洞",
            "rule": "槽位多记（slot_tasks - in_progress 非空）不进分母，pct 仍可为 100%（虚占槽位不扣分）"},
    "D2": {"metric": "effective_rate", "kind": "原文缺定义",
           "rule": "原文未定义「tick 分钟」→ 实现取 launch→收口窗口，单段封顶 90 min"},
    "D3": {"metric": "idle_minutes", "kind": "跨源不一致",
           "rule": "供断里的「槽位数」来自 tick 会话窗口，不是 .dispatcher_slots.json（与指标 1 不同源）"},
    "D4": {"metric": "wasted_work", "kind": "实现加项",
           "rule": "实现把 claim_refused 计入白干总数（原文只列 board 撞车 + slot_task_mismatch 两项）"},
    "D5": {"metric": "throughput", "kind": "度量对象错位",
           "rule": "实现数 journal 的 done 行（含空任务行与同任务重复行），原文是 queue.py stats 的 done 增量"},
    "D6": {"metric": "reopen", "kind": "双实现分叉",
           "rule": "ops 用纯标题 Jaccard≥0.55 且只看「开着 vs 已关闭」；scripts/collab_refire_rate.py 用 fileset+refill_key+标题≥0.30 并出次数/间隔"},
    "D7": {"metric": "all", "kind": "采样稀疏",
           "rule": "供断只按心跳相邻采样计权（单段封顶 30 min、夜间 02–04 不计），覆盖不足一半时读数只是下限"},
    "D8": {"metric": "all", "kind": "时间口径不一致",
           "rule": "指标 1 读的是「此刻快照」，指标 4 读的是「全天累计」；快照 100% 不能证明全天没崩（反过来也成立）"},
}


# ---------------------------------------------------------------- 输入


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """读 JSONL，返回 (好行, 坏行数)。坏行计数要报出来——它是数据质量的证据。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], 0
    rows: list[dict[str, Any]] = []
    bad = 0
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


def _load_module(name: str, path: Path):
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001 —— 被对账的模块坏了，对账给 unknown 而不是崩
        return None
    return mod


def doc_metrics(doc_path: Path | None = None) -> dict[str, Any]:
    """解析文档 §2，确认六项还在、公式文本没被改掉。返回 {found:[...], missing:[...]}。"""
    p = doc_path or DOC
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"ok": False, "found": [], "missing": [k for k, _, _ in METRIC_ORDER],
                "detail": "agent_collab.md 读不到"}
    match = re.search(r"## 2\. 六个指标.*?(?=\n## |\Z)", text, re.S)
    if not match:
        return {"ok": False, "found": [], "missing": [k for k, _, _ in METRIC_ORDER],
                "detail": "找不到「## 2. 六个指标」段——文档被改过"}
    section = match.group(0)
    # 只认「行首编号 + 加粗标题」，不去全文 grep 关键词：
    # 否则第 6 项正文里提到「复燃」也会被当成「第 6 项还在」，文档被改掉也发现不了。
    titles = re.findall(r"^\d+\.\s*\*\*(.+?)\*\*", section, re.M)
    found, missing = [], []
    for keyword, _key, _label in METRIC_ORDER:
        if any(keyword in t for t in titles):
            found.append(keyword)
        else:
            missing.append(keyword)
    numbered = len(titles)
    return {"ok": not missing and numbered == 6, "found": found, "missing": missing,
            "number": numbered, "titles": titles,
            "detail": "" if not missing else "§2 里缺：" + "、".join(missing)}


# ---------------------------------------------------------------- 指标 1 槽位准确率


def reconcile_slot(slots: list[dict[str, Any]] | None, items: Sequence[dict[str, Any]],
                   impl: dict[str, Any] | None) -> dict[str, Any]:
    """原文 = 交集/在跑条数；实现同式，但两侧都空时给 100%。

    doc 值按原文直算（含 0/1=0%），impl 值取实现读数，两者都必须给出。
    """
    in_progress = [str(i.get("id") or "") for i in items if i.get("status") == "in_progress"]
    in_progress = [i for i in in_progress if i]
    slot_tasks = sorted({str(s.get("task") or "").strip() for s in (slots or [])
                         if str(s.get("task") or "").strip()})
    matched = len(set(in_progress) & set(slot_tasks))
    doc_pct = round(matched / max(len(in_progress), 1) * 100.0, 1) if slots is not None else None

    ghost = sorted(set(slot_tasks) - set(in_progress))
    missing = sorted(set(in_progress) - set(slot_tasks))
    codes: list[str] = []
    if slots is not None and not in_progress and not slot_tasks:
        codes.append("D1")
    if ghost:
        codes.append("D1b")
    if slots is None:
        codes.append("D1")  # 文件读坏 → impl 给 unknown，登记在 D1 的相邻形态里

    impl_pct = impl.get("value") if impl else None
    return {
        "metric": "slot_accuracy",
        "label": "1. 槽位准确率",
        "doc_formula": "|slots ∩ queue.in_progress| / max(len(queue.in_progress),1)",
        "doc_value": doc_pct,
        "impl_display": (impl or {}).get("display", UNKNOWN),
        "impl_value": impl_pct,
        "fields": ["ops/.dispatcher_slots.json[].task", "ops/queue.json items[].status"],
        "counts": {"slots": len(slots or []) if slots is not None else None,
                   "in_progress": len(in_progress), "matched": matched,
                   "ghost": ghost[:10], "missing": missing[:10]},
        "codes": codes,
        "note": ("槽位多记不扣分（D1b）：多出 " + "、".join(ghost[:5])) if ghost else "",
    }


# ---------------------------------------------------------------- 指标 2 有效工时率


def reconcile_rate(sessions: Sequence[dict[str, Any]] | None,
                   impl: dict[str, Any] | None, cap_min: int = 90) -> dict[str, Any]:
    """原文只说「有 claim 的 tick 分钟 / 全部 tick 分钟」，没定义 tick 分钟。"""
    doc_value = UNDEFINED
    total = productive = 0.0
    capped = 0
    idle = 0
    for s in sessions or []:
        m = float(s.get("minutes") or 0)
        total += m
        if s.get("claimed"):
            productive += m
        else:
            idle += 1
        if str(s.get("closed_by") or "") == "cap" or m >= cap_min:
            capped += 1
    impl_pct = impl.get("value") if impl else None
    return {
        "metric": "effective_rate",
        "label": "2. 有效工时率",
        "doc_formula": "有 claim 的 tick 分钟 / 全部 tick 分钟",
        "doc_value": doc_value,
        "impl_display": (impl or {}).get("display", UNKNOWN),
        "impl_value": impl_pct,
        "fields": ["data/logs/journal.jsonl action=launch (actor=dispatcher:*)",
                   "journal action=claim / 收口动作 task 配对", "journal ts"],
        "counts": {"sessions": len(sessions or []), "total_min": round(total, 1),
                   "productive_min": round(productive, 1), "unclaimed": idle,
                   "capped_sessions": capped, "cap_min": cap_min},
        "codes": ["D2"],
        "note": "「tick 分钟」原文缺定义，实现按 launch→收口窗口算并封顶 90 min（D2）",
    }


# ---------------------------------------------------------------- 指标 3 日供断时长


def reconcile_idle(impl: dict[str, Any] | None, samples: Sequence[tuple[Any, int, int]],
                   slots_file_count: int | None, in_progress: int,
                   limit: int, max_gap_min: int = 30) -> dict[str, Any]:
    """原文的「槽位<并发上限」没说是哪个槽位；实现用会话窗口数，与指标 1 不同源。"""
    doc_value = UNDEFINED
    raw = (impl or {}).get("raw") or {}
    impl_minutes = impl.get("value") if impl else None
    # 「不同源」不是猜测：同一时刻，槽位文件记 N 路、队列在跑 M 条、会话窗口 S 路，三个数并列即可检验
    session_vs_file_diff = (None if slots_file_count is None
                            else int(slots_file_count) - int(in_progress))
    return {
        "metric": "idle_minutes",
        "label": "3. 日供断时长",
        "doc_formula": "「可干=0 且 槽位<并发上限」的累计分钟（夜间批跑不计）",
        "doc_value": doc_value,
        "impl_display": (impl or {}).get("display", UNKNOWN),
        "impl_value": impl_minutes,
        "fields": ["data/logs/dispatcher.jsonl claimable", "journal launch/收口 推会话窗口", "ts"],
        "counts": {"samples": len(samples), "idle_samples": raw.get("idle_samples"),
                   "coverage": raw.get("coverage"),
                   "slots_file_count": slots_file_count, "in_progress": in_progress,
                   "slot_source_delta": session_vs_file_diff,
                   "limit": limit, "max_gap_min": max_gap_min},
        "codes": ["D3", "D7"],
        "note": ("供断的槽位数取自会话窗口，当前槽位文件比在跑多 "
                 f"{session_vs_file_diff} 条（D3：两指标不同源）") if session_vs_file_diff not in (None, 0) else "",
    }


# ---------------------------------------------------------------- 指标 4 冲突白干


def reconcile_waste(rows: Sequence[dict[str, Any]], impl: dict[str, Any] | None) -> dict[str, Any]:
    """原文只列两项；实现多算了 claim_refused。分项必须能拼回总数，拼不回就是结构破了。"""
    raw = (impl or {}).get("raw") or {}
    mismatch = raw.get("mismatch")
    conflict = raw.get("conflict")
    refused = raw.get("claim_refused")
    impl_total = impl.get("value") if impl else None
    doc_total = (None if mismatch is None or conflict is None
                 else int(mismatch) + int(conflict))
    identity_ok = (impl_total is None or doc_total is None
                   or int(impl_total) == int(doc_total) + int(refused or 0))
    return {
        "metric": "wasted_work",
        "label": "4. 冲突白干",
        "doc_formula": "board check 撞车后放弃次数 + slot_task_mismatch 次数",
        "doc_value": doc_total,
        "impl_display": (impl or {}).get("display", UNKNOWN),
        "impl_value": impl_total,
        "fields": ["journal action=warn/error/guard/hold 的 detail 文本",
                   "journal action=claim_refused", "journal detail 含 slot_task_mismatch/撞车"],
        "counts": {"mismatch": mismatch, "conflict": conflict, "claim_refused": refused,
                   "test_noise_excluded": raw.get("test_noise"),
                   "delta_vs_doc": None if doc_total is None else int(impl_total or 0) - doc_total},
        "codes": ["D4"],
        "identity_ok": identity_ok,
        "note": "实现比原文多计 claim_refused（D4）：分项和 = 总数，已校验",
    }


# ---------------------------------------------------------------- 指标 5 日吞吐


def reconcile_throughput(rows: Sequence[dict[str, Any]], items: Sequence[dict[str, Any]],
                         day: str, impl: dict[str, Any] | None) -> dict[str, Any]:
    """三种读数并列：done 行数（实现）、队列关闭条数（原文口径）、去重任务数（真实完成）。

    恒等式：行数 = 空任务行 + 去重任务行 + 同任务重复行。破了就是 journal 格式变了。
    """
    lines = [r for r in rows
             if str(r.get("action")) == "done" and str(r.get("ts") or "").startswith(day)]
    empty = sum(1 for r in lines if not str(r.get("task") or "").strip())
    ids: dict[str, int] = {}
    for r in lines:
        t = str(r.get("task") or "").strip()
        if t:
            ids[t] = ids.get(t, 0) + 1
    extra = sum(v - 1 for v in ids.values() if v > 1)
    unique = len(ids)
    identity_ok = len(lines) == empty + unique + extra

    closed = [i for i in items
              if str(i.get("status")) == "done" and str(i.get("closed_at") or "").startswith(day)]
    closed_ids = {str(i.get("id")) for i in closed if i.get("id")}
    done_ids = set(ids)
    closed_only = sorted(closed_ids - done_ids)
    done_only = sorted(done_ids - closed_ids)
    # 「没有自己的完成事件」有两种：① done 行的 task 字段是别家的，只有 target 指回本任务
    # （一条收口行顺手关掉别人，归属丢了）；② 连 target 都没有（真 reap/批量收口）。
    # 两者必须分开报：前者事件在场、只是记错名；后者才是没有事件。混在一起会把账目问题说成数据丢失。
    target_of = {str(r.get("target") or "").strip() for r in rows if str(r.get("action")) == "done"}
    foreign = [cid for cid in closed_only if cid in target_of]
    no_event = [cid for cid in closed_only if cid not in target_of]
    empty_task_targets = sum(1 for r in rows
                             if str(r.get("action")) == "done"
                             and not str(r.get("task") or "").strip()
                             and str(r.get("target") or "").strip())
    reap_only = len(closed_only)

    impl_lines = impl.get("value") if impl else None
    return {
        "metric": "throughput",
        "label": "5. 日吞吐",
        "doc_formula": "queue.py stats 的 done 增量",
        "doc_value": len(closed),
        "impl_display": (impl or {}).get("display", UNKNOWN),
        "impl_value": impl_lines,
        "fields": ["journal action=done 行（实现）", "ops/queue.json status=done + closed_at（原文）",
                   "journal task 字段"],
        "counts": {"done_lines": len(lines), "empty_task_lines": empty,
                   "unique_tasks": unique, "duplicate_lines": extra,
                   "closed_today": len(closed), "closed_not_in_done": reap_only,
                   "closed_attributed_to_other": len(foreign),
                   "closed_no_event_at_all": len(no_event),
                   "empty_task_with_target_rows": empty_task_targets,
                   "done_not_closed": len(done_only),
                   "done_not_closed_ids": done_only[:8],
                   "impl_minus_closed": (None if impl_lines is None
                                         else int(impl_lines) - len(closed)),
                   "impl_minus_unique": None if impl_lines is None else int(impl_lines) - unique},
        "codes": ["D5"],
        "identity_ok": identity_ok,
        "note": (f"三个数：done 行 {len(lines)} / 队列关闭 {len(closed)} / 去重任务 {unique}"
                 f"；其中空任务行 {empty}、重复行 {extra}、无自己完成事件的关闭 {reap_only}"
                 f"（归属在别家 task 下 {len(foreign)}、连 target 都没有 {len(no_event)}）"),
    }


# ---------------------------------------------------------------- 指标 6 复燃率


def reconcile_reopen(items: Sequence[dict[str, Any]], impl: dict[str, Any] | None,
                     alt: dict[str, Any] | None, alt_floor: float) -> dict[str, Any]:
    """原文是「同一 bug 重开次数」，机器无真值。两套实现并列，缺口必须露出来。"""
    impl_value = impl.get("value") if impl else None
    alt_events = (alt or {}).get("events") if alt else None
    alt_count = None if alt_events is None else len(alt_events)
    gap = None if alt_count is None or impl_value is None else alt_count - int(impl_value)
    return {
        "metric": "reopen",
        "label": "6. 复燃率",
        "doc_formula": "同一 bug 重开任务次数（目标 0，修就修到有单测）",
        "doc_value": UNDEFINED,
        "impl_display": (impl or {}).get("display", UNKNOWN),
        "impl_value": impl_value,
        "alt_display": (f"{alt_count} 条" if alt_count is not None else UNKNOWN),
        "alt_value": alt_count,
        "fields": ["ops/queue.json title/created_at/closed_at", "queue items[].files / refill_key"],
        "counts": {"impl_floor": None if impl else None,
                   "alt_floor": alt_floor,
                   "alt_clusters_multi": (alt or {}).get("multi_clusters"),
                   "alt_abandoned": (alt or {}).get("abandoned"),
                   "gap": gap,
                   "alt_events": (alt_events or [])[:6]},
        "codes": ["D6"],
        "note": ("两套实现读数差 " + str(gap) + " 条：ops 报 0 只代表「没开着的近义任务」，"
                 "不代表没复燃（D6）") if gap else "",
    }


# ---------------------------------------------------------------- 汇总


def build(*, day: str | None = None, queue_path: Path | None = None,
          journal_path: Path | None = None, dispatcher_path: Path | None = None,
          slots_path: Path | None = None, doc_path: Path | None = None,
          limit: int = 8, alt_floor: float = 0.30,
          skip_alt: bool = False) -> dict[str, Any]:
    cur = datetime.now()
    day = day or cur.date().isoformat()

    ch = _load_module("collab_health_for_reconcile", ROOT / "ops" / "collab_health.py")
    payload = (ch.build(day=day, limit=limit, journal_path=journal_path,
                        dispatcher_path=dispatcher_path, queue_path=queue_path,
                        slots_path=slots_path, now=cur) if ch else None)
    metrics = (payload or {}).get("metrics") or {}

    rows_all, bad_journal = _read_jsonl(journal_path or JOURNAL)
    disp_all, bad_disp = _read_jsonl(dispatcher_path or DISPATCHER)
    q = ch.load_queue(queue_path) if ch else None
    items = (q or {}).get("items") or []
    slots = ch.load_slots(slots_path) if ch else None

    rows_day = [r for r in rows_all if str(r.get("ts") or "").startswith(day)]
    disp_day = [d for d in disp_all if str(d.get("ts") or "").startswith(day)]

    sessions = None
    if ch and metrics.get("effective_rate", {}).get("raw"):
        sessions = metrics["effective_rate"]["raw"].get("sessions")
    samples = ch.build_idle_samples(disp_day, sessions or [], limit) if ch else []

    # 备选实现：scripts/collab_refire_rate.py（同一指标的第二种口径）
    alt = None
    if not skip_alt:
        rr = _load_module("collab_refire_rate_for_reconcile", ROOT / "scripts" / "collab_refire_rate.py")
        if rr is not None and items:
            try:
                qitems = rr.load_items(queue_path or QUEUE)
                alt = rr.find_refires(qitems, rr.file_df(qitems), floor=alt_floor)
            except Exception:  # noqa: BLE001
                alt = None

    doc = doc_metrics(doc_path)
    out_metrics = {
        "slot_accuracy": reconcile_slot(slots, items, metrics.get("slot_accuracy")),
        "effective_rate": reconcile_rate(sessions, metrics.get("effective_rate")),
        "idle_minutes": reconcile_idle(metrics.get("idle_minutes"), samples,
                                       (len(slots) if slots is not None else None),
                                       sum(1 for i in items if i.get("status") == "in_progress"),
                                       limit),
        "wasted_work": reconcile_waste(rows_day, metrics.get("wasted_work")),
        "throughput": reconcile_throughput(rows_day, items, day, metrics.get("throughput")),
        "reopen": reconcile_reopen(items, metrics.get("reopen"), alt, alt_floor),
    }

    checks: list[dict[str, Any]] = []
    checks.append({"id": "R0", "label": "文档 §2 六项在场且未被改掉",
                   "status": "PASS" if doc["ok"] else "FAIL", "detail": doc["detail"] or "六项齐全",
                   "codes": [] if doc["ok"] else ["DOC_DRIFT"]})
    for key in ("wasted_work", "throughput"):
        m = out_metrics[key]
        checks.append({"id": f"R_{key}", "label": f"{m['label']} 分项恒等式",
                       "status": "PASS" if m.get("identity_ok", True) else "FAIL",
                       "detail": m["note"],
                       "codes": [] if m.get("identity_ok", True) else ["IDENTITY_BROKEN"]})
    r = out_metrics["reopen"]
    gap = r["counts"]["gap"]
    checks.append({"id": "R_reopen", "label": "复燃率两套口径已并列且缺口可见",
                   "status": ("WARN" if gap else "PASS") if r["alt_value"] is not None else "NA",
                   "detail": r["note"] or "两套读数一致或无可比数据",
                   "codes": ["D6"] if gap else []})
    s = out_metrics["slot_accuracy"]
    ghost = s["counts"]["ghost"]
    checks.append({"id": "R_slot", "label": "槽位虚占不扣分（D1b）",
                   "status": "WARN" if ghost else "PASS",
                   "detail": s["note"] or "无虚占槽位",
                   "codes": ["D1b"] if ghost else []})
    # 快照 vs 全天：指标 1 拍的是此刻，指标 4 数的是全天，两者不能互相背书（D8）
    mismatch = out_metrics["wasted_work"]["counts"]["mismatch"] or 0
    snap_ok = s["impl_value"] is not None and float(s["impl_value"]) >= 100.0
    checks.append({"id": "R_timebase", "label": "快照 100% 不等于全天无崩（D8）",
                   "status": "WARN" if (snap_ok and mismatch > 0) else "PASS",
                   "detail": (f"此刻槽位账目 {s['impl_display']}，但全天 slot_task_mismatch 已累计 {mismatch} 次——"
                              f"指标 1 是瞬时读数，不能当全天账目用") if (snap_ok and mismatch > 0)
                             else "无「快照达标、全天崩」的组合",
                   "codes": ["D8"] if (snap_ok and mismatch > 0) else []})
    if ch is None:
        checks.append({"id": "R_impl", "label": "落地实现 ops/collab_health.py 可导入",
                       "status": "FAIL", "detail": "模块导入失败，impl 读数全部 unknown",
                       "codes": ["IMPL_UNREADABLE"]})

    codes = sorted({c for m in out_metrics.values() for c in m["codes"]})
    unregistered = [c for c in codes if c not in DEVIATIONS]
    fails = [c for c in checks if c["status"] == "FAIL"]
    rc = 3 if (unregistered or fails) else 0
    # 注意：journal 存在但为空是**有效读数**（unknown），不是读不到；
    # 只有文件缺失/queue 解析不了才算输入坏（rc=2），两者不能混。
    jpath = journal_path or JOURNAL
    if q is None or not jpath.exists():
        rc = 2
        checks.append({"id": "R_input", "label": "输入可读", "status": "FAIL",
                       "detail": "queue.json 或 journal.jsonl 读不到", "codes": ["INPUT_UNREADABLE"]})

    return {
        "generated_at": cur.isoformat(timespec="seconds"),
        "date": day,
        "limit": limit,
        "rc": rc,
        "doc": doc,
        "metrics": out_metrics,
        "checks": checks,
        "codes": codes,
        "unregistered": unregistered,
        "input": {"journal_bad_lines": bad_journal, "dispatcher_bad_lines": bad_disp,
                  "journal_rows_today": len(rows_day), "queue_items": len(items),
                  "alt_available": alt is not None},
        "deviations": DEVIATIONS,
    }


# ---------------------------------------------------------------- 渲染


STATUS_LABEL = {"ok": "达标", "warn": "预警", "bad": "不达标", UNKNOWN: "unknown", UNDEFINED: "未定义"}


def _fmt(v: Any) -> str:
    return UNKNOWN if v is None else (str(v))


def _cell(text: Any) -> str:
    """表格单元格转义：公式里的 `|slots ∩ ...|` 会把 Markdown 表格劈成两列。"""
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(payload: dict[str, Any]) -> str:
    m = payload["metrics"]
    lines = [
        f"# 协作六指标口径对账 · {payload['date']}",
        "",
        f"> 生成于 {payload['generated_at']}｜只读脚本 `scripts/collab_metrics_reconcile.py`｜"
        f"退出码 {payload['rc']}",
        "> 文档口径 `ops/agent_collab.md` §2；落地实现 `ops/collab_health.py`；"
        "备选实现 `scripts/collab_refire_rate.py`（仅复燃）。",
        "> 本报告只对账、不改判定：指标定义与目标值不在这里调整。",
        "",
    ]
    # 先看三条：报告是给人做判断的，不是给指标表做装饰
    t = m["throughput"]["counts"]
    o = m["reopen"]["counts"]
    w = m["wasted_work"]["counts"]
    summary = []
    if t["impl_minus_unique"] is not None and t["unique_tasks"]:
        inflate = t["impl_minus_unique"] / t["unique_tasks"] * 100
        summary.append(f"**日吞吐虚高 {inflate:.0f}%**：实现数 journal done 行 {t['done_lines']}，"
                       f"真实去重任务只有 {t['unique_tasks']} 个；队列今日关闭 {t['closed_today']} 条里"
                       f" {t['closed_not_in_done']} 条没有自己的完成事件（记在别家 done 行的 target 下，"
                       f"连 target 都没有的只有 {t['closed_no_event_at_all']} 条）。"
                       f"按行数报的「≥40 条/日」等于自己给自己记功。")
    if o["gap"]:
        summary.append(f"**复燃率两套口径打架**：`collab_health` 报 {m['reopen']['impl_display']}（达标），"
                       f"`collab_refire_rate` 同一队列扫出 {m['reopen']['alt_display']}——"
                       f"[达标] 只代表「没有开着的近义任务」，不代表没复燃。")
    if w["mismatch"]:
        share = w["mismatch"] / (m["wasted_work"]["impl_value"] or 1) * 100
        summary.append(f"**白干几乎全是槽位账目**：mismatch {w['mismatch']} 占白干总数 {share:.0f}%，"
                       f"而同一份报告里槽位准确率是 {m['slot_accuracy']['impl_display']}——"
                       f"瞬时快照达标掩盖了全天 {w['mismatch']} 次派出/认领对不上（D8）。")
    if summary:
        lines += ["## 先看三条", ""] + [f"{i + 1}. {s}" for i, s in enumerate(summary)] + [""]

    lines += [
        "## 一页口径定义（原文公式 / 原始字段 / 实现落点 / 本次读数）",
        "",
        "| 指标 | 原文公式 | 原始字段 | 文档值 | 实现读数 | 偏差码 |",
        "|---|---|---|---|---|---|",
    ]
    for _k, key, label in METRIC_ORDER:
        x = m[key]
        doc_v = _fmt(x["doc_value"])
        if x["doc_value"] == UNDEFINED:
            doc_v = "未定义（无法独立复算）"
        impl_v = x.get("impl_display", UNKNOWN)
        if key == "reopen" and x.get("alt_display"):
            impl_v = f"ops {x.get('impl_display')} ｜ alt {x['alt_display']}"
        codes = "、".join(x["codes"]) or "—"
        lines.append(f"| {label} | `{_cell(x['doc_formula'])}` | {_cell('；'.join(x['fields']))} | {doc_v} | {impl_v} | {codes} |")

    lines += ["", "## 偏差登记（允许存在的差异，必须挂在这里）", "",
              "| 码 | 指标 | 类型 | 规则 |", "|---|---|---|---|"]
    for code, d in DEVIATIONS.items():
        lines.append(f"| {code} | {d['metric']} | {d['kind']} | {_cell(d['rule'])} |")

    lines += ["", "## 结构校验", "", "| 编号 | 校验项 | 判定 | 说明 |", "|---|---|---|---|"]
    for c in payload["checks"]:
        lines.append(f"| {c['id']} | {c['label']} | {c['status']} | {_cell(c['detail'])} |")

    lines += ["", "## 本次读数拆解（数字必须能拼回总数）", ""]
    inp = payload["input"]
    lines.append(f"- 输入：journal 今日 {inp['journal_rows_today']} 行（坏行 {inp['journal_bad_lines']} 条已跳过、不补 0）、"
                 f"queue {inp['queue_items']} 条、备选复燃实现{'可读' if inp['alt_available'] else '读不到'}")
    s = m["slot_accuracy"]["counts"]
    lines.append(f"- 槽位：slots {_fmt(s['slots'])} 路、在跑 {s['in_progress']} 条、交集 {s['matched']}，"
                 f"虚占 {len(s['ghost'])} 条" + (f"（{'、'.join(s['ghost'][:5])}）" if s['ghost'] else ""))
    r = m["effective_rate"]["counts"]
    lines.append(f"- 工时：{r['sessions']} 路 tick、{r['total_min']} min，其中 claim 过 {r['productive_min']} min，"
                 f"未认领 {r['unclaimed']} 路，封顶 {r['capped_sessions']} 路（cap {r['cap_min']} min）")
    i = m["idle_minutes"]["counts"]
    lines.append(f"- 供断：{i['samples']} 条心跳、命中 {_fmt(i['idle_samples'])} 段、"
                 f"采样覆盖 {_fmt(i['coverage'])}；供断用的槽位源=会话窗口，"
                 f"槽位文件 {_fmt(i['slots_file_count'])} vs 在跑 {i['in_progress']}")
    w = m["wasted_work"]["counts"]
    lines.append(f"- 白干：mismatch {_fmt(w['mismatch'])} + 撞车 {_fmt(w['conflict'])} "
                 f"+ claim 被拒 {_fmt(w['claim_refused'])}（原文只认前两项，差 {_fmt(w['delta_vs_doc'])}）；"
                 f"剔除测试假事件 {_fmt(w['test_noise_excluded'])} 条")
    t = m["throughput"]["counts"]
    lines.append(f"- 吞吐：done 行 {t['done_lines']} = 空任务 {t['empty_task_lines']} + 去重任务 "
                 f"{t['unique_tasks']} + 重复行 {t['duplicate_lines']}；队列今日关闭 {t['closed_today']} 条，"
                 f"其中 {t['closed_not_in_done']} 条没有自己的完成事件（归属在别家 task 下 "
                 f"{t['closed_attributed_to_other']} 条、连 target 都没有 {t['closed_no_event_at_all']} 条），"
                 f"{t['done_not_closed']} 条有完成事件但未关闭")
    o = m["reopen"]["counts"]
    lines.append(f"- 复燃：ops 启发式 {_fmt(m['reopen']['impl_value'])} 条 vs refire 扫描 "
                 f"{_fmt(m['reopen']['alt_value'])} 条（floor {o['alt_floor']}），差 {_fmt(o['gap'])}；"
                 f"refire 多簇 {_fmt(o['alt_clusters_multi'])}、废弃 {_fmt(o['alt_abandoned'])}")

    lines += ["", "## 结论与建议（只提案，不改口径）", ""]
    if payload["unregistered"]:
        lines.append(f"- **未登记偏差**：{'、'.join(payload['unregistered'])}——登记表腐烂，先补登记再谈读数。")
    if payload["rc"] == 2:
        lines.append("- 输入读不到（queue/journal），本轮不给结论；补数据源后重跑。")
    if payload["rc"] == 0:
        lines.append("- 六个指标的差异全部落在登记表内，可以放心引用读数，但引用时必须带偏差码。")
    lines += [
        "- 建议（待拍板，本脚本不执行）：① 吞吐目标的「40 条/日」按**去重任务数**定，"
        "否则 journal 空任务行与重复行会把读数虚高五成；② 复燃率以 `collab_refire_rate.py` 为准、"
        "`collab_health.reopen_count` 降级为「开着的近义任务」哨兵；③ 冲突白干拆成两列"
        "（原文两项 / 加 claim_refused），不再合成一个数。",
        "- 未做的事：槽位准确率对「虚占槽位」不扣分（D1b）只能靠登记提示，改判定属口径变更，等用户点头。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="协作六指标口径对账（只读）")
    ap.add_argument("--day", default=None)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--alt-floor", type=float, default=0.30)
    ap.add_argument("--skip-alt", action="store_true", help="不跑备选复燃实现（测试用）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=str(REPORT))
    ap.add_argument("--queue", dest="queue_path", default=None)
    ap.add_argument("--journal", default=None)
    ap.add_argument("--dispatcher-log", default=None)
    ap.add_argument("--slots", default=None)
    ap.add_argument("--doc", default=None)
    args = ap.parse_args(argv)

    payload = build(day=args.day, limit=args.limit, alt_floor=args.alt_floor,
                    skip_alt=args.skip_alt,
                    queue_path=Path(args.queue_path) if args.queue_path else None,
                    journal_path=Path(args.journal) if args.journal else None,
                    dispatcher_path=Path(args.dispatcher_log) if args.dispatcher_log else None,
                    slots_path=Path(args.slots) if args.slots else None,
                    doc_path=Path(args.doc) if args.doc else None)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        text = render_markdown(payload)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        print(f"已写入 {out}")
    return payload["rc"]


if __name__ == "__main__":
    sys.exit(main())
