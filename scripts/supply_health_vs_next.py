"""q-784 供给口径对账：plan.py health 的 claimable 与 queue.py next 到底给谁。

为什么要有这个探针：health 与 next 名义上同源，实际是两份过滤器——
health 走 ``plan.claimable_view``（busy 只比字面相等、不读槽位预留）；
next 走 ``queue.pick``（``_overlaps`` 认目录前缀、跳过别的存活 pid 预留的号）。
两边每各写一份判据，就会出现「health 说可发 N，派工器一条也发不出」的假供给。
本脚本逐条列出 health 说可发、next 却不给的条目，并指到具体那道闸：
``ghost``（对象已不存在）/ ``not_before`` / ``defer_until`` / ``files`` / ``slots``（预留）/ ``duplicate``。

只读：不写队列、不认领、不占槽位、不留痕。rc=0 两口径一致；rc=1 有差且逐条归因；
rc=2 读数解析失败（health 文本 / next 文本 / queue.json 任一读不出来）。

用法：
    python scripts/supply_health_vs_next.py
    python scripts/supply_health_vs_next.py --json
    python scripts/supply_health_vs_next.py --at 2026-12-08T04:30:00 --by tick:probe
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = ROOT / "ops" / "plan.py"
QUEUE_PATH = ROOT / "ops" / "queue.py"

_HEALTH_READY = re.compile(r"可立即发放\s+(\d+)\s*/\s*(\d+)")
_HEALTH_VERDICT = re.compile(
    r"VERDICT\s+(?P<verdict>[A-Z]+)\s*｜\s*claimable\s+(?P<claimable>\d+)"
    r"\s*｜\s*refillable\s+(?P<refillable>\d+)"
)
_TASK_ID = re.compile(r"q-\d+")


class ParseError(ValueError):
    """读数解析失败：宁可 rc=2，也不许猜一个数出来。"""


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ParseError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_ops() -> tuple[Any, Any]:
    """按路径加载 plan.py / queue.py（不能 import queue：会遮蔽标准库）。"""
    plan = _load_module("aqs_plan_for_supply_probe", PLAN_PATH)
    return plan, plan._queue()


def parse_health_text(text: str) -> dict[str, Any]:
    """从 ``plan.py health`` 的文本里读口径数；两行缺一行就算解析失败。"""
    ready = _HEALTH_READY.search(text)
    verdict = _HEALTH_VERDICT.search(text)
    if not ready or not verdict:
        raise ParseError("health 文本缺「可立即发放 N/M」或「VERDICT …｜claimable …」行")
    return {
        "ready": int(ready.group(1)),
        "floor": int(ready.group(2)),
        "verdict": verdict.group("verdict"),
        "claimable": int(verdict.group("claimable")),
        "refillable": int(verdict.group("refillable")),
    }


def parse_next_text(text: str) -> str | None:
    """读 ``queue.py next --dry-run`` 的第一行：任务号或 EMPTY（返回 None）。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ParseError("next 输出为空，无法判断「实际可发」")
    head = lines[0]
    if head == "EMPTY":
        return None
    if not _TASK_ID.fullmatch(head):
        raise ParseError(f"next 首行不是任务号/EMPTY：{head[:60]!r}")
    return head


def _dedupe(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str]]:
    """同 id 多条只留第一条（与 dispatcher / claimable_view 同口径）；返回重复的 id。"""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    dups: set[str] = set()
    for item in items:
        tid = str(item.get("id") or "")
        if tid and tid in seen:
            dups.add(tid)
            continue
        seen.add(tid)
        kept.append(item)
    return kept, dups


def gate_rows(
    items: list[dict[str, Any]],
    *,
    at: str,
    by: str = "",
    busy: set[str] | None = None,
    reserved: dict[str, int] | None = None,
    gone: Any = None,
    real_files: Any = None,
    overlaps: Any = None,
    not_yet: Any = None,
) -> list[dict[str, Any]]:
    """逐条判「queue.pick 会不会把这条发出去」，并给出卡住的闸。

    ``next_ok=True`` 只代表通过全部闸门，不代表会被本次 next 发出——
    同批多条通过时，只有 (priority, created_at) 最小的那条会被 ``next`` 发出。
    """
    busy = set() if busy is None else set(busy)
    reserved = reserved or {}
    gone = gone or (lambda _item: False)
    real_files = real_files or (lambda files: [str(f).strip() for f in (files or []) if str(f).strip()])
    overlaps = overlaps or (lambda mine, theirs: mine == theirs)
    not_yet = not_yet or (lambda _item: None)

    pending, dups = _dedupe([i for i in items if str(i.get("status") or "") == "pending"])

    rows: list[dict[str, Any]] = []
    for item in pending:
        tid = str(item.get("id") or "")
        row: dict[str, Any] = {
            "id": tid,
            "title": str(item.get("title") or ""),
            "priority": item.get("priority", 9),
            "created_at": str(item.get("created_at") or ""),
            "next_ok": False,
            "reason": "",
        }
        if tid in dups:
            row["reason"] = "duplicate:同 id 多条（两边都只算一条）"
            rows.append(row)
            continue
        if gone(item):
            row["reason"] = "ghost:对象已不存在（登记文件全缺）"
            rows.append(row)
            continue
        pid = reserved.get(tid) or 0
        if pid:
            row["reason"] = f"slots:已被存活 pid {pid} 预留（next --by 会跳过）"
            rows.append(row)
            continue
        field = not_yet(item)
        if field:
            value = item.get(field)
            row["reason"] = f"{field}:未到点（{value}）"
            rows.append(row)
            continue
        files = real_files(item.get("files"))
        hits = sorted({f for f in files if any(overlaps(f, b) for b in busy)})
        if hits:
            row["reason"] = f"files:与在跑任务相交（{hits[0]}）"
            row["files"] = hits
            rows.append(row)
            continue
        row["next_ok"] = True
        row["reason"] = "eligible"
        rows.append(row)
    return rows


def pick_order(rows: list[dict[str, Any]]) -> list[str]:
    """``queue.pick`` 的排序口径：priority 小的先，同 priority 按 created_at。"""
    eligible = [r for r in rows if r["next_ok"]]
    eligible.sort(key=lambda r: (r.get("priority", 9), r.get("created_at", "")))
    return [r["id"] for r in eligible]


def _health_tag(reason: str) -> str:
    """把 claimable_view 的 reasons 文本压成短标签（对账表用）。"""
    if "对象已不存在" in reason:
        return "ghost"
    if "未到点" in reason:
        return "schedule"
    if "files" in reason:
        return "files"
    return "other"


def reconcile(
    health_ids: list[str],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """把两边逐条并排：health 认不认、next 发不发、差异行怎么归因。

    只做集合对账，不判优先级排队——同批通过而没被发出的条目是队列顺序，
    不是口径差，单独列 ``queued`` 不算差异。
    """
    for row in rows:  # 原地打标：调用方拿到的 payload["rows"] 也要带 health 列
        row["health"] = row["id"] in health_ids
    left = [r for r in rows if r["health"] and not r["next_ok"]]
    right = [r for r in rows if r["next_ok"] and not r["health"]]
    queued = [r for r in rows if r["health"] and r["next_ok"]]
    row_ids = {r["id"] for r in rows}
    missing = [tid for tid in health_ids if tid not in row_ids]
    return {
        "left": left,
        "right": right,
        "queued": queued,
        "missing": missing,
    }


def run_cli(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def assemble(health_ids: list[str], rows: list[dict[str, Any]], *, by: str, at: str,
             health_reasons: dict[str, str] | None = None,
             queue_total: int | None = None) -> dict[str, Any]:
    """把两边并成一份对账 payload（collect 与单测共用同一条装配路径）。"""
    health_reasons = health_reasons or {}
    rec = reconcile(health_ids, rows)
    for row in rec["right"]:
        row["health_reason"] = health_reasons.get(row["id"], "")
    return {
        "at": at,
        "by": by,
        "health_ids": list(health_ids),
        "health_reasons": health_reasons,
        "order": pick_order(rows),
        "rows": rows,
        "left": rec["left"],
        "right": rec["right"],
        "queued": rec["queued"],
        "missing": rec["missing"],
        "queue_total": len(rows) if queue_total is None else int(queue_total),
    }


def collect(by: str, at: str | None = None) -> dict[str, Any]:
    """读现状并算出对账行（纯读，不写队列）。"""
    plan, q = load_ops()
    stamp = at or datetime.now().isoformat(timespec="seconds")
    data = q.load()
    items = data.get("items") or []
    cv = plan.claimable_view(items, stamp)
    health_ids = [str(i.get("id")) for i in cv["claimable"] if i.get("id")]
    health_reasons = {str(r.get("id")): str(r.get("reason") or "") for r in cv["reasons"]}
    reserved = {
        str(i.get("id")): q.reserved_by_pid(str(i.get("id")), by)
        for i in items
        if i.get("status") == "pending" and q.reserved_by_pid(str(i.get("id")), by)
    }
    rows = gate_rows(
        items,
        at=stamp,
        by=by,
        busy=q.running_files(data),
        reserved=reserved,
        gone=q.object_still_gone,
        real_files=q._real_files,
        overlaps=q._overlaps,
        not_yet=lambda item: q.not_yet(item, stamp),
    )
    return assemble(health_ids, rows, by=by, at=stamp, health_reasons=health_reasons,
                    queue_total=len(items))


def judge(health: dict[str, Any] | None, next_id: str | None, payload: dict[str, Any]) -> tuple[int, list[str]]:
    """0 一致 / 1 有差且已归因 / 2 读数解析失败。"""
    if health is None:
        return 2, ["读数解析失败：拿不到 health 口径数"]
    notes: list[str] = []
    left = payload["left"]
    right = payload["right"]
    order = payload["order"]
    if left:
        notes.append(f"health 说可发、next 不给：{len(left)} 条（已逐条归因）")
    if right:
        unattr = [r["id"] for r in right if not r.get("health_reason")]
        notes.append(f"next 可发、health 不算：{len(right)} 条" +
                     (f"（未归因 {len(unattr)} 条：{'、'.join(unattr)}）" if unattr else "（已逐条归因）"))
    if payload["missing"]:
        notes.append(f"health 列表里有、队列里找不到的 id：{'、'.join(payload['missing'])}")
    if health["claimable"] != len(payload["health_ids"]):
        notes.append(
            f"health 文本 claimable={health['claimable']} 与视图复算 {len(payload['health_ids'])} 不一致"
            "（读数期间队列被别的路改过，或时钟跨秒）")
    if order:
        if next_id is None:
            notes.append(f"next 说 EMPTY，但本地判据有 {len(order)} 条可发（next 与 pick 不同源）")
        elif next_id != order[0]:
            notes.append(f"next 发出 {next_id}，本地判据的第一条是 {order[0]}（排序/预留口径差）")
    elif next_id is not None:
        notes.append(f"next 发出 {next_id}，但本地判据认为一条都过不了闸（ghost/预留口径差）")
    return (1 if notes else 0), notes


def _fmt_row(row: dict[str, Any]) -> str:
    mark_h = "✓" if row.get("health") else "·"
    mark_n = "✓" if row.get("next_ok") else "·"
    return f"  {row['id']:<8} health={mark_h} next={mark_n}  {row['reason']}"


def render(payload: dict[str, Any], health: dict[str, Any], next_id: str | None, rc: int,
           notes: list[str]) -> str:
    lines = [
        f"# 供给口径对账 at={payload['at']} by={payload['by']}",
        f"health(文本)：可立即发放 {health['ready']}/{health['floor']}｜VERDICT {health['verdict']}"
        f"｜claimable {health['claimable']}｜refillable {health['refillable']}",
        f"health(视图)：claimable {len(payload['health_ids'])} 条"
        f"｜{('、'.join(payload['health_ids']) if payload['health_ids'] else '无')}",
        f"next --dry-run：{next_id if next_id else 'EMPTY'}",
        f"队列 pending 总数 {sum(1 for r in payload['rows'])}，过闸 {len(payload['order'])} 条"
        f"（前三条 {('、'.join(payload['order'][:3]) if payload['order'] else '无')}）",
        "",
        "差一表（health 说 N=claimable / next 实际可发 M=过闸条数）：",
    ]
    if not payload["rows"]:
        lines.append("  （没有 pending 条目）")
    for row in payload["rows"]:
        lines.append(_fmt_row(row))
    lines.append("")
    lines.append(f"汇总：health {health['claimable']} / next 过闸 {len(payload['order'])}"
                 f"｜health-only {len(payload['left'])} 条（health 说可发、next 不给）"
                 f"｜next-only {len(payload['right'])} 条")
    if payload["queued"]:
        others = [r["id"] for r in payload["queued"] if r["id"] != (next_id or "")]
        lines.append(f"同批过闸但按优先级排队、本轮不会发出：{len(others)} 条"
                     + (f"（{'、'.join(others[:8])}{'…' if len(others) > 8 else ''}）" if others else ""))
    for note in notes:
        lines.append(f"差异｜{note}")
    lines.append(f"结论 rc={rc} " + ("两口径一致" if rc == 0 else "有差且已归因" if rc == 1 else "读数解析失败"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="plan.py health 与 queue.py next 供给口径对账（只读）")
    parser.add_argument("--by", default="tick:supply-probe",
                        help="模拟哪一路在问 next（影响槽位预留判定，默认 tick:supply-probe）")
    parser.add_argument("--at", default=None, help="对账时点（ISO，默认现在）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON（含 rc）")
    args = parser.parse_args(argv)

    health_rc, health_text = run_cli(["ops/plan.py", "health"])
    if health_rc == 2:
        print("FAIL｜health 自己报队列读不出来（rc=2），供给口径不可对账", file=sys.stderr)
        return 2
    try:
        health = parse_health_text(health_text)
    except ParseError as exc:
        print(f"FAIL｜{exc}", file=sys.stderr)
        print(health_text[:400], file=sys.stderr)
        return 2

    next_rc, next_text = run_cli(["ops/queue.py", "next", "--dry-run", "--by", args.by])
    try:
        next_id = parse_next_text(next_text)
    except ParseError as exc:
        print(f"FAIL｜{exc}", file=sys.stderr)
        print(next_text[:400], file=sys.stderr)
        return 2

    try:
        payload = collect(args.by, args.at)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"FAIL｜队列读不出来：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    rc, notes = judge(health, next_id, payload)
    if args.json:
        out = {**payload, "health_text": health, "next_id": next_id, "notes": notes, "rc": rc}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return rc
    print(render(payload, health, next_id, rc, notes))
    return rc


if __name__ == "__main__":
    sys.exit(main())
