#!/usr/bin/env python
"""供给口径对账：claimable 条目在「发放口径」与「认领闸门」两侧逐条复核（q-642 / F-03）。

背景（2026-12-07 实测）：`queue.py next` 把 q-641 判成可认领并发出去，`queue.py claim`
同一条却 rc=6 `file_conflict BUSY q-483`。q-483 的 `files` 是空的——发放侧把空声明
当成「不占任何文件」（`running_files` 只累加真路径），认领侧把空声明当成「独占」
（`_conflict`：任一方为空即冲突）。两侧口径不一致，于是一批条目被计进供给、却
一条都领不走，派工器按供给数起新路，新路只能空转烧预算。

本脚本只读：不改 ops/queue.py、不写 queue/slots/state，不触发回收。它把两套口径
分别实现成纯函数，逐条列出差异，并给「幽灵候选」（对象已不存在 / 被空声明独占挡死 /
被别人预留 / 容量满 / 时点未到）点名。

用法：
    python scripts/supply_gate_recon.py                 # 真人可读摘要
    python scripts/supply_gate_recon.py --json          # 机器可读
    python scripts/supply_gate_recon.py --probe 2       # 抽样 2 条跑 claim --dry-run 对账
    python scripts/supply_gate_recon.py --write-report reports/supply_gate_recon_2026.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "ops" / "queue.json"
SLOTS = ROOT / "ops" / ".dispatcher_slots.json"

#: files 里的「没写文件」占位词，与 ops/queue.py:_FILES_PLACEHOLDERS 同集。
PLACEHOLDERS = frozenset({"none", "null", "nil", "n/a", "na", "-", "—", "–", "tbd", "未声明"})

#: 认领侧把「未声明 files 的在跑条数」计入的上限（ops/queue.py:UNDECLARED_PARALLEL_MAX）。
UNDECLARED_PARALLEL_MAX = 2

#: 硬线 120 分钟（ops/queue.py:STALE_MIN 的二倍口径），报告里要和它对照。
HARD_STALE_MIN = 120


def real_files(files: Any) -> list[str]:
    """去掉空串与占位词，只留真路径（同 queue.py:_real_files）。"""
    out = []
    for raw in files or []:
        text = str(raw).strip()
        if not text or text.lower() in PLACEHOLDERS:
            continue
        out.append(text.replace("\\", "/"))
    return out


def placeholder_only(files: Any) -> bool:
    """声明了但全是占位词：这一轮明确不动文件，不按独占算。"""
    raw = [f for f in (files or []) if str(f).strip()]
    return bool(raw) and not real_files(raw)


def overlaps(a: str, b: str) -> bool:
    """精确相等，或任一方是目录级声明（以 / 结尾的前缀）。"""
    a, b = a.replace("\\", "/"), b.replace("\\", "/")
    if a == b:
        return True
    for outer, inner in ((a, b), (b, a)):
        if outer.endswith("/") and inner.startswith(outer):
            return True
    return False


def sched_stamp(value: Any) -> str:
    s = str(value).strip()
    if len(s) <= 10:
        s += "T00:00:00"
    return s


def not_yet(item: dict[str, Any], at: str) -> str | None:
    """执行时点未到就返回挡住的字段名（同 queue.py:not_yet，两个字段都看）。"""
    for f in ("not_before", "defer_until"):
        v = item.get(f)
        if v and sched_stamp(v) > at:
            return f
    return None


def missing_object(item: dict[str, Any], exists: Callable[[str], bool]) -> list[str] | None:
    """对象已不存在：登记的真文件全不在盘上，且首见时至少有一个在。

    首见即全缺的不算（那是任务要新建的产物），与 queue.py:missing_object 同口径。
    """
    files = [f for f in real_files(item.get("files")) if not f.endswith("/")]
    if not files:
        return None
    if any(exists(f) for f in files):
        return None
    sight = item.get("files_at_first_sight") or {}
    if not sight.get("present"):
        return None
    return files


# ── 发放口径（next / pick 看到的「可认领」） ──────────────────────────────


def supply_view(data: dict[str, Any], at: str,
                reserved_ids: Iterable[str] = ()) -> list[str]:
    """复刻 queue.py:pick 的筛选：pending、未预留、对象未判死、files 与 busy 不相交、时点已到。

    关键差异点：busy 只由在跑条目的**真路径**拼成（`running_files`），`files` 为空的
    在跑条目对 busy 贡献 0 个路径 —— 于是它挡不住任何人，供给被高估。
    """
    busy: set[str] = set()
    for it in data["items"]:
        if it.get("status") == "in_progress":
            busy.update(real_files(it.get("files")))
    reserved = set(reserved_ids)
    out: list[str] = []
    for it in data["items"]:
        if it.get("status") != "pending" or it.get("id") in reserved:
            continue
        if it.get("object_stale_files") and not any(
                exists_true(f) for f in real_files(it["object_stale_files"])):
            continue
        files = real_files(it.get("files"))
        if busy and (not files or any(overlaps(f, b) for f in files for b in busy)):
            continue
        if not_yet(it, at):
            continue
        out.append(str(it["id"]))
    return out


def exists_true(_path: str) -> bool:  # 占位：object_stale_files 判活用真盘，见 main
    return False


# ── 认领口径（claim 的闸门顺序） ──────────────────────────────────────────


@dataclass
class Gate:
    """一次认领判定要的上下文（只在内存里，不落盘）。"""
    running: list[dict[str, Any]]
    at: str
    cap: int
    exists: Callable[[str], bool]
    reserved_ids: set[str] = field(default_factory=set)


def exclusive_holders(running: list[dict[str, Any]]) -> list[str]:
    """在跑条目里 files 为空（且不是占位词）的那几条：它们按独占挡住所有新认领。"""
    rows = []
    for it in running:
        if placeholder_only(it.get("files")):
            continue
        if not real_files(it.get("files")):
            rows.append(str(it["id"]))
    return rows


def gate_verdict(item: dict[str, Any], g: Gate) -> tuple[str, str]:
    """按 claim 的闸门顺序判一条 pending 能不能领；返回 (结论, 说明)。

    顺序同 queue.py:_decide_claim：预留 → 对象存在性 → 容量 → files 冲突（含独占）→ 时点。
    已关闭/已在跑不在本函数职责内（这里只喂 pending）。
    """
    if str(item["id"]) in g.reserved_ids:
        return "BLOCK_RESERVED", "被别的存活槽位预留"
    miss = missing_object(item, g.exists)
    if miss:
        return "BLOCK_OBJECT", f"登记文件全缺（{len(miss)} 个）"
    if len(g.running) >= g.cap:
        return "BLOCK_CAPACITY", f"并发已满 {len(g.running)}/{g.cap}"
    files = real_files(item.get("files"))
    if not placeholder_only(item.get("files")):
        for r in g.running:
            if placeholder_only(r.get("files")):
                continue
            theirs = real_files(r.get("files"))
            if not files or not theirs:
                return "BLOCK_FILE", f"独占挡死：在跑 {r['id']} 未声明 files"
            if any(overlaps(f, t) for f in files for t in theirs):
                return "BLOCK_FILE", f"与在跑 {r['id']} 抢同一文件"
    field_hit = not_yet(item, g.at)
    if field_hit:
        return "BLOCK_NOT_YET", f"{field_hit} 未到点"
    return "CLAIMABLE", "两侧都放行"


def reconcile(data: dict[str, Any], g: Gate,
              reserved_ids: Iterable[str] = ()) -> list[dict[str, Any]]:
    """逐条对账：发放侧说能领的，认领侧到底能不能领。"""
    supplied = set(supply_view(data, g.at, reserved_ids))
    rows = []
    for it in data["items"]:
        if it.get("status") != "pending":
            continue
        verdict, why = gate_verdict(it, g)
        in_supply = str(it["id"]) in supplied
        if in_supply and verdict == "CLAIMABLE":
            kind = "AGREE_CLAIMABLE"
        elif in_supply:
            kind = "SUPPLY_OVERCOUNT"      # 幽灵：算进供给，领不走 ← 本任务要抓的
        elif verdict == "CLAIMABLE":
            kind = "SUPPLY_UNDERCOUNT"
        else:
            kind = "BOTH_BLOCK"
        rows.append({
            "id": str(it["id"]), "title": str(it.get("title") or "")[:70],
            "priority": it.get("priority"),
            "supply_says": in_supply, "gate_says": verdict, "gate_why": why,
            "class": kind,
            "undecided_files": not real_files(it.get("files")),
        })
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sup = [r for r in rows if r["supply_says"]]
    gate = [r for r in rows if r["gate_says"] == "CLAIMABLE"]
    return {
        "pending": len(rows),
        "supply_claimable": len(sup),
        "gate_claimable": len(gate),
        "overcount": [r["id"] for r in rows if r["class"] == "SUPPLY_OVERCOUNT"],
        "undercount": [r["id"] for r in rows if r["class"] == "SUPPLY_UNDERCOUNT"],
        "by_verdict": {v: sum(1 for r in rows if r["gate_says"] == v)
                       for v in {r["gate_says"] for r in rows}},
    }


def lease_rows(data: dict[str, Any], at: str,
               exists: Callable[[str], bool]) -> list[dict[str, Any]]:
    """在跑条目的租约体检行：持有时长 + 缺哪条判据（供报告点名幽灵租约）。"""
    dt = datetime.fromisoformat(at)
    out = []
    for it in data["items"]:
        if it.get("status") != "in_progress":
            continue
        claimed_at = it.get("claimed_at")
        age = None
        if claimed_at:
            try:
                age = round((dt - datetime.fromisoformat(claimed_at)).total_seconds() / 60, 1)
            except ValueError:
                age = None
        missing_keys = []
        if not real_files(it.get("files")):
            missing_keys.append("files 未声明")
        if not it.get("holder_pid"):
            missing_keys.append("holder_pid 缺")
        out.append({
            "id": str(it["id"]), "claimed_by": it.get("claimed_by"),
            "holder_pid": it.get("holder_pid"), "age_min": age,
            "files": real_files(it.get("files")), "missing_keys": missing_keys,
            "over_hard_line": bool(age is not None and age >= HARD_STALE_MIN),
        })
    return out


def probe_claim(task_id: str, by: str, timeout: int = 40) -> dict[str, Any]:
    """真机抽样：跑一次 `queue.py claim --dry-run`（只读探针，不占用、不写队列）。"""
    cmd = [sys.executable, str(ROOT / "ops" / "queue.py"),
           "claim", "--id", task_id, "--by", by, "--dry-run"]
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"id": task_id, "rc": None, "out": "TIMEOUT"}
    return {"id": task_id, "rc": p.returncode,
            "out": (p.stdout or p.stderr).strip().splitlines()[:2]}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="供给口径对账（只读）")
    ap.add_argument("--queue", default=str(QUEUE))
    ap.add_argument("--slots", default=str(SLOTS))
    ap.add_argument("--at", default=None, help="对账基准时刻，默认现在")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--probe", type=int, default=0, help="抽样 N 条跑 claim --dry-run 复核")
    ap.add_argument("--by", default="recon:supply")
    ap.add_argument("--write-report", default=None)
    args = ap.parse_args(argv)

    at = args.at or datetime.now().isoformat(timespec="seconds")
    qpath = Path(args.queue)
    if not qpath.exists():
        print(f"QUEUE_MISSING {qpath}", file=sys.stderr)
        return 2
    data = load_json(qpath)

    def exists(rel: str) -> bool:
        return (ROOT / rel).exists()

    cap = 8
    state_path = ROOT / "ops" / ".dispatcher_state.json"
    if state_path.exists():
        try:
            cap = int(load_json(state_path).get("max_parallel") or 8)
        except (ValueError, json.JSONDecodeError):
            cap = 8

    running = [i for i in data["items"] if i.get("status") == "in_progress"]
    # 预留：槽位表里活着、且派给别家的号码
    reserved: set[str] = set()
    slots_rows: list[dict[str, Any]] = []
    spath = Path(args.slots)
    if spath.exists():
        try:
            slots_rows = load_json(spath)
        except json.JSONDecodeError:
            slots_rows = []
        for s in slots_rows if isinstance(slots_rows, list) else []:
            tid = str(s.get("task") or "")
            if tid and s.get("pending_claim"):
                reserved.add(tid)

    # object_stale_files 的复活判据要真盘，补一遍 supply_view（它是纯函数，这里用闭包绕开）
    global exists_true
    exists_true = exists

    g = Gate(running=running, at=at, cap=cap, exists=exists, reserved_ids=reserved)
    rows = reconcile(data, g, reserved)
    summ = summary(rows)
    holders = exclusive_holders(running)
    leases = lease_rows(data, at, exists)

    probes = []
    if args.probe > 0:
        targets = [r["id"] for r in rows if r["class"] == "SUPPLY_OVERCOUNT"][:args.probe]
        for tid in targets:
            probes.append(probe_claim(tid, args.by))

    payload = {
        "at": at, "queue": str(qpath), "cap": cap,
        "running": len(running), "exclusive_holders": holders,
        "summary": summ, "rows": rows, "leases": leases, "probes": probes,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        print(f"# 供给口径对账 {at}")
        print(f"pending={summ['pending']} 在跑={len(running)} cap={cap}")
        print(f"发放侧可领={summ['supply_claimable']}　认领侧可领={summ['gate_claimable']}")
        if holders:
            print(f"独占挡死源：{', '.join(holders)}（files 为空 → 认领侧按独占，发放侧不计）")
        print("\n| 条目 | 发放 | 认领 | 差异类 |")
        for r in rows:
            if r["class"] == "BOTH_BLOCK":
                continue
            print(f"| {r['id']} | {'是' if r['supply_says'] else '否'} | {r['gate_says']} "
                  f"| {r['class']}｜{r['gate_why']} |")
        for p in probes:
            print(f"探针 {p['id']} rc={p['rc']} {p['out']}")

    if args.write_report:
        write_report(Path(args.write_report), payload)
    return 0


def write_report(path: Path, p: dict[str, Any]) -> None:
    s, at = p["summary"], p["at"]
    lines = [
        "# 供给口径对账（q-642 / F-03 演练洞）", "",
        f"- 基准时刻：{at}　队列：`{p['queue']}`　cap={p['cap']}　在跑={p['running']}",
        f"- 待办 {s['pending']} 条：发放侧说可领 **{s['supply_claimable']}**，"
        f"认领侧真能领 **{s['gate_claimable']}**",
        f"- 高估（算进供给、领不走）：{len(s['overcount'])} 条"
        f"{('：' + '、'.join(s['overcount'])) if s['overcount'] else ''}",
        f"- 独占挡死源（在跑但 files 为空）：{('、'.join(p['exclusive_holders']) or '无')}", "",
        "## 逐条对账", "",
        "| 条目 | 优先级 | 发放侧 | 认领侧 | 差异类 | 判据 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in p["rows"]:
        lines.append(f"| {r['id']} | P{r['priority']} | {'可领' if r['supply_says'] else '不发'}"
                     f" | {r['gate_says']} | {r['class']} | {r['gate_why']} |")
    lines += ["", "## 在跑租约体检（供幽灵租约交叉引用）", "",
              "| 条目 | 持有时长(分) | holder_pid | 缺判据 | 超 120 分钟硬线 |",
              "| --- | --- | --- | --- | --- |"]
    for l in p["leases"]:
        age = "?" if l["age_min"] is None else f"{l['age_min']}"
        lines.append(f"| {l['id']} | {age} | {l['holder_pid'] or '缺'} | "
                     f"{('、'.join(l['missing_keys']) or '齐')} | {'是' if l['over_hard_line'] else '否'} |")
    if p["probes"]:
        lines += ["", "## 真机探针（claim --dry-run，只读）", ""]
        for pr in p["probes"]:
            lines.append(f"- `{pr['id']}` rc={pr['rc']}｜{pr['out']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
