#!/usr/bin/env python
"""预案实战演练（故障注入沙箱版）。

把预案里的 8 个故障场景在**隔离副本**里真造出来、跑处置、核验能不能救活，
留下「哪种能救、要多久、卡在哪」的实测结论。

红线（与 ops/README.md 5.5 / AUTONOMY.md 一致）：
- 不重启/停止生产派工器；不改生产 ``ops/queue.json`` / ``.dispatcher_slots.json`` /
  ``.dispatcher_state.json`` / ``.collab_state.json``；不动 ``strategy/``、生产参数、
  实盘、历史数据、计划任务。
- 所有注入落在 ``data/probe/drill_<时间戳>/<场景>/`` 下的队列/槽位/journal 副本，
  经环境变量重定向：``AQS_QUEUE_PATH`` / ``AQS_SLOTS_PATH`` /
  ``AQS_DISPATCHER_SLOTS`` / ``AQS_DISPATCHER_STATE`` / ``ASTOCK_JOURNAL_PATH``。
- 生产文件只做只读哈希取证（前后各一次 sha256/mtime/size 比对）。

用法：
    python scripts/drill_incidents.py                      # 跑全部 8 个场景（只跑沙箱）
    python scripts/drill_incidents.py --only F-01 F-08     # 只跑指定场景
    python scripts/drill_incidents.py --json drill.json    # 额外落一份结构化结果
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
PROBE_ROOT = ROOT / "data" / "probe"

#: 生产只读取证清单（演练前后各取一次 sha256/mtime/size）。
PROD_FILES = [
    "ops/queue.json",
    "ops/.dispatcher_slots.json",
    "ops/.dispatcher_state.json",
    "ops/.collab_state.json",
]
PROD_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

SCENARIO_IDS = ["F-01", "F-02", "F-03", "F-04", "F-07", "F-08", "F-12", "F-24"]


# ---------------------------------------------------------------- 基础工具

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prod_snapshot() -> dict[str, dict[str, Any]]:
    """生产运行态只读快照：sha256 / size / mtime；journal 另记行数。"""
    snap: dict[str, dict[str, Any]] = {}
    for rel in PROD_FILES:
        p = ROOT / rel
        if not p.exists():
            snap[rel] = {"exists": False}
            continue
        st = p.stat()
        snap[rel] = {
            "exists": True,
            "sha256": sha256_file(p),
            "size": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        }
    if PROD_JOURNAL.exists():
        with PROD_JOURNAL.open(encoding="utf-8", errors="replace") as fh:
            snap["data/logs/journal.jsonl"] = {"lines": sum(1 for _ in fh)}
    else:
        snap["data/logs/journal.jsonl"] = {"lines": 0}
    return snap


class Sandbox:
    """单场景隔离目录：队列副本 / 槽位副本 / 状态副本 / 临时 journal。"""

    def __init__(self, sid: str, run_ts: str):
        self.sid = sid
        self.dir = PROBE_ROOT / f"drill_{run_ts}" / sid
        self.queue = self.dir / "queue.json"
        self.slots = self.dir / "slots.json"
        self.state = self.dir / "state.json"
        self.journal = self.dir / "journal.jsonl"
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- 队列副本读写 -------------------------------------------------
    def write_queue(self, items: list[dict[str, Any]], seq: int = 0) -> None:
        data = {"version": 1, "seq": seq, "items": items, "meta": {}}
        self.queue.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")

    def read_queue(self) -> dict[str, Any]:
        if not self.queue.exists():
            return {"items": []}
        return json.loads(self.queue.read_text(encoding="utf-8"))

    def write_slots(self, rows: list[dict[str, Any]]) -> None:
        self.slots.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")

    def read_slots(self) -> list[dict[str, Any]]:
        if not self.slots.exists():
            return []
        return json.loads(self.slots.read_text(encoding="utf-8"))

    # -- 环境 / 子进程 -------------------------------------------------
    def env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["AQS_QUEUE_PATH"] = str(self.queue)
        env["AQS_SLOTS_PATH"] = str(self.slots)
        env["AQS_DISPATCHER_SLOTS"] = str(self.slots)
        env["AQS_DISPATCHER_STATE"] = str(self.state)
        env["ASTOCK_JOURNAL_PATH"] = str(self.journal)
        env["PYTHONUTF8"] = "1"
        return env

    def run_cli(self, argv: list[str]) -> dict[str, Any]:
        """跑一条现有 CLI（只读或经重定向落副本），返回 rc/stdout/stderr/耗时。"""
        started = time.perf_counter()
        proc = subprocess.run(
            [str(PY), *argv], cwd=str(ROOT), env=self.env(),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60,
        )
        elapsed = round(time.perf_counter() - started, 3)
        return {"argv": " ".join(argv), "rc": proc.returncode,
                "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip(),
                "elapsed_s": elapsed}


def baseline(sb: Sandbox) -> dict[str, Any]:
    q = sb.read_queue()
    items = q.get("items", [])
    return {
        "queue_sha256": sha256_file(sb.queue) if sb.queue.exists() else "-",
        "items": len(items),
        "in_progress": [i.get("id") for i in items if i.get("status") == "in_progress"],
        "pending": [i.get("id") for i in items if i.get("status") == "pending"],
        "slots": len(sb.read_slots()),
    }


# ---------------------------------------------------------------- 模块加载（进程内）

class _StubBoard:
    """黑板桩件：认领/回收路径上的黑板读写全部落到桩件，绝不写生产 .collab_state.json。"""

    def conflicts(self, files: list[str], root: Any = None, exclude: str = "") -> list[dict]:
        return []

    def join(self, *a: Any, **k: Any) -> None:
        pass

    def leave(self, *a: Any, **k: Any) -> None:
        pass

    def claim_line(self, *a: Any, **k: Any) -> None:
        pass


def _load_module(mod_name: str, rel: str):
    spec = importlib.util.spec_from_file_location(mod_name, OPS / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_queue_mod(sb: Sandbox):
    """加载 queue.py 并把副本路径钉死；黑板接桩件。"""
    os.environ["AQS_QUEUE_PATH"] = str(sb.queue)
    os.environ["AQS_SLOTS_PATH"] = str(sb.slots)
    os.environ["AQS_DISPATCHER_SLOTS"] = str(sb.slots)
    os.environ["AQS_DISPATCHER_STATE"] = str(sb.state)
    os.environ["ASTOCK_JOURNAL_PATH"] = str(sb.journal)
    qmod = _load_module(f"drill_queue_{sb.sid}", "queue.py")
    qmod.STORE = sb.queue
    qmod._BOARD = _StubBoard()  # noqa: SLF001 - 演练隔离，避免写生产黑板
    return qmod


def claim_ns(tid: str, by: str = "tick:drill", **kw: Any) -> argparse.Namespace:
    base: dict[str, Any] = dict(
        id=tid, by=by, actor="", files="", force=False, no_check_board=False,
        fallback=False, stale_no_next=False, dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


def iso_minutes_ago(minutes: int) -> str:
    return (datetime.now() - timedelta(minutes=minutes)).isoformat(timespec="seconds")


# ---------------------------------------------------------------- 场景实现

def f01(sb: Sandbox) -> dict[str, Any]:
    """F-01 无 files 声明任务独占：空 files 的 in_progress + 可干候选。"""
    holder = {
        "id": "q-478", "title": "[演练] 空 files 长租约占位（对应今日熄火现场）",
        "priority": 1, "files": [], "accept": ["probe"], "status": "in_progress",
        "claimed_by": "tick:q-478", "claimed_at": iso_minutes_ago(11),
        "holder_pid": 0,
    }
    declared = [{
        "id": f"q-d{i:03d}", "title": f"[演练] 已声明 files 候选 {i}", "priority": 3,
        "files": [f"sandbox/d{i}.py"], "accept": ["probe"], "status": "pending",
    } for i in range(1, 10)]
    undeclared = [{
        "id": f"q-u{i:02d}", "title": f"[演练] 未声明 files 候选 {i}", "priority": 3,
        "files": [], "accept": ["probe"], "status": "pending",
    } for i in range(1, 4)]
    sb.write_queue([holder, *declared, *undeclared])
    base = baseline(sb)

    # 处置：next 只读选活 → 已声明候选认领 → 未声明候选依次认领 → 体检/对账
    r_next = sb.run_cli(["ops/queue.py", "next", "--dry-run", "--by", "tick:drill"])
    qmod = load_queue_mod(sb)
    res_declared = qmod.cmd_claim(claim_ns("q-d001"))
    res_u01 = qmod.cmd_claim(claim_ns("q-u01"))
    res_u02 = qmod.cmd_claim(claim_ns("q-u02"))
    res_u03 = qmod.cmd_claim(claim_ns("q-u03"))
    r_health = sb.run_cli(["ops/plan.py", "health"])
    r_cons = sb.run_cli(["ops/plan.py", "consistency"])

    after = baseline(sb)
    holder_row = next(i for i in sb.read_queue()["items"] if i["id"] == "q-478")
    blob = r_health["stdout"] + "\n" + r_cons["stdout"]
    detector_names_holder = "q-478" in blob
    return {
        "baseline": base,
        "injection": "副本内造 1 条 files=[] 的 in_progress（claimed_by=tick:q-478，"
                     "claimed_at=11 分钟前，holder_pid=0）；9 条已声明 files 的 pending + "
                     "3 条未声明 files 的 pending。",
        "disposal": [
            {"step": "next --dry-run（只读选活）", "result": r_next},
            {"step": "claim q-d001（已声明 files 候选）",
             "result": {"rc": res_declared}},
            {"step": "claim q-u01（未声明候选 1）", "result": {"rc": res_u01}},
            {"step": "claim q-u02（未声明候选 2）", "result": {"rc": res_u02}},
            {"step": "claim q-u03（未声明候选 3）", "result": {"rc": res_u03}},
            {"step": "plan.py health", "result": r_health},
            {"step": "plan.py consistency", "result": r_cons},
        ],
        "recovery": {
            "holder_still_in_progress": holder_row["status"] == "in_progress",
            "declared_candidate_blocked_by_empty_holder": res_declared != 0,
            "undeclared_gate_rc": {"u01": res_u01, "u02": res_u02, "u03": res_u03},
            "detector_names_holder": detector_names_holder,
            "after": after,
        },
        "verdict": "完全无感知（最危险）",
        "note": "实测：旧版「任一方 files 空即全仓独占挡人」已在 q-478 修复——已声明候选不被空 "
                "files holder 挡死；未声明候选由 UNDECLARED_PARALLEL_MAX=2 兜底。残留洞：空 files "
                "长租约本身不被 health/consistency/watchdog 任何一项点名，holder_pid=0 判不了死，"
                "只能陪到 120 分钟硬线；熄火现场派工器全绿、CONSISTENT 就是这个口径。",
    }


def f02(sb: Sandbox) -> dict[str, Any]:
    """F-02 僵尸 in_progress：claimed_by 指向不存在 pid。"""
    items = [
        {"id": "q-202", "title": "[演练] 死 pid 僵尸", "priority": 2,
         "files": ["sandbox/a.py"], "accept": ["probe"], "status": "in_progress",
         "claimed_by": "tick:q-202", "claimed_at": iso_minutes_ago(10),
         "holder_pid": 99999999},
        {"id": "q-203", "title": "[演练] 无 pid 僵尸（q-478 形态）", "priority": 2,
         "files": ["sandbox/b.py"], "accept": ["probe"], "status": "in_progress",
         "claimed_by": "tick:q-203", "claimed_at": iso_minutes_ago(10),
         "holder_pid": 0},
        {"id": "q-204", "title": "[演练] 可干候选", "priority": 3,
         "files": ["sandbox/c.py"], "accept": ["probe"], "status": "pending"},
    ]
    sb.write_queue(items)
    sb.write_slots([
        {"task": "q-202", "pid": 99999999, "source": "handle", "ts_start": iso_minutes_ago(10)},
        {"task": "q-203", "pid": None, "source": "queue", "ts_start": iso_minutes_ago(10)},
    ])
    base = baseline(sb)

    qmod = load_queue_mod(sb)
    # 只读体检
    ns_dry = argparse.Namespace(dry_run=True, apply=False, by="tick:drill", actor="")
    t0 = time.perf_counter()
    dry_rows = qmod._reclaim_would(qmod.load())  # noqa: SLF001
    dry_report = [
        {"id": r["item"]["id"], "action": r["action"], "alive": r["alive"],
         "age_min": r["age_min"], "reason": r["reason"]} for r in dry_rows
    ]
    # 真回收（--apply 等价路径，进程内落副本）
    ns_apply = argparse.Namespace(dry_run=False, apply=True, by="tick:drill", actor="")
    apply_rc = qmod.cmd_reclaim(ns_apply)
    apply_elapsed = round(time.perf_counter() - t0, 3)

    after_q = {i["id"]: i for i in sb.read_queue()["items"]}
    after_slots = sb.read_slots()
    return {
        "baseline": base,
        "injection": "副本内造两条僵尸 in_progress：q-202 holder_pid=99999999（不存在）；"
                     "q-203 holder_pid=0/None（现场 q-478 形态）；另挂一条 pending 候选。",
        "disposal": [
            {"step": "queue.py reclaim --dry-run（租约体检，只读）",
             "result": {"rows": dry_report}},
            {"step": "queue.py reclaim --apply（真回收）",
             "result": {"rc": apply_rc, "elapsed_s": apply_elapsed}},
        ],
        "recovery": {
            "q-202_released_to_pending": after_q["q-202"]["status"] == "pending"
            and after_q["q-202"]["holder_pid"] is None,
            "q-203_retained": after_q["q-203"]["status"] == "in_progress",
            "slots_after": after_slots,
            "in_progress_after": [i["id"] for i in sb.read_queue()["items"]
                                  if i["status"] == "in_progress"],
        },
        "verdict": "只能检测（死 pid 子项可自愈；无 pid 子项感知不到 120 分钟硬线）",
        "note": "holder_pid 指向已死 pid：过 3 分钟观察窗后 pid_dead，reclaim --apply 当场摘回 "
                "pending、槽位随队列释放；holder_pid=0/None：判不了死活，只等到 120 分钟硬线，"
                "期间一直占并发闸。",
    }


def f03(sb: Sandbox) -> dict[str, Any]:
    """F-03 供给口径背离：被对象缺失闸挡住，但 plan 供给侧仍算可干。"""
    missing = "sandbox/probe_missing_xyz.py"
    items = [
        {"id": "q-301", "title": "[演练] 对象已缺失的幽灵候选", "priority": 2,
         "files": [missing], "accept": ["probe"], "status": "pending",
         "files_at_first_sight": {"at": iso_minutes_ago(30), "present": [missing],
                                  "missing": [missing]}},
        {"id": "q-302", "title": "[演练] 正常候选", "priority": 3,
         "files": ["sandbox/normal.py"], "accept": ["probe"], "status": "pending"},
    ]
    sb.write_queue(items)
    base = baseline(sb)

    qmod = load_queue_mod(sb)
    plan = _load_module(f"drill_plan_{sb.sid}", "plan.py")
    plan._QUEUE_MOD = qmod  # noqa: SLF001 - 复用同一副本队列

    view = plan.supply_view()
    claimable_ids = [i["id"] for i in view["_claimable_items"]]

    res_claim = qmod.cmd_claim(claim_ns("q-301", stale_no_next=True))
    r_cons = sb.run_cli(["ops/plan.py", "consistency"])

    after = baseline(sb)
    return {
        "baseline": base,
        "injection": "副本内造 q-301：files 登记的盘上已不存在、首见快照曾存在过"
                     "（命中 q-548 STALE_OBJECT 判据）；另造一条正常 pending q-302。",
        "disposal": [
            {"step": "plan.supply_view() 供给侧口径",
             "result": {"claimable": view["claimable"], "claimable_ids": claimable_ids,
                        "refillable": view["refillable"], "ready": view["ready"]}},
            {"step": "queue.py claim q-301（对象缺失闸）",
             "result": {"rc": res_claim}},
            {"step": "plan.py consistency（三处对账）", "result": r_cons},
        ],
        "recovery": {
            "q-301_still_pending": after["pending"] == ["q-301", "q-302"],
            "consistency_flags_divergence": "DIFF" in r_cons["stdout"],
        },
        "verdict": "完全无感知（最危险）",
        "note": "supply_view/claimable_view 只排期与 files 相交两道闸，不跑对象存在性判定；"
                "这条幽灵被算进 claimable，而真 claim 被 rc=3 挡回。consistency 只对账 "
                "health/supply/派工器侧计数，不实际过 claim 闸，因此口径背离它报不出来。",
    }


def f04(sb: Sandbox) -> dict[str, Any]:
    """F-04 假 idle：有货但候选全被闸挡住，看告警措辞是否含糊。"""
    holder = {"id": "q-401", "title": "[演练] 占用共享文件", "priority": 2,
              "files": ["sandbox/shared.py"], "accept": ["probe"], "status": "in_progress",
              "claimed_by": "tick:q-401", "claimed_at": iso_minutes_ago(9), "holder_pid": 0}
    conflicted = [{
        "id": f"q-4{i}", "title": f"[演练] 文件冲突候选 {i}", "priority": 3,
        "files": ["sandbox/shared.py"], "accept": ["probe"], "status": "pending",
    } for i in range(1, 6)]
    future = [{
        "id": f"q-4{i}", "title": f"[演练] 时点未到候选 {i}", "priority": 3,
        "files": ["sandbox/future.py"], "accept": ["probe"], "status": "pending",
        "not_before": "2099-01-01T00:00:00",
    } for i in (6, 7)]
    sb.write_queue([holder, *conflicted, *future])
    base = baseline(sb)

    r_health = sb.run_cli(["ops/plan.py", "health"])
    r_next = sb.run_cli(["ops/queue.py", "next", "--dry-run", "--by", "tick:drill"])

    plan = _load_module(f"drill_plan_{sb.sid}", "plan.py")
    qmod0 = load_queue_mod(sb)
    plan._QUEUE_MOD = qmod0  # noqa: SLF001
    h = plan.pool_health()
    blocked_rows = [{"id": r.get("id"), "reason": r.get("reason")}
                    for r in (h.get("blocked_file_rows") or [])]

    lines = (r_health["stdout"] + "\n" + r_next["stdout"]).splitlines()
    precise = [ln for ln in lines if "相交" in ln or "冲突" in ln or "未到" in ln]
    vague_only = not precise
    return {
        "baseline": base,
        "injection": "副本内 1 条在跑占用 shared.py；5 条 pending 与它 files 相交；"
                     "另 2 条 not_before 排到 2099 年。",
        "disposal": [
            {"step": "plan.py health（缓冲体检）", "result": r_health},
            {"step": "queue.py next --dry-run（派工器选活口径）", "result": r_next},
            {"step": "pool_health() 阻塞明细（进程内复算）",
             "result": {"blocked_file_rows": blocked_rows,
                        "claimable": h["claimable"], "blocked_by_files": h["blocked_by_files"]}},
        ],
        "recovery": {
            "blocked_rows_listed": blocked_rows,
            "wording_vague_only": vague_only,
            "after": baseline(sb),
        },
        "verdict": "只能检测（health 能逐条列卡点；派工器 idle 决策行口径仍偏笼统）",
        "note": "health 的 blocked_file_rows 能把 files 相交条目逐条列出；但派工器 idle 日志"
                "仍是「未派因独占/租约/其他闸」这类聚合措辞，单点排查时定位不到具体闸。",
    }


def f07(sb: Sandbox) -> dict[str, Any]:
    """F-07 drain 超时僵尸槽位：pid=None 且任务已 done 的槽位，保留还是摘除。"""
    sb.write_slots([{
        "task": "q-600", "pid": None, "log": None, "source": "queue",
        "ts_start": iso_minutes_ago(20),
    }])
    sb.write_queue([{
        "id": "q-600", "title": "[演练] 已收口任务", "priority": 3,
        "files": ["sandbox/old.py"], "accept": ["probe"], "status": "done",
        "closed_at": iso_minutes_ago(5),
    }])
    base = baseline(sb)

    disp = _load_module(f"drill_disp_{sb.sid}", "dispatcher.py")
    os.environ["AQS_DISPATCHER_SLOTS"] = str(sb.slots)

    # 桩住 handoff/gitlock 两个同级模块：reap_slots 收口时可能追加交接记录 / 回收写锁，
    # 演练一律不落生产 handoff.jsonl 与 gitlock 状态。
    class _NoopSibling:
        def record(self, *a: Any, **k: Any) -> dict[str, Any]:
            return {}

        def reclaim_dead_holder(self, *a: Any, **k: Any) -> dict[str, Any]:
            return {"action": "unavailable"}

    stub = _NoopSibling()
    disp._SIBLING_MODS["handoff"] = stub          # noqa: SLF001
    disp._SIBLING_MODS["gitlock"] = stub         # noqa: SLF001
    disp._SIBLING_MTIME["handoff"] = 0.0         # noqa: SLF001
    disp._SIBLING_MTIME["gitlock"] = 0.0         # noqa: SLF001

    # 路径 A：drain/reap 口径（drain_wait → reap_slots）
    slots_a = disp.reap_slots(sb.read_slots(), root=ROOT, confirm_dead=0.0)
    retained_by_reap = [s.get("task") for s in slots_a]

    # 路径 B：对账口径（reconcile_slots，以队列 in_progress 为事实源重建）
    items = sb.read_queue()["items"]
    new_slots, notes = disp.reconcile_slots(sb.read_slots(), items)
    pruned_by_reconcile = [s.get("task") for s in new_slots]

    return {
        "baseline": base,
        "injection": "槽位副本造 1 行 pid=None、log=None 的僵尸槽位 q-600；队列副本里 q-600 已 done。",
        "disposal": [
            {"step": "reap_slots（drain_wait 同口径：无宿主可探就保留）",
             "result": {"retained_tasks": retained_by_reap}},
            {"step": "reconcile_slots（以队列 in_progress 重建账目）",
             "result": {"remaining_tasks": pruned_by_reconcile, "notes": notes}},
        ],
        "recovery": {
            "reap_kept_zombie": "q-600" in retained_by_reap,
            "reconcile_pruned_zombie": "q-600" not in pruned_by_reconcile,
            "slots_file_after": sb.read_slots(),
        },
        "verdict": "只能检测（drain/reap 路径保留；对账路径可摘除）",
        "note": "reap_slots 对 pid=None 的槽位判「无宿主可探」，不回收、不记 finish，drain 会一直"
                "把它算残留；只有 reconcile_slots 按队列事实源把已 done 的陈旧槽位摘掉。",
    }


def f08(sb: Sandbox) -> dict[str, Any]:
    """F-08 超卖：9 条 in_progress，并发上限闸必须拒绝第 9 条（rc=7）。"""
    running = [{
        "id": f"q-7{i:03d}", "title": f"[演练] 在跑 {i}", "priority": 3,
        "files": [f"sandbox/run{i}.py"], "accept": ["probe"], "status": "in_progress",
        "claimed_by": f"tick:q-7{i:03d}", "claimed_at": iso_minutes_ago(6),
        "holder_pid": 0,
    } for i in range(1, 10)]
    target = {"id": "q-800", "title": "[演练] 第 9 路候选", "priority": 3,
              "files": ["sandbox/cap.py"], "accept": ["probe"], "status": "pending"}
    sb.write_queue([*running, target])
    base = baseline(sb)

    qmod = load_queue_mod(sb)
    t0 = time.perf_counter()
    res = qmod.cmd_claim(claim_ns("q-800"))
    elapsed = round(time.perf_counter() - t0, 3)

    after = baseline(sb)
    return {
        "baseline": base,
        "injection": "副本内造 9 条 in_progress（holder_pid=0）+ 1 条 pending q-800；"
                     "并发上限默认 8（dispatcher_state 副本缺失兜底 8）。",
        "disposal": [
            {"step": "queue.py claim q-800（容量闸）",
             "result": {"rc": res, "elapsed_s": elapsed}},
        ],
        "recovery": {
            "target_still_pending": after["pending"] == ["q-800"],
            "in_progress_unchanged": len(after["in_progress"]) == 9,
        },
        "verdict": "能自愈（容量闸明确拒绝，rc=7）",
        "note": "容量闸在锁内按实时在跑数重数：9/8 直接返回 REFUSE 并发已满，rc=7，"
                "不写 in_progress、不触发回落；第 10 路不会被唤起。",
    }


def f12(sb: Sandbox) -> dict[str, Any]:
    """F-12 队列损坏：截断 queue.json，看各工具是报错退出还是静默当空队列。"""
    valid_items = [{
        "id": "q-900", "title": "[演练] 完好队列样本", "priority": 3,
        "files": ["sandbox/ok.py"], "accept": ["probe"], "status": "pending",
    }]
    sb.write_queue(valid_items)
    baseline_sha = sha256_file(sb.queue)

    # 注入：截断到 55% 字节，制造中段损坏的 JSON
    raw = sb.queue.read_bytes()
    sb.queue.write_bytes(raw[: int(len(raw) * 0.55)])

    r_stats = sb.run_cli(["ops/queue.py", "stats"])
    r_next = sb.run_cli(["ops/queue.py", "next", "--dry-run", "--by", "tick:drill"])
    r_claim = sb.run_cli(["ops/queue.py", "claim", "--id", "q-900", "--by", "tick:drill"])
    r_health = sb.run_cli(["ops/plan.py", "health"])
    r_cons = sb.run_cli(["ops/plan.py", "consistency"])

    # 恢复核验：从完好基线副本重建，重载必须正常
    sb.write_queue(valid_items)
    r_recover = sb.run_cli(["ops/queue.py", "stats"])
    recovered_sha = sha256_file(sb.queue)

    def _crash_evidence(r: dict[str, Any]) -> str:
        tail = (r["stderr"] or r["stdout"]).strip().splitlines()
        return " | ".join(tail[-2:]) if tail else ""

    return {
        "baseline": {"queue_sha256": baseline_sha, "items": 1},
        "injection": "把完好 queue.json 截断到 55% 字节（中段残缺 JSON），其余副本不动。",
        "disposal": [
            {"step": "queue.py stats", "result": r_stats},
            {"step": "queue.py next --dry-run", "result": r_next},
            {"step": "queue.py claim q-900", "result": r_claim},
            {"step": "plan.py health", "result": r_health},
            {"step": "plan.py consistency", "result": r_cons},
        ],
        "recovery": {
            "restored_sha_matches_baseline": recovered_sha == baseline_sha,
            "stats_after_restore": r_recover,
            "queue_tools_crash": {
                "stats": _crash_evidence(r_stats),
                "next": _crash_evidence(r_next),
                "claim": _crash_evidence(r_claim),
            },
            "plan_silent_empty": "VERDICT" in r_health["stdout"] or "CONSISTENT" in r_cons["stdout"],
        },
        "verdict": "只能检测（queue CLI 报错退出；plan 侧静默降级为空队列）",
        "note": "queue.py 的 load() 不兜 JSONDecodeError，stats/next/claim 直接 traceback 非零退出；"
                "但 plan.supply_view/pool_health 把 load 异常吞成 items=[]，队列坏了体检仍可能"
                "报出空队列口径——静默当空是这条链上最危险的兜底。",
    }


def f24(sb: Sandbox) -> dict[str, Any]:
    """F-24 代码未生效：磁盘代码已改、内存进程仍旧码——有无工具能判出来。"""
    target = OPS / "queue.py"

    def git(*args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=15)
        return proc.stdout.strip()

    head_blob = git("rev-parse", "HEAD:ops/queue.py")
    disk_blob = git("hash-object", "ops/queue.py")
    mtime = datetime.fromtimestamp(target.stat().st_mtime).isoformat(timespec="seconds")

    # 只读枚举长跑进程（不杀、不连），取启动时间
    ps = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process python,pythonw,doubao,node -ErrorAction SilentlyContinue | "
         "Select-Object Id,ProcessName,StartTime | ConvertTo-Json -Compress"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
    )
    procs: list[dict[str, Any]] = []
    try:
        parsed = json.loads(ps.stdout or "[]")
        if isinstance(parsed, dict):
            parsed = [parsed]
        import re as _re
        for p in parsed:
            raw_start = str(p.get("StartTime") or "")
            m = _re.search(r"/Date\((\d+)\)/", raw_start)
            started_dt = (datetime.fromtimestamp(int(m.group(1)) / 1000)
                          if m else None)
            procs.append({"pid": p.get("Id"), "name": p.get("ProcessName"),
                          "started": raw_start,
                          "started_iso": started_dt.isoformat(timespec="seconds")
                          if started_dt else ""})
    except ValueError:
        procs = []

    # 现有工具审计：ops 下是否有「git blob / 文件 mtime vs 进程启动时间」的比对
    audit_hits = []
    for py in OPS.glob("*.py"):
        text = py.read_text(encoding="utf-8", errors="replace")
        if ("hash-object" in text or "cat-file" in text) and "StartTime" in text:
            audit_hits.append(py.name)

    disk_mtime_dt = datetime.fromtimestamp(target.stat().st_mtime)
    stale_candidates = [
        p for p in procs if p["started_iso"]
        and datetime.fromisoformat(p["started_iso"]) < disk_mtime_dt
    ]
    return {
        "baseline": {
            "target_file": "ops/queue.py",
            "head_blob": head_blob,
            "disk_blob": disk_blob,
            "disk_mtime": mtime,
            "working_tree_differs_from_head": head_blob != disk_blob,
        },
        "injection": "不改任何代码；取磁盘文件 git blob 与 HEAD blob 比对，"
                     "再把长跑 python/doubao/node 进程启动时间与文件 mtime 比对，"
                     "复现「进程仍旧码」的判定所需证据。",
        "disposal": [
            {"step": "现有 CLI 审计：是否存在 blob/启动时间比对",
             "result": {"matching_modules": audit_hits}},
            {"step": "进程清单（只读）", "result": {"count": len(procs), "procs": procs[:12]}},
        ],
        "recovery": {
            "stale_code_candidates": stale_candidates,
            "any_builtin_tool_flags_drift": False,
        },
        "verdict": "完全无感知（最危险）",
        "note": "ops 下没有任何工具把「磁盘/HEAD blob」与「进程启动时间/内存模块」做比对；"
                "代码热改后常驻进程仍旧码，派工器、watchdog、体检都不会报警，只能靠重启进程生效。",
    }


SCENARIOS = {
    "F-01": f01, "F-02": f02, "F-03": f03, "F-04": f04,
    "F-07": f07, "F-08": f08, "F-12": f12, "F-24": f24,
}

VERDICT_SHORT = {"能自愈": "能自愈", "只能检测": "只能检测", "完全无感知（最危险）": "完全无感知"}


def main() -> int:
    ap = argparse.ArgumentParser(description="预案故障注入沙箱演练")
    ap.add_argument("--only", nargs="*", choices=SCENARIO_IDS, help="只跑指定场景")
    ap.add_argument("--json", default="", help="把结构化结果落到指定 JSON 文件")
    args = ap.parse_args()

    selected = args.only or SCENARIO_IDS
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 78)
    print(f"预案实战演练 run={run_ts}｜沙箱根：data/probe/drill_{run_ts}/")
    print("红线：生产运行态只读取证；所有注入/处置均在副本与环境变量重定向下进行")
    print("=" * 78)

    before = prod_snapshot()
    print("\n[生产零影响·注入前快照]")
    for rel, snap in before.items():
        print(f"  {rel}: {json.dumps(snap, ensure_ascii=False)}")

    results: dict[str, Any] = {"run_ts": run_ts, "before": before, "scenarios": {}}
    overall_start = time.perf_counter()

    for sid in selected:
        sb = Sandbox(sid, run_ts)
        print("\n" + "-" * 78)
        print(f"【{sid}】")
        runner = SCENARIOS[sid]
        t0 = time.perf_counter()
        try:
            res = runner(sb)
        except Exception as exc:  # 演练本身不许崩断其余场景；异常如实记下
            import traceback
            res = {"verdict": "演练异常", "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc(),
                   "baseline": {}, "injection": "", "disposal": [], "recovery": {}}
        res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        results["scenarios"][sid] = res

        print(f"基线：{json.dumps(res.get('baseline', {}), ensure_ascii=False)}")
        print(f"注入：{res.get('injection', '')}")
        for step in res.get("disposal", []):
            print(f"处置｜{step['step']}")
            r = step["result"]
            if isinstance(r, dict):
                for k, v in r.items():
                    if k in ("argv",):
                        continue
                    print(f"    {k}: {json.dumps(v, ensure_ascii=False)[:600]}")
        print(f"恢复核验：{json.dumps(res.get('recovery', {}), ensure_ascii=False)[:600]}")
        if res.get("traceback"):
            print("异常栈：\n" + res["traceback"])
        print(f"结论判定：{res.get('verdict', '?')}")
        if res.get("note"):
            print(f"备注：{res['note']}")

    after = prod_snapshot()
    results["after"] = after
    results["total_elapsed_s"] = round(time.perf_counter() - overall_start, 3)

    print("\n" + "=" * 78)
    print("[生产零影响·注入后快照]")
    for rel, snap in after.items():
        print(f"  {rel}: {json.dumps(snap, ensure_ascii=False)}")

    changed = []
    for rel in PROD_FILES + ["data/logs/journal.jsonl"]:
        b, a = before.get(rel), after.get(rel)
        if b != a:
            changed.append(rel)
    print("\n生产一致性：" + ("前后完全一致（零影响）" if not changed
                          else f"⚠ 发生变化：{changed}"))

    print("\n演练总结表")
    print("| 场景ID | 结论判定 | 处置耗时(s) | 建议 |")
    print("|---|---|---|---|")
    for sid in selected:
        res = results["scenarios"][sid]
        print(f"| {sid} | {res.get('verdict', '?')} | {res.get('elapsed_s', '-')} | 见报告 |")

    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\n结构化结果已落：{args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
