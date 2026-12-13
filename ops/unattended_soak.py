"""ops/unattended_soak.py — 无人值守连续运行证据采样器（只读采集，不干预生产）

本线定位：**证据线**。只采快照、追加 jsonl、写自己的运行日志；不改队列、
不杀生产进程、不碰 strategy/。采样器自身用 pid 锁保证重复启动只有一个实例。

用法：
    python ops/unattended_soak.py --once            # 采一份快照就退出
    python ops/unattended_soak.py                  # 常驻，默认每 30s 一份
    python ops/unattended_soak.py --interval 60
    python ops/unattended_soak.py --stop           # 停止常驻采样器

快照落盘：reports/unattended_ops.jsonl（每行一条 JSON 快照）
采样器日志：data/logs/soak_<YYYY-MM-DD>.log（由启动脚本重定向，本脚本不自己写）

口径说明（2026-12-07 现场核实）：
- 派工器**没有独立心跳文件**；探活字段是 ops/.dispatcher_state.json 的
  `last_check_at`（约 10s 一刷）。`.dispatcher_wake` 是 0 字节唤醒信号，不是心跳。
- 「空槽」= 8 路里没有 in_progress 占用的数量 = MAX_PARALLEL - in_progress。
- 槽位曲线同时记 slots 文件条数与队列 in_progress 条数，差值即账目缺口曲线。
- 可干条数以 plan.py `pool_health()` 的 ready 为准（与 `plan.py health` 同源）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"
DATA_LOGS = ROOT / "data" / "logs"

QUEUE_JSON = OPS / "queue.json"
SLOTS_JSON = OPS / ".dispatcher_slots.json"
STATE_JSON = OPS / ".dispatcher_state.json"
DISPATCHER_LOCK = OPS / ".dispatcher.lock"
MAIN_LOG = DATA_LOGS / "dispatcher_main.log"

JSONL_OUT = ROOT / "reports" / "unattended_ops.jsonl"
# 采样器自身 pid 锁放 data/logs（运行态，随 data/ 整体忽略，不污染 ops/ 留档）
SOAK_PID = DATA_LOGS / ".unattended_soak.pid"

MAX_PARALLEL = 8  # 与 dispatcher.MAX_PARALLEL 硬上限一致，只用于空槽口径

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", OPS / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD


# ──────────────────────────────── 只读取数 ────────────────────────────────


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def queue_counts(qdata: Any) -> dict[str, int]:
    """队列各状态条数；items 缺失/损坏时全 0，不抛。"""
    items = (qdata or {}).get("items") or []
    counts = {"pending": 0, "in_progress": 0, "done": 0, "failed": 0, "total": len(items)}
    for it in items:
        status = str(it.get("status") or "")
        if status in counts:
            counts[status] += 1
    return counts


def slots_count(slots: Any) -> int:
    return len(slots) if isinstance(slots, list) else 0


def probe_state(state: Any) -> dict[str, Any]:
    """从 state.json 取探活字段；heartbeat_age_s 由 last_check_at 推算。"""
    if not isinstance(state, dict):
        state = {}
    last_check = state.get("last_check_at")
    age: float | None = None
    if last_check:
        try:
            age = time.time() - datetime.fromisoformat(str(last_check)).timestamp()
        except ValueError:
            age = None
    return {
        "last_check_at": last_check,
        "heartbeat_age_s": age,
        "last_action": state.get("last_action"),
        "last_reason": state.get("last_reason"),
        "last_supply_refill_at": state.get("last_supply_refill_at"),
    }


def _read_lock_pid() -> int | None:
    try:
        return int(DISPATCHER_LOCK.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


# ──────────────────────── 进程表（命令行匹配，不看端口/名字） ────────────────────────


def _norm_token(tok: str) -> str:
    return tok.strip().strip('"').replace("/", "\\").lower()


def is_dispatcher_loop_cmdline(line: str) -> bool:
    """命令行是否为「真的在跑 ops/dispatcher.py --loop」。

    两个坑（与 ops/dispatcher_guard.py 同口径）：
    1. tick 提示词原文里含 "ops/dispatcher.py 唤起的自动 tick"，只按子串会误判；
       所以要求 argv[0] 是 python*。
    2. 必须带 --loop（--status / --once / --revive 不算常驻派工器）。
    """
    line = line or ""
    if "dispatcher.py" not in line.lower():
        return False
    try:
        toks = shlex.split(line, posix=False)
    except ValueError:
        toks = line.split()
    if not toks:
        return False
    exe = Path(_norm_token(toks[0])).name
    if not exe.startswith("python"):
        return False
    args = toks[1:]
    if not args:
        return False
    first = _norm_token(args[0])
    if first in ("ops\\dispatcher.py", ".\\ops\\dispatcher.py"):
        # 相对路径启动（`python.exe ops/dispatcher.py --loop`）是 dispatcher_guard
        # 2026-12-08 假归属冲突的同因：argv[1] 没有前导分隔符。
        return "--loop" in toks
    if not any(_norm_token(t).endswith("\\ops\\dispatcher.py") for t in args):
        return False
    return "--loop" in toks


def _run(cmd: list[str], timeout: int) -> tuple[int, str]:
    try:
        proc = _proc().run(
            cmd, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, repr(exc)


def process_table() -> list[dict[str, Any]]:
    """进程表 [{pid, ppid, cmdline}]。直走 PowerShell CIM（不再调 wmic，避免拉起外部控制台）。"""
    rows: list[dict[str, Any]] = []
    rc, out = _run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CommandLine"
         " | ConvertTo-Json -Compress"],
        timeout=120,
    )
    if rc != 0 or not out:
        return []
    try:
        data = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return []
    for row in data if isinstance(data, list) else [data]:
        try:
            rows.append({
                "pid": int(row.get("ProcessId") or 0),
                "ppid": int(row.get("ParentProcessId") or 0),
                "cmdline": str(row.get("CommandLine") or ""),
            })
        except (TypeError, ValueError):
            continue
    return rows


def dispatcher_instances(table: list[dict[str, Any]]) -> dict[str, Any]:
    """命令行命中的 pid，按父子链去重成实例 root；进程表拿不到时 instances=None。"""
    parent: dict[int, int] = {}
    disp: dict[int, int] = {}
    for row in table:
        try:
            pid = int(row.get("pid") or 0)
            ppid = int(row.get("ppid") or 0)
        except (TypeError, ValueError, KeyError):
            continue
        if pid <= 0:
            continue
        parent[pid] = ppid
        if is_dispatcher_loop_cmdline(str(row.get("cmdline") or "")):
            disp[pid] = ppid

    def root_of(pid: int) -> int:
        cur, seen = pid, {pid}
        while True:
            pp = disp.get(cur) or parent.get(cur) or 0
            if pp in disp and pp not in seen:
                seen.add(pp)
                cur = pp
                continue
            return cur

    roots = sorted({root_of(pid) for pid in disp})
    return {
        "pids": sorted(disp),
        "ppids": {str(k): v for k, v in disp.items()},
        "roots": roots,
        "instances": len(roots) if table else None,
    }


# ──────────────────────── 供给侧健康（plan.py 同源口径） ────────────────────────


def load_plan_health() -> dict[str, Any]:
    """在进程内加载 plan.py 并取 pool_health()；只读，不触发 fill/refill。"""
    spec = importlib.util.spec_from_file_location("ops_plan_soak", OPS / "plan.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 ops/plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pool_health()


def health_summary(h: dict[str, Any]) -> dict[str, Any]:
    keys = ["ready", "floor", "ok", "open", "queued", "blocked",
            "ready_open", "ready_queued", "ready_manual",
            "deferred_queued", "gated", "injectable"]
    return {k: h.get(k) for k in keys}


# ──────────────────────── 主日志增量事件解析 ────────────────────────

_REFILL_RE = re.compile(r"REFILL \+(\d+)")
_LAUNCH_RE = re.compile(r"launch｜(q-\S+).*→ pid (\d+)")
_MISMATCH_RE = re.compile(r"warn｜slot_task_mismatch｜(.*)")


def parse_log_events(lines: list[str]) -> list[dict[str, Any]]:
    """识别 refill/+N、launch、claim、mismatch 记录；无法归类的行不进证据。"""
    events: list[dict[str, Any]] = []
    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        m = _REFILL_RE.search(line)
        if m:
            events.append({"kind": "refill", "added": int(m.group(1)), "detail": line.strip()})
            continue
        m = _LAUNCH_RE.search(line)
        if m:
            events.append({"kind": "launch", "task": m.group(1),
                           "pid": int(m.group(2)), "detail": line.strip()})
            continue
        if "claim" in line.lower():
            events.append({"kind": "claim", "detail": line.strip()})
            continue
        if _MISMATCH_RE.search(line):
            events.append({"kind": "mismatch", "detail": line.strip()})
    return events


def read_new_log_lines(path: Path, offset: int) -> tuple[list[str], int]:
    """读第 offset 行之后的新行；日志被轮转/截断（总行数<offset）时从头重读。

    偏移按**行数**计，避开 Windows 文本模式 \n→\r\n 带来的字节/字符错位。
    """
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return [], offset
    if len(lines) < offset:
        offset = 0
    return lines[offset:], len(lines)


def last_log_offset() -> int:
    """从上一份快照取已读行数，避免每次启动把整份主日志重扫一遍。"""
    if not JSONL_OUT.exists():
        return 0
    last: str | None = None
    try:
        with JSONL_OUT.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = line
        if last:
            return int(json.loads(last).get("log_offset") or 0)
    except (OSError, ValueError, TypeError):
        return 0
    return 0


# ──────────────────────── 快照组装与落盘 ────────────────────────


def build_snapshot() -> dict[str, Any]:
    errors: list[str] = []

    qdata = _read_json(QUEUE_JSON)
    qc = queue_counts(qdata)

    slots = _read_json(SLOTS_JSON)
    slot_n = slots_count(slots)

    state = _read_json(STATE_JSON)
    probe = probe_state(state)

    inst: dict[str, Any] = {"pids": [], "ppids": {}, "roots": [], "instances": None}
    try:
        inst = dispatcher_instances(process_table())
    except Exception as exc:  # noqa: BLE001 —— 采样器不能因为取数失败而崩
        errors.append(f"process_table: {exc!r}")

    health: dict[str, Any] | None = None
    try:
        health = health_summary(load_plan_health())
    except Exception as exc:  # noqa: BLE001
        errors.append(f"plan_health: {exc!r}")

    prev_offset = last_log_offset()
    new_lines, new_offset = read_new_log_lines(MAIN_LOG, prev_offset)
    events = parse_log_events(new_lines)

    claimable = health.get("ready") if health else None
    empty_slots = MAX_PARALLEL - qc["in_progress"]

    return {
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ts_epoch": time.time(),
        "sampler_pid": os.getpid(),
        "dispatcher": {**inst, "lock_pid": _read_lock_pid()},
        "probe": probe,
        "queue": qc,
        "slots": {"count": slot_n, "in_progress": qc["in_progress"],
                  "gap": slot_n - qc["in_progress"]},
        "health": health,
        "claimable": claimable,
        "empty_slots": empty_slots,
        "refill_events": events,
        "log_offset": new_offset,
        "errors": errors,
    }


def append_snapshot(snap: dict[str, Any]) -> None:
    JSONL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with JSONL_OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ──────────────────────── 采样器自身 pid 锁（幂等单实例） ────────────────────────


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def lock_decision(existing: int | None, self_pid: int, alive: bool) -> tuple[str, int | None]:
    """纯判断：已有活实例 → ('busy', 持有者)；否则 → ('run', 本 pid)。

    单独拆出来是为了让单测不碰文件系统、不调 os.kill（本机在并发负载下
    偶发线程/文件句柄阻塞，证据采样器的锁决策必须可离线复算）。
    """
    if existing and alive:
        return "busy", existing
    return "run", self_pid


def acquire_sampler_lock() -> tuple[bool, int | None]:
    """拿到锁返回 (True, 本 pid)；已有活实例返回 (False, 持有者 pid)。"""
    existing: int | None = None
    if SOAK_PID.exists():
        try:
            existing = int(SOAK_PID.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            existing = None
    action, holder = lock_decision(existing, os.getpid(),
                                   bool(existing and _pid_alive(existing)))
    if action == "busy":
        return False, holder
    SOAK_PID.write_text(str(os.getpid()), encoding="utf-8")
    return True, os.getpid()


def release_sampler_lock() -> None:
    try:
        SOAK_PID.unlink()
    except OSError:
        pass


def stop_sampler() -> int:
    if not SOAK_PID.exists():
        print("无采样器锁文件，采样器未在运行")
        return 0
    try:
        pid = int(SOAK_PID.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        print("采样器锁文件损坏，已清理")
        release_sampler_lock()
        return 1
    if not _pid_alive(pid):
        release_sampler_lock()
        print(f"pid {pid} 已不在，清理锁文件")
        return 0
    os.kill(pid, signal.SIGTERM)
    time.sleep(1)
    release_sampler_lock()
    print(f"已停止采样器 pid {pid}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="无人值守连续运行证据采样器（只读）")
    ap.add_argument("--interval", type=int, default=30, help="常驻采样间隔秒")
    ap.add_argument("--once", action="store_true", help="采一份快照就退出")
    ap.add_argument("--stop", action="store_true", help="停止常驻采样器")
    args = ap.parse_args(argv)

    if args.stop:
        return stop_sampler()

    if args.once:
        snap = build_snapshot()
        append_snapshot(snap)
        print(json.dumps(snap, ensure_ascii=False))
        return 0

    ok, holder = acquire_sampler_lock()
    if not ok:
        print(f"采样器已在运行（pid {holder}），本进程退出")
        return 0
    try:
        while True:
            snap = build_snapshot()
            append_snapshot(snap)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        release_sampler_lock()


if __name__ == "__main__":
    raise SystemExit(main())
