"""ops/cycle.py — 轮次边界熄火 + 统一启动（ROUND_PROTOCOL §9）。

stop=§9.1 熄火六步；start=§9.2 统一启动七步；status 只读。标准库依赖；
队列归还口径对齐 queue.py release/relinquish；不删 queue.json 历史与 journal。
退出码：0 成功；2 配额/参数非法；7 STILL_RUNNING: <pids>；8 INSTANCE_EXISTS: <pid>。

    python ops/cycle.py stop  [--drain-timeout 900] [--force-after-timeout] [--root PATH]
    python ops/cycle.py start [--policy ops/slot_policy.json] [--wait 120] [--root PATH]
    python ops/cycle.py status [--json] [--root PATH]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

RC_OK, RC_SCHEMA, RC_STILL_RUNNING, RC_INSTANCE_EXISTS = 0, 2, 7, 8
RC_PAUSED, RC_NEED_RELEASE = 5, 10
STOP_MAX_AGE_S = 900

# §9.0 关键模块：mtime 晚于派工器启动时间即需走熄火+统一启动。
KEY_MODULES = ["dispatcher.py", "queue.py", "plan.py", "orchestrator.py",
               "proc.py", "round.py", "cycle.py", "submit.py"]

DEFAULT_POLICY: dict[str, Any] = {
    "version": 1, "max_parallel": 8,
    "lanes": {"orchestrate": 1, "research": 5, "ops": 2},
    "orchestrate_hold_timeout_s": 3600, "round_close_timeout_s": 7200,
}


# ---------------------------------------------------------------- 路径 / JSON

def resolve_root(cli_root: str | None) -> Path:
    if cli_root:
        return Path(cli_root).resolve()
    env = os.environ.get("AQS_CYCLE_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[1]


def paths(root: Path) -> dict[str, Path]:
    ops, logdir, rounds = root / "ops", root / "data" / "logs", root / "data" / "rounds"
    return {"ops": ops, "queue": ops / "queue.json", "slots": ops / ".dispatcher_slots.json",
            "state": ops / ".dispatcher_state.json", "lock": ops / ".dispatcher.lock",
            "stop": ops / ".dispatcher.stop", "policy": ops / "slot_policy.json",
            "logdir": logdir, "rounds": rounds, "journal": logdir / "journal.jsonl"}


def _iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _ts_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 进程枚举
# 归并口径照抄 dispatcher_guard.py：命令行命中 + 父子链归根，一棵树只算一个实例。

def _pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259
    finally:
        k32.CloseHandle(handle)


def _root_marker(root: Path | None) -> str:
    if root is None:
        return ""
    return str(root.resolve()).replace("/", "\\").lower()


def _norm_token(tok: str) -> str:
    return tok.strip().strip('"').replace("/", "\\").lower()


def is_dispatcher_cmdline(line: str, root: Path | None = None) -> bool:
    line = line or ""
    if "dispatcher.py" not in line.lower():
        return False
    marker = _root_marker(root)
    if marker and marker not in line.replace("/", "\\").lower():
        return False
    try:
        toks = shlex.split(line, posix=False)
    except ValueError:
        toks = line.split()
    if not toks:
        return False
    if not Path(_norm_token(toks[0])).name.startswith("python"):
        return False
    return any(_norm_token(t).endswith("ops\\dispatcher.py") for t in toks[1:])


def process_table() -> list[dict[str, Any]]:
    if os.name != "nt":
        return []
    ps = ("Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,"
          "CommandLine | ConvertTo-Json -Compress")
    try:
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=120, stdin=subprocess.DEVNULL)
        out = (proc.stdout or "").strip()
        if proc.returncode != 0 or not out:
            return []
        data = json.loads(out.splitlines()[-1])
    except (subprocess.TimeoutExpired, ValueError, OSError, IndexError):
        return []
    rows: list[dict[str, Any]] = []
    for row in data if isinstance(data, list) else [data]:
        try:
            rows.append({"pid": int(row.get("ProcessId") or 0),
                         "ppid": int(row.get("ParentProcessId") or 0),
                         "cmdline": str(row.get("CommandLine") or "")})
        except (TypeError, ValueError):
            continue
    return rows


def instance_trees(rows: list[dict[str, Any]] | None = None,
                    root: Path | None = None) -> dict[str, Any]:
    rows = process_table() if rows is None else rows
    parent: dict[int, int] = {}
    disp: dict[int, int] = {}
    for r in rows:
        try:
            pid, ppid = int(r.get("pid") or 0), int(r.get("ppid") or 0)
        except (TypeError, ValueError):
            continue
        if pid <= 0:
            continue
        parent[pid] = ppid
        if is_dispatcher_cmdline(str(r.get("cmdline") or ""), root):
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
    return {"roots": roots, "pids": sorted(disp), "parent": parent,
            "dispatcher": disp, "checked": bool(rows)}


def descendants(parent: dict[int, int], root: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for pid, ppid in parent.items():
        children.setdefault(ppid, []).append(pid)
    seen, stack, out = {root}, [root], []
    while stack:
        for ch in children.get(stack.pop(), []):
            if ch not in seen:
                seen.add(ch)
                out.append(ch)
                stack.append(ch)
    return out


# ---------------------------------------------------------------- 锁 / 停止信号

def read_lock_payload(lock: Path) -> dict[str, Any]:
    try:
        raw = lock.read_text(encoding="utf-8").strip()
    except OSError:
        return {"pid": 0, "epoch": None, "ts": None, "raw": "", "legacy": True}
    parts = raw.split("|")
    try:
        pid = int(parts[0])
    except (ValueError, IndexError):
        pid = 0
    epoch = float(parts[1]) if len(parts) >= 2 else None
    ts = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
    return {"pid": pid, "epoch": epoch, "ts": ts, "raw": raw, "legacy": len(parts) < 2}


def read_stop_signal(stop: Path) -> dict[str, Any]:
    """BOM / 损坏 / 超龄 / pid 已死 → stale；active=True 才是新鲜有效信号。"""
    if not stop.exists():
        return {"active": False, "stale": False, "reason": "无停止信号", "meta": None}
    raw = stop.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return {"active": False, "stale": True, "reason": "带 BOM，按陈旧信号处理", "meta": None}
    try:
        meta = json.loads(raw.decode("utf-8").strip())
        at = datetime.fromisoformat(str(meta.get("at")))
        pid = meta.get("pid")
    except (ValueError, TypeError, AttributeError):
        return {"active": False, "stale": True, "reason": "无有效时间戳，按陈旧处理", "meta": None}
    age = (datetime.now() - at).total_seconds()
    if age > STOP_MAX_AGE_S:
        return {"active": False, "stale": True, "reason": f"信号陈旧 {age:.0f}s", "meta": meta}
    if pid and not _pid_alive(int(pid)):
        return {"active": False, "stale": True, "reason": f"pid {pid} 已不存活", "meta": meta}
    return {"active": True, "stale": False, "reason": "新鲜 stop 信号", "meta": meta}


# ---------------------------------------------------------------- pause（§11）

def read_pause(root: Path) -> dict[str, Any]:
    """读人工暂停标记；cycle.py 只读，不写。过期不删文件，只判 expired。"""
    p = paths(root)["ops"] / ".dispatcher.pause"
    if not p.exists():
        return {"exists": False, "expired": False, "until": None, "by": None,
                "reason": None, "remaining_s": None}
    meta = read_json(p, {})
    until = meta.get("until")
    remaining: float | None = None
    expired = False
    if until:
        try:
            exp = datetime.fromisoformat(str(until))
            remaining = (exp - datetime.now()).total_seconds()
            expired = remaining <= 0
        except (ValueError, TypeError):
            expired = False
    return {"exists": True, "expired": expired, "until": until,
            "by": meta.get("by"), "reason": meta.get("reason"),
            "remaining_s": round(remaining, 1) if remaining is not None else None}


# ---------------------------------------------------------------- 进程启动时间

def _proc_started_at(pid: int) -> str | None:
    """派工器根进程启动时间（ISO）；拿不到返回 None。"""
    if os.name != "nt" or not pid:
        return None
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' | "
             "Select-Object -ExpandProperty CreationDate"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30, stdin=subprocess.DEVNULL)
        out = (proc.stdout or "").strip()
        if not out:
            return None
        return datetime.fromisoformat(out.splitlines()[0].strip()).isoformat(timespec="seconds")
    except (subprocess.TimeoutExpired, ValueError, OSError, IndexError):
        return None


# ---------------------------------------------------------------- §9.0 release-check

def release_check(root: Path) -> dict[str, Any]:
    """只读判定是否需要熄火+统一启动（§9.0）。不执行任何停启动作。"""
    state = read_json(paths(root)["state"], {})
    trees = _live_dispatchers(root)
    started_iso = _proc_started_at(trees["roots"][0]) if trees["roots"] else None
    if not started_iso:
        # 进程已退出：回落到 state 持久化的上一轮启动时间（dispatcher 写）。
        started_iso = state.get("started_at")
    started_epoch: float | None = None
    if started_iso:
        try:
            started_epoch = datetime.fromisoformat(str(started_iso)).timestamp()
        except ValueError:
            started_epoch = None

    stale: list[str] = []
    for mod in KEY_MODULES:
        f = paths(root)["ops"] / mod
        if f.exists() and started_epoch and f.stat().st_mtime > started_epoch:
            stale.append(mod)

    n_ip = len(in_progress_items(load_queue(root)["items"]))
    n_slots = len(load_slots(root))
    diff = n_slots - n_ip
    streak_missing = "reconcile_fail_streak" not in state
    try:
        streak = int(state.get("reconcile_fail_streak") or 0)
    except (TypeError, ValueError):
        streak = 0

    reasons: list[str] = []
    if stale:
        reasons.append("关键模块 mtime 晚于派工器进程启动时间")
    if diff > 0 and streak >= 2:
        reasons.append("槽位账与队列 in_progress 差 >0 且 reconcile 连续 2 轮未收口")

    return {"need_release": "yes" if reasons else "no", "reason": reasons,
            "stale_modules": stale, "process_started_at": started_iso,
            "slots_vs_inprogress_diff": diff,
            "reconcile_streak_missing": streak_missing}



def load_queue(root: Path) -> dict[str, Any]:
    data = read_json(paths(root)["queue"], None)
    return data if isinstance(data, dict) and isinstance(data.get("items"), list) else {"items": []}


def in_progress_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if str(i.get("status") or "") == "in_progress"]


def release_lease(root: Path, task_id: str, reason: str, by: str = "cycle:stop") -> bool:
    """release/relinquish 口径归还：回 pending、清认领字段、留 interrupted 标记。"""
    qp = paths(root)["queue"]
    with _file_lock(qp.parent / ".queue.lock"):
        data = load_queue(root)
        target = next((i for i in data["items"] if str(i.get("id") or "") == task_id), None)
        if target is None or str(target.get("status") or "") != "in_progress":
            return False
        target["status"] = "pending"
        target["interrupted"] = True
        target["interrupted_at"] = _iso()
        target["note"] = (target.get("note") or "") + f" | {_iso()} interrupted：{reason}"
        target["claimed_by"] = target["claimed_at"] = target["holder_pid"] = None
        target.pop("lease_renewed", None)
        target.pop("lease_renewed_at", None)
        write_json_atomic(qp, data)
    _journal_event(root, f"EVT=relinquish by={by} id={task_id} rc={RC_OK} at={_iso()}｜{reason}")
    return True


def _file_lock(lock_path: Path):
    class _L:
        def __init__(self, path: Path):
            self.path, self.fh = path, None

        def __enter__(self) -> "_L":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = self.path.open("a+b")
            self.fh.seek(0)
            deadline = time.time() + 30.0
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return self
                except OSError:
                    if time.time() >= deadline:
                        raise
                    time.sleep(0.1)

        def __exit__(self, *exc: Any) -> None:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            finally:
                self.fh.close()
    return _L(lock_path)


# ---------------------------------------------------------------- 台账 / 槽位 / 日志

def merge_state(root: Path, **patch: Any) -> dict[str, Any]:
    """读改写合并运行态台账：已有字段（launches/assigned/budget_today…）保留。"""
    sp = paths(root)["state"]
    st = read_json(sp, {})
    if not isinstance(st, dict):
        st = {}
    st.update(patch)
    write_json_atomic(sp, st)
    return st


def load_slots(root: Path) -> list[dict[str, Any]]:
    slots = read_json(paths(root)["slots"], None)
    return slots if isinstance(slots, list) else []


def save_slots(root: Path, slots: list[dict[str, Any]]) -> None:
    write_json_atomic(paths(root)["slots"], slots)


def _journal_event(root: Path, line: str) -> None:
    jp = paths(root)["journal"]
    try:
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- 配额 / 轮次

def validate_policy(policy: dict[str, Any]) -> list[str]:
    """§2 硬不变量校验；返回错误清单（空 = 合法）。"""
    errs: list[str] = []
    try:
        maxp = int(policy.get("max_parallel", 0))
    except (TypeError, ValueError):
        return ["max_parallel 不是整数"]
    lanes = policy.get("lanes") or {}
    if not isinstance(lanes, dict):
        return ["lanes 不是对象"]
    try:
        counts = {k: int(v) for k, v in lanes.items()}
    except (TypeError, ValueError):
        return ["lane 配额不是整数"]
    if counts.get("orchestrate", 0) != 1:
        errs.append("orchestrate 配额必须恒为 1，不得为 0 或被调整掉")
    if sum(counts.values()) > maxp:
        errs.append(f"sum(lanes)={sum(counts.values())} > max_parallel={maxp}")
    research = counts.get("research", 0)
    if any(lane != "orchestrate" and research < c for lane, c in counts.items()):
        errs.append("research 必须是配额最大的主推车道")
    return errs


def load_policy(root: Path, policy_arg: str | None) -> tuple[dict[str, Any], list[str]]:
    p = Path(policy_arg) if policy_arg else paths(root)["policy"]
    if policy_arg and not p.exists():
        return DEFAULT_POLICY, [f"policy 文件不存在：{p}"]
    if not p.exists():
        return dict(DEFAULT_POLICY), []
    data = read_json(p, None)
    if not isinstance(data, dict):
        return DEFAULT_POLICY, ["policy 文件不是 JSON 对象"]
    return data, []


def current_round(root: Path) -> int:
    rp = paths(root)
    cur = read_json(rp["rounds"] / "current.json", None)
    if isinstance(cur, dict) and cur.get("round"):
        try:
            return int(cur["round"])
        except (TypeError, ValueError):
            pass
    existing: list[int] = []
    if rp["rounds"].exists():
        for d in rp["rounds"].iterdir():
            if d.is_dir() and d.name.startswith("round-"):
                try:
                    existing.append(int(d.name.split("-")[1]))
                except (ValueError, IndexError):
                    continue
    return max(existing + [0]) + 1


# ================================================================ §9.1 熄火

def _live_dispatchers(root: Path) -> dict[str, Any]:
    return instance_trees(root=root)


def stop_checks(root: Path, trees: dict[str, Any]) -> dict[str, Any]:
    slots = load_slots(root)
    stop = paths(root)["stop"]
    stopped = sorted(paths(root)["ops"].glob(".dispatcher.stopped.*"))
    tick_pids: list[int] = []
    for rp in trees["roots"]:
        tick_pids.extend(descendants(trees["parent"], rp))
    return {"dispatcher_procs": len(trees["pids"]), "tick_procs": len(tick_pids),
            "slots_empty": slots == [],
            "stop_consumed": (not stop.exists()) and bool(stopped), "tick_pids": tick_pids}


def cmd_stop(root: Path, drain_timeout: float, force_after_timeout: bool) -> int:
    p = paths(root)
    trees = _live_dispatchers(root)
    lock = read_lock_payload(p["lock"])
    lock_alive = bool(lock["pid"] and _pid_alive(lock["pid"]))
    slots = load_slots(root)
    original_slots = list(slots)
    n_ip = len(in_progress_items(load_queue(root)["items"]))

    # §9.3 幂等：已停系统空操作。
    if (not trees["pids"] and not lock_alive and not slots and n_ip == 0
            and not read_stop_signal(p["stop"])["active"]):
        print("already_stopped｜无派工器实例、无持锁存活、槽位为空、队列无在跑", flush=True)
        return RC_OK

    stale = read_stop_signal(p["stop"])
    if stale["stale"]:
        _retire_stop(root, p["stop"], f"陈旧信号先消费：{stale['reason']}")

    # §9.1.1 写停止信号（json.dumps 无 BOM，不直接 kill）。
    cur_pid = lock["pid"] or (trees["roots"][0] if trees["roots"] else 0)
    p["stop"].parent.mkdir(parents=True, exist_ok=True)
    p["stop"].write_text(json.dumps({"at": _iso(), "pid": cur_pid}, ensure_ascii=False),
                         encoding="utf-8")
    print(f"[1/6] 已写停止信号 {p['stop'].name}（pid={cur_pid}）", flush=True)

    # §9.1.2 等在跑任务自然收口，上限 drain_timeout_s。
    deadline = time.monotonic() + max(0.0, float(drain_timeout))
    drained = False
    while True:
        if not load_slots(root) and not in_progress_items(load_queue(root)["items"]):
            drained = True
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)

    if not drained:
        print(f"[2/6] drain {drain_timeout}s 未收口，进入超时归还流程", flush=True)
        # §9.1.3 标 interrupted 并按 release/relinquish 归还；禁止 pid=None 僵尸槽位。
        for slot in load_slots(root):
            task = str(slot.get("task") or "")
            if task:
                release_lease(root, task, "drain 超时，轮次边界熄火归还")
        slots_now = load_slots(root)
        zombies = [s for s in slots_now if s.get("pid") is None]
        if zombies:
            print(f"[3/6] 摘除 {len(zombies)} 条 pid=None 僵尸槽位（备份先行）", flush=True)
            for z in zombies:
                _journal_event(root, f"EVT=reclaim by=cycle:stop id={z.get('task')} "
                                     f"rc={RC_OK}｜僵尸槽位 pid=None，已摘账")
        save_slots(root, [s for s in slots_now if s.get("pid") is not None])
    else:
        print("[2/6] 任务已自然收口", flush=True)

    # §9.1.4 停进程树（父子链归根去重，一棵树一个实例）。
    killed: list[int] = []
    for pid in trees["roots"] + trees["pids"]:
        killed.extend(_kill_tree(pid))
    print(f"[4/6] 已停进程树：{sorted(set(killed))}" if killed else "[4/6] 无存活进程树需停",
          flush=True)

    # §9.1.5 备份原始槽位账后清空为 []。
    if original_slots:
        bak = p["ops"] / f".dispatcher_slots.bak_{_ts_stamp()}.json"
        write_json_atomic(bak, original_slots)
        print(f"[5/6] 槽位账备份 {bak.name} 后清空", flush=True)
    save_slots(root, [])

    _retire_stop(root, p["stop"], "熄火收口，停止信号已消费")
    merge_state(root, phase="stopped", slots=[], pid=None, updated_at=_iso())

    # §9.1.6 熄火校验四项逐项输出。
    trees_after = _live_dispatchers(root)
    checks = stop_checks(root, trees_after)
    print("[6/6] 熄火校验：", flush=True)
    print(f"  dispatcher 进程数 = {checks['dispatcher_procs']}（期望 0）", flush=True)
    print(f"  tick 任务进程数 = {checks['tick_procs']}（期望 0）", flush=True)
    print(f"  slots = {'[]' if checks['slots_empty'] else '非空'}（期望 []）", flush=True)
    print(f"  stop 信号已消费 = {checks['stop_consumed']}", flush=True)
    if checks["dispatcher_procs"] or checks["tick_procs"]:
        print(f"STILL_RUNNING: {trees_after['pids'] + checks['tick_pids']}", flush=True)
        return RC_STILL_RUNNING
    return RC_OK


def _kill_tree(pid: int) -> list[int]:
    if not pid or not _pid_alive(pid):
        return []
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired, OSError):
            pass
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    return [pid]


def _retire_stop(root: Path, stop: Path, reason: str) -> None:
    if not stop.exists():
        return
    target = stop.parent / f".dispatcher.stopped.{_ts_stamp()}"
    try:
        stop.rename(target)
    except OSError:
        try:
            stop.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
    _journal_event(root, f"EVT=stop_consumed｜{reason}")


# ================================================================ §9.2 统一启动

def _lane_occupancy(items: list[dict[str, Any]], slots: list[dict[str, Any]]) -> dict[str, int]:
    by_id = {str(i.get("id")): i for i in items}
    occ: dict[str, int] = {}
    for s in slots:
        lane = str((by_id.get(str(s.get("task") or "")) or {}).get("lane") or "research")
        occ[lane] = occ.get(lane, 0) + 1
    for i in in_progress_items(items):
        occ.setdefault(str(i.get("lane") or "research"), 0)
    return occ


def _missing_lanes(policy: dict[str, Any], occ: dict[str, int]) -> list[str]:
    return [lane for lane, want in (policy.get("lanes") or {}).items()
            if occ.get(lane, 0) < int(want)]


def _spawn_dispatcher(root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    """带日志重定向启动（禁止哑巴进程）；隐藏窗口、脱离父进程。"""
    p = paths(root)
    logdir = p["logdir"]
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%H%M%S")
    out_log, err_log = logdir / f"dispatcher_{stamp}.log", logdir / f"dispatcher_{stamp}.err.log"

    venv_py = root / ".venv" / "Scripts" / ("pythonw.exe" if os.name == "nt" else "python")
    exe = venv_py if venv_py.exists() else Path(sys.executable)
    if os.name == "nt" and not venv_py.exists():
        pw = exe.with_name("pythonw.exe")
        if pw.exists():
            exe = pw

    cmd = [str(exe), "-u", str(p["ops"] / "dispatcher.py"), "--loop",
           "--max-parallel", str(int(policy.get("max_parallel", 8)))]
    env = dict(os.environ)
    env.pop("ASTOCK_DISPATCHED", None)
    env.setdefault("PYTHONIOENCODING", "utf-8")

    flags = 0
    si = None
    if os.name == "nt":
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        flags |= getattr(subprocess, "DETACHED_PROCESS", 0)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0

    fh_out, fh_err = out_log.open("ab"), err_log.open("ab")
    try:
        proc = subprocess.Popen(cmd, cwd=str(root), stdin=subprocess.DEVNULL,
                                stdout=fh_out, stderr=fh_err, env=env,
                                creationflags=flags, startupinfo=si)
    finally:
        fh_out.close()
        fh_err.close()
    return {"pid": proc.pid, "out_log": str(out_log), "err_log": str(err_log)}


def cmd_start(root: Path, policy_arg: str | None, wait: float,
              force: bool = False, force_by: str | None = None,
              clear_pause: bool = False) -> int:
    p = paths(root)

    # §9.2.1 先跑 9.1 熄火校验；有残留 rc=7，不许带病启动。
    trees = _live_dispatchers(root)
    slots = load_slots(root)
    stop_active = read_stop_signal(p["stop"])["active"]
    tick_pids: list[int] = []
    for rp in trees["roots"]:
        tick_pids.extend(descendants(trees["parent"], rp))
    residual = trees["pids"] + tick_pids
    if residual or slots or stop_active:
        print(f"STILL_RUNNING: {residual}", flush=True)
        return RC_STILL_RUNNING

    # §11 人工暂停：未过期且未显式 --clear-pause → rc=5，不许启动。
    pause = read_pause(root)
    who = force_by or os.environ.get("USERNAME") or "operator"
    if pause["exists"] and pause["expired"]:
        # 过期不删文件，归档为 .expired.<ts> 并留痕（不阻塞启动）。
        src = p["ops"] / ".dispatcher.pause"
        dst = p["ops"] / f".dispatcher.pause.expired.{_ts_stamp()}"
        try:
            src.rename(dst)
        except OSError:
            pass
        _journal_event(root, f"EVT=pause_archived by={who} until={pause['until']}")
        print("[pause] 过期暂停标记已归档", flush=True)
    elif pause["exists"] and not pause["expired"]:
        if not clear_pause:
            print(f"PAUSED: until={pause['until']} by={pause['by']}", flush=True)
            return RC_PAUSED
        (p["ops"] / ".dispatcher.pause").unlink(missing_ok=True)
        _journal_event(root, f"EVT=pause_cleared by={who}")
        print("[pause] 已按人工指示清除暂停标记", flush=True)

    # §9.2.2 单实例锁：已有实例存活 rc=8。
    lock = read_lock_payload(p["lock"])
    if lock["pid"] and _pid_alive(lock["pid"]):
        print(f"INSTANCE_EXISTS: {lock['pid']}", flush=True)
        return RC_INSTANCE_EXISTS

    # §9.2.3 配额合法性（§2 不变量），不合法 rc=2。
    policy, load_errs = load_policy(root, policy_arg)
    errs = validate_policy(policy) + load_errs
    if errs:
        for e in errs:
            print(f"POLICY_INVALID: {e}", flush=True)
        return RC_SCHEMA

    # §9.0 发布闸：release-check 命中且未显式 --force → rc=10，不产生任何进程。
    rel = release_check(root)
    if rel["need_release"] == "yes" and not force:
        print(f"RELEASE_REQUIRED: {rel['stale_modules']}", flush=True)
        return RC_NEED_RELEASE

    # §9.2.4 带日志重定向启动。
    proc_info = _spawn_dispatcher(root, policy)
    print(f"[4/7] 已拉起派工器 pid={proc_info['pid']}｜stdout={proc_info['out_log']}"
          f"｜stderr={proc_info['err_log']}", flush=True)

    # §9.2.5 wait 内达到各车道目标配额；达到即成功，不死等 8/8。
    deadline = time.monotonic() + max(0.0, float(wait))
    reached = False
    occ: dict[str, int] = {}
    while time.monotonic() < deadline:
        occ = _lane_occupancy(load_queue(root)["items"], load_slots(root))
        if not _missing_lanes(policy, occ):
            reached = True
            break
        time.sleep(0.5)

    slots_now = load_slots(root)
    occ = _lane_occupancy(load_queue(root)["items"], slots_now)
    missing = _missing_lanes(policy, occ)
    try:
        err_log_empty = Path(proc_info["err_log"]).stat().st_size == 0
    except OSError:
        err_log_empty = False

    round_n = current_round(root)
    rdir = p["rounds"] / f"round-{round_n:03d}"
    rdir.mkdir(parents=True, exist_ok=True)
    start_record = {
        "pid": proc_info["pid"], "tree_pids": sorted(set(trees["pids"] + [proc_info["pid"]])),
        "started_at": _iso(), "policy": policy, "slots": slots_now,
        "err_log_empty": err_log_empty,
        "forced": bool(force),
        "forced_by": force_by or (os.environ.get("USERNAME") if force else None),
        "release_check": rel,
    }
    write_json_atomic(rdir / "start.json", start_record)
    print(f"[6/7] start.json 落盘：{rdir / 'start.json'}", flush=True)

    if not reached:
        # §9.2.7 未达配额：记 start_degraded，不重试、不强行补派。
        detail = (f"EVT=start_degraded round={round_n} "
                  f"want={json.dumps(policy.get('lanes') or {}, ensure_ascii=False)} "
                  f"got={json.dumps(occ, ensure_ascii=False)} "
                  f"missing_lanes={json.dumps(missing, ensure_ascii=False)}")
        _journal_event(root, detail)
        print(f"[7/7] start_degraded｜缺车道：{missing}｜占用={occ}", flush=True)
    else:
        print(f"[5/7] 已达车道配额｜占用={occ}", flush=True)

    merge_state(root, pid=proc_info["pid"], phase="running",
                started_at=start_record["started_at"], slots=slots_now, updated_at=_iso())
    return RC_OK


# ================================================================ status（只读）

def cmd_release_check(root: Path) -> int:
    result = release_check(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return RC_NEED_RELEASE if result["need_release"] == "yes" else RC_OK


def cmd_status(root: Path, as_json: bool) -> int:
    p = paths(root)
    trees = _live_dispatchers(root)
    lock = read_lock_payload(p["lock"])
    slots = load_slots(root)
    occ = _lane_occupancy(load_queue(root)["items"], slots)
    policy, _ = load_policy(root, None)
    stop = read_stop_signal(p["stop"])
    pause = read_pause(root)

    start_records: list[dict[str, Any]] = []
    if p["rounds"].exists():
        for d in sorted(p["rounds"].iterdir()):
            sj = d / "start.json"
            if sj.exists():
                start_records.append({"round": d.name, "record": read_json(sj, {})})
    stopped = sorted(p["ops"].glob(".dispatcher.stopped.*"))

    report = {
        "instance": {"roots": trees["roots"], "pids": trees["pids"], "checked": trees["checked"],
                     "lock_pid": lock["pid"],
                     "lock_alive": bool(lock["pid"] and _pid_alive(lock["pid"]))},
        "lanes": {"occupancy": occ, "policy": policy.get("lanes", {})},
        "slots_count": len(slots), "slots": slots,
        "stop_signal": {"exists": p["stop"].exists(), "active": stop["active"],
                        "reason": stop["reason"]},
        "last_start": start_records[-1] if start_records else None,
        "last_stop": stopped[-1].name if stopped else None,
        "pause": pause,
    }
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return RC_OK

    print(f"实例树：roots={report['instance']['roots']} pids={report['instance']['pids']}"
          f"｜锁 pid={lock['pid']} alive={report['instance']['lock_alive']}")
    print(f"车道占用/配额：{occ} / {policy.get('lanes', {})}")
    print(f"slots 条数：{len(slots)}")
    print(f"停止信号：{'存在（' + stop['reason'] + '）' if p['stop'].exists() else '无'}")
    if pause["exists"]:
        if pause["expired"]:
            print(f"暂停：已于 {pause['until']} 过期（文件保留，判失效）")
        else:
            print(f"暂停：until={pause['until']} by={pause['by']} 剩余 {pause['remaining_s']}s")
    else:
        print("暂停：无")
    if report["last_start"]:
        print(f"最近 start：{report['last_start']['round']}｜"
              f"pid={report['last_start']['record'].get('pid')}")
    else:
        print("最近 start：无")
    print(f"最近 stop：{report['last_stop'] or '无'}")
    return RC_OK


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="轮次边界熄火与统一启动（§9）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s_stop = sub.add_parser("stop")
    s_stop.add_argument("--drain-timeout", type=float, default=900)
    s_stop.add_argument("--force-after-timeout", action="store_true")
    s_stop.add_argument("--root", default="")
    s_start = sub.add_parser("start")
    s_start.add_argument("--policy", default="")
    s_start.add_argument("--wait", type=float, default=120)
    s_start.add_argument("--force", action="store_true",
                        help="人工明确要求：跳过 release-check 并在 start.json 记 forced")
    s_start.add_argument("--force-by", default=None)
    s_start.add_argument("--clear-pause", action="store_true",
                        help="清除人工暂停标记后继续启动")
    s_start.add_argument("--root", default="")
    s_rel = sub.add_parser("release-check", help="§9.0 只读判定是否需要熄火+统一启动")
    s_rel.add_argument("--root", default="")
    s_status = sub.add_parser("status")
    s_status.add_argument("--json", action="store_true")
    s_status.add_argument("--root", default="")

    args = ap.parse_args(argv)
    root = resolve_root(args.root or None)
    if args.cmd == "stop":
        return cmd_stop(root, args.drain_timeout, args.force_after_timeout)
    if args.cmd == "start":
        return cmd_start(root, args.policy or None, args.wait, args.force,
                         args.force_by, args.clear_pause)
    if args.cmd == "release-check":
        return cmd_release_check(root)
    return cmd_status(root, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
