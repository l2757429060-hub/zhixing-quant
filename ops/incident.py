"""ops/incident.py — 失效模式诊断与安全自愈引擎。

``diagnose`` 只读逐条检查已知失效模式（30s 内出全量结论，网络/进程类带短超时）；
``heal`` 只对安全白名单内的簿记问题处置，默认 dry-run，须显式 ``--apply`` 才真改；
``status`` 一句话总览。

安全红线（写进代码）：本模块不存在 kill 进程、改生产参数、删历史数据、写
``strategy/`` 的动作；摘僵尸租约只走 ``queue.release_lease`` 合法接口，槽位只经
``dispatcher.save_slots`` 落盘；处置幂等（二跑 already_ok），双留痕
``data/logs/incident.log`` + journal ``EVT=heal`` 行。接线由调度线决定，本文件不注册任何钩子。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
OPS = Path(__file__).resolve().parent

QUEUE_ENV, SLOTS_ENV, STATE_ENV, LOGDIR_ENV = (
    "INCIDENT_QUEUE_PATH", "INCIDENT_SLOTS_PATH", "INCIDENT_STATE_PATH", "INCIDENT_LOG_DIR")


def _queue_path() -> Path:
    return Path(os.environ.get(QUEUE_ENV) or (OPS / "queue.json"))


def _slots_path() -> Path:
    return Path(os.environ.get(SLOTS_ENV) or (OPS / ".dispatcher_slots.json"))


def _state_path() -> Path:
    return Path(os.environ.get(STATE_ENV) or (OPS / ".dispatcher_state.json"))


def _log_dir() -> Path:
    return Path(os.environ.get(LOGDIR_ENV) or (ROOT / "data" / "logs"))


INCIDENT_LOG = _log_dir() / "incident.log"

#: 安全自愈白名单：只碰明显错的簿记（僵尸租约 / 断流告警 / 僵尸槽位）。
SAFE_HEAL: frozenset[str] = frozenset({"F-02", "F-05", "F-07"})

IDLE_ROUNDS = 3
FAMINE_WINDOW_MIN = 30
LAUNCH_GAP_MIN = 5
EMPTY_FILES_STUCK_MIN = 5
LOG_STALE_MIN = 10
DISK_MIN_FREE_PCT = 10.0
LOG_DIR_LIMIT_BYTES = 2 * 1024 ** 3
NET_TIMEOUT_SEC = 2
PROC_ENUM_TIMEOUT_SEC = 6

OK, SUSPECT, CONFIRMED = "OK", "SUSPECT", "CONFIRMED"
_PLACEHOLDERS = {"none", "null", "nil", "n/a", "na", "-", "—", "–", "tbd", "未声明"}

_MODULE_CACHE: dict[str, Any] = {}


def _sibling(name: str, filename: str) -> Optional[Any]:
    if name in _MODULE_CACHE:
        return _MODULE_CACHE[name]
    path = OPS / filename
    if not path.exists():
        _MODULE_CACHE[name] = None
        return None
    try:
        spec = importlib.util.spec_from_file_location(f"incident_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"incident_{name}"] = mod
        spec.loader.exec_module(mod)
        _MODULE_CACHE[name] = mod
        return mod
    except Exception as exc:  # noqa: BLE001 —— 兄弟模块失败不许搞挂诊断
        _MODULE_CACHE[name] = None
        _MODULE_CACHE[f"{name}_err"] = f"{type(exc).__name__}: {exc}"
        return None


def _now() -> datetime:
    return datetime.now()


def _parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _age_min(value: Any) -> Optional[float]:
    ts = _parse_ts(value)
    return None if ts is None else ((_now() - ts).total_seconds() / 60.0)


def _alive(pid: Any) -> bool:
    qmod = _sibling("queue", "queue.py")
    if not pid or qmod is None:
        return False
    try:
        return bool(qmod.pid_alive(int(pid)))
    except Exception:  # noqa: BLE001
        return False


@dataclass
class Snapshot:
    queue_data: Optional[dict[str, Any]] = None
    queue_error: Optional[str] = None
    slots: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    plan_view: Optional[dict[str, Any]] = None
    plan_error: Optional[str] = None
    dispatch: dict[str, Any] = field(default_factory=dict)
    journal_recent: list[str] = field(default_factory=list)

    def items(self) -> list[dict[str, Any]]:
        return list((self.queue_data or {}).get("items") or [])

    def running(self) -> list[dict[str, Any]]:
        return [i for i in self.items() if str(i.get("status") or "") == "in_progress"]

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {str(i.get("id") or ""): i for i in self.items()}

    def in_progress_ids(self) -> set[str]:
        return {str(i.get("id")) for i in self.running()}

    def max_parallel(self) -> int:
        try:
            cap = int(self.state.get("max_parallel") or 0)
            if cap > 0:
                return cap
        except (TypeError, ValueError):
            pass
        qmod = _sibling("queue", "queue.py")
        if qmod is not None:
            try:
                return int(qmod.max_parallel())
            except Exception:  # noqa: BLE001
                pass
        return 8

    @classmethod
    def load(cls) -> "Snapshot":
        snap = cls()
        try:
            snap.queue_data = json.loads(_queue_path().read_text(encoding="utf-8"))
            snap.queue_data.setdefault("items", [])
            snap.queue_data.setdefault("meta", {})
        except FileNotFoundError:
            snap.queue_error = "queue.json 不存在"
        except (ValueError, OSError) as exc:
            snap.queue_error = f"{type(exc).__name__}: {exc}"
        try:
            data = json.loads(_slots_path().read_text(encoding="utf-8"))
            snap.slots = [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
        except (OSError, ValueError):
            snap.slots = []
        try:
            snap.state = json.loads(_state_path().read_text(encoding="utf-8"))
            if not isinstance(snap.state, dict):
                snap.state = {}
        except (OSError, ValueError):
            snap.state = {}
        plan_mod = _sibling("plan", "plan.py")
        if plan_mod is not None:
            try:
                snap.plan_view = plan_mod.supply_view()
            except Exception as exc:  # noqa: BLE001
                snap.plan_error = f"{type(exc).__name__}: {exc}"
        disp_mod = _sibling("dispatcher", "dispatcher.py")
        if disp_mod is not None:
            try:
                snap.dispatch = disp_mod.read_state(ROOT) or {}
            except Exception:  # noqa: BLE001
                snap.dispatch = {}
        try:
            journal_path = _log_dir() / "journal.jsonl"
            snap.journal_recent = journal_path.read_text(
                encoding="utf-8", errors="replace").splitlines()[-2000:]
        except OSError:
            snap.journal_recent = []
        return snap


@dataclass
class CheckResult:
    id: str
    title: str
    status: str = OK
    summary: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    needs_human: bool = True
    suggestion: str = ""
    heal_kind: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "status": self.status,
                "summary": self.summary, "evidence": self.evidence,
                "needs_human": self.needs_human, "suggestion": self.suggestion,
                "heal_kind": self.heal_kind}


def _empty_files(files: Any) -> bool:
    if files is None:
        return True
    if isinstance(files, dict):
        return not files
    if isinstance(files, (list, tuple, set)):
        cleaned = [str(f).strip() for f in files if str(f).strip()]
        return not cleaned or all(f.lower() in _PLACEHOLDERS for f in cleaned)
    return str(files).strip().lower() in _PLACEHOLDERS


def _normalize_owner(by: str) -> str:
    s = (by or "").strip()
    for prefix in ("tick:", "tick-"):
        if s.startswith(prefix):
            return s[len(prefix):]
    return s


def _claimable(snap: Snapshot) -> int:
    return int(snap.dispatch.get("claimable") or (snap.plan_view or {}).get("claimable") or 0)


def check_f01(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-01", "无 files 声明任务独占全仓")
    running = snap.running()
    empty = [i for i in running if _empty_files(i.get("files"))]
    claimable = _claimable(snap)
    evidence = {"empty_files_tasks": [str(i.get("id")) for i in empty],
                "claimable": claimable, "running": len(running)}
    if not empty:
        res.summary = "在跑任务均有 files 声明"
        res.evidence = evidence
        return res
    stuck = [round(_age_min(i.get("claimed_at")) or 0.0, 1) for i in empty]
    evidence["stuck_min"], evidence["files_sample"] = stuck, [repr(i.get("files")) for i in empty[:3]]
    if claimable >= 3 and len(running) <= 2 and any(m >= EMPTY_FILES_STUCK_MIN for m in stuck):
        res.status = CONFIRMED
        res.summary = (f"{empty[0].get('id')} files 为空占位，挡住 {claimable} 条可干，"
                       f"在跑仅 {len(running)}/{snap.max_parallel()} 已持续 {max(stuck):.1f} 分钟")
    elif claimable >= 3 and len(running) <= 2:
        res.status = SUSPECT
        res.summary = "空 files 在跑且有货、槽位有空余，观察是否已持续 ≥5 分钟"
    else:
        res.summary = "空 files 在跑，但负载/槽位条件未同时成立"
    res.suggestion = "独占规则改动归抢通线；本引擎只标记+告警，不放宽规则"
    res.evidence = evidence
    return res


def _own_lease_death(item: dict[str, Any]) -> Optional[str]:
    holder = item.get("holder_pid") or 0
    try:
        holder = int(holder)
    except (TypeError, ValueError):
        holder = 0
    if holder <= 0:
        return None
    return None if _alive(holder) else "pid_dead"


def check_f02(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-02", "僵尸 in_progress 租约")
    qmod = _sibling("queue", "queue.py")
    dead: list[dict[str, Any]] = []
    for item in snap.running():
        death = None
        if qmod is not None:
            try:
                death = qmod.lease_death(item)
            except Exception:  # noqa: BLE001
                death = None
        death = death or _own_lease_death(item)
        if death:
            dead.append({"id": str(item.get("id")), "death": death,
                         "holder_pid": item.get("holder_pid"),
                         "claimed_by": item.get("claimed_by")})
    res.evidence = {"dead": dead, "count": len(dead)}
    if dead:
        res.status = CONFIRMED
        res.summary = f"{len(dead)} 条在跑租约宿主已死/超租约：{', '.join(d['id'] for d in dead)}"
        res.needs_human, res.heal_kind = False, "release_lease"
    else:
        res.summary = "在跑租约宿主均可探活或未超硬线"
    return res


def check_f03(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-03", "供给口径背离（plan vs dispatcher）")
    plan_n, disp_n = (snap.plan_view or {}).get("claimable"), snap.dispatch.get("claimable")
    res.evidence = {"plan_claimable": plan_n, "dispatcher_claimable": disp_n}
    if plan_n is None or disp_n is None:
        res.summary = "供给侧模块未就绪，本次不做口径对照"
        return res
    if int(plan_n) != int(disp_n):
        res.status = CONFIRMED
        res.summary = f"plan claimable={plan_n} 与 dispatcher 可派={disp_n} 不一致"
        res.suggestion = "核对两侧过滤器（not_before / defer_until / files 冲突闸）是否同源"
    else:
        res.summary = f"两侧可派口径一致（claimable={plan_n}）"
    return res


def check_f04(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-04", "假 idle（有货却空转）")
    claimable = _claimable(snap)
    idle_rounds = int(snap.state.get("idle_rounds") or 0)
    last_action = str(snap.state.get("last_action") or "")
    res.evidence = {"claimable": claimable, "idle_rounds": idle_rounds, "last_action": last_action}
    if claimable <= 0:
        res.summary = "当前无可干条目，idle 属正常"
    elif idle_rounds >= IDLE_ROUNDS:
        res.status = CONFIRMED
        res.summary = f"连续 {idle_rounds} 轮 idle 但 claimable={claimable}>0"
    elif last_action in ("wait", "idle", "blocked"):
        res.status = SUSPECT
        res.summary = f"最近动作 {last_action} 且有货 {claimable} 条，观察轮次是否累积"
    else:
        res.summary = "未见连续空转迹象"
    return res


def _famine_alert_seen(snap: Snapshot) -> bool:
    window = _now() - timedelta(minutes=FAMINE_WINDOW_MIN)
    for line in snap.journal_recent:
        if not any(tag in line for tag in ("FAMINE", "famine", "饥荒")):
            continue
        try:
            ts = _parse_ts(json.loads(line).get("ts"))
            if ts is None or ts >= window:
                return True
        except ValueError:
            return True
    return False


def check_f05(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-05", "真饥荒（告警缺失可自动补发）")
    view = snap.plan_view
    if view is None:
        res.summary = "供给侧模块未就绪，跳过饥荒判定"
        res.evidence = {"plan_error": snap.plan_error}
        return res
    famine = int(view.get("claimable") or 0) == 0 and \
        int(view.get("dispatchable") or 0) < int(view.get("floor") or 1)
    res.evidence = {"claimable": view.get("claimable"), "dispatchable": view.get("dispatchable"),
                    "floor": view.get("floor"), "ready": view.get("ready")}
    if not famine:
        res.summary = f"未处于饥荒（dispatchable={view.get('dispatchable')}/floor={view.get('floor')}）"
        return res
    alerted = _famine_alert_seen(snap)
    res.evidence["alert_emitted"] = alerted
    if alerted:
        res.summary = "饥荒已在窗口内发过告警"
    else:
        res.status = CONFIRMED
        res.summary = "真饥荒但 journal 内未见饥荒告警，可自动补发一条"
        res.needs_human, res.heal_kind = False, "famine_alert"
    return res


def check_f06(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-06", "换血后不认领（疑似 halted 语义未重置）")
    pid = snap.state.get("pid")
    hb_age, gap = _age_min(snap.state.get("updated_at")), _age_min(snap.state.get("last_launch_at"))
    goods = int((snap.plan_view or {}).get("dispatchable") or snap.dispatch.get("claimable") or 0) > 0
    res.evidence = {"pid": pid, "alive": _alive(pid),
                    "heartbeat_age_min": round(hb_age, 1) if hb_age is not None else None,
                    "launch_gap_min": round(gap, 1) if gap is not None else None,
                    "goods": goods, "last_action": snap.state.get("last_action"),
                    "last_reason": snap.state.get("last_reason")}
    if not _alive(pid):
        res.summary = "派工器进程不在（另见 F-09/F-02）"
        return res
    if hb_age is not None and hb_age <= 1.0 and gap is not None and gap >= LAUNCH_GAP_MIN and goods:
        res.status = CONFIRMED
        res.summary = (f"pid {pid} 存活、心跳 {round(hb_age, 1)} 分钟内，"
                       f"但 {round(gap, 1)} 分钟零 launch 且有货 {goods} 条")
        res.suggestion = "疑似 halted/阻塞语义未随换血重置；人工确认后重启派工器，本引擎不杀进程"
    else:
        res.summary = "未见活进程空转不认领迹象"
    return res


def _zombie_slots(snap: Snapshot) -> list[dict[str, Any]]:
    in_prog = snap.in_progress_ids()
    out: list[dict[str, Any]] = []
    for row in snap.slots:
        task = str(row.get("task") or "")
        try:
            pid = int(row.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid <= 0 and task and task not in in_prog:
            out.append(row)
    return out


def check_f07(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-07", "drain 超时僵尸槽位")
    zombies = _zombie_slots(snap)
    res.evidence = {"zombies": [{k: r.get(k) for k in ("task", "pid", "log")} for r in zombies],
                    "residual": snap.state.get("residual") or []}
    if zombies:
        res.status = CONFIRMED
        res.summary = f"{len(zombies)} 条僵尸槽位：" + ", ".join(str(r.get("task")) for r in zombies)
        res.needs_human, res.heal_kind = False, "prune_slot"
    else:
        res.summary = "槽位表无 pid=null 的失账条目"
    return res


def check_f08(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-08", "超卖（在跑超过并发上限）")
    running, cap = snap.running(), snap.max_parallel()
    res.evidence = {"in_progress": len(running), "max_parallel": cap,
                    "tasks": [str(i.get("id")) for i in running]}
    if len(running) > cap:
        res.status = CONFIRMED
        res.summary = f"在跑 {len(running)} > 并发上限 {cap}（超卖）"
        res.suggestion = "人工定位多余实例；本引擎不杀进程、不自动收口任务"
    else:
        res.summary = f"在跑 {len(running)}/{cap}，未超并发"
    return res


def _norm_token(tok: str) -> str:
    return tok.strip().strip('"').replace("/", "\\").lower()


def _is_dispatcher_cmdline(line: str) -> bool:
    """真在跑 ops/dispatcher.py：argv[0] 是 python*，且参数末尾命中 \\ops\\dispatcher.py。"""
    line = line or ""
    if not line or "dispatcher.py" not in line.lower():
        return False
    try:
        toks = shlex.split(line, posix=False)
    except ValueError:
        toks = line.split()
    if not toks:
        return False
    if not Path(_norm_token(toks[0])).name.startswith("python"):
        return False
    return any(_norm_token(t).endswith("\\ops\\dispatcher.py")
               or _norm_token(t) == "ops\\dispatcher.py" for t in toks[1:])


def _process_table() -> list[dict[str, Any]]:
    """进程表 [{pid, ppid, cmdline}]；拿不到返回空列表（不猜 0）。"""
    ps = ("Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CommandLine"
          " | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                             capture_output=True, text=True, timeout=PROC_ENUM_TIMEOUT_SEC,
                             check=False)
        data = json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else []
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError):
        return []
    if isinstance(data, dict):
        data = [data]
    rows: list[dict[str, Any]] = []
    for r in data if isinstance(data, list) else []:
        try:
            rows.append({"pid": int(r.get("ProcessId") or 0),
                         "ppid": int(r.get("ParentProcessId") or 0),
                         "cmdline": str(r.get("CommandLine") or "")})
        except (TypeError, ValueError):
            continue
    return rows


def _instance_roots(rows: list[dict[str, Any]]) -> list[int]:
    """按父子链向上归根：同一棵树里的 launcher/child 算一个实例。"""
    parent: dict[int, int] = {}
    disp: dict[int, int] = {}
    for r in rows:
        pid, ppid = r["pid"], r["ppid"]
        if pid <= 0:
            continue
        parent[pid] = ppid
        if _is_dispatcher_cmdline(r["cmdline"]):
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

    return sorted({root_of(pid) for pid in disp})


def check_f09(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-09", "多实例派工器")
    rows = _process_table()
    roots = _instance_roots(rows)
    tree_pids = [r["pid"] for r in rows if _is_dispatcher_cmdline(r["cmdline"])]
    lock_pid = snap.state.get("pid")
    res.evidence = {"roots": roots, "tree_pids": tree_pids, "lock_pid": lock_pid}
    if len(roots) > 1:
        res.status = CONFIRMED
        res.summary = f"检测到 {len(roots)} 棵独立实例树：root pid {roots}"
        res.suggestion = "建议保留持锁/最新实例，人工停掉其余；本引擎不杀进程"
    else:
        res.summary = f"归并后实例数={len(roots)}（启动器/子进程同树计一个），未见多开"
    return res


def check_f10(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-10", "写锁异常")
    glock = _sibling("gitlock", "gitlock.py")
    payload: dict[str, Any] = {}
    if glock is not None:
        try:
            payload = glock.status_payload(by="incident") or {}
        except Exception as exc:  # noqa: BLE001
            payload = {"error": f"{type(exc).__name__}: {exc}"}
    state = payload.get("state") or "free"
    res.evidence = {"gitlock": payload}
    # 只报三类真异常：pid 不存在 / epoch 不符 / 超 STALE；别人正常持有不算异常。
    if state in ("free", "healthy"):
        res.summary = "写锁正常持有或空闲"
    elif state in ("stale", "pid_reused"):
        res.status = CONFIRMED
        res.summary = f"写锁 {state}：{payload.get('reason') or '可回收状态'}"
    elif state in ("pid_missing", "pid_reused_young"):
        res.status = SUSPECT
        res.summary = f"写锁 {state}：{payload.get('reason') or '需人工确认'}"
    else:
        res.summary = f"写锁状态 {state}，不判异常"
    return res


def _previous_queue_count() -> Optional[int]:
    candidates: list[Path] = []
    for pat in ("queue.json.bak*", "queue.*.json", "queue.json.*"):
        candidates.extend(OPS.glob(pat))
    for bdir in (ROOT / "backups", ROOT / "data" / "archive"):
        if bdir.exists():
            candidates.extend(bdir.glob("queue*.json"))
    best: Optional[tuple[float, int]] = None
    for path in candidates:
        try:
            n = len(json.loads(path.read_text(encoding="utf-8")).get("items") or [])
            mt = path.stat().st_mtime
            if best is None or mt > best[0]:
                best = (mt, n)
        except (OSError, ValueError, AttributeError):
            continue
    return best[1] if best else None


def check_f12(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-12", "队列损坏")
    if snap.queue_error:
        res.status = CONFIRMED
        res.summary = f"queue.json 解析失败：{snap.queue_error}"
        res.suggestion = "人工从最近备份恢复；本引擎绝不自动覆盖 queue.json"
        res.evidence = {"error": snap.queue_error}
        return res
    prev = _previous_queue_count()
    res.evidence = {"current": len(snap.items()), "previous": prev}
    if prev and prev > 0:
        drop = 1.0 - len(snap.items()) / prev
        res.evidence["drop_pct"] = round(drop * 100, 1)
        if drop > 0.20:
            res.status = CONFIRMED
            res.summary = f"队列条数骤降 {drop*100:.1f}%（{prev} → {len(snap.items())}）"
            res.suggestion = "核对是否误清；需要时从备份恢复，禁止自动回写"
            return res
    res.summary = f"队列可读，条数 {len(snap.items())}（上次 {prev or '未知'}）"
    return res


def check_f13(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-13", "槽位/队列不一致")
    running, slot_tasks = snap.running(), [str(r.get("task") or "") for r in snap.slots]
    extras = [t for t in slot_tasks if t and t not in snap.in_progress_ids()]
    missing = [str(i.get("id")) for i in running if str(i.get("id")) not in set(slot_tasks)]
    res.evidence = {"slots": len(snap.slots), "in_progress": len(running),
                   "slot_extra": extras, "in_progress_missing_slot": missing}
    if len(snap.slots) != len(running):
        res.status = CONFIRMED
        res.summary = f"槽位 {len(snap.slots)} ≠ 在跑 {len(running)}；多记 {len(extras)}，缺记 {len(missing)}"
    else:
        res.summary = f"槽位与在跑一致（{len(running)}）"
    return res


def check_f14(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-14", "归属缺失/错配")
    done_ids = {str(i.get("id")) for i in snap.items()
                if str(i.get("status") or "") in ("done", "failed", "cancelled")}
    problems: list[dict[str, Any]] = []
    for item in snap.running():
        tid, by = str(item.get("id") or ""), str(item.get("claimed_by") or "")
        ref = _normalize_owner(by)
        if ref and ref in done_ids and ref != tid:
            problems.append({"id": tid, "kind": "claims_done_task", "claimed_by": by, "done_task": ref})
        holder = item.get("holder_pid") or 0
        try:
            holder = int(holder)
        except (TypeError, ValueError):
            holder = 0
        if holder > 0:
            for row in snap.slots:
                if int(row.get("pid") or 0) == holder and str(row.get("task")) not in ("", tid):
                    problems.append({"id": tid, "kind": "holder_slot_mismatch",
                                     "holder_pid": holder, "slot_task": row.get("task")})
                    break
    res.evidence = {"problems": problems, "count": len(problems)}
    if problems:
        res.status = CONFIRMED
        res.summary = f"{len(problems)} 条归属存疑：" + "; ".join(
            f"{p['id']}({p['kind']})" for p in problems[:5])
        res.suggestion = "人工核对认领链；归属不清的租约不要直接收口"
    else:
        res.summary = "在跑任务认领归属自洽"
    return res


def check_f15(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-15", "日志断流")
    alive = _alive(snap.state.get("pid"))
    stale: list[dict[str, Any]] = []
    freshest: Optional[float] = None
    for name in ("dispatcher_main.log", "watchdog.log", "dispatcher_stdout.log"):
        p = _log_dir() / name
        if not p.exists():
            continue
        age = _age_min(p.stat().st_mtime)
        if age is not None:
            freshest = age if freshest is None else min(freshest, age)
            if age > LOG_STALE_MIN:
                stale.append({"log": name, "age_min": round(age, 1)})
    res.evidence = {"pid": snap.state.get("pid"), "alive": alive, "stale": stale,
                    "freshest_age_min": round(freshest, 1) if freshest is not None else None}
    if alive and stale:
        res.status = CONFIRMED
        res.summary = f"派工器存活但日志 {len(stale)} 份超 {LOG_STALE_MIN} 分钟未更新"
        res.suggestion = "核对进程是否卡在 I/O 或子进程等待；本引擎不重启进程"
    else:
        res.summary = "日志更新正常，或进程已不存活"
    return res


_CRITICAL_MODULES = ("pandas", "numpy")


def check_f16(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-16", "依赖缺失")
    missing = [m for m in _CRITICAL_MODULES if _import_fails(m)]
    res.evidence = {"missing": missing, "checked": list(_CRITICAL_MODULES)}
    if missing:
        res.status = CONFIRMED
        res.summary = f"关键模块 import 失败：{', '.join(missing)}"
        res.suggestion = "在对应 venv 内补齐依赖；勿在生产参数上绕路"
    else:
        res.summary = "关键依赖均可 import"
    return res


def _import_fails(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return False
    except ImportError:
        return True


def _git_proxy() -> Optional[str]:
    try:
        out = subprocess.run(["git", "config", "--get", "http.https://github.com.proxy"],
                             capture_output=True, text=True, timeout=NET_TIMEOUT_SEC, check=False)
        val = out.stdout.strip()
        if val:
            return val
        out = subprocess.run(["git", "config", "--get", "http.proxy"],
                             capture_output=True, text=True, timeout=NET_TIMEOUT_SEC, check=False)
        return out.stdout.strip() or None
    except (subprocess.TimeoutExpired, OSError):
        return None


def check_f17(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-17", "死代理")
    proxy = _git_proxy()
    res.evidence = {"proxy": proxy}
    if not proxy or "7890" not in proxy:
        res.summary = "git 未配置 7890 代理"
        return res
    try:
        with socket.create_connection(("127.0.0.1", 7890), timeout=NET_TIMEOUT_SEC):
            reachable = True
    except OSError:
        reachable = False
    res.evidence["reachable"] = reachable
    if not reachable:
        res.status = CONFIRMED
        res.summary = f"git 代理 {proxy} 端口 7890 不通（死代理）"
        res.suggestion = ("一次性绕过：git -c http.https://github.com.proxy= fetch "
                          "<remote> <branch>；恢复代理后再清配置")
    else:
        res.summary = "7890 代理端口可连"
    return res


def check_f19(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-19", "磁盘/句柄压力")
    evidence: dict[str, Any] = {}
    try:
        usage = shutil.disk_usage(str(ROOT))
        evidence["disk_free_pct"] = round(usage.free / usage.total * 100, 1)
        evidence["disk_free_gb"] = round(usage.free / 1024 ** 3, 1)
    except OSError as exc:
        evidence["disk_error"] = str(exc)
    log_bytes = 0
    log_dir = _log_dir()
    if log_dir.exists():
        for p in log_dir.rglob("*"):
            try:
                if p.is_file():
                    log_bytes += p.stat().st_size
            except OSError:
                continue
    evidence["logs_mb"] = round(log_bytes / 1024 ** 2, 1)
    low_disk = evidence.get("disk_free_pct") is not None and evidence["disk_free_pct"] < DISK_MIN_FREE_PCT
    big_logs = log_bytes > LOG_DIR_LIMIT_BYTES
    res.evidence = evidence
    if low_disk or big_logs:
        res.status = CONFIRMED
        res.summary = ("磁盘剩余偏低" if low_disk else "") + \
            ("；" if low_disk and big_logs else "") + ("data/logs 体积超限" if big_logs else "")
        res.suggestion = "清理归档/旧日志释放空间；禁止删除在跑任务的台账与历史数据"
    else:
        res.summary = "磁盘与日志体积在阈值内"
    return res


def check_f24(snap: Snapshot) -> CheckResult:
    res = CheckResult("F-24", "代码未生效（需换血）")
    started = _parse_ts(snap.state.get("started_at"))
    evidence: dict[str, Any] = {"started_at": snap.state.get("started_at")}
    changed: list[str] = []
    for fname in ("dispatcher.py", "queue.py"):
        p = OPS / fname
        if not p.exists():
            continue
        mtime = datetime.fromtimestamp(p.stat().st_mtime)
        evidence[fname + "_mtime"] = mtime.isoformat(timespec="seconds")
        if started is not None and mtime > started:
            changed.append(fname)
    res.evidence = evidence
    if started is None:
        res.summary = "无派工器启动时间基线，跳过代码新鲜度比对"
    elif changed:
        # 并行开发期文件 mtime 持续新于启动时间属正常（本来就等下次换血生效），
        # 只给 SUSPECT 提示；升级 CONFIRMED 需「已 commit 且队列标注待生效」或
        # 「同一文件连续 N 小时 mtime 变而进程未重启」等更强证据。
        res.status = SUSPECT
        res.summary = (f"磁盘代码 {', '.join(changed)} 晚于进程启动 "
                       f"{started.isoformat(timespec='seconds')}，待下次换血生效（提示，非故障）")
        res.suggestion = "排期换血重启派工器；比对口径以 tree/blob 为准，不以 commit sha 为准"
    else:
        res.summary = "运行中进程加载的磁盘代码未见滞后改动"
    return res


CHECKS: list[tuple[str, Callable[[Snapshot], CheckResult]]] = [
    ("F-01", check_f01), ("F-02", check_f02), ("F-03", check_f03),
    ("F-04", check_f04), ("F-05", check_f05), ("F-06", check_f06),
    ("F-07", check_f07), ("F-08", check_f08), ("F-09", check_f09),
    ("F-10", check_f10), ("F-12", check_f12), ("F-13", check_f13),
    ("F-14", check_f14), ("F-15", check_f15), ("F-16", check_f16),
    ("F-17", check_f17), ("F-19", check_f19), ("F-24", check_f24),
]


def diagnose() -> list[CheckResult]:
    snap = Snapshot.load()
    return [fn(snap) for _, fn in CHECKS]


@dataclass
class HealAction:
    fid: str
    action: str
    before: str
    after: str
    result: str  # ok | refused | dry_run
    reason: str = ""
    target: str = ""

    def line(self) -> str:
        base = (f"HEAL｜{self.fid}｜action={self.action}｜before={self.before}｜"
                f"after={self.after}｜result={self.result}")
        return base + (f"｜reason={self.reason}" if self.reason else "")


def _trail(action: HealAction, evt: str, rc: int) -> None:
    try:
        INCIDENT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with INCIDENT_LOG.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"{_now().isoformat(timespec='seconds')} {action.line()}\n")
    except OSError:
        pass
    line = (f"EVT={evt} by=incident id={action.target or action.fid} "
            f"rc={rc} at={_now().isoformat(timespec='seconds')}")
    try:
        qmod = _sibling("queue", "queue.py")
        if qmod is not None:
            qmod.evt_log(evt, "incident", action.target or action.fid, rc,
                         reason=action.reason, detail=action.line())
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        jmod = _sibling("journal", "journal.py")
        if jmod is not None:
            jmod.append_plaintext(line)
    except Exception:  # noqa: BLE001
        pass


def _heal_f02(snap: Snapshot, apply: bool) -> list[HealAction]:
    qmod = _sibling("queue", "queue.py")
    out: list[HealAction] = []
    for item in snap.running():
        death = None
        if qmod is not None:
            try:
                death = qmod.lease_death(item)
            except Exception:  # noqa: BLE001
                death = None
        death = death or _own_lease_death(item)
        if not death:
            continue
        tid, holder = str(item.get("id")), item.get("holder_pid") or 0
        before = f"in_progress holder_pid={holder} claimed_by={item.get('claimed_by')}"
        if not apply:
            out.append(HealAction("F-02", "release_lease", before, "（dry-run，未改）",
                                  "dry_run", target=tid))
            continue
        if qmod is None:
            out.append(HealAction("F-02", "release_lease", before, "无 queue 合法接口",
                                  "refused", reason="queue 模块不可用，仅报不改", target=tid))
            continue
        try:
            ok = bool(qmod.release_lease(tid, expect_pid=int(holder or 0),
                                         reason="incident: 僵尸租约自动摘除", by="incident"))
        except Exception as exc:  # noqa: BLE001
            out.append(HealAction("F-02", "release_lease", before, f"异常 {type(exc).__name__}",
                                  "refused", reason=str(exc)[:200], target=tid))
            continue
        if ok:
            out.append(HealAction("F-02", "release_lease", before, "已归还 pending，槽位账摘除",
                                  "ok", target=tid))
            _trail(out[-1], "heal", 0)
        else:
            out.append(HealAction("F-02", "release_lease", before, "release_lease 未放行",
                                  "refused", reason="判死证据不足或接口拒绝", target=tid))
    if not out:
        out.append(HealAction("F-02", "release_lease", "无僵尸租约", "账目已干净",
                              "refused", reason="already_ok"))
    return out


def _heal_f05(snap: Snapshot, apply: bool) -> list[HealAction]:
    view = snap.plan_view
    famine = bool(view) and int(view.get("claimable") or 0) == 0 and \
        int(view.get("dispatchable") or 0) < int(view.get("floor") or 1)
    if not famine:
        return [HealAction("F-05", "famine_alert", "未处于饥荒", "无需补发",
                           "refused", reason="already_ok")]
    if _famine_alert_seen(snap):
        return [HealAction("F-05", "famine_alert", "饥荒未告警", "窗口内已有告警",
                           "refused", reason="already_ok")]
    before = "claimable=0 且 dispatchable<floor，journal 无饥荒告警"
    if not apply:
        return [HealAction("F-05", "famine_alert", before, "（dry-run，未补发）", "dry_run")]
    detail = "incident 自动补发饥荒告警：claimable=0、ready<floor"
    try:
        qmod = _sibling("queue", "queue.py")
        if qmod is not None:
            qmod.jlog("famine_alert", detail, by="incident")
        jmod = _sibling("journal", "journal.py")
        if jmod is not None:
            jmod.append_plaintext(
                f"EVT=famine_alert by=incident id=- rc=0 at={_now().isoformat(timespec='seconds')}")
        action = HealAction("F-05", "famine_alert", before, "告警已补发", "ok")
        _trail(action, "heal", 0)
        return [action]
    except Exception as exc:  # noqa: BLE001
        return [HealAction("F-05", "famine_alert", before, f"异常 {type(exc).__name__}",
                           "refused", reason=str(exc)[:200])]


def _heal_f07(snap: Snapshot, apply: bool) -> list[HealAction]:
    zombies = _zombie_slots(snap)
    if not zombies:
        return [HealAction("F-07", "prune_slot", "无僵尸槽位", "已是干净账目",
                           "refused", reason="already_ok")]
    disp_mod = _sibling("dispatcher", "dispatcher.py")
    keep = [r for r in snap.slots if r not in zombies]
    out: list[HealAction] = []
    for row in zombies:
        tid = str(row.get("task"))
        before = f"slot pid=None task={tid} log={row.get('log')}"
        if not apply:
            out.append(HealAction("F-07", "prune_slot", before, "（dry-run，未摘）",
                                  "dry_run", target=tid))
            continue
        if disp_mod is None or not hasattr(disp_mod, "save_slots"):
            out.append(HealAction("F-07", "prune_slot", before, "无公开槽位接口",
                                  "refused", reason="dispatcher.save_slots 不可用，仅报不改",
                                  target=tid))
            continue
        try:
            ok = bool(disp_mod.save_slots(keep, path=_slots_path(), require_lock=False))
        except Exception as exc:  # noqa: BLE001
            out.append(HealAction("F-07", "prune_slot", before, f"异常 {type(exc).__name__}",
                                  "refused", reason=str(exc)[:200], target=tid))
            continue
        if ok:
            out.append(HealAction("F-07", "prune_slot", before, "僵尸槽位已摘除，其余槽位未动",
                                  "ok", target=tid))
            _trail(out[-1], "heal", 0)
        else:
            out.append(HealAction("F-07", "prune_slot", before, "save_slots 拒写",
                                  "refused", reason="锁归属校验未通过", target=tid))
    return out


def heal(only: Optional[set[str]] = None, apply: bool = False) -> list[HealAction]:
    snap = Snapshot.load()
    actions: list[HealAction] = []
    wanted = lambda fid: only is None or fid in only  # noqa: E731
    if wanted("F-02"):
        actions.extend(_heal_f02(snap, apply))
    if wanted("F-05"):
        actions.extend(_heal_f05(snap, apply))
    if wanted("F-07"):
        actions.extend(_heal_f07(snap, apply))
    return actions


def _render_table(results: list[CheckResult]) -> str:
    headers = ("ID", "状态", "证据一句话", "证据数据")
    rows = [(r.id, r.status, r.summary,
             json.dumps(r.evidence, ensure_ascii=False, default=str)[:160]) for r in results]
    widths = [min(40, max(len(h), max((len(row[i]) for row in rows), default=0)))
              for i, h in enumerate(headers)]

    def _fmt(row: tuple[str, ...]) -> str:
        cells = []
        for i, cell in enumerate(row):
            text = str(cell)
            if len(text) > widths[i]:
                text = text[:widths[i] - 1] + "…"
            cells.append(text.ljust(widths[i]))
        return "  ".join(cells)

    lines = [_fmt(headers), _fmt(tuple("-" * w for w in widths))]
    lines.extend(_fmt(row) for row in rows)
    return "\n".join(lines)


def _cmd_diagnose(args: argparse.Namespace) -> int:
    results = diagnose()
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2,
                         default=str))
    else:
        print(_render_table(results))
    return 0


def _cmd_heal(args: argparse.Namespace) -> int:
    only = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    apply = bool(args.apply) and not args.dry_run
    actions = heal(only=only, apply=apply)
    if not actions:
        print("HEAL｜无命中可处置的模式")
    for act in actions:
        print(act.line())
    ok = sum(a.result == "ok" for a in actions)
    refused = sum(a.result == "refused" for a in actions)
    dry = sum(a.result == "dry_run" for a in actions)
    print(f"HEAL｜合计 ok={ok} refused={refused} dry_run={dry}｜"
          f"模式={'apply' if apply else 'dry-run'}")
    return 0


def _cmd_status(_: argparse.Namespace) -> int:
    results = diagnose()
    hit = [r for r in results if r.status in (SUSPECT, CONFIRMED)]
    auto = [r for r in hit if r.id in SAFE_HEAL]
    human = [r for r in hit if r.id not in SAFE_HEAL]
    print(f"诊断命中 {len(hit)} 条｜可自动处置 {len(auto)} 条｜待人工 {len(human)} 条")
    if hit:
        print("命中：" + ", ".join(f"{r.id}({r.status})" for r in hit))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="失效模式诊断与安全自愈引擎")
    sub = ap.add_subparsers(dest="command", required=True)
    p_diag = sub.add_parser("diagnose", help="只读诊断全部失效模式")
    p_diag.add_argument("--json", action="store_true", help="输出 JSON")
    p_diag.set_defaults(func=_cmd_diagnose)
    p_heal = sub.add_parser("heal", help="对安全簿记问题执行处置（默认 dry-run）")
    p_heal.add_argument("--dry-run", action="store_true", help="只打印计划动作（默认）")
    p_heal.add_argument("--apply", action="store_true", help="真改；缺省只演练")
    p_heal.add_argument("--only", default="", help="逗号分隔的 F-xx 白名单")
    p_heal.set_defaults(func=_cmd_heal)
    p_status = sub.add_parser("status", help="一句话总览")
    p_status.set_defaults(func=_cmd_status)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
