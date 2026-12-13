"""ops/dispatcher_guard.py — 派工器的外部守护（只用标准库，不 import 仓库任何模块）

为什么还要这一层：dispatcher.py 内部已经把「单轮异常」兜住了，但兜不住三类**进程级**故障：

1. **启动期就挂**：ops/orchestrator.py / queue.py 被别的路改坏（语法错、缺依赖、半截文件），
   常驻进程直接退出。watchdog 的 revive 用同一份坏文件重起，一天失败 5 次后停手——
   接下来整天熄火，而且没人知道「是哪个文件坏了」。
2. **解释器/依赖坏了**：.venv 里包被卸、ABI 变了、pip 装到一半，进程起得来但一轮就死。
3. **硬崩**：OOM、被任务管理器杀、睡眠唤醒失败——内存里的 try/except 来不及跑。

它只做四件事，且每一步都可单独调用：

    probe()            探活：state.last_check_at 新鲜度 + 锁内 pid 存活（双口径任一成立即活）
    doctor()          体检：ops/ 下派工器依赖的模块逐个 py_compile，再 `--status` 冒烟
    repair_env()       修依赖：pip install -r requirements.txt（6 小时冷却，日志落盘）
    spawn()            重启：DETACHED_PROCESS 起常驻派工器，等心跳，指数退避

## 与 B1（dispatcher.py）的受控重启协议

- `ops/.dispatcher.stop`：guard 判断需要替换旧实例时写这个文件；dispatcher 停止 claim、
  等子进程收敛（--drain-timeout 默认 900s）后写 `ops/.dispatcher_state.json`：
  `{pid, phase: running|draining|stopped, started_at, slots, updated_at}` 再退出。
- guard 只在 **旧实例已退出（phase=stopped 或旧 pid 消失或陈旧锁）且队列 in_progress=0**
  之后才拉起新实例；协议字段缺失（老版本没有 phase）时回落到心跳/pid 探活，**绝不盲杀**。
- 运行态台账（launches/assigned/last_check_at…）与协议字段同在一个 state 文件里，读取时
  必须容忍字段缺失。

## 锁归属三重校验（pid + 进程启动时间 epoch + 锁内时间戳）

只看 pid 会踩三类坑：pid 复用（旧进程死后 pid 被新进程拿到）、陈旧锁（持有者已退出）、
机器重启后残留的死锁。锁负载格式兼容老版本纯 pid 文本：

    `<pid>`                  老版本：只有 pid（legacy，无法排除复用）
    `<pid>|<epoch>|<ts>`    新版本：pid + 进程创建 epoch 秒 + 锁写入时间戳

明确不做的事：不创建/修改任何计划任务（复用现成的 AStock-Watchdog，每 5 分钟调一次
`--once`）、不改代码、不 git checkout 回滚（坏文件只报告不擅自回退）、不写槽位账目文件、
不 kill 正在跑任务的派工器或其子进程。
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

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"
LOGDIR = ROOT / "data" / "logs"
LOCK = OPS / ".dispatcher.lock"
STOP = OPS / ".dispatcher.stop"
OFF = OPS / ".dispatcher_off"
DISPATCHER_STATE = OPS / ".dispatcher_state.json"
QUEUE = OPS / "queue.json"
STATE = LOGDIR / ".dispatcher_guard_state.json"
GUARD_LOCK = LOGDIR / ".dispatcher_guard.lock"
CRASHLOG = LOGDIR / "dispatcher_crash.log"
MAINLOG = LOGDIR / "dispatcher_main.log"


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ops_proc", OPS / "proc.py"
        )
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD


_PROC_MOD = None

# 探活陈旧阈值：dispatcher 约每 10s 刷新一次 last_check_at，120s 即 12 个周期没刷新才算死
HEARTBEAT_STALE = 120
BOOT_WAIT = 25                 # 起进程后等心跳的秒数
MIN_GAP = 60                   # 两次重启尝试的最小间隔（防手抖调用变成进程风暴）
MAX_GAP = 300                  # 退避上限：5 分钟一次，和 watchdog 的节奏对齐
REPAIR_COOLDOWN = 6 * 3600     # 依赖修复冷却
DRAIN_TIMEOUT = 900            # 受控重启等待旧实例 drain 的上限（与 dispatcher --drain-timeout 对齐）
INSTANCE_WARN_COOLDOWN = 1800  # 多开告警冷却：watchdog 5 分钟一调，不冷却会一天刷 288 条 warn
BROKEN_ALERT_COOLDOWN = 1800   # 持续坏版本告警冷却：退避期内不重复刷 error
LOG_ROTATE_BYTES = 20 * 1024 * 1024

# 派工器启动链条上会 import 的模块；任何一个 py_compile 失败，重启都是白搭
REQUIRED_MODULES = (
    "dispatcher.py",
    "orchestrator.py",
    "queue.py",
    "handoff.py",
    "journal.py",
    "board.py",
    "gitlock.py",
    "push_guard.py",
)


# ---------------------------------------------------------------- 基础工具

def _now() -> datetime:
    return datetime.now()


def _ts() -> str:
    return _now().isoformat(timespec="seconds")


def _out(msg: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(msg, flush=True)


def _pid_alive(pid: int) -> bool:
    """只查「进程还在不在」，不查它是不是派工器 —— 拿不到句柄就当死了。"""
    if not pid or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _pid_epoch(pid: int) -> float | None:
    """进程创建时间（epoch 秒）。读不到返回 None —— 「无从判龄」不等于「已死」。

    与 dispatcher._pid_create_epoch 同一口径（GetProcessTimes 的 CreationTime），
    用来识别 pid 复用：锁里记的启动时间和现存进程对不上，就不是同一个持有者。
    """
    if os.name != "nt" or not pid or pid <= 0:
        return None

    class _FT(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
    k32.GetProcessTimes.restype = ctypes.c_bool
    k32.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(_FT)] * 4
    k32.CloseHandle.restype = ctypes.c_bool
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    handle = k32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        parts = [_FT(), _FT(), _FT(), _FT()]  # creation / exit / kernel / user
        if not k32.GetProcessTimes(handle, *[ctypes.byref(p) for p in parts]):
            return None
        c = parts[0]
        return ((c.dwHighDateTime << 32) | c.dwLowDateTime) / 1e7 - 11644473600.0
    finally:
        k32.CloseHandle(handle)


def read_pid(lock: Path | None = None) -> int:
    """读锁里的 pid。默认值不写死在函数签名上 —— 写死的话测试改了模块常量也不生效。"""
    return read_lock_payload(lock)["pid"]


def read_lock_payload(lock: Path | None = None) -> dict:
    """解析锁负载：兼容老版本纯 pid 与新版本 `pid|epoch|ts`。

    Returns: {pid, epoch, ts, raw, legacy}
    """
    p = lock or LOCK
    try:
        raw = p.read_text(encoding="utf-8").strip()
    except OSError:
        return {"pid": 0, "epoch": None, "ts": None, "raw": "", "legacy": True}
    parts = raw.split("|")
    pid = 0
    try:
        pid = int(parts[0])
    except (ValueError, IndexError):
        pid = 0
    epoch: float | None = None
    if len(parts) >= 2:
        try:
            epoch = float(parts[1])
        except ValueError:
            epoch = None
    ts = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
    return {"pid": pid, "epoch": epoch, "ts": ts, "raw": raw, "legacy": len(parts) < 2}


def heartbeat_age(lock: Path | None = None) -> float | None:
    p = lock or LOCK
    try:
        return time.time() - p.stat().st_mtime
    except OSError:
        return None


def _parse_ts(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def read_dispatcher_state() -> dict:
    """读运行态台账；文件坏/缺失返回 {}。协议字段与台账字段混在一起，一律容忍缺失。"""
    try:
        data = json.loads(DISPATCHER_STATE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def protocol_state() -> dict | None:
    """B1 受控重启协议状态。state 里没有 `phase` 字段 → 协议未落地，返回 None 走回落口径。"""
    st = read_dispatcher_state()
    if "phase" not in st:
        return None
    return {
        "pid": st.get("pid"),
        "phase": st.get("phase"),
        "started_at": st.get("started_at"),
        "slots": st.get("slots"),
        "updated_at": st.get("updated_at"),
    }


def _state_age(st: dict | None = None) -> float | None:
    st = st if st is not None else read_dispatcher_state()
    dt = _parse_ts(st.get("last_check_at") or st.get("updated_at"))
    if dt is None:
        return None
    return (time.time() - dt.timestamp())


def queue_in_progress() -> int:
    """队列里仍在跑的任务条数（只读，不纠正槽位账目）。"""
    try:
        data = json.loads(QUEUE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    items = data.get("items") or [] if isinstance(data, dict) else []
    return sum(1 for i in items if isinstance(i, dict) and i.get("status") == "in_progress")


def probe() -> dict:
    """派工器到底活着没：pid 活 或 state 心跳新，任一成立就算活。

    注意：`last_action=idle` 是合法的「真没活」，不是故障信号，探活不看它。
    """
    payload = read_lock_payload()
    pid = payload["pid"]
    alive_pid = bool(pid and _pid_alive(pid))
    state = read_dispatcher_state()
    age = _state_age(state)
    fresh = age is not None and age < HEARTBEAT_STALE
    # phase=stopped 是派工器自己写的「我已收工」：那份心跳再新也不是活着。
    # 不看这个字段会让 guard 空等 HEARTBEAT_STALE（120s）才肯复活——drain 正常退出
    # 后 2 分钟内重启一律被判 alive（2026-12-07 21:22 实测卡住一次）。
    if str(state.get("phase") or "") == "stopped":
        fresh = False
    alive = alive_pid or fresh
    return {
        "alive": alive,
        "pid": pid,
        "age_s": None if age is None else int(age),
        "lock_exists": LOCK.exists(),
        "state_age_s": None if age is None else int(age),
        "phase": state.get("phase"),
        "pid_alive": alive_pid,
        "state_fresh": fresh,
    }


# ---------------------------------------------------------------- 锁归属三重校验

def lock_audit(lock: Path | None = None) -> dict:
    """三重校验锁归属：pid 存活 + 启动时间 epoch 一致 + 锁内时间戳合理。

    Returns: {pid, alive, stale, reason, checks, epoch_live}
      stale=True 表示这把锁不该再被当成「现存实例持有的锁」，可以接管/判陈旧。
    """
    payload = read_lock_payload(lock)
    pid = payload["pid"]
    checks: list[str] = []
    if not pid:
        return {"pid": 0, "alive": False, "stale": False,
                "reason": "无锁或锁内无 pid", "checks": checks, "epoch_live": None}

    alive = _pid_alive(pid)
    live_epoch = _pid_epoch(pid) if alive else None
    if not alive:
        # 陈旧锁 / 重启后残留死锁：持有者已退出，pid 再被复用也与本锁无关。
        return {"pid": pid, "alive": False, "stale": True,
                "reason": "持锁进程已退出，锁为陈旧锁", "checks": ["pid 不存活"], "epoch_live": None}

    if payload["epoch"] is not None and live_epoch is not None:
        if abs(payload["epoch"] - live_epoch) > 2.0:
            return {"pid": pid, "alive": True, "stale": True,
                    "reason": f"pid 复用：锁内启动时间 {payload['epoch']:.0f} 与现存进程 "
                              f"{live_epoch:.0f} 不符",
                    "checks": ["epoch 不符"], "epoch_live": live_epoch}
        checks.append("epoch 一致")
    else:
        checks.append("legacy 纯 pid 锁：未带启动时间，无法排除 pid 复用")

    if payload["ts"]:
        ts_dt = _parse_ts(payload["ts"])
        if ts_dt is None:
            checks.append("锁内时间戳读不懂")
        elif ts_dt.timestamp() > time.time() + 60:
            return {"pid": pid, "alive": True, "stale": True,
                    "reason": "锁内时间戳在未来，锁不可信", "checks": ["时间戳异常"],
                    "epoch_live": live_epoch}
        checks.append("锁内时间戳合理")

    return {"pid": pid, "alive": True, "stale": False,
            "reason": "持锁进程存活且归属一致", "checks": checks, "epoch_live": live_epoch}


# ---------------------------------------------------------------- 多开检测
#
# 为什么要单独做：2026-12-07 上午出现过「无锁僵尸派工器同时在写 state」——两个实例
# 各自跑循环、各自 refill，槽位账目与队列对不上时根本分不清是谁写的。心跳只能证明
# 「至少有一个活着」，证不了「只有一个」。这里按进程表数实例。
#
# 两个坑，都在实测里踩过：
# 1. 本机 tick 进程的命令行里含提示词原文，里面有 "ops/dispatcher.py 唤起的自动 tick"
#    字样——只按子串匹配会把 8 路 tick 全算成派工器。所以要求 argv[0] 是 python*。
# 2. .venv\Scripts\pythonw.exe 只是启动器，会再 exec 一个 pythonw 子进程跑脚本
#    （实测 30328→31392）。按 pid 线性计数会算成 2 个实例，必须按父子链去重。
#
# 2026-12-07 09:48 distill_window 事故同类教训：不能把「自己拉起的后代子进程」误判成
# 另一个会话而自杀式 BLOCK。实例树按父子链向上归根，同一棵树里的 launcher/child 算一个。

def _norm_token(tok: str) -> str:
    return tok.strip().strip('"').replace("/", "\\").lower()


def is_dispatcher_cmdline(line: str) -> bool:
    """这行命令行是不是「真的在跑 ops/dispatcher.py」（而非提示词里提到了它）。"""
    line = line or ""
    if not line or "dispatcher.py" not in line.lower():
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
    # 相对路径启动（`python.exe ops/dispatcher.py --loop`）是常态：argv[1] 就是
    # `ops\dispatcher.py`，没有前导分隔符，旧判据 endswith("\ops\dispatcher.py") 会漏。
    # 2026-12-08 03:34 实测：锁里 pid 6536 明明是持锁派工器，却被这里判成
    # 「不是派工器命令行（归属冲突）」写了一条假警。相对形式只认 argv[1]，避免
    # 把提示词里提到该路径的 tick 进程算成派工器。
    first = _norm_token(args[0])
    if first in ("ops\\dispatcher.py", ".\\ops\\dispatcher.py"):
        return True
    return any(_norm_token(t).endswith("\\ops\\dispatcher.py") for t in args)


def process_table() -> list[dict]:
    """进程表 [{pid, ppid, cmdline}]。直走 PowerShell CIM（不再调 wmic，避免拉起外部控制台）。"""
    rows: list[dict] = []
    rc, out = _run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CommandLine"
         " | ConvertTo-Json -Compress"], timeout=120)
    if rc != 0 or not out:
        return []
    try:
        data = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return []
    for row in data if isinstance(data, list) else [data]:
        try:
            rows.append({"pid": int(row.get("ProcessId") or 0),
                         "ppid": int(row.get("ParentProcessId") or 0),
                         "cmdline": str(row.get("CommandLine") or "")})
        except (TypeError, ValueError):
            continue
    return rows


def instance_check(table: list[dict] | None = None) -> dict:
    """数「几个派工器实例」：命令行命中 + 父子链去重 + 锁归属核对。

    Returns: {instances, roots, pids, conflicts, checked}
      instances=None 表示进程表拿不到（unknown，不补 0）；checked=False 同义。
    只报告，不杀进程——杀错会带走正在跑 tick 的父进程。
    """
    rows = process_table() if table is None else table
    checked = bool(rows)
    parent: dict[int, int] = {}
    disp: dict[int, int] = {}                   # pid -> ppid
    for r in rows:
        try:
            pid, ppid = int(r.get("pid") or 0), int(r.get("ppid") or 0)
        except (TypeError, ValueError):
            continue
        if pid <= 0:
            continue
        parent[pid] = ppid
        if is_dispatcher_cmdline(str(r.get("cmdline") or "")):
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
    lock_pid = read_pid()
    conflicts: list[str] = []
    if len(roots) > 1:
        conflicts.append(f"多开 {len(roots)} 个实例（root pid {', '.join(map(str, roots))}）")
    audit = lock_audit()
    if lock_pid and lock_pid in parent and lock_pid not in disp and audit["alive"]:
        conflicts.append(f"锁里 pid {lock_pid} 活着但不是派工器命令行（归属冲突）")
    # 锁里写的是启动器 exec 出来的**子进程** pid（实测 30328→31392），所以只要这个 pid
    # 属于某一棵实例树就算对得上，不能拿 root 直接比。
    if roots and lock_pid and audit["alive"] and lock_pid not in disp:
        conflicts.append(f"锁归属 pid {lock_pid} 不属于任何实例（root {roots}）")
    if audit["stale"] and lock_pid and not audit["alive"]:
        conflicts.append(f"锁为陈旧锁（pid {lock_pid} 已不存活）")
    return {
        "instances": len(roots) if checked else None,
        "roots": roots,
        "pids": sorted(disp),
        "conflicts": conflicts,
        "checked": checked,
    }


def _instance_warn(inst: dict) -> bool:
    """冲突时写 journal warn，带冷却：同一句话 30 分钟内只报警一次。"""
    conflicts = inst.get("conflicts") or []
    if not conflicts:
        return False
    detail = "；".join(conflicts)
    st = load_state()
    last = st.get("instance_warn_at") or ""
    if st.get("instance_warn_detail") == detail:
        try:
            if (_now() - datetime.fromisoformat(last)).total_seconds() < INSTANCE_WARN_COOLDOWN:
                return False
        except ValueError:
            pass
    st["instance_warn_at"] = _ts()
    st["instance_warn_detail"] = detail
    save_state(st)
    journal("warn", f"派工器多开/归属冲突：{detail}"[:300])
    return True


def python_exe() -> Path:
    """派工器该用哪个解释器：优先仓库 venv，坏了才退回当前解释器。"""
    cand = ROOT / ".venv" / "Scripts" / "python.exe"
    if os.name != "nt":
        cand = ROOT / ".venv" / "bin" / "python"
    return cand if cand.exists() else Path(sys.executable)


def _run(cmd: list[str], *, timeout: int = 120, cwd: Path = ROOT) -> tuple[int, str]:
    """跑子进程并把 stdout+stderr 合成一段文本，超时/异常都返回 rc=-1 不抛。"""
    try:
        proc = _proc().run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, ((proc.stdout or "") + (proc.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return -1, f"超时（{timeout}s）：{' '.join(cmd)}"
    except Exception as exc:  # noqa: BLE001 —— 守护器自己不许因为跑不动子进程而崩
        return -1, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------- 体检

def compile_report(root: Path = ROOT) -> list[str]:
    """逐个 py_compile；返回坏掉的模块清单（空 = 全好）。"""
    py = python_exe()
    broken: list[str] = []
    for name in REQUIRED_MODULES:
        path = root / "ops" / name
        if not path.exists():
            broken.append(f"{name}: 文件不存在")
            continue
        rc, out = _run([str(py), "-m", "py_compile", str(path)], timeout=60)
        if rc != 0:
            tail = " | ".join(line for line in out.splitlines()[-3:] if line.strip())
            broken.append(f"{name}: {tail or f'rc={rc}'}")
    return broken


def smoke() -> tuple[bool, str]:
    """`--status` 能不能跑通。跑不通往往就是缺依赖（ImportError/ModuleNotFoundError）。"""
    rc, out = _run([str(python_exe()), str(OPS / "dispatcher.py"), "--status"], timeout=90)
    ok = rc == 0 and "派工器：" in out
    return ok, out


def classify(text: str) -> tuple[str, str]:
    """把报错文本归成「该修依赖」还是「该叫人」，决定要不要 pip install。

    Returns: (kind, detail)，kind ∈ missing_module / import_error / syntax / lock / other / ok
    """
    body = text or ""
    if "派工器：" in body and "Traceback" not in body:
        return "ok", ""
    for line in body.splitlines():
        low = line.lower()
        if "modulenotfounderror" in low or "no module named" in low:
            name = line.split("No module named", 1)[-1].strip().strip("'\"") if "No module named" in line else line.strip()
            return "missing_module", name
        if "importerror" in low or "dll load failed" in low:
            return "import_error", line.strip()
        if "syntaxerror" in low or "indentationerror" in low or "taberror" in low:
            return "syntax", line.strip()
        if "已有派工器在跑" in line:
            return "lock", line.strip()
    first = next((line.strip() for line in body.splitlines() if line.strip()), "")
    return ("other", first) if first else ("ok", "")


def doctor() -> dict:
    broken = compile_report()
    if broken:
        return {"ok": False, "kind": "syntax", "detail": "；".join(broken), "broken": broken}
    ok, out = smoke()
    kind, detail = classify(out)
    return {"ok": ok, "kind": kind, "detail": detail, "broken": []}


# ---------------------------------------------------------------- 状态与审计留痕

def load_state() -> dict:
    try:
        data = json.loads(STATE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(data: dict) -> None:
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, STATE)
    except OSError:
        pass


def audit(action: str, check: str, result: str, detail: str = "") -> None:
    """每次自愈动作落一条可审计记录：检查项、动作、结果、细节。

    环形历史留在 guard state（最近 50 条），同时 notable 动作写 journal；
    留痕失败不影响守护主流程。
    """
    st = load_state()
    hist = st.get("history") or []
    hist.append({"ts": _ts(), "action": action, "check": check,
                 "result": result, "detail": detail[:300]})
    st["history"] = hist[-50:]
    save_state(st)
    journal(action, f"[{check}] {result}：{detail}"[:300])


def journal(action: str, detail: str, *, task: str = "") -> None:
    """留痕失败不影响守护；journal.py 本身坏了就只写 crash log。"""
    try:
        cmd = [str(python_exe()), str(OPS / "journal.py"), "log", "--action", action, "--detail", detail]
        if task:
            cmd += ["--task", task]
        _run(cmd, timeout=60)
    except Exception:  # noqa: BLE001
        pass


def repair_env(*, force: bool = False) -> tuple[bool, str]:
    """pip install -r requirements.txt。带冷却，失败也留痕，返回 (装成功没, 说明)。"""
    st = load_state()
    last = st.get("repair_at") or ""
    if not force and last:
        try:
            gap = (_now() - datetime.fromisoformat(last)).total_seconds()
        except ValueError:
            gap = REPAIR_COOLDOWN + 1
        if gap < REPAIR_COOLDOWN:
            return False, f"依赖修复冷却中（{int(gap)}s < {REPAIR_COOLDOWN}s，上次 {last}）"
    req = ROOT / "requirements.txt"
    if not req.exists():
        return False, "requirements.txt 不存在，无法自动修复"
    py = python_exe()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / "pip_repair.log"
    rc, out = _run([str(py), "-m", "pip", "install", "-r", str(req), "--disable-pip-version-check"],
                   timeout=900)
    try:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {_ts()} rc={rc} ===\n{out[-4000:]}\n")
    except OSError:
        pass
    st["repair_at"] = _ts()
    st["repair_rc"] = rc
    save_state(st)
    ok = rc == 0
    journal("warn" if not ok else "decision",
            f"派工器依赖修复 {'成功' if ok else '失败'}（rc={rc}）："
            f"{out.splitlines()[-1][:120] if out.strip() else '无输出'}")
    return ok, (out.splitlines()[-1][:200] if out.strip() else f"rc={rc}")


# ---------------------------------------------------------------- 受控重启门控

def restart_gate(old_pid: int = 0) -> dict:
    """判断现在能不能安全拉起新实例：旧实例已退出 **且** 队列 in_progress=0。

    Returns: {ok, gone, mode, in_progress, reason}
      mode ∈ protocol-stopped / legacy-pid-dead / stale-lock / no-lock / old-alive
    协议未落地时（protocol_state() is None）走 legacy 口径：只认 pid 消失 / 陈旧锁。
    """
    proto = protocol_state()
    n_ip = queue_in_progress()

    if proto and proto.get("phase") == "stopped":
        gone, mode = True, "protocol-stopped"
    elif old_pid and not _pid_alive(old_pid):
        gone, mode = True, "legacy-pid-dead"
    else:
        audit = lock_audit()
        if audit["stale"] and not audit["alive"]:
            gone, mode = True, "stale-lock"
        elif audit["pid"] == 0 and proto is None and not old_pid:
            # legacy 模式且连锁都没有：没有可双开的旧实例
            gone, mode = True, "no-lock"
        else:
            gone, mode = False, "old-alive"

    if not gone:
        return {"ok": False, "gone": False, "mode": mode, "in_progress": n_ip,
                "reason": "旧实例仍在 claim（mode=%s），等待 drain，禁止双开抢锁" % mode}
    if n_ip > 0:
        return {"ok": False, "gone": True, "mode": mode, "in_progress": n_ip,
                "reason": f"队列仍有 {n_ip} 条 in_progress，等任务收敛后再拉起"}
    return {"ok": True, "gone": True, "mode": mode, "in_progress": 0,
            "reason": "旧实例已退出且队列已空，可安全拉起"}


def request_drain(st: dict | None = None) -> bool:
    """写 `.dispatcher.stop` 请求旧实例 drain；已存在则不重复写。返回是否本次新写。"""
    if STOP.exists():
        return False
    try:
        STOP.parent.mkdir(parents=True, exist_ok=True)
        STOP.write_text(_ts(), encoding="utf-8")
        audit("warn", "drain-request", "written", f"已写 {STOP.name}，等待旧实例收敛（上限 {DRAIN_TIMEOUT}s）")
        return True
    except OSError as exc:
        journal("error", f"写 stop 信号失败：{type(exc).__name__}: {exc}")
        return False


def backoff_seconds(fails: int) -> int:
    """指数退避：60s → 120s → 240s，封顶 300s。持续坏版本不再尝试刷屏。"""
    return min(MAX_GAP, MIN_GAP * (2 ** max(0, int(fails) - 1)))


# ---------------------------------------------------------------- 重启

def rotate_log() -> None:
    try:
        if MAINLOG.exists() and MAINLOG.stat().st_size > LOG_ROTATE_BYTES:
            MAINLOG.replace(MAINLOG.with_suffix(".1.log"))
    except OSError:
        pass


def spawn(max_parallel: int | None = None) -> int:
    """起一个常驻派工器（隐藏窗口、脱离父进程），返回 pid。

    2026-12-07 限流事故后补两条硬约束（原来这一行只带 ``--max-parallel 8``）：

    * ``--max-per-day`` 必须显式给。dispatcher 不给这个参数时会走"自适应 48→128"，
      等于守护进程每次复活都偷偷把日预算砍到 128 甚至 48，账面上却看不出来。
    * 并行默认降到 2。当天 517 次唤起把账号额度吃干（429/710022004），
      单路实测照样被拒 —— 说明症结在总量不在并发，先把并发压到保守值。
    两者都可用环境变量覆盖：``ASTOCK_MAX_PARALLEL`` / ``ASTOCK_MAX_PER_DAY``。
    """
    if max_parallel is None:
        try:
            max_parallel = int(os.environ.get("ASTOCK_MAX_PARALLEL") or 2)
        except ValueError:
            max_parallel = 2
    max_per_day = os.environ.get("ASTOCK_MAX_PER_DAY") or "1000"
    boost = OPS / "dispatcher.py"
    py = python_exe()
    pythonw = py.with_name("pythonw.exe")
    exe = pythonw if (os.name == "nt" and pythonw.exists()) else py
    LOGDIR.mkdir(parents=True, exist_ok=True)
    rotate_log()
    env = dict(os.environ)
    env.pop("ASTOCK_DISPATCHED", None)   # 复活出来的进程必须是干净的常驻进程
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # 多后端开关（2026-12-07）：ASTOCK_MULTI_CLI=1 时让派工器走路由壳，
    # 壳挂了或参数不认就把这个变量去掉，立刻退回直连 doubao —— 回滚只需一个环境变量
    if os.environ.get("ASTOCK_MULTI_CLI") == "1" and not env.get("ASTOCK_CLI"):
        wrapper = ROOT / "ops" / "win" / "doubao_multi.cmd"
        if wrapper.exists():
            env["ASTOCK_CLI"] = str(wrapper)
    with MAINLOG.open("ab") as fh:
        proc = _proc().Popen(
            [str(exe), "-u", str(boost), "--loop",
             "--max-parallel", str(int(max_parallel)),
             "--max-per-day", str(max_per_day)],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            detach=True,
            start_new_session=(os.name != "nt"),
            env=env,
        )
    return proc.pid


def wait_beat(pid: int, *, timeout: int = BOOT_WAIT, old_pid: int = 0) -> bool:
    """等「锁里换成了一个活着的、不是旧实例的 pid」。

    不能要求 `read_pid() == pid`：.venv\\Scripts\\pythonw.exe 只是启动器，会再 exec
    一个 pythonw.exe 子进程去跑脚本，锁里写的是**子进程** pid（2026-12-07 实测
    32884→15088）。按 pid 相等判定会把成功启动误判成失败，然后重复 spawn。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        cur = read_pid()
        age = heartbeat_age()
        if cur and cur != old_pid and _pid_alive(cur) and (age is None or age < timeout):
            return True
        if not _pid_alive(pid) and not (cur and _pid_alive(cur)):
            return False
        time.sleep(0.5)
    cur = read_pid()
    return bool(cur and cur != old_pid and _pid_alive(cur))


def logtail(path: Path = MAINLOG, n: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


def _guard_lock_payload() -> str:
    epoch = _pid_epoch(os.getpid())
    parts = [str(os.getpid())]
    if epoch is not None:
        parts.append(f"{epoch:.3f}")
    parts.append(_ts())
    return "|".join(parts)


def _guard_lock_acquire() -> bool:
    """守护自己也要单实例：两个 guard 同时 spawn 会变成两个派工器抢锁。

    接管陈旧锁（holder 已退出 / pid 复用 / 重启残留）必须留 journal 记录。
    """
    try:
        GUARD_LOCK.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(GUARD_LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        payload = read_lock_payload(GUARD_LOCK)
        holder = payload["pid"]
        takeover = ""
        if holder and holder != os.getpid():
            if not _pid_alive(holder):
                takeover = "holder 已退出（陈旧 guard 锁）"
            elif payload["epoch"] is not None:
                live_epoch = _pid_epoch(holder)
                if live_epoch and abs(payload["epoch"] - live_epoch) > 2.0:
                    takeover = "pid 复用（epoch 不符）"
        if takeover:
            journal("warn", f"夺取陈旧 guard 锁（pid {holder}：{takeover}）")
            try:
                GUARD_LOCK.unlink()
            except OSError:
                return False
            return _guard_lock_acquire()
        if not holder:
            # 锁文件在但读不出 pid：当成残留清掉重试
            try:
                GUARD_LOCK.unlink()
            except OSError:
                return False
            return _guard_lock_acquire()
        return False
    try:
        os.write(fd, _guard_lock_payload().encode("utf-8"))
    finally:
        os.close(fd)
    return True


def _guard_lock_release() -> None:
    try:
        if read_lock_payload(GUARD_LOCK)["pid"] == os.getpid():
            GUARD_LOCK.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------- 主流程

def _broken_alert(st: dict, kind: str, detail: str) -> None:
    """持续坏版本：退避 + 明确告警，冷却期内不重复刷 error。"""
    last = st.get("broken_alert_at") or ""
    fresh = True
    if last:
        try:
            fresh = (_now() - datetime.fromisoformat(last)).total_seconds() >= BROKEN_ALERT_COOLDOWN
        except ValueError:
            fresh = True
    if fresh:
        st["broken_alert_at"] = _ts()
        journal("error", f"派工器无法启动（{kind}）：{detail[:300]}（未自动回滚，等人处理）")
    st["broken_kind"] = kind
    st["broken_detail"] = detail[:300]


def once(*, allow_repair: bool = True, force: bool = False) -> dict:
    """探活 → 体检 → （必要时）修依赖 → 门控 → 重启。返回结构化结果，永不抛异常。"""
    result: dict = {"ts": _ts(), "status": "unknown"}
    inst = instance_check()
    result["instances"] = inst.get("instances")
    result["instance_roots"] = inst.get("roots")
    result["instance_conflicts"] = inst.get("conflicts")
    result["instance_warned"] = _instance_warn(inst)
    if OFF.exists():
        result.update(status="off", why="停机开关存在，不复活（人主动关的）")
        return result
    pr = probe()
    result.update(pr)
    if pr["alive"]:
        st = load_state()
        if st.get("fails"):
            st["fails"] = 0
            st.pop("broken_kind", None)
            st.pop("broken_detail", None)
            save_state(st)
        result.update(status="alive", why=f"心跳 {pr['age_s']}s / pid {pr['pid']}")
        return result

    st = load_state()
    last = st.get("last_attempt") or ""
    if last and not force:
        try:
            gap = (_now() - datetime.fromisoformat(last)).total_seconds()
        except ValueError:
            gap = backoff_seconds(st.get("fails") or 0) + 1
        if gap < backoff_seconds(st.get("fails") or 0):
            result.update(status="backoff", why=f"距上次尝试 {int(gap)}s 退避中")
            return result

    st["fails"] = int(st.get("fails") or 0) + 1
    st["last_attempt"] = _ts()
    save_state(st)

    doc = doctor()
    result["doctor"] = doc
    audit("decision", "doctor", "pass" if doc["ok"] else f"fail:{doc['kind']}", doc["detail"][:200])
    if not doc["ok"]:
        kind, detail = doc["kind"], doc["detail"]
        if kind in ("missing_module", "import_error") and allow_repair:
            ok, msg = repair_env()
            result["repair"] = {"ok": ok, "msg": msg}
            audit("repair", "pip-install", "ok" if ok else "fail", msg[:200])
            doc = doctor()
            result["doctor"] = doc
            if not doc["ok"]:
                # 依赖修复失败：报红，不静默继续，也不拿坏环境反复重启
                _broken_alert(st, doc["kind"], f"依赖修复后仍不可用：{doc['detail']}")
                result.update(status="broken", why=f"依赖修复失败（{doc['kind']}）：{doc['detail'][:200]}")
                save_state(st)
                return result
        else:
            # 语法错/半截文件：重启一百次也是同一个错，退避 + 告警，别刷进程
            _broken_alert(st, kind, detail)
            result.update(status="broken", why=f"{kind}：{detail[:300]}")
            save_state(st)
            return result

    old_pid = read_pid()
    gate = restart_gate(old_pid)
    result["gate"] = gate
    if not gate["ok"]:
        # 旧实例还在跑：协议模式下写 stop 信号请它 drain；legacy 模式不盲杀、不双开。
        if protocol_state() is not None and not gate["gone"]:
            request_drain(st)
        status = "draining" if gate["gone"] else "waiting"
        result.update(status=status, why=gate["reason"])
        audit("guard", "restart-gate", "blocked", gate["reason"][:200])
        save_state(st)
        return result

    pid = spawn()
    ok = wait_beat(pid, old_pid=old_pid)
    if ok:
        result.update(status="revived", pid=pid, why="已重启并拿到心跳")
        st["fails"] = 0
        st.pop("broken_kind", None)
        st.pop("broken_detail", None)
        st["revives"] = int(st.get("revives") or 0) + 1
        st["last_revive"] = _ts()
        save_state(st)
        audit("decision", "spawn", "revived", f"pid {pid}，gate={gate['mode']}")
        return result

    tail = logtail()
    kind, detail = classify(tail)
    result.update(status="dead", why=f"重启后 {BOOT_WAIT}s 没拿到心跳（{kind}：{detail[:160]}）")
    if kind in ("missing_module", "import_error") and allow_repair:
        ok, msg = repair_env()
        result["repair"] = {"ok": ok, "msg": msg}
        if ok:
            pid2 = spawn()
            if wait_beat(pid2, old_pid=read_pid()):
                result.update(status="revived", pid=pid2, why="修依赖后重启成功")
                st["fails"] = 0
                save_state(st)
                audit("decision", "spawn", "revived", f"pid {pid2}（修依赖后）")
                return result
    journal("error", f"派工器重启失败：{result['why'][:300]}")
    save_state(st)
    return result


def watch(interval: int = 60) -> int:
    """常驻守护：每 interval 秒一次 once（默认 60）。给不想依赖 watchdog 的场景用。"""
    if not _guard_lock_acquire():
        print("已有守护在跑，本次退出", flush=True)
        return 0
    try:
        while True:
            try:
                r = once()
                if r.get("status") not in ("alive", "off"):
                    print(f"{_ts()} {r.get('status')}｜{r.get('why')}", flush=True)
            except Exception as exc:  # noqa: BLE001 —— 守护器自己也不许死
                print(f"{_ts()} guard error｜{type(exc).__name__}: {exc}", flush=True)
            time.sleep(max(10, int(interval)))
    finally:
        _guard_lock_release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派工器外部守护：探活/体检/修依赖/重启")
    ap.add_argument("--once", action="store_true", help="跑一轮（默认）")
    ap.add_argument("--watch", action="store_true", help="常驻守护（60 秒一轮）")
    ap.add_argument("--interval", type=int, default=60, help="--watch 的轮询秒数")
    ap.add_argument("--doctor", action="store_true", help="只体检，不动进程")
    ap.add_argument("--instances", action="store_true", help="只数实例（多开/锁归属），不动进程")
    ap.add_argument("--gate", action="store_true", help="只看重启门控结论，不动进程")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--no-repair", action="store_true", help="禁止自动 pip install")
    ap.add_argument("--force", action="store_true", help="忽略最小间隔，立刻尝试")
    ap.add_argument("--quiet", action="store_true", help="只在有动作时输出")
    args = ap.parse_args(argv)

    if args.doctor:
        doc = doctor()
        print(json.dumps(doc, ensure_ascii=False) if args.json else
              ("体检通过｜" + doc["detail"] if doc["ok"] else f"体检失败（{doc['kind']}）｜{doc['detail']}"))
        return 0 if doc["ok"] else 1

    if args.instances:
        inst = instance_check()
        print(json.dumps(inst, ensure_ascii=False) if args.json else
              (f"实例 {inst['instances']} 个（root {inst['roots']}）"
               + (f"｜冲突：{'；'.join(inst['conflicts'])}" if inst["conflicts"] else "｜无冲突")))
        return 0 if not inst["conflicts"] else 1

    if args.gate:
        gate = restart_gate(read_pid())
        print(json.dumps(gate, ensure_ascii=False) if args.json else
              f"gate={'ok' if gate['ok'] else 'blocked'}｜{gate['reason']}")
        return 0 if gate["ok"] else 1

    if args.watch:
        return watch(interval=args.interval)

    res = once(allow_repair=not args.no_repair, force=args.force)
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    elif not args.quiet or res.get("status") not in ("alive", "off"):
        print(f"{res.get('status')}｜{res.get('why') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
