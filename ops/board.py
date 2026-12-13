"""ops/board.py — 多 agent 共享黑板：唯一写入方 + 协作状态单一事实源

## 职责边界（2026-12-07 收敛）

历史上 `board.py` / `handoff.py` / `collab_health.py` 各自读一遍 queue.json、
slots、黑板文件，各算一套「现在有几条线、在改什么」。本模块把**当前线 / 文件占用 /
锁 / 阻塞**这一类「现状」收敛到一份机器可读事实源：

    事实源文件：``ops/.collab_state.json``（运行态，已入 .gitignore，不入库）

- **谁写**：只有 `board.py` 写 `.collab_state.json`（claim-line / release-line /
  join / step / leave / reap），其它模块一律只读。
- **谁读**：`handoff.py`（交接简报的在跑线清单、锁、卡点）与
  `collab_health.py`（当前线占用子集）都通过 `board.load_state(root)` /
  `board.assemble_state(root)` 读同一份装配结果，不再各自扫文件。
- **派生现状不入库**：git 工作区改动、锁持有时长、队列在跑条目每次现取（缓存不超过
  一次命令进程）；事实源里只持久化「线路登记声明」（lanes）这一部分。

## 与旧 `.agents_board.json` 的关系

旧黑板文件 `.agents_board.json` 是本文件的上一代持久化存储；2026-12-07 起线路
登记改落到 `.collab_state.json` 的 `lanes` 段。`handoff.py` / `scripts/
claim_reconcile.py` 等只读侧已切到新文件；`queue.py` 仍通过本模块对外暴露的
`join / leave / board_join / board_leave` 接口写，签名不变。

## 四条看板问题（`python ops/board.py status` 一次回答）

1. 现在几条线在跑？owner / 起跑时间 / 文件 / 任务；
2. 有没有两条线声明同一文件（冲突）？工作区已改但没人声明的文件（漏声明）；
3. 谁持有哪把锁、持有多久、是不是死锁（pid 不存在 / 账实不符 / 超 STALE）；
4. 每条线卡在哪、在等谁、下一步是什么。

判定口径：查不到就写「未知」，不许补 0；僵尸声明超 3 小时只提示复核，不自动清。

用法：
    python ops/board.py status                      # 四块纯文本看板
    python ops/board.py list [--json]               # 活跃线（兼容旧口径）
    python ops/board.py claim-line --by A --files ops/plan.py ops/queue.py \
        --task q-xxx --note "改 supply_view 文件冲突闸"
    python ops/board.py release-line --by A [--task q-xxx]
    python ops/board.py join --task q-086 --files a.py,b.py --note "开工"   # 兼容 queue.py
    python ops/board.py step --task q-086 --note "改完冲突判定，跑测试"
    python ops/board.py leave --task q-086
    python ops/board.py check --files ops/queue.py,ops/board.py [--by tick:q-588]  # 撞不撞（--by 不算自己）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
#: 单一事实源（运行态，不入库）。只有本模块写。
STATE = Path(__file__).resolve().parent / ".collab_state.json"
#: 旧黑板路径名保留为常量，兼容历史引用；新写入不再落这个文件。
BOARD = Path(__file__).resolve().parent / ".agents_board.json"
LOCK = Path(__file__).resolve().parent / ".board.lock"
QUEUE = Path(__file__).resolve().parent / "queue.json"
SLOTS = Path(__file__).resolve().parent / ".dispatcher_slots.json"
DISPATCHER_STATE = Path(__file__).resolve().parent / ".dispatcher_state.json"

STALE_MIN = 180          # 线路声明多久没动静就当成幽灵（队列状态仍说了算）
PID_STALE_MIN = 30       # last_seen 超这么久且宿主 pid 确认不在 → 摘除（q-256）
ZOMBIE_HOURS = 3.0       # 声明超过 N 小时未释放 → 疑似僵尸声明（只提示，不自动清）
#: 与 ops/gitlock.py 同阈值；这里只读口径，不导入 gitlock（避免双向依赖）。
GITLOCK_WARN_AT = 300
GITLOCK_STALE = 600

#: 已知锁文件：name=文件名，kind=锁类型。记录字段按内容识别（parse_lock_record），
#: **不再按固定列号取**——git 写锁的 epoch 列自 q-503 起是可选的，按列号会把
#: epoch 当时间戳、把 iso 当 owner。dispatcher 锁只有 pid，时间从 dispatcher_state.json 取。
KNOWN_LOCKS = (
    {"name": ".git_write.lock", "kind": "git_write"},
    {"name": ".dispatcher.lock", "kind": "dispatcher"},
)

# ---------------------------------------------------------------- 协作事件流（只读消费）
#
# 冻结契约（queue.py 认领协议线写入，本侧只消费，字段名不改）：
#   EVT=<claim|claim_fail|fallback|release|relinquish|finish> by=<actor> id=<task> rc=<n> at=<iso>
# 事件先写主 journal（与既有 JSONL 同文件，plaintext 行混排，解析时跳过非 EVT 行）；
# 另保留两个 sidecar 候选路径，供契约线把事件落到独立文件时无需改本侧。
EVENT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
EVENT_SIDECARS = ("data/logs/collab_events.txt", "data/logs/claim_events.log")
#: claim_fail 后多久内的另一条异号 claim 仍按「回落」配对（超过则不追认为同一次回落）。
FALLBACK_WINDOW_MIN = 15
#: live 汇总里「近 1 小时静默回落」的回看窗。
SILENT_LOOKBACK_MIN = 60
#: 并发上限的**兜底**值（只在 state 里没有 max_parallel 时用）。q-802 起 live 分母
#: 不再恒定取它，而是走 ``live_capacity(root)``：与 ``ops/queue.py:max_parallel()`` 同源。
LIVE_CAPACITY = 8
_QUEUE_SIBLING: Any = None
_QUEUE_SIBLING_ERR = ""
#: by 取这些值视为归属缺失（契约：为空或 unknown；其余同义占位一并归此）。
ACTOR_MISSING = {"", "unknown", "?", "none", "null", "n/a"}
#: 既有 JSONL 里映射到契约事件的动作（老 journal 没有 EVT= 行，向后兼容读）。
LEGACY_CLAIM_ACTIONS = {"claim"}
LEGACY_FINISH_ACTIONS = {"done", "fail", "task_done", "tick_done", "q_done", "tick_finish"}
#: JSONL 动作 → 契约事件的兜底映射；detail 里若内嵌 EVT= 片段，以片段为准。
LEGACY_ACTION_EVT = {"fallback": "fallback", "claim_refused": "claim_fail",
                     "release": "release", "relinquish": "relinquish"}


def _queue_sibling() -> Any:
    """按路径加载 ``ops/queue.py``（不 import，避免 ops/ 遮蔽标准库 ``queue``）。

    live 分母必须复用 queue 的解析器，不能再各写一份优先级：q-787 实测 board 恒定报
    8、queue 按 ``state.max_parallel=4`` 拒 claim，同一时刻「有 8 个位置」和「只放 4 个」
    同时成立（CAPACITY_DRIFT）。
    """
    global _QUEUE_SIBLING, _QUEUE_SIBLING_ERR
    if _QUEUE_SIBLING is not None or _QUEUE_SIBLING_ERR:
        return _QUEUE_SIBLING
    try:
        import importlib.util
        path = Path(__file__).resolve().parent / "queue.py"
        spec = importlib.util.spec_from_file_location("ops_queue_from_board", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _QUEUE_SIBLING = mod
    except Exception as exc:  # noqa: BLE001 —— 读不到兄弟模块不许把 live 搞挂
        _QUEUE_SIBLING_ERR = f"{type(exc).__name__}: {exc}"
        _QUEUE_SIBLING = None
    return _QUEUE_SIBLING


def _positive_int(raw: Any) -> int:
    try:
        cap = int(raw)
    except (TypeError, ValueError):
        return 0
    return cap if cap > 0 else 0


def live_capacity(root: Path | None = None) -> dict[str, Any]:
    """live 分母的唯一解析点：与 ``ops/queue.py:max_parallel()`` 同源（q-802）。

    优先级照 queue 一模一样：``AQS_MAX_PARALLEL`` → ``<root>/ops/.dispatcher_state.json:
    max_parallel`` → 兜底 ``LIVE_CAPACITY``；读不到就写「state 缺省」，不冒充某个配置值。

    - root = 真仓库根（默认）→ 直接调 ``queue.max_parallel()``，两边不可能各算一份；
    - root = 临时根（单测/演练）→ 按同一优先级就地读 ``<root>/ops/.dispatcher_state.json``，
      不回读生产 state（否则单测会跟着线上并发数变红）。
    - ``queue≠state``（通常是 ``AQS_MAX_PARALLEL`` 临时覆盖）→ ``drift=True``，供
      ``render_live`` 打 CAPACITY_DRIFT，别再让板子和容量闸各说各话。

    返回 ``{value, source, queue_value, queue_live, state_value, drift, drift_detail}``。
    """
    base = Path(root).resolve() if root else ROOT
    env_cap = _positive_int(os.environ.get("AQS_MAX_PARALLEL"))
    try:
        state = json.loads((base / "ops" / ".dispatcher_state.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        state = {}
    state_cap = _positive_int((state or {}).get("max_parallel")) if isinstance(state, dict) else 0

    if env_cap:
        local_val, source = env_cap, "env:AQS_MAX_PARALLEL"
    elif state_cap:
        state_src = "state:ops/.dispatcher_state.json:max_parallel"
        local_val, source = state_cap, state_src
    else:
        local_val = LIVE_CAPACITY
        source = f"fallback:state 缺省（无 max_parallel）→ 兜底 {LIVE_CAPACITY}"

    value, queue_value, queue_live = local_val, local_val, False
    if os.path.normcase(str(base)) == os.path.normcase(str(ROOT)):
        qmod = _queue_sibling()
        if qmod is not None:
            try:
                queue_value = max(1, int(qmod.max_parallel()))
                queue_live = True
                value = queue_value
            except Exception:  # noqa: BLE001 —— queue 解析失败就退回本地同优先级结果
                queue_value = local_val
        else:
            source += f"（queue.py 加载失败：{_QUEUE_SIBLING_ERR}）"

    drift = bool(state_cap and value != state_cap)
    detail = f"queue={value}≠state={state_cap}" if drift else ""
    return {"value": value, "source": source, "queue_value": queue_value,
            "queue_live": queue_live, "state_value": state_cap or None,
            "drift": drift, "drift_detail": detail}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- 持久化（唯一写方）


def state_path(root: Path | None = None) -> Path:
    return (Path(root) / "ops" / ".collab_state.json") if root else STATE


def lock_path(root: Path | None = None) -> Path:
    """锁文件跟着 root 走：默认（root=None/仓库根）就是真正的 ops/.board.lock。

    测试传 tmp root 也只抢 ``<tmp>/ops/.board.lock``，不碰生产锁（q-309）。
    """
    if root is None:
        return LOCK
    return Path(root) / "ops" / ".board.lock"


class lock:
    """跨进程互斥：拿不到就等，最多 20 秒（与 queue.py 同一套语义）。"""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else LOCK

    def __enter__(self):
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > 120:
                        self.path.unlink()       # 崩溃留下的锁
                        continue
                except OSError:
                    pass
                time.sleep(0.2)
        raise TimeoutError(f"等 {self.path.name} 超过 20 秒")

    def __exit__(self, *_exc):
        try:
            self.path.unlink()
        except OSError:
            pass


def load(path: Path | None = None) -> dict[str, Any]:
    """读事实源；坏文件降级为空骨架（不抛）。兼容旧形参 path。"""
    p = path or STATE
    if not p.exists():
        return {"version": 1, "updated_at": now(), "lanes": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "updated_at": now(), "lanes": {}}
    data.setdefault("lanes", {})
    return data


def load_state(root: Path | None = None) -> dict[str, Any]:
    """其它模块读事实源的统一入口（只读，不拿锁、不清幽灵）。"""
    return load(state_path(root))


def save(data: dict[str, Any], path: Path | None = None) -> None:
    """原子写事实源。包外不得调用；包内写盘一律走这里。"""
    p = path or STATE
    data["updated_at"] = now()
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def save_state(data: dict[str, Any], root: Path | None = None) -> None:
    save(data, state_path(root))


# ---------------------------------------------------------------- 队列 / 槽位读取


def _queue_items(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    """队列条目按 id 索引——黑板以它的 status / holder_pid 为准做清理。"""
    try:
        items = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8")).get("items") or []
    except (OSError, ValueError):
        return {}
    return {str(i.get("id")): i for i in items if isinstance(i, dict)}


def _queue_status(root: Path = ROOT) -> dict[str, str]:
    return {task: str(item.get("status") or "") for task, item in _queue_items(root).items()}


def _read_json(path: Path, default: Any) -> tuple[Any, str]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except OSError:
        return default, "文件缺失"
    except ValueError:
        return default, "文件损坏"


def _pid_state(pid: int) -> bool | None:
    """宿主进程在不在：True=在，False=确实没了，None=查询失败/没记 pid。

    只查询不杀；Windows 上绝不能用 ``os.kill(pid, 0)``——那是 TerminateProcess。
    口径与 ``ops/queue.pid_alive`` 一致，三态：查询失败不能当成已死。
    """
    try:
        pid = int(pid or 0)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return True if k32.GetLastError() == 5 else False   # 5=拒绝访问：进程还在
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    except Exception:  # noqa: BLE001 — 查询失败只标 unknown，不影响摘除以外的逻辑
        return None


def reap(data: dict[str, Any], root: Path = ROOT, stale_min: int = STALE_MIN,
         pid_stale_min: int = PID_STALE_MIN, pid_state: Any = None) -> list[str]:
    """摘掉幽灵线路，返回被摘掉的 task。

    三条判定，任一成立即摘：

    1. 队列里已不是 ``in_progress``（收工/回收）；
    2. ``last_seen`` 超过 ``stale_min``（默认 180 分钟硬线）；
    3. ``last_seen`` 超过 ``pid_stale_min``（默认 30 分钟）**且**队列记的
       ``holder_pid`` 确认不在了——崩溃的 tick 不会自己 leave（q-256）。

    第 3 条只在 pid 状态为 ``False`` 时成立；查询失败/没记 pid 判不了，
    保留 lane 并把 ``pid_state`` 标成 ``unknown``。
    """
    items = _queue_items(root)
    if not items:
        return []           # 队列读不到就先不动黑板：宁可留着，也别把活跃的误摘了
    probe = pid_state or _pid_state
    gone: list[str] = []
    lanes = data.get("lanes") or {}
    for task, info in list(lanes.items()):
        item = items.get(task) or {}
        if str(item.get("status") or "") != "in_progress":
            gone.append(task)
            continue
        try:
            age = (datetime.now() - datetime.fromisoformat(str(info.get("last_seen") or ""))).total_seconds()
        except ValueError:
            age = 0
        if age > stale_min * 60:
            gone.append(task)
            continue
        if age > pid_stale_min * 60:
            state = probe(item.get("holder_pid") or 0)
            if state is False:
                gone.append(task)
                continue
            if state is None:
                info["pid_state"] = "unknown"
    for task in gone:
        lanes.pop(task, None)
    return gone


# ---------------------------------------------------------------- 线路登记（写）


def claim_line(by: str, files: list[str], task_ref: str = "", note: str = "",
               root: Path = ROOT) -> dict[str, Any]:
    """登记一条线的文件占用（唯一对外登记入口）。

    ``by``：线路 owner（如 `A` / `tick:q-437`）；``task_ref``：关联任务号（可空）。
    重复登记幂等：起点 `since` 不变，文件并集补齐，`last_seen` 刷新。
    """
    by = (by or "").strip()
    task_ref = (task_ref or "").strip()
    key = task_ref or by
    files = sorted({f.strip() for f in files if f and f.strip()})
    with lock(lock_path(root)):
        data = load(state_path(root))
        lanes = data.setdefault("lanes", {})
        info = lanes.get(key) or {}
        info.update({
            "task": key,
            "owner": by or info.get("owner") or key,
            "files": sorted(set((info.get("files") or [])) | set(files)),
            "task_ref": task_ref or info.get("task_ref") or "",
            "note": note or info.get("note") or "",
            "since": info.get("since") or now(),
            "last_seen": now(),
        })
        lanes[key] = info
        save_state(data, root)
    return info


def release_line(by: str = "", task: str = "", root: Path = ROOT) -> bool:
    """释放一条线的登记；按 owner 或 task 定位。返回是否真有登记被释放。"""
    target = (task or by or "").strip()
    if not target:
        return False
    with lock(lock_path(root)):
        data = load(state_path(root))
        lanes = data.setdefault("lanes", {})
        hit = None
        for key, info in lanes.items():
            if key == target or info.get("owner") == target or info.get("task_ref") == target:
                hit = key
                break
        if hit is None:
            return False
        lanes.pop(hit, None)
        save_state(data, root)
    return True


def join(task: str, files: list[str], note: str = "", root: Path = ROOT) -> dict[str, Any]:
    """兼容 queue.py 的旧接口：task 即任务号，owner 默认取 task。"""
    return claim_line(by=task, files=files, task_ref=task, note=note, root=root)


def step(task: str, note: str, root: Path = ROOT) -> dict[str, Any] | None:
    with lock(lock_path(root)):
        data = load(state_path(root))
        lanes = data.setdefault("lanes", {})
        info = lanes.get(task)
        if info is None:
            return None
        info["note"] = note
        info["last_seen"] = now()
        info["steps"] = ((list(info.get("steps") or [])) + [{"ts": now(), "note": note}])[-8:]
        save_state(data, root)
    return info


def leave(task: str, root: Path = ROOT) -> bool:
    with lock(lock_path(root)):
        data = load(state_path(root))
        existed = (data.setdefault("lanes", {})).pop(task, None) is not None
        save_state(data, root)
    return existed


def active(root: Path = ROOT) -> list[dict[str, Any]]:
    """持久化登记的活跃线（经过 reap 清理并落盘）。"""
    with lock(lock_path(root)):
        data = load(state_path(root))
        reap(data, root)
        save_state(data, root)
    return list((data.get("lanes") or {}).values())


def _backfill(data: dict[str, Any], root: Path) -> int:
    """队列里在跑、黑板上没有的，按队列的 files 补建（不丢改造上线前认领的几路）。"""
    lanes = data.setdefault("lanes", {})
    try:
        items = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8")).get("items") or []
    except (OSError, ValueError):
        return 0
    n = 0
    for i in items:
        task = str(i.get("id"))
        if str(i.get("status")) != "in_progress" or task in lanes:
            continue
        lanes[task] = {
            "task": task,
            "owner": str(i.get("claimed_by") or task),
            "files": sorted(str(f) for f in (i.get("files") or [])),
            "note": f"（从队列补建）{str(i.get('title') or '')[:30]}",
            "since": str(i.get("claimed_at") or now()),
            "last_seen": now(),
        }
        n += 1
    return n


# ---------------------------------------------------------------- 冲突 / 覆盖判定


def _covers(declared: str, path: str) -> bool:
    """声明是否覆盖某路径：精确相等，或目录前缀（声明以 / 结尾 / 互为前缀）。"""
    d, p = declared.strip("/"), path.strip("/")
    if not d or not p:
        return False
    return d == p or p.startswith(d + "/") or d.startswith(p + "/")


def _is_self(info: dict[str, Any], who: str) -> bool:
    """这条线是不是 `who` 自己的：owner / task 直接相等，或 ``tick:q-588`` 对 ``q-588``。"""
    if not who:
        return False
    task = str(info.get("task") or "")
    owner = str(info.get("owner") or "")
    return who in (task, owner) or bool(task and who.endswith(":" + task))


def conflicts(files: list[str], root: Path = ROOT, exclude: str = "",
              strict_undeclared: bool = False) -> list[dict[str, Any]]:
    """我要改的这些文件，和黑板上别人正在改的重叠吗？（兼容旧 check 接口）

    ``exclude`` 用来排除自己那条线：check 是开工前的自检，如果把自己刚声明的
    文件算成冲突，每路 check 本路文件都恒 rc=1（2026-12-07 实测 q-572 自己撞自己），
    工具就退化成噪声。判定别人的线不受影响。

    缺声明不再按「全仓独占」判冲突（b-529）：旧实现「有一方 files 为空 → 独占」
    等于把「不知道对方写哪儿」当成「对方可能在写我要写的文件」。2026-12-07 队列里
    任何一条忘记声明 files 的线（q-483 未声明、槽位幽灵 q-451/q-641 文件未知）都会让
    所有别的路的 claim 判 board_clash——8 路全空转，工具退化成全队互锁。
    现在只在**真有路径重叠**时报警；想保留旧的严格口径（诊断/演练用）
    传 ``strict_undeclared=True``。
    """
    mine = {f.strip() for f in files if f and f.strip()}
    hits: list[dict[str, Any]] = []
    for info in active(root):
        if _is_self(info, exclude):
            continue
        other = set(info.get("files") or [])
        if not other or not mine:
            if strict_undeclared:
                hits.append({"task": info.get("task"), "files": sorted(other),
                             "reason": "有一方未声明 files（独占）"})
            continue
        overlap = {p for p in mine if any(_covers(o, p) for o in other)}
        if overlap:
            hits.append({"task": info.get("task"), "files": sorted(overlap), "reason": "文件重叠"})
    return hits


def find_conflicts(lanes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """两两比对：两条线声明同一文件 → 冲突对（含双方 owner / 起跑时间）。"""
    rows = [l for l in lanes if l.get("files")]
    out: list[dict[str, Any]] = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            overlap = sorted({p for p in a["files"] if any(_covers(q, p) for q in b["files"])})
            if overlap:
                out.append({
                    "file": overlap[0],
                    "files": overlap,
                    "a": a.get("task") or a.get("owner"),
                    "b": b.get("task") or b.get("owner"),
                    "a_owner": a.get("owner"), "b_owner": b.get("owner"),
                    "a_since": a.get("since"), "b_since": b.get("since"),
                })
    return out


def _declared_paths(lanes: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for lane in lanes:
        out.extend(str(f) for f in (lane.get("files") or []))
    return out


def _reproducible_copies(root: Path = ROOT) -> dict[str, str]:
    """`strategy_lab/<exp>/GENERATED.json` 登记的「可随时重建的副本」→ 相对路径: sha256。

    实验副本按设计不入库（见 strategy_lab 复跑说明），否则每次实验都把一整份
    冻结策略复制进历史；但它们会一直出现在 `git status`，被当漏声明每小时喊。
    这里只读清单，不改文件。
    """
    out: dict[str, str] = {}
    lab = root / "strategy_lab"
    if not lab.is_dir():
        return out
    for manifest_path in sorted(lab.glob("*/GENERATED.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        files = data.get("files")
        if not isinstance(files, dict):
            continue
        base_dir = manifest_path.parent.relative_to(root).as_posix()
        for name, info in files.items():
            digest = info.get("sha256") if isinstance(info, dict) else info
            if isinstance(name, str) and isinstance(digest, str) and digest:
                out[f"{base_dir}/{name}"] = digest
    return out


def _matches_digest(root: Path, rel: str, digest: str) -> bool:
    try:
        return hashlib.sha256((root / rel).read_bytes()).hexdigest() == digest
    except OSError:
        return False


_TRIAGE_MOD: Any = None


def _triage_mod() -> Any:
    """按路径加载 ops/workspace_triage.py（同 _journal_mod 的加载方式，避免 ops/ 遮蔽）。"""
    global _TRIAGE_MOD
    if _TRIAGE_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ops_workspace_triage_from_board",
            Path(__file__).resolve().parent / "workspace_triage.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TRIAGE_MOD = mod
    return _TRIAGE_MOD


def _runtime_noise(path: str) -> bool:
    """运行态账本 / 生成快照 / 一次性临时件：黑板不再喊漏声明（q-778）。

    名单只在 `ops/workspace_triage.py`（单一真值），这里 import 复用、不复制；
    这三类 triage 本来就判「leave、不入库」，拿它们当漏声明只会教人忽略告警。
    业务/代码文件不在这三类里，真实未声明改动仍然照报。
    """
    wt = _triage_mod()
    return wt.is_temp_path(path) or wt.is_runtime_path(path) or wt.is_generated_path(path)


def find_undeclared(changed: list[dict[str, str]], lanes: list[dict[str, Any]],
                    *, root: Path | None = None) -> list[dict[str, str]]:
    """工作区已改但没有任何线声明的文件。

    例外两类：① `strategy_lab/<exp>/GENERATED.json` 登记过、且磁盘内容与登记哈希
    逐字节一致的可复现副本；② workspace_triage 判为运行态/生成物/临时件的路径
    （q-778：`data/decisions/*`、`data/rounds/*`、`ops/.dispatcher.*`、自动报告快照）。
    手改一个字节哈希就对不上，照样报漏声明；业务代码文件也不在任何豁免里。
    """
    declared = _declared_paths(lanes)
    copies = _reproducible_copies(root or ROOT)
    out: list[dict[str, str]] = []
    for entry in changed:
        path = entry["path"]
        if any(_covers(d, path) for d in declared):
            continue
        digest = copies.get(path)
        if digest and _matches_digest(root or ROOT, path, digest):
            continue
        if _runtime_noise(path):
            continue
        out.append(entry)
    return out


def find_zombies(lanes: list[dict[str, Any]], now: datetime | None = None,
                 hours: float = ZOMBIE_HOURS) -> list[dict[str, Any]]:
    """声明超 N 小时未释放 → 疑似僵尸声明（只提示复核，不自动清）。"""
    cur = now or datetime.now()
    out: list[dict[str, Any]] = []
    for lane in lanes:
        stamp = lane.get("last_seen") or lane.get("since")
        try:
            ts = datetime.fromisoformat(str(stamp))
        except ValueError:
            continue
        age_h = (cur - ts).total_seconds() / 3600.0
        if age_h > hours:
            out.append({
                "task": lane.get("task") or lane.get("owner"),
                "owner": lane.get("owner"),
                "since": lane.get("since"),
                "last_seen": stamp,
                "age_hours": round(age_h, 1),
            })
    return out


# ---------------------------------------------------------------- 现取现状（派生，不入库）


def git_changed(root: Path = ROOT) -> list[dict[str, str]]:
    """git 工作区改动（porcelain）。读失败返回空，不抛。"""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain=v1"], cwd=str(root),
            capture_output=True, text=True, errors="replace", timeout=15,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows: list[dict[str, str]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        code = line[:2]
        path = line[3:].strip()
        if path.startswith('"') and path.endswith('"'):
            path = path[1:-1]
        if path:
            rows.append({"status": code.strip(), "path": path})
    return rows


def git_ahead(root: Path = ROOT) -> int | None:
    """本地领先远端多少个提交；读不到返回 None（未知，不补 0）。"""
    try:
        out = subprocess.run(
            ["git", "rev-list", "--count", "@{u}..HEAD"], cwd=str(root),
            capture_output=True, text=True, errors="replace", timeout=15,
        ).stdout.strip()
        return int(out) if out.isdigit() else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def _lock_age_seconds(at: str) -> float | None:
    try:
        return (datetime.now() - datetime.fromisoformat(at)).total_seconds()
    except (ValueError, TypeError):
        return None


def _is_iso_like(token: str) -> bool:
    """看起来像 ISO 时间戳（YYYY-MM-DDTHH:MM:SS…）。锁记录的 epoch 列是纯数字、owner 是 q-xxx。"""
    if len(token) < 10 or token[4:5] != "-" or token[7:8] != "-":
        return False
    try:
        datetime.fromisoformat(token)
        return True
    except ValueError:
        return False


def parse_lock_record(text: str) -> tuple[int | None, str, str]:
    """解析 ops/*.lock 记录 → (pid, 持锁时间 iso, owner)。

    两种合法格式（q-503 起 epoch 列可选）：
        ``<pid> <epoch> <iso> [owner]``
        ``<pid> <iso> [owner]``          ← epoch 探测不到时省略，不能补 0
    所以**不能按固定列号取**：按列号取会把 epoch 当时间戳、把 iso 当 owner（旧实现正是如此，
    看板上于是「持有时间未知 + owner 显示成时间戳」）。这里按「像不像时间戳」定位，
    owner 取最后一个既非时间戳也非纯数字的字段。
    """
    parts = text.split()
    if not parts:
        return None, "", ""
    pid = int(parts[0]) if parts[0].isdigit() else None
    ts = next((p for p in parts[1:] if _is_iso_like(p)), "")
    owner = ""
    if parts and len(parts) > 1:
        last = parts[-1]
        if not _is_iso_like(last) and not last.replace(".", "", 1).isdigit():
            owner = last
    return pid, ts, owner


def lock_snapshot(root: Path = ROOT) -> list[dict[str, Any]]:
    """扫描 ops 下已知锁文件：持有者 / 时长 / pid 存活 / 是否死锁。

    死锁判据（任一）：pid 确认不存在；锁记录 pid 与 dispatcher 账目 pid 不符；
    持有超 ``GITLOCK_STALE``(600s)。pid 查不到记 ``unknown``，不猜。
    """
    out: list[dict[str, Any]] = []
    ops_dir = root / "ops"
    known = {k["name"]: k for k in KNOWN_LOCKS}
    candidates: list[str] = [k["name"] for k in KNOWN_LOCKS]
    try:
        for f in ops_dir.iterdir():
            if f.name.endswith(".lock") and f.name not in candidates:
                candidates.append(f.name)
    except OSError:
        pass

    disp_state: dict[str, Any] = {}
    ds, ds_err = _read_json(root / "ops" / ".dispatcher_state.json", {})
    if isinstance(ds, dict):
        disp_state = ds

    for name in candidates:
        p = ops_dir / name
        if not p.exists():
            continue
        desc = known.get(name) or {"kind": name}
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        pid, ts, owner = parse_lock_record(text)

        age: float | None = None
        mismatch = False
        if desc["kind"] == "dispatcher":
            started = str(disp_state.get("started_at") or "")
            ts = started or ts
            age = _lock_age_seconds(started) if started else None
            state_pid = disp_state.get("pid")
            if pid is not None and state_pid is not None and int(state_pid) != pid:
                mismatch = True
        else:
            age = _lock_age_seconds(ts)

        alive = _pid_state(pid) if pid is not None else None
        verdict = "持有中"
        flags: list[str] = []
        if mismatch:
            verdict = "疑似死锁（账实不符：锁 pid 与 dispatcher_state pid 不一致）"
            flags.append("账实不符")
        elif desc["kind"] == "git_write":
            # 写锁是**跨命令持有**的（acquire 子进程写完即退出，真正持锁的是同一路 tick 的
            # 后续命令），所以「pid 已退出」是常态而非死锁（q-503）。判死只认时间线。
            if age is not None and age > GITLOCK_STALE:
                verdict = "可回收（超 STALE 600s，下一次 acquire 按时间强制回收）"
                flags.append("超 STALE")
            elif age is not None and age >= GITLOCK_WARN_AT:
                verdict = "长持有告警（未超 STALE，先不抢）"
                flags.append("过告警线")
            elif alive is False:
                verdict = "跨命令持有（holder 进程已退出属正常，等 STALE 或人工 reclaim）"
                flags.append("holder 已退出（不回收）")
            elif alive is None:
                verdict = "未知（pid 存活查不到，不判死）"
        elif alive is False:
            verdict = "疑似死锁（pid 不存在）"
            flags.append("pid 不存在")
        elif alive is None:
            verdict = "未知（pid 存活查不到，不判死）"

        out.append({
            "name": name, "kind": desc["kind"], "pid": pid, "owner": owner,
            "since": ts, "age_seconds": None if age is None else round(age, 1),
            "pid_alive": alive, "mismatch": mismatch, "verdict": verdict, "flags": flags,
            "needs_release": (desc["kind"] == "git_write" and alive is not False
                              and verdict == "持有中" and age is not None and age < GITLOCK_WARN_AT),
        })
    return out


def _latest_progress(item: dict[str, Any]) -> str:
    prog = item.get("progress") or []
    if isinstance(prog, list) and prog:
        last = prog[-1]
        if isinstance(last, dict):
            return str(last.get("note") or "")
    return str(item.get("note") or "")


def find_blockers(lanes: list[dict[str, Any]], queue_items: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """每条线的卡点与在等谁；没有显式记录就写未知，不编。"""
    out: list[dict[str, Any]] = []
    for lane in lanes:
        task = str(lane.get("task") or lane.get("task_ref") or "")
        item = queue_items.get(task) or {}
        reason = _latest_progress(item) or str(lane.get("note") or "")
        waits_on = sorted({w for w in _qids(reason) if w != task})
        deferred = str(item.get("defer_until") or "")
        if deferred and deferred > now():
            reason = f"被 defer 到 {deferred}" + (f"；{reason}" if reason else "")
        if not reason:
            reason = "未知（无显式卡点记录）"
        out.append({"task": task or lane.get("owner"), "owner": lane.get("owner"),
                    "reason": reason, "waits_on": waits_on})
    return out


def _qids(text: str) -> list[str]:
    import re
    return re.findall(r"q-\d+", str(text))


# ---------------------------------------------------------------- 协作事件解析与告警判定


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00").split("+")[0])
    except ValueError:
        return None


_OWNER_PREFIXES = ("tick:", "tick-", "dispatcher:", "dispatcher-", "agent:", "agent-")


def _actor_base(actor: str) -> str:
    """归一化 actor：去 `tick:` / `tick-` / `dispatcher:` 等前缀并小写，用于归属比对（展示仍用原名）。"""
    a = str(actor or "").strip().lower()
    for p in _OWNER_PREFIXES:
        if a.startswith(p):
            a = a[len(p):]
            break
    if ":" in a:
        a = a.split(":")[-1]
    return a.strip()


def _parse_evt_line(line: str) -> dict[str, Any] | None:
    """解析冻结契约的 plaintext 行：``EVT=claim by=.. id=.. rc=.. at=..``。

    非 EVT= 行返回 None（交给 legacy JSONL 路径）；字段缺失留空，不猜默认值。
    """
    if not line.startswith("EVT="):
        return None
    fields: dict[str, str] = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            fields[k.strip()] = v.strip()
    evt = fields.get("EVT", "")
    if not evt:
        return None
    rc_raw = fields.get("rc", "")
    rc = int(rc_raw) if rc_raw.lstrip("-").isdigit() else None
    return {"evt": evt, "by": fields.get("by", ""), "id": fields.get("id", ""),
            "rc": rc, "at": fields.get("at", ""), "source": "evt"}


def _event_from_legacy(row: dict[str, Any]) -> dict[str, Any] | None:
    """既有 JSONL 行向后兼容映射。

    claim→claim、收口类→finish、fallback/claim_refused/release/relinquish 按动作兜底；
    若 `detail` 内嵌了冻结契约的 `EVT=...` 片段（认领协议线现在就这么写），片段字段覆盖兜底值。
    其余动作不进协作事件流。
    """
    action = str(row.get("action") or "")
    detail = str(row.get("detail") or "")
    evt: str | None = None
    rc: int | None = None
    if action in LEGACY_CLAIM_ACTIONS:
        evt, rc = "claim", 0
    elif action in LEGACY_FINISH_ACTIONS:
        evt = "finish"
    elif action in LEGACY_ACTION_EVT:
        evt = LEGACY_ACTION_EVT[action]
    ev: dict[str, Any] = {"evt": evt or "", "by": str(row.get("actor") or ""),
                          "id": str(row.get("task") or row.get("target") or ""),
                          "rc": rc, "at": str(row.get("ts") or ""), "source": "legacy"}
    if "EVT=" in detail:
        parsed = _parse_evt_line(detail[detail.index("EVT="):])
        if parsed:
            for k in ("evt", "by", "id", "rc", "at"):
                if parsed.get(k) not in ("", None):
                    ev[k] = parsed[k]
    if not ev["evt"]:
        return None
    return ev


def event_paths(root: Path = ROOT) -> list[Path]:
    """事件候选文件：主 journal 优先，sidecar 存在才读（不存在不造文件）。"""
    paths = [root / "data" / "logs" / "journal.jsonl"]
    for rel in EVENT_SIDECARS:
        paths.append(root / rel)
    return [p for p in paths if p.exists()]


def read_collab_events(root: Path = ROOT, paths: list[Path] | None = None) -> list[dict[str, Any]]:
    """读协作事件流：契约 EVT= plaintext 行 + 既有 JSONL 认领/收口行，按时间升序。

    坏行/非事件行一律跳过，不抛——看板不能因为日志里一条碎片整页崩。
    """
    out: list[dict[str, Any]] = []
    for p in (paths or event_paths(root)):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            ev = _parse_evt_line(line)
            if ev is not None:
                out.append(ev)
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                ev = _event_from_legacy(row)
                if ev:
                    out.append(ev)
    out.sort(key=lambda e: e.get("at") or "")
    return out


def detect_collab_audits(events: Sequence[dict[str, Any]],
                         lanes: Sequence[dict[str, Any]],
                         queue_items: dict[str, dict[str, Any]],
                         now: datetime | None = None,
                         alive_tasks: set[str] | None = None) -> dict[str, Any]:
    """三类协作告警检测：越权认领 / 静默回落 / 归属缺失。

    判定口径（与事故形态一一对应）：

    - **OWNER_MISSING**：`EVT=claim` 行 `by` 为空 / unknown / 占位符，归属无法追溯。
    - **UNAUTHORIZED_CLAIM**：claim 的 actor 在黑板登记里没有对应占用声明，
      或队列 `claimed_by` 也不是该 actor；登记存在但线号与任务不符，单列「声明线号不符」。
      声明比对认两个来源：`.collab_state.json` 的 lanes（黑板）+ `queue.json` 的 claimed_by（队列账）。
    - **SILENT_FALLBACK**：同一 actor 先 `claim_fail` rc=4（NOT_FOUND），
      窗口内又 claim 到**另一个**任务，且中间没有 `EVT=fallback` 行——
      即「自己回落到 next 拿到的活、却没留回落痕」（q-selftest2 → q-465 事故形态）。

    误报边界：

    - 审计对象只覆盖**当前存活**任务（在跑 / 黑板登记 / 槽位）；历史已收口任务不再拿当前
      状态回溯判越权，否则旧 journal 会刷屏。静默回落按时间窗配对，不受存活集合限制。
    - rc=5 TAKEN_BY / rc=6 NOT_CLAIMABLE 不属于自行回落，不配对；
      有显式 `EVT=fallback` 行的回落不算静默；不同 actor 不互相配对。
    """
    by_owner: dict[str, dict[str, Any]] = {}
    by_task: dict[str, dict[str, Any]] = {}
    for lane in lanes or []:
        owner = _actor_base(lane.get("owner"))
        task = str(lane.get("task") or lane.get("task_ref") or "")
        if owner:
            by_owner.setdefault(owner, lane)
        if task:
            by_task.setdefault(task, lane)
    queue_owner = {str(k): _actor_base((v or {}).get("claimed_by"))
                   for k, v in (queue_items or {}).items()}
    alive = alive_tasks if alive_tasks is not None else set(queue_owner) | set(by_task)

    alerts: list[dict[str, Any]] = []
    pending_fail: dict[str, dict[str, Any]] = {}

    for ev in events:
        actor = str(ev.get("by") or "")
        base = _actor_base(actor)
        task = str(ev.get("id") or "")
        evt = ev.get("evt")
        ts = _parse_dt(ev.get("at"))

        if evt == "fallback":
            if base and base in pending_fail:
                pending_fail[base]["covered"] = True
            continue
        if evt == "claim_fail":
            if ev.get("rc") == 4 and base:
                pending_fail[base] = {"req_id": task, "at": ts,
                                      "at_str": ev.get("at") or "", "covered": False}
            continue
        if evt != "claim":
            continue

        if task not in alive:
            # 历史已收口任务：不回溯判越权/归属缺失，仅参与回落配对。
            continue

        if actor.strip().lower() in ACTOR_MISSING:
            alerts.append({"kind": "OWNER_MISSING", "actor": actor, "task": task,
                           "at": ev.get("at") or "",
                           "detail": "claim 行 by 为空/unknown，归属无法追溯"})
            continue

        lane_o = by_owner.get(base)
        lane_t = by_task.get(task)
        q_owner = queue_owner.get(task)
        authorized = False
        mismatch = False
        if lane_o is not None:
            o_task = str(lane_o.get("task") or lane_o.get("task_ref") or "")
            if o_task == task:
                authorized = True
            else:
                mismatch = True
        if not authorized and lane_t is not None and _actor_base(lane_t.get("owner")) == base:
            authorized = True
        if not authorized and q_owner and q_owner == base:
            authorized = True
        if not authorized:
            reason = "声明线号不符" if mismatch else "无占用声明（黑板与队列均无该 actor 对该任务的归属）"
            alerts.append({"kind": "UNAUTHORIZED_CLAIM", "actor": actor, "task": task,
                           "at": ev.get("at") or "", "detail": reason})

        pf = pending_fail.get(base)
        if pf and pf.get("req_id") and task and task != pf["req_id"]:
            if ts is not None and pf.get("at") is not None:
                gap = (ts - pf["at"]).total_seconds() / 60.0
                if gap < 0 or gap > FALLBACK_WINDOW_MIN:
                    pf = None
            if pf and not pf.get("covered"):
                alerts.append({
                    "kind": "SILENT_FALLBACK", "actor": actor, "task": task,
                    "at": ev.get("at") or "",
                    "detail": f"先 claim {pf['req_id']} 失败(rc=4)，未留 EVT=fallback 即回落认领 {task}",
                })
            pending_fail.pop(base, None)

    counts = {"unauthorized": 0, "silent_fallback": 0, "owner_missing": 0, "fallback": 0}
    kind_map = {"UNAUTHORIZED_CLAIM": "unauthorized", "SILENT_FALLBACK": "silent_fallback",
                "OWNER_MISSING": "owner_missing"}
    for a in alerts:
        counts[kind_map[a["kind"]]] += 1
    counts["fallback"] = sum(1 for e in events if e.get("evt") == "fallback")
    return {"alerts": alerts, "counts": counts}


# ---------------------------------------------------------------- 槽位归属对账（同槽位内部自洽）

TASK_ID_RE = re.compile(r"^q-\d+$")


def _owner_legal_for_task(owner: str, task: str) -> bool:
    """owner 是否为任务 task 的合法等价主体：同号，或 `tick:<号>` / `tick-<号>` 这类前缀形式。"""
    if not owner or not task:
        return False
    return _actor_base(owner) == _actor_base(task)


def detect_assignment_audits(rows: Sequence[dict[str, Any]],
                            queue_items: dict[str, dict[str, Any]],
                            slots: Sequence[dict[str, Any]],
                            now: datetime | None = None) -> dict[str, Any]:
    """槽位内部自洽对账：任务号与认领者对不上、或认领者已收口仍挂槽位。

    - **SLOT_OWNER_MISMATCH**：槽位/队列账内，任务号与 owner 不是同一合法主体
      （合法：owner==任务号，或 owner 为 ``tick:<任务号>`` 等价形式）。
    - **STALE_ASSIGNED**：owner 指向的任务已不在 `in_progress`（done/failed/dropped/不在队列），
      却仍被写进槽位 → 标注「槽位记账滞后」。

    误报边界：

    - 黑板自登记（仅 board 来源）的行不做槽位错配判定，归属冲突由既有 conflicts/zombies 管；
    - owner 自身就是本任务号时不再判 stale（自己的 worker 挂自己的任务）；
    - 非任务号占位 owner（manual / tick / unknown 等）不参与错配与 stale 判定；
    - 本函数只读装配结果，不回写 slots/queue/状态文件。
    """
    qstatus = {str(k): str((v or {}).get("status") or "") for k, v in (queue_items or {}).items()}
    alerts: list[dict[str, Any]] = []

    for row in rows or []:
        task = str(row.get("task") or "")
        owner = str(row.get("owner") or "")
        if not task or not owner:
            continue
        base = _actor_base(owner)
        sources = row.get("sources") or []
        common: dict[str, Any] = {
            "kind": "", "task": task, "owner": owner, "actor": owner,
            "slot": None, "sources": list(sources),
            "since": str(row.get("since") or ""), "at": str(row.get("since") or ""),
        }

        # STALE_ASSIGNED：owner 指向的任务已收口/消失（且不是自己挂自己）
        if base != _actor_base(task) and TASK_ID_RE.match(base):
            if base not in qstatus:
                common["kind"] = "STALE_ASSIGNED"
                common["detail"] = (f"认领者 {owner}（主体 {base}）对应的任务已不在队列；"
                                    f"槽位记账滞后，别按此 owner 对接")
                alerts.append(common)
            elif qstatus[base] != "in_progress":
                common["kind"] = "STALE_ASSIGNED"
                common["detail"] = (f"认领者 {owner}（主体 {base}）队列状态={qstatus[base]}"
                                    f"（非 in_progress）；槽位记账滞后")
                alerts.append(common)

        # SLOT_OWNER_MISMATCH：槽位/队列账内主体不一致；占位 owner 不报
        if "slots" in sources or "queue" in sources:
            if not _owner_legal_for_task(owner, task):
                placeholder = base in {"manual", "tick", "unknown", "", "none", "null"}
                looks_like_owner = TASK_ID_RE.match(base) or ":" in owner or "-" in owner
                if not placeholder and looks_like_owner:
                    alerts.append({**common, "kind": "SLOT_OWNER_MISMATCH",
                                   "detail": f"槽位任务 {task} 与认领者 {owner} 不一致"
                                             f"（合法形式：owner={task} 或 tick:{task}）"})

    counts = {"slot_mismatch": 0, "stale_assigned": 0}
    for a in alerts:
        if a["kind"] == "SLOT_OWNER_MISMATCH":
            counts["slot_mismatch"] += 1
        else:
            counts["stale_assigned"] += 1
    return {"alerts": alerts, "counts": counts}


# ---------------------------------------------------------------- 装配（三方共读）


def assemble_state(root: Path = ROOT, now: datetime | None = None) -> dict[str, Any]:
    """把持久化登记 + 队列在跑 + 槽位 + 锁 + git 现状装配成一份只读快照。

    这是 handoff.py / collab_health.py 读「当前线」的统一入口；派生字段每次现取，
    不落盘、不缓存。
    """
    cur = now or datetime.now()
    persisted = load_state(root).get("lanes") or {}

    queue_data, queue_err = _read_json(root / "ops" / "queue.json", {})
    items_raw = (queue_data.get("items") if isinstance(queue_data, dict) else None) or []
    queue_items = {str(i.get("id")): i for i in items_raw if isinstance(i, dict)}
    running = [i for i in items_raw if str(i.get("status")) == "in_progress"]

    slots_raw, slots_err = _read_json(root / "ops" / ".dispatcher_slots.json", [])
    slots = [s for s in slots_raw if isinstance(s, dict)] if isinstance(slots_raw, list) else []
    slot_by = {str(s.get("task") or ""): s for s in slots}

    rows: dict[str, dict[str, Any]] = {}

    def _touch(task: str) -> dict[str, Any]:
        return rows.setdefault(task, {
            "task": task, "owner": "", "files": [], "since": "",
            "note": "", "pid": None, "sources": [],
        })

    for item in running:
        task = str(item.get("id") or "")
        if not task:
            continue
        row = _touch(task)
        row["sources"].append("queue")
        row["owner"] = row["owner"] or str(item.get("claimed_by") or "")
        row["files"] = sorted(set(row["files"]) | {str(f) for f in (item.get("files") or []) if str(f).strip()})
        row["since"] = row["since"] or str(item.get("claimed_at") or "")
        row["pid"] = row["pid"] if row["pid"] is not None else item.get("holder_pid")
        row["note"] = row["note"] or str(item.get("note") or "")

    for task, slot in slot_by.items():
        if not task:
            continue
        row = _touch(task)
        if "slots" not in row["sources"]:
            row["sources"].append("slots")
        row["files"] = sorted(set(row["files"]) | {str(f) for f in (slot.get("files") or []) if str(f).strip()})
        row["since"] = row["since"] or str(slot.get("ts_start") or slot.get("started_at") or "")
        row["pid"] = row["pid"] if row["pid"] is not None else slot.get("pid")

    for task, info in persisted.items():
        if not task:
            continue
        row = _touch(task)
        if "board" not in row["sources"]:
            row["sources"].append("board")
        row["owner"] = row["owner"] or str(info.get("owner") or "")
        row["files"] = sorted(set(row["files"]) | {str(f) for f in (info.get("files") or []) if str(f).strip()})
        row["since"] = row["since"] or str(info.get("since") or "")
        row["note"] = row["note"] or str(info.get("note") or "")[:40]

    ordered = sorted(rows.values(), key=lambda r: (r["since"] or "9999", r["task"]))
    changed = git_changed(root)
    lanes_list = ordered
    events = read_collab_events(root)
    alive = {i["id"] for i in queue_items.values() if i.get("status") == "in_progress"}
    alive |= {str(l.get("task") or l.get("task_ref") or "") for l in persisted.values()}
    alive |= {str(s.get("task") or "") for s in slots}
    alive.discard("")
    event_audit = detect_collab_audits(events, list(persisted.values()), queue_items,
                                       now=cur, alive_tasks=alive)
    assign_audit = detect_assignment_audits(ordered, queue_items, slots, now=cur)
    audit = {
        "alerts": event_audit["alerts"] + assign_audit["alerts"],
        "counts": {**event_audit["counts"], **assign_audit["counts"]},
    }
    return {
        "generated_at": cur.isoformat(timespec="seconds"),
        "lanes": lanes_list,
        "audit": audit,
        "counts": {"slots": len(slots), "queue": len(running), "board": len(persisted)},
        "conflicts": find_conflicts(lanes_list),
        "undeclared": find_undeclared(changed, lanes_list, root=root),
        "zombies": find_zombies(lanes_list, now=cur),
        "locks": lock_snapshot(root),
        "blockers": find_blockers(lanes_list, queue_items),
        "changed": changed,
        "ahead": git_ahead(root),
        "errors": "；".join(x for x in (queue_err, slots_err) if x),
    }


# ---------------------------------------------------------------- 看板渲染


def _truncate(text: str, width: int) -> str:
    text = str(text or "")
    return text if len(text) <= width else text[: width - 1] + "…"


def _console_width() -> int:
    try:
        return max(72, min(120, shutil.get_terminal_size((100, 24)).columns))
    except OSError:
        return 100


def render_status(state: dict[str, Any]) -> str:
    """四块纯文本看板：线清单 / 冲突与漏声明 / 锁状态 / 卡点与待谁。

    纯文本、无 ANSI 颜色码（控制台会乱码）；红行一律以 `!!` 前缀。
    """
    width = _console_width()
    lines: list[str] = []
    lanes = state.get("lanes") or []
    lines.append(f"# 协作看板 · {state.get('generated_at', '?')}｜共 {len(lanes)} 条线")
    if state.get("errors"):
        lines.append(f"!! 读数告警：{state['errors']}（缺的来源按「未知」处理）")

    # ① 线清单
    lines.append("")
    lines.append("== 线清单（owner / 开始时间 / 文件 / 任务） ==")
    if not lanes:
        lines.append("  （查不到在跑的线——slots、队列、黑板都没有，别当成 0 路）")
    for lane in lanes:
        files = "、".join(lane.get("files") or []) or "文件未知"
        since = lane.get("since") or "起跑时间未知"
        owner = lane.get("owner") or "未知"
        src = "+".join(lane.get("sources") or []) or "来源未知"
        head = f"  {_truncate(lane.get('task') or owner, 14)}｜owner={_truncate(owner, 18)}｜起于 {_truncate(since, 19)}｜来源 {src}"
        lines.append(head)
        lines.append(f"      文件：{_truncate(files, width - 8)}")

    # ② 冲突与漏声明
    lines.append("")
    lines.append("== 冲突与漏声明 ==")
    conflicts = state.get("conflicts") or []
    undeclared = state.get("undeclared") or []
    zombies = state.get("zombies") or []
    if not conflicts and not undeclared and not zombies:
        lines.append("  无文件冲突、无漏声明、无僵尸声明")
    for c in conflicts:
        lines.append(f"!! 冲突：{c['a']} ↔ {c['b']} 都声明 {_truncate('、'.join(c['files']), width - 12)}"
                     f"（{c.get('a_since') or '?'} / {c.get('b_since') or '?'}）")
    for u in undeclared:
        lines.append(f"!! 漏声明：工作区已改动 [{u['status']}] {u['path']}，没有任何线声明")
    for z in zombies:
        lines.append(f"!! 疑似僵尸声明：{z['task']}（owner={z.get('owner')}）已登记 {z['age_hours']}h，"
                     f"超 {ZOMBIE_HOURS}h 未释放，请复核（不自动清）")

    # 协作告警：越权认领 / 静默回落 / 归属缺失（事件流审计）
    lines.append("")
    lines.append("== 协作告警（越权认领 / 静默回落 / 归属缺失） ==")
    audit_alerts = (state.get("audit") or {}).get("alerts") or []
    if not audit_alerts:
        lines.append("  无越权认领、无静默回落、无归属缺失")
    for a in audit_alerts:
        lines.append(f"!! {a['kind']}：{a.get('actor') or '?'}｜{a.get('task') or '?'}｜"
                     f"{a.get('at') or '?'}｜{a.get('detail') or ''}")

    # ③ 锁状态
    lines.append("")
    lines.append("== 锁状态（持有者 / 时长 / 是否死锁） ==")
    locks = state.get("locks") or []
    if not locks:
        lines.append("  无持有的锁")
    for lk in locks:
        age = "未知" if lk["age_seconds"] is None else f"{lk['age_seconds']:.0f}s"
        owner = lk.get("owner") or "未署名"
        pid = lk.get("pid") if lk.get("pid") is not None else "?"
        prefix = "!!" if lk["verdict"].startswith("疑似死锁") else "  "
        lines.append(f"{prefix}{lk['name']}｜pid={pid}｜owner={owner}｜持有 {age}｜{lk['verdict']}")

    # ④ 卡点与待谁
    lines.append("")
    lines.append("== 卡点与待谁 ==")
    blockers = state.get("blockers") or []
    if not blockers:
        lines.append("  无在跑线")
    for b in blockers:
        wait = "、".join(b.get("waits_on") or []) or "无显式等待"
        lines.append(f"  {b['task']}｜卡点：{_truncate(b['reason'], width - 24)}｜等待：{wait}")

    return "\n".join(lines)


# ---------------------------------------------------------------- 实时视图（live）


def live_view(root: Path = ROOT, now: datetime | None = None) -> dict[str, Any]:
    """此刻谁在干什么：槽位/队列/黑板三路合并 + 事件流审计告警。

    派生读数每次现取，不写事实源；持有分钟数取最早的起跑时间（队列 claimed_at →
    槽位 ts_start → 黑板 since），读不到写「未知」，不补 0。
    """
    cur = now or datetime.now()
    state = assemble_state(root, now=cur)
    audit = state.get("audit") or {"alerts": [], "counts": {}}
    alerts = audit.get("alerts") or []

    rows: list[dict[str, Any]] = []
    for row_idx, lane in enumerate(state["lanes"], 1):
        since = str(lane.get("since") or "")
        held_min: float | None = None
        dt = _parse_dt(since)
        if dt is not None:
            held_min = max(0.0, (cur - dt).total_seconds() / 60.0)
        row_alerts = []
        for a in alerts:
            if a.get("task") and a["task"] == lane.get("task"):
                a["slot"] = row_idx
                row_alerts.append(dict(a, held_min=held_min))
        kinds = {a["kind"] for a in row_alerts}
        if "STALE_ASSIGNED" in kinds:
            owner_flag = "stale"
        elif "SLOT_OWNER_MISMATCH" in kinds:
            owner_flag = "mismatch"
        else:
            owner_flag = "ok"
        rows.append({
            "task": lane.get("task") or lane.get("owner") or "?",
            "owner": lane.get("owner") or "",
            "since": since,
            "held_min": held_min,
            "declared": "board" in (lane.get("sources") or []),
            "sources": lane.get("sources") or [],
            "owner_flag": owner_flag,
            "alerts": row_alerts,
        })

    silent_1h = [a for a in alerts if a["kind"] == "SILENT_FALLBACK" and (
        (dt := _parse_dt(a.get("at"))) is None or (cur - dt).total_seconds() <= SILENT_LOOKBACK_MIN * 60)]
    counts = audit.get("counts") or {}
    cap = live_capacity(root)
    summary = {
        "running": len(rows),
        "capacity": cap["value"],
        "capacity_source": cap["source"],
        "queue_capacity": cap["queue_value"],
        "queue_live": cap["queue_live"],
        "state_capacity": cap["state_value"],
        "capacity_drift": cap["drift"],
        "capacity_drift_detail": cap["drift_detail"],
        "ownerless": sum(1 for r in rows if not r["owner"]),
        "conflicts": len(state.get("conflicts") or []),
        "unauthorized": int(counts.get("unauthorized", 0)),
        "silent_fallback_1h": len(silent_1h),
        "owner_missing": int(counts.get("owner_missing", 0)),
        "slot_mismatch": int(counts.get("slot_mismatch", 0)),
        "stale_assigned": int(counts.get("stale_assigned", 0)),
    }
    return {"generated_at": cur.isoformat(timespec="seconds"), "rows": rows,
            "alerts": alerts, "summary": summary}


def render_live(view: dict[str, Any]) -> str:
    """纯文本实时视图：行首固定标签（SUMMARY/SLOT/ALERT），可 grep、可贴微信/日志。"""
    s = view["summary"]
    queue_txt = (f"queue.max_parallel()={s['queue_capacity']}" if s.get("queue_live")
                 else f"queue 口径镜像={s['queue_capacity']}（临时根未回读生产）")
    cap_line = (f"SUMMARY 在跑 {s['running']}/{s['capacity']}"
                f"｜分母 {s['capacity']} ← {s['capacity_source']}｜{queue_txt}")
    if s.get("capacity_drift"):
        cap_line += f"｜⚠CAPACITY_DRIFT {s.get('capacity_drift_detail') or ''}"
    lines = [
        f"# 协作实时视图 · {view['generated_at']}",
        cap_line + f"｜无主 {s['ownerless']}｜冲突 {s['conflicts']}"
        f"｜越权 {s['unauthorized']}｜静默回落(近{SILENT_LOOKBACK_MIN}min) {s['silent_fallback_1h']}"
        f"｜归属缺失 {s['owner_missing']}｜槽位错配 {s['slot_mismatch']}｜记账滞后 {s['stale_assigned']}",
        "",
        "-- 槽位 --",
    ]
    if not view["rows"]:
        lines.append("  （查不到在跑任务——slots/队列/黑板都没有，别当成 0 路，先跑 dispatcher --status）")
    for i, r in enumerate(view["rows"], 1):
        held = "未知" if r["held_min"] is None else f"{r['held_min']:.1f}min"
        declared = "yes" if r["declared"] else "no"
        owner = r["owner"] or "无主"
        flag = r.get("owner_flag") or "ok"
        if flag == "stale":
            owner += "⚠记账滞后"
        elif flag == "mismatch":
            owner += "⚠错配"
        src = "+".join(r["sources"]) or "来源未知"
        lines.append(f"SLOT[{i}] {r['task']}｜owner={owner}｜持有 {held}｜声明={declared}｜来源 {src}")
        for a in r["alerts"]:
            lines.append(f"  ALERT {a['kind']}｜{a.get('at') or '?'}｜{a.get('detail') or ''}")

    lines.append("")
    lines.append("-- 告警 --")
    if not view["alerts"]:
        lines.append("  无告警")
    for a in view["alerts"]:
        slot = a.get("slot")
        slot_tag = f"｜SLOT[{slot}]" if slot else ""
        lines.append(f"ALERT {a['kind']}｜{a.get('actor') or '?'}｜{a.get('task') or '?'}"
                     f"{slot_tag}｜{a.get('at') or '?'}｜{a.get('detail') or ''}")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def cmd_list(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else ROOT
    with lock(lock_path(root)):
        data = load(state_path(root))
        _backfill(data, root)
        removed = reap(data, root)
        save_state(data, root)
    rows = list((data.get("lanes") or {}).values())
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(render_status(assemble_state(root)))
        if removed:
            print(f"removed: {'、'.join(removed)}（last_seen 超 {PID_STALE_MIN} 分钟且宿主进程已退出）")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else ROOT
    print(render_status(assemble_state(root)))
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else ROOT
    print(render_live(live_view(root)))
    return 0


def cmd_claim_line(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else ROOT
    info = claim_line(args.by, args.files or [], args.task or "", args.note or "", root)
    print(f"CLAIMED {info['task']}｜owner={info['owner']}｜{len(info['files'])} 个文件｜{info['note']}")
    return 0


def cmd_release_line(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else ROOT
    ok = release_line(getattr(args, "by", "") or "", getattr(args, "task", "") or "", root)
    print("RELEASED" if ok else "NOT_FOUND 没有匹配的登记")
    return 0 if ok else 1


def cmd_join(args: argparse.Namespace) -> int:
    files = [f for f in (args.files or "").split(",") if f.strip()]
    info = join(args.task, files, args.note or "", Path(args.root) if args.root else ROOT)
    print(f"JOINED {info['task']}｜{len(info['files'])} 个文件｜{info['note']}")
    return 0


def cmd_step(args: argparse.Namespace) -> int:
    info = step(args.task, args.note, Path(args.root) if args.root else ROOT)
    if info is None:
        print(f"NOT_ON_BOARD {args.task}（还没登记，先 claim-line）")
        return 1
    print(f"STEP {args.task}｜{args.note}")
    return 0


def cmd_leave(args: argparse.Namespace) -> int:
    ok = leave(args.task, Path(args.root) if args.root else ROOT)
    print(f"LEFT {args.task}" if ok else f"NOT_ON_BOARD {args.task}")
    return 0


_JOURNAL_MOD: Any = None


def _journal_mod() -> Any:
    """按路径加载 ops/journal.py（照 queue.py 的加载方式，避免 ops/ 遮蔽标准库）。"""
    global _JOURNAL_MOD
    if _JOURNAL_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ops_journal_from_board", Path(__file__).resolve().parent / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _JOURNAL_MOD = mod
    return _JOURNAL_MOD


def log_edit_collision(files: list[str], by: str, peers: list[str],
                       root: Path = ROOT) -> None:
    """同文件双写留痕（b-536 ③）：`EVT=edit_collision files=.. by=.. loser=..`。

    开工前 check 是「动笔前第一道闸」，检出重叠即写 journal：by=检出方（后来者），
    loser=检出方（应让出），peers=已占用该文件的另一路任务。日志失败不挡检查。
    """
    if not files:
        return
    line = (f"EVT=edit_collision files={','.join(files)} by={by or '?'} "
            f"loser={by or '?'} peers={','.join(peers) or '?'} at={now()}")
    try:
        jm = _journal_mod()
        path = Path(root) / "data" / "logs" / "journal.jsonl"
        jm.log("edit_collision", line, peers[0] if peers else "",
               actor_id=by or None, task_id=_task_of(by), path=path)
        jm.append_plaintext(line, path=path)
    except Exception:  # noqa: BLE001 —— 日志失败不影响检查结论
        pass


def _task_of(actor: str) -> str | None:
    """tick:q-665 / q-665 / tick-665 → q-665；`unowned:precheck` 这类无主身份 → None。

    q-856 起预检可能没有任务号：宁可在 journal 的 task 字段留空，也不把身份字符串
    冒充成任务号（否则事后按 task 过滤会多出一堆假条目）。
    """
    text = (actor or "").strip()
    for prefix in ("tick:", "tick-"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text if re.fullmatch(r"q-\d+", text) else None


PRECHECK_FALLBACK_ACTOR = "unowned:precheck"


def precheck_actor(env: dict[str, str] | None = None) -> str:
    """开工预检的身份：``--by`` 没给时按 DOUBAO_TICK / ASTOCK_TASK 认，认不出就 fixed actor。

    q-856：以前 ``board.py check --files a,b`` 不带 ``--by`` 检出撞车时**什么都不写**，
    journal 里查不到「谁在预检时撞了」——撞车事实被隐形。现在预检也落痕，身份尽量自报：
    派工器注入的 ``DOUBAO_TICK``（如 ``q-848``）或 ``ASTOCK_TASK`` 归一成 ``tick:<task>``；
    两者都没有（手工/未知宿主）就用 ``unowned:precheck``，宁可标「无主」也不丢事件。
    """
    env = os.environ if env is None else env
    for key in ("DOUBAO_TICK", "ASTOCK_TASK"):
        raw = (env.get(key) or "").strip()
        if not raw:
            continue
        if raw.startswith(("tick:", "tick-")):
            return raw
        return f"tick:{raw}"
    return PRECHECK_FALLBACK_ACTOR


def cmd_check(args: argparse.Namespace) -> int:
    files = [f for f in (args.files or "").split(",") if f.strip()]
    root = Path(args.root) if args.root else ROOT
    by = (getattr(args, "by", "") or "").strip()
    # 冲突判定不变：仍只按显式 --by 排除自己（预检不排除任何线，q-588 语义照旧）。
    hits = conflicts(files, root, exclude=by)
    if not hits:
        print(f"OK 无冲突（{len(files) or '全部'} 个文件）")
        return 0
    for h in hits:
        print(f"CONFLICT {h['task']}｜{h['reason']}｜{'、'.join(h['files']) or '（独占）'}")
    # q-856：落痕这一步不再要求 --by；没给就自报身份，取不到记为 unowned:precheck。
    actor = by or precheck_actor()
    clash_files = sorted({p for h in hits for p in (h.get("files") or [])})
    log_edit_collision(clash_files or files, actor,
                       [str(h.get("task") or "?") for h in hits], root)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多 agent 共享黑板 + 协作状态看板")
    ap.add_argument("--root", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="四块协作看板")
    p_status.set_defaults(func=cmd_status)

    p_list = sub.add_parser("list", help="现在谁在干什么（兼容旧口径）")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_live = sub.add_parser("live", help="实时视图：谁在干什么 + 越权/回落/归属告警")
    p_live.set_defaults(func=cmd_live)

    p_claim = sub.add_parser("claim-line", help="登记一条线的文件占用")
    p_claim.add_argument("--by", required=True, help="线路 owner（如 A / tick:q-437）")
    p_claim.add_argument("--files", nargs="*", default=[], help="占用文件（空格分隔）")
    p_claim.add_argument("--task", default="", help="关联任务号 q-xxx")
    p_claim.add_argument("--note", default="")
    p_claim.set_defaults(func=cmd_claim_line)

    p_release = sub.add_parser("release-line", help="释放一条线的登记")
    p_release.add_argument("--by", default="")
    p_release.add_argument("--task", default="")
    p_release.set_defaults(func=cmd_release_line)

    p_join = sub.add_parser("join", help="兼容 queue.py：声明我这一路")
    p_join.add_argument("--task", required=True)
    p_join.add_argument("--files", default="")
    p_join.add_argument("--note", default="")
    p_join.set_defaults(func=cmd_join)

    p_step = sub.add_parser("step", help="记一步进展")
    p_step.add_argument("--task", required=True)
    p_step.add_argument("--note", required=True)
    p_step.set_defaults(func=cmd_step)

    p_leave = sub.add_parser("leave", help="我这一路收工了")
    p_leave.add_argument("--task", required=True)
    p_leave.set_defaults(func=cmd_leave)

    p_check = sub.add_parser("check", help="我要改的文件会不会撞")
    p_check.add_argument("--files", default="")
    p_check.add_argument("--by", default="", help="本路 owner（如 tick:q-588）；自己的线不算冲突")
    p_check.set_defaults(func=cmd_check)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
