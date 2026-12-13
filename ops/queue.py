"""ops/queue.py — 持续优化任务队列（无第三方依赖）

用法：
    python ops/queue.py stats
    python ops/queue.py list [--all]
    python ops/queue.py next            # 打印下一个可认领任务的 id
    python ops/queue.py claim --id q-001 --by tick
    python ops/queue.py progress --id q-001 --note "已跑到 201/2000" --defer-until 2026-12-07T04:00
    python ops/queue.py done  --id q-001 --note "改了什么"
    python ops/queue.py fail  --id q-001 --note "为什么失败"
    python ops/queue.py add   --title "..." --priority 2 [--files a.py,b.py] [--accept "验收口径"]
    python ops/queue.py defer --id q-106 --until 2026-12-08T09:40   # 未到点前 next 不发放
    python ops/queue.py undefer --id q-106                          # 提前解禁
    python ops/queue.py refill          # 根据仓库现状自动补任务
    python ops/queue.py due             # 打印今天还没跑的定时职责
    python ops/queue.py stamp --key daily   # 标记 daily 职责今天已跑
    python ops/queue.py reclaim --dry-run   # 租约体检：谁会被回收、谁该延租（只读）
    python ops/queue.py reclaim --apply     # 真按判定回收（活着的不动，pid 死了/超 120 分钟才回收）
    python ops/queue.py forward-record --date 2026-12-07 --state PASS --forward 5
                                        # 记 22:35 快照验收判定（refill 据此停补）

设计约束（对应 AUTONOMY.md）：
- 同一时刻只允许一个任务处于 in_progress；认领时若已有别的任务在跑，直接拒绝。
- files 字段用于声明独占文件；与在跑任务的文件重叠则不发放。
- 卡住超过 90 分钟的 in_progress 会被自动回收为 pending（记一次 stale）；
  但回收前先探认领者进程：claim 记 holder_pid（--by tick:q-162 → 派工器槽位里的
  宿主 pid），**pid 已死立刻回收（认领满 3 分钟后判，q-333）**；90 分钟线上还活着
  就延租到 120 分钟并记 lease_renewed；没有 holder_pid 的旧记录按 120 分钟硬线回收
  （见 `reclaim --dry-run`）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
# 读交易日历要 import utils（仓库根的包）。只把**仓库根**放进路径，绝不放 ops/：
# 一旦 ops/ 在路径上，`import queue` 会被本文件截胡（见 _load_refill 的注释）。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# 队列与锁：默认就是 ops/ 下的生产文件；`AQS_QUEUE_PATH` 只给单测/并发演练注入临时库
# （实跑留证要两条真进程抢同一份队列，绝不能拿生产 queue.json 当靶子）。
STORE = Path(os.environ.get("AQS_QUEUE_PATH") or (Path(__file__).resolve().parent / "queue.json"))
LOCK = STORE.parent / ".queue.lock"
SLOTS = Path(__file__).resolve().parent / ".dispatcher_slots.json"
# 槽位表的注入口（q-469）：单测/演练用 AQS_SLOTS_PATH 指到临时文件，
# 绝不改生产 ops/.dispatcher_slots.json——那里面记着别的路正在跑的真实 pid。
SLOTS_ENV = "AQS_SLOTS_PATH"
# 派工器的运行快照：并发配置（max_parallel）由它写，queue 的容量闸从它读。
# 读不到就按默认 8（与 dispatcher.default_parallel() 的硬上限一致）。
DISPATCH_STATE = Path(__file__).resolve().parent / ".dispatcher_state.json"
# 派工器唤起 tick 时注入 ASTOCK_TASK=<派给我的任务号>；跨任务号认领时靠它找回本进程宿主。
TASK_ENV = "ASTOCK_TASK"
STALE_MIN = 90
LEASE_MAX_MIN = 120
# q-333：holder_pid 已确认退出时的观察窗。认领后头 3 分钟里宿主可能还在起 node，
# 3 分钟后 pid 仍死 = 这一路真的没了，立刻回收，不必陪它等到 90 分钟线。
EARLY_RECLAIM_MIN = 3

# 人工暂停哨兵：文件存在 = 这条职责被明确停掉，due 不再报告它。
# 2026-12-07 起 modeltrain 线被用户停掉（GOAL §5），但 due 仍按 14 天间隔天天报，
# 下一位 tick 照着报单去起 GPU 作业就违背用户决定。哨兵让「停」这件事有落点，
# 而不是靠每个 agent 记得读 GOAL。恢复 = 删文件（且需用户明确同意重开）。
MODELTRAIN_PAUSE = Path(__file__).resolve().parent / ".modeltrain_paused"
WAKE_FILE = Path(__file__).resolve().parent / ".dispatcher_wake"
# 探针/自检类产物一律落 data/probe/（协议 v2）：dry-run 快照、自检 dump 都不许写 data/logs/
# —— 2026-12-07 事故正是自检 agent 把 probe_write.txt / probe_edit.txt 灌进了 data/logs/。
PROBE_DIR = ROOT / "data" / "probe"

# 协作认领协议 v2 的事件名（对外契约，别线看板/冒烟脚本按此解析 EVT= 前缀）。
EVT_CLAIM = "claim"
EVT_CLAIM_FAIL = "claim_fail"
EVT_FALLBACK = "fallback"
EVT_RELEASE = "release"
EVT_RELINQUISH = "relinquish"
EVT_FINISH = "finish"

# 协议 v2 退出码表（对外固定口径）：
#   0 成功；2 参数非法；3 STALE_OBJECT（任务对象已不存在，q-548）；4 NOT_FOUND；
#   5 TAKEN_BY:<actor>；6 NOT_CLAIMABLE:<reason>；7 并发已满；
#   8 NOT_OWNER: by=<x> status=<y>（认领身份不属于在跑执行者）
RC_OK = 0
RC_BAD_ARG = 2
RC_STALE_OBJECT = 3
RC_NOT_FOUND = 4
RC_TAKEN = 5
RC_NOT_CLAIMABLE = 6
RC_FULL = 7
RC_NOT_OWNER = 8   # NOT_OWNER：--by 指向一条已结束/不可认领的任务身份（q-631/q-632 事故）
RC_CORRUPT = 9  # 队列库损坏/不可读（F-12）：非零退出并落告警，禁止被上层当成空队列饥荒
RC_MISSING_FILES = 2  # q-665：claim 未带 --files 真实路径（与参数非法同码，reason=MISSING_FILES）

#: files 声明里的占位词：写法上是「这一轮不动文件」，不是路径（q-611）。
_FILES_PLACEHOLDERS = {"none", "null", "nil", "n/a", "na", "-", "—", "–", "tbd", "未声明"}

# 未声明 files 任务同时在池的上限（安全阀，与 orchestrator.py 同值）。
# 缺声明 ≠ 全仓独占：任一方空声明不再天然判 BUSY；两条都未声明的互踩风险由这个
# 小并发上限兜底，避免一条空声明任务把整队候选全部挡死（2026-12-07 q-478 事故）。
UNDECLARED_PARALLEL_MAX = 2


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


_JOURNAL: Any = None


def journal() -> Any:
    """按路径加载 ops/journal.py（不 import，避免 ops/ 进 sys.path 遮蔽标准库）。"""
    global _JOURNAL
    if _JOURNAL is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("ops_journal_from_queue",
                                                      Path(__file__).resolve().parent / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _JOURNAL = mod
    return _JOURNAL


def jlog(action: str, detail: str, target: str = "", by: str = "") -> None:
    """队列的每次状态流转都留痕（谁认领、谁收口、几点、哪条）。写失败不影响队列。

    `by` 是调用方自报的身份（如 `q-070`，由派工器写进 tick 的提示词）。环境变量在
    Windows 的 CLI → PowerShell 链路里会被清洗，靠不住，所以显式传比隐式继承可靠。
    """
    try:
        by = (by or "").strip()
        if by.startswith("tick:"):
            norm = by.split(":", 1)[1]
            actor_id, task_id = f"tick:{norm}", norm
        elif by.startswith("tick-"):
            # 有的 tick 自报成 --by tick-q082（把前缀也带上了），规范化回 tick:q082
            norm = by[len("tick-"):]
            actor_id, task_id = f"tick:{norm}", norm
        elif by.startswith("q-"):
            actor_id, task_id = f"tick:{by}", by
        elif by == "tick":
            actor_id, task_id = "tick", None   # 老口径的默认署名，别拼成 tick:tick
        else:
            actor_id, task_id = (by or None), None  # mainagent 这类非队列身份原样保留
        journal().log(action, detail, target, actor_id=actor_id, task_id=task_id)
    except Exception:  # noqa: BLE001 —— 日志不该把队列搞挂
        pass


def _actor(args: argparse.Namespace) -> str:
    """统一署名：`--by` 优先，其次别名 `--actor`；都缺省返回空串（由各命令定默认）。

    协议 v2：所有改队列状态的子命令同时接受 `--by` 与 `--actor`，同时给以 `--by` 为准。
    """
    by = str(getattr(args, "by", "") or "").strip()
    actor = str(getattr(args, "actor", "") or "").strip()
    return by or actor


def _actor_key(name: str) -> str:
    """身份归一化：`tick:q-709` / `tick-q-709` / `q-709` 视为同一路（q-709 归属校验用）。

    派工器唤起时 claim 署 `tick:<号>`，收工按提示词约定署 `<号>`，两种写法必须算同一个人，
    否则「持有者自己 release」会被误判成代交。
    """
    s = str(name or "").strip().lower()
    for prefix in ("tick:", "tick-"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s


def evt_log(evt: str, by: str, task: str, rc: int, reason: str = "", *,
            action: str = "", detail: str = "") -> None:
    """协议 v2 留痕：固定一行 `EVT=<evt> by=<actor> id=<task> rc=<n> at=<iso>`。

    - `action` 落 journal 的旧动作名（兼容 collab_health / journal_coverage 既有审计），
      缺省就用 evt 名；EVT kv 串写进 detail，别线按 `EVT=` 前缀即可反查谁、何时、哪条、结果。
    - `claim_fail` 必须带 rc 与短原因，禁止只记一行 failed。
    """
    actor = (by or "").strip() or "?"
    line = f"EVT={evt} by={actor} id={task or '-'} rc={rc} at={now()}"
    if reason:
        line += f" reason={reason}"
    body = f"{line}｜{detail}" if detail else line
    jlog(action or evt, body, task or "", by=actor)
    # 协议 v2：明文 EVT 行混排进主 journal，board 消费端按 `EVT=` 前缀解析。
    try:
        journal().append_plaintext(line)
    except Exception:  # noqa: BLE001 —— 日志失败不影响队列主流程
        pass


def probe_path(name: str) -> Path:
    """探针产物路径：data/probe/<name>，目录不存在就建；绝不指向 data/logs/。"""
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    return PROBE_DIR / name


def write_probe(name: str, payload: str) -> Path:
    """把一次探针/自检快照落到 data/probe/（协议 v2 禁止写 data/logs/）。"""
    p = probe_path(name)
    p.write_text(payload, encoding="utf-8", newline="\n")
    return p


def wake_dispatcher(path: Path | None = None) -> None:
    """收工、让出槽位或批量灌进新活时踢派工器一脚：它每 2 秒探一眼，看见就立即补位。

    光靠轮询也能发现，但「tick 已经退出」到「下一轮体检」之间那几秒，
    用户看到的就是「停了一路没人接」。refill/add 灌进可认领条目后同样要踢——
    否则新活在队列里躺着，派工器要等下一个完整体检周期才看见（2026-12-07 11:08 实测
    7 条可 claim 空等 10 分钟以上）。
    """
    try:
        (path or WAKE_FILE).touch()
    except OSError:
        pass


def max_parallel() -> int:
    """并发硬上限：读派工器**配置**（state.max_parallel），再退环境变量，最后默认 8。

    容量必须来自配置，不能来自「现在开了几路」：原实现拿 `.dispatcher_slots.json`
    的 list 长度当上限，而那个文件就是**当前在跑路数**的账本，于是 cap 恒等于
    in_progress——稳态下每一条新认领都被「并发已满 5/5」拒掉（2026-12-07T11:42
    本路 tick:q-440 实测 rc=7），派工器却仍按 --max-parallel 8 起新路，多起的路
    只能空转烧日预算（当日已唤起 217 次）。配置口径的唯一来源是派工器自己写的
    `ops/.dispatcher_state.json:max_parallel`，`AQS_MAX_PARALLEL` 只给测试/人工临时覆盖。
    """
    try:
        cap = int(os.environ.get("AQS_MAX_PARALLEL") or 0)
    except ValueError:
        cap = 0
    if cap > 0:
        return cap
    try:
        state = json.loads(DISPATCH_STATE.read_text(encoding="utf-8"))
        cap = int((state or {}).get("max_parallel") or 0)
    except (OSError, ValueError, TypeError):
        cap = 0
    return max(1, cap or 8)


def claim_files_mode() -> str:
    """q-665：claim --files 的强制口径。

    ``audit``（默认）——照旧放行，但把本次声明的文件落进条目的 ``files_at_claim``
    审计字段；``require``——没带真实 ``--files`` 直接 rc=2 MISSING_FILES，把
    「不声明就开工」挡在动笔之前。只认环境变量 ``AQS_CLAIM_FILES_MODE``。
    """
    raw = (os.environ.get("AQS_CLAIM_FILES_MODE") or "").strip().lower()
    return raw if raw in {"audit", "require"} else "audit"


_BOARD: Any = None


def board() -> Any:
    """惰性加载 ops/board.py：队列是权威，黑板只是给人/别的 tick 看的实时意图。"""
    global _BOARD
    if _BOARD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ops_board_from_queue", Path(__file__).resolve().parent / "board.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BOARD = mod
    return _BOARD


def board_join(task: str, files: list[str], note: str = "") -> None:
    try:
        board().join(task, files, note)
    except Exception:  # noqa: BLE001 —— 黑板写失败不影响认领
        pass


def board_leave(task: str) -> None:
    try:
        board().leave(task)
    except Exception:  # noqa: BLE001
        pass


def board_conflicts(files: list[str], task: str,
                     soft_undeclared_other: bool = False) -> list[dict[str, Any]]:
    """本路要改的文件和黑板其他路的交集（排除自己这条）。黑板读失败不算冲突。

    ``soft_undeclared_other=True``：对方 files 为空（未声明）的命中剔除出硬冲突——
    缺声明 ≠ 全仓独占（b-529 / q-478 事故回归），只有真文件重叠才硬拒。
    """
    try:
        rows = board().conflicts([f for f in files if f])
    except Exception:  # noqa: BLE001 —— 黑板坏了不许挡住任何认领
        return []
    rows = [h for h in rows if str(h.get("task")) != str(task)]
    if soft_undeclared_other:
        rows = [h for h in rows if h.get("files")]
    return rows



def load() -> dict[str, Any]:
    if not STORE.exists():
        return {"version": 1, "seq": 0, "items": [], "meta": {}}
    with STORE.open(encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("items", [])
    data.setdefault("meta", {})
    data.setdefault("seq", 0)
    return data


def save(data: dict[str, Any]) -> None:
    tmp = STORE.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, STORE)


class lock:
    """跨进程互斥：拿不到锁就等，最多 20 秒。"""

    def __enter__(self):
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    age = time.time() - LOCK.stat().st_mtime
                    if age > 120:
                        LOCK.unlink()
                        continue
                except FileNotFoundError:
                    continue
                time.sleep(0.4)
        raise SystemExit("队列被占用，放弃本次（下次 tick 再来）")

    def __exit__(self, *exc):
        try:
            LOCK.unlink()
        except FileNotFoundError:
            pass


def pid_alive(pid: int) -> bool:
    """只查询不杀。Windows 上绝不能用 os.kill(pid, 0)——那是 TerminateProcess。

    与 dispatcher._pid_alive 同一口径（OpenProcess + STILL_ACTIVE），但这里不 import
    dispatcher：queue 被每次 tick 调几十次，别为一个查询把派工器的整套依赖拉进来。
    """
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def _normalize_task(by: str) -> str:
    """tick:q-162 / tick-q162 / q-162 都归一成 q-162。"""
    s = (by or "").strip()
    for prefix in ("tick:", "tick-"):
        if s.startswith(prefix):
            return s[len(prefix):]
    return s


# 系统/通道身份：不是队列任务号，认领时不做任务状态闸。
SYSTEM_ACTORS = {"operator", "dispatcher", "guard", "mainagent", "manual",
                 "tick", "root", "admin", "bot", "agent"}

_TASK_ID_RE = re.compile(r"^q-\d+$")


def _identity_gate(actor: str, data: dict[str, Any],
                   target_id: str = "") -> dict[str, Any]:
    """认领身份闸（q-631/q-632 事故）：`--by` 必须能追到一条在跑的执行者。

    事故形态：q-624/q-621 已 finish，派生进程却用 `--by q-624 / --by q-621` 认领了
    q-631/q-632，新任务挂在已完成任务名下、pid=None 占槽，归属链断掉。

    返回与 `_decide_claim` 同构的决策字典：
    - 白名单：`tick:<任务号>` 派工器 tick、`operator/dispatcher/guard` 等系统身份直接放行；
    - 裸任务号 `q-xxx`：台账里查到且状态非 in_progress（done/failed/dropped/pending/
      defer…）→ rc=8 `NOT_OWNER`；查不到（自由命名 / 未知号）按旧口径放行，不误伤；
    - in_progress 身份：有 holder_pid 就必须探活，已退出同样 NOT_OWNER；无 pid 的旧记录放行。
    """
    a = (actor or "").strip()
    allow: dict[str, Any] = {"ok": True, "rc": RC_OK, "reason": "", "message": ""}
    if not a:
        return allow
    if a.startswith("tick:") or a.startswith("tick-"):
        return allow
    if a.lower() in SYSTEM_ACTORS:
        return allow
    task_id = _normalize_task(a)
    if target_id and task_id == target_id:
        return allow  # 裸号自指：认领派给自己的那条，属正常派工路径
    if not _TASK_ID_RE.match(task_id):
        return allow  # 自由命名（smoke 等）不按队列身份校验
    item = next((i for i in data.get("items", []) if str(i.get("id")) == task_id), None)
    if item is None:
        return allow  # 未知号：台账查无此身份，旧口径放行，不编造归属
    st = str(item.get("status") or "")
    if st == "in_progress":
        pid = item.get("holder_pid")
        if pid:
            try:
                if not pid_alive(int(pid)):
                    return {"ok": False, "rc": RC_NOT_OWNER,
                            "reason": f"not_owner holder_dead {task_id} pid={pid}",
                            "message": f"NOT_OWNER: by={a} status=in_progress "
                                       f"holder_pid={pid} 已退出"}
            except (TypeError, ValueError):
                pass
        return allow
    return {"ok": False, "rc": RC_NOT_OWNER,
            "reason": f"not_owner status={st} task={task_id}",
            "message": f"NOT_OWNER: by={a} status={st}｜身份 {a} 对应的任务已结束/不可认领，"
                       f"不许用已完成任务名下领新活"}


def _slot_pid_for(rows: list[dict], task: str) -> int:
    """按任务号在槽位表里找**仍然活着**的宿主 pid；同一号可能并发多路，取最后一条。"""
    if not task:
        return 0
    for row in reversed(rows):
        if str(row.get("task") or "").strip() != task:
            continue
        try:
            pid = int(row.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        if pid > 0 and pid_alive(pid):
            return pid
    return 0


def slots_path(path: Path | None = None) -> Path:
    """槽位表路径：显式传参 > AQS_SLOTS_PATH 注入 > 生产文件。

    演练/单测必须走环境变量注入。生产那份 `.dispatcher_slots.json` 记着别的路正在跑的
    真实 pid，改一行就把派工器的账本弄坏、还会顺手冤杀别人家的活。
    """
    if path is not None:
        return path
    raw = os.environ.get(SLOTS_ENV, "").strip()
    return Path(raw) if raw else SLOTS


def slot_rows(slots: Path | None = None) -> list[dict]:
    """读槽位表；读不到/不是 list 就当空表（抢单防护不许因读盘失败把认领卡死）。"""
    try:
        data = json.loads(slots_path(slots).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []


def self_lane_pid(by: str = "") -> int:
    """本路自己的宿主 pid：派工器派给**本路**那条任务号的槽位 pid。

    只认「派给我的号」（`--by`）与「我自己声明在干的号」（ASTOCK_TASK），
    **绝不退到目标任务号**：目标号的槽位正是要防的那个占位者，退过去就等于把
    抢单的人当自己人，防护形同虚设（这正是 q-469 之前 27.5% 被抢的根）。
    """
    env = os.environ.get("ASTOCK_HOLDER_PID", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    rows = slot_rows()
    if not rows:
        return 0
    for raw in (by, os.environ.get(TASK_ENV, "")):
        task = _normalize_task(raw)
        if not task:
            continue
        pid = _slot_pid_for(rows, task)
        if pid > 0:
            return pid
    return 0


def reserved_by_pid(task_id: str, by: str = "", *,
                    slots: Path | None = None, alive: Any = None) -> int:
    """目标任务号是否已被**本路以外**的存活 pid 登记为派定额度（抢单防护，q-469）。

    2026-12-07 实测：当日 240 次唤起里 66 次任务号被别的路抢走（27.5%），被派的那一路
    紧接着 8/8 空转。派工器把「这条派给了谁」写进槽位表，但 `claim` 从没读过它——
    任何一路拿着号先跑 claim 都能抢走，被派的那一路反倒 NOT_PENDING。

    返回占位者 pid（0 = 放行）。放行三类：
    - 槽位里没有这个任务号（派工器还没落账，或这条本来就没人派）；
    - 该号的槽位 pid 已死（与 dispatcher 同口径 `pid_alive`，死人不占位）；
    - 认领者自己就是那条槽位的 pid（派给自己的那条，正常路径）。
    """
    if not task_id:
        return 0
    rows = slot_rows(slots)
    if not rows:
        return 0
    me = self_lane_pid(by)
    alive_fn = alive or pid_alive
    owner = 0
    for row in rows:
        if str(row.get("task") or "").strip() != task_id:
            continue
        try:
            pid = int(row.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        if pid <= 0 or pid == me:
            continue
        if alive_fn(pid):
            owner = pid  # 同一号并发多路：取最后一条仍活着的
    return owner


def resolve_holder_pid(by: str = "", task_id: str = "",
                       slots: Path | None = None) -> int:
    """认领者真正会活过 90 分钟的那个进程的 pid。

    `queue.py claim` 自己是个秒级进程，记 os.getpid() 没有意义——90 分钟线上它早死了，
    等于没加这道门。真正活着的是派工器唤起的 tick 宿主（doubao.exe -p），派工器把它
    写进了 `.dispatcher_slots.json` 的 {task, pid}。所以这里按 `--by tick:q-162`
    的任务号去槽位表里取 pid，并用 pid_alive 确认还没退出。

    q-375：跨越任务号的认领（tick:q-319 去认领 q-332）会让「按 by 查」落空——槽位只记
    派出去的那一条，且那条可能已经退出。之前的实现是「by 查不到就返回 0」，于是这类记
    录退化成无主租约、要等 120 分钟硬线。现在按候选依次探活，任何一个命中就用它：
        1) `--by` 的任务号（派工器派给我的那条）
        2) `ASTOCK_TASK`（本进程自己声明在干的那条）
        3) 实际认领的 `task_id`
    仍只认 pid_alive 通过的；三条都落空才记 0（旧行为：无可探宿主，120 分钟硬线回收）。
    """
    env = os.environ.get("ASTOCK_HOLDER_PID", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    rows = slot_rows(slots)
    if not rows:
        return 0

    candidates: list[str] = []
    for raw in (by, os.environ.get(TASK_ENV, ""), task_id):
        task = _normalize_task(raw)
        if task and task not in candidates:
            candidates.append(task)
    for task in candidates:
        pid = _slot_pid_for(rows, task)
        if pid > 0:
            return pid
    return 0


def lease_death(item: dict[str, Any], *, expect_pid: int = 0,
                alive: Any = None, at: datetime | None = None) -> str | None:
    """一条 in_progress 租约「能不能判死」的唯一口径（q-504）。

    返回死亡证据的机器可读码，``None`` 表示**判不了死活、一律不动**：

    - ``hard_line``：认领超过 ``LEASE_MAX_MIN``（120）分钟——时间到了不得不放，活着也放；
    - ``pid_dead``：``holder_pid`` 有值且探不到；``expect_pid`` 与它相同也算
      （reap 已用进程树 + 二次确认判死这一路）。

    ``holder_pid=0`` **永远不算死亡证据**：认领时探不到宿主只说明「无从判活」，
    不代表发起认领的那个 tick 已经退出。2026-12-07 q-477 就是这样被误杀的——
    12:43 巡检把 holder_pid=0 的在跑租约当死租约清成 pending，槽位立刻被抢，
    认领者收工时只能对一条 pending 写 done，留痕断链。
    """
    cur = at or datetime.now()
    try:
        t0 = datetime.fromisoformat(str(item.get("claimed_at") or ""))
    except (TypeError, ValueError):
        t0 = None
    if t0 is not None and cur - t0 > timedelta(minutes=LEASE_MAX_MIN):
        return "hard_line"
    try:
        holder = int(item.get("holder_pid") or 0)
    except (TypeError, ValueError):
        holder = 0
    if expect_pid and holder == int(expect_pid):
        return "pid_dead"
    if holder <= 0:
        return None
    alive_fn = alive or pid_alive
    try:
        return None if alive_fn(holder) else "pid_dead"
    except Exception:  # noqa: BLE001 —— 探活失败按「不确定」处理，宁可不动
        return None


def _reclaim_would(data: dict[str, Any], at: datetime | None = None,
                   alive: Any = None) -> list[dict[str, Any]]:
    """列出「现在会被回收」与「现在该延租」的条目，供 reclaim --dry-run 和回收共用。

    q-333：旧口径先在 90 分钟线上做一次判断，于是**早于 90 分钟退出的宿主仍占着槽**。
    实测 q-019 蒸馏的宿主 08:07 就 exit 了，条目却要等到 09:37 才回到 pending，中间
    90 分钟那份文件谁都不能碰。进程是可探的、时间是盲的，所以先按 pid 判：
    认领满 EARLY_RECLAIM_MIN 分钟后 holder_pid 仍不存活 → 直接回收；
    存活项照旧在 90 分钟线上延租、120 分钟硬线兜底。
    """
    cur = at or datetime.now()
    alive_fn = alive or pid_alive
    rows: list[dict[str, Any]] = []
    for item in data["items"]:
        if item.get("status") != "in_progress":
            continue
        try:
            t0 = datetime.fromisoformat(item["claimed_at"])
        except (KeyError, ValueError, TypeError):
            continue
        age = cur - t0
        age_min = round(age.total_seconds() / 60, 1)
        pid = int(item.get("holder_pid") or 0)
        is_alive = bool(pid and alive_fn(pid))
        death = lease_death(item, alive=lambda _p: is_alive, at=cur)
        if death == "hard_line":
            action, reason = "reclaim", f"超过 {LEASE_MAX_MIN} 分钟硬线"
        elif pid == 0:
            # 没有可探的宿主（手工认领 / 跨任务号认领）：无从判死，只等硬线。
            # q-504：这一支永远不许走 reclaim——holder_pid=0 不是死亡证据。
            if age <= timedelta(minutes=STALE_MIN):
                continue
            action, reason = "hold", f"无 holder_pid，等 {LEASE_MAX_MIN} 分钟硬线"
        elif is_alive:
            if age <= timedelta(minutes=STALE_MIN):
                continue  # 正常在跑，还没到延租线；别让每次 stats 都刷一遍 lease_renewed
            action, reason = "renew", f"holder_pid {pid} 仍存活，延租到 {LEASE_MAX_MIN} 分钟"
        elif age <= timedelta(minutes=EARLY_RECLAIM_MIN):
            action, reason = "hold", f"holder_pid {pid} 刚退出，认领才 {age_min} 分钟，留一个观察窗"
        elif death == "pid_dead":
            action, reason = "reclaim", f"holder_pid {pid} 已退出（按进程判定，不必等 {STALE_MIN} 分钟线）"
        else:
            continue  # 探活失败 = 不确定：宁可留到硬线，也不动
        rows.append({"item": item, "pid": pid, "age_min": age_min,
                     "alive": is_alive, "action": action, "reason": reason})
    return rows


def _stale_reason(row: dict[str, Any]) -> str:
    """回收原因（q-385）：写进 stale_log 的机器可读口径。

    - ``reclaim``：120 分钟硬线（含没有 holder_pid 的旧记录），时间到了不得不放；
    - ``timeout``：已过 90 分钟线、宿主确认已死，按进程判定回收；
    - ``early_dead``：未到 90 分钟线就确认宿主退出（q-333 的提前回收）。
    """
    if row["age_min"] > LEASE_MAX_MIN or not row["pid"]:
        return "reclaim"
    return "timeout" if row["age_min"] > STALE_MIN else "early_dead"


def reclaim_stale(data: dict[str, Any], at: datetime | None = None,
                  alive: Any = None, by: str = "") -> list[str]:
    """回收/延租过期认领，返回真正被回收的任务 id（延租不改状态）。

    旧口径只看 claimed_at > 90 分钟就回收，会把还在跑的长作业连人带锁踢掉；
    新口径先探 holder_pid：活着延到 120 分钟（记 lease_renewed），死了立刻回收
    （q-333：不必等 90 分钟），没有 pid 的到 120 分钟硬线才回收。120 分钟是硬线，
    活着也回收——防僵尸占位。

    q-385：每次回收往 ``stale_log`` 追加一条来源证据（ts / holder_pid / 是否存活 /
    原因），只留最近 ``MAX_STALE_LOG`` 条。以前 90 分钟回收只看时间，stats 里
    「幽灵常客」只有一个 stale 次数，查不出是谁、死没死——证据只活在当时的 stdout 里。

    q-504：每次真回收再往 journal 记一条 ``reclaim``（actor / 原 claimed_by / holder_pid /
    原因），与 :func:`release_dead_lease` 的事件口径共用 :func:`lease_death`，
    保证「时间线」和「进程线」两条路判死标准一致。
    """
    cur = at or datetime.now()
    notes = []
    for row in _reclaim_would(data, at=cur, alive=alive):
        item = row["item"]
        if row["action"] == "renew":
            item["lease_renewed"] = int(item.get("lease_renewed") or 0) + 1
            item["lease_renewed_at"] = cur.isoformat(timespec="seconds")
            continue
        if row["action"] != "reclaim":
            continue
        label = "超时回收" if row["age_min"] > STALE_MIN else "提前回收"
        was_claimed = str(item.get("claimed_by") or "")
        log = item.get("stale_log")
        log = log if isinstance(log, list) else []
        log.append({
            "ts": cur.isoformat(timespec="seconds"),
            "holder_pid": int(row["pid"] or 0),
            "alive": bool(row["alive"]),
            "reason": _stale_reason(row),
        })
        item["stale_log"] = log[-MAX_STALE_LOG:]
        item["status"] = "pending"
        item["stale"] = int(item.get("stale", 0)) + 1
        item["note"] = (item.get("note") or "") + f" | {now()} {label}（{row['reason']}）"
        item["claimed_by"] = None
        item["claimed_at"] = None
        item["holder_pid"] = None
        notes.append(item["id"])
        jlog("reclaim",
             f"{label}｜{row['reason']}｜原 claimed_by={was_claimed or '?'}"
             f"｜holder_pid={int(row['pid'] or 0)}｜存活={bool(row['alive'])}",
             item["id"], by=by or "queue:reclaim")
    return notes


LEASE_RELEASE_REASON = "reap 确认持有进程已死，归还并发容量"


def release_dead_lease(data: dict[str, Any], task_id: str, *, expect_pid: int = 0,
                       reason: str = "", at: datetime | None = None,
                       alive: Any = None, by: str = "") -> bool:
    """把「持有进程已确认死亡」的在跑租约还回 pending，返回是否真的还回（q-470）。

    与 :func:`reclaim_stale` 的分工：那条走**时间线**（90 分钟 / 120 分钟硬线，靠 claim
    时顺手体检，且没有 pid 的死租约只能陪到硬线）；这条走**事件**——派工器 reap / reconcile
    摸到了进程证据，容量就该当场还出来，否则一条死租约能把并发闸占到 120 分钟
    （2026-12-07 实测 8 条 in_progress 全是死租约，新认领一律 rc=7）。

    判死只看 :func:`lease_death` 返回的两条证据（本函数不再自己发明口径）：
    - ``hard_line``：认领超过 120 分钟（活着也放，防僵尸永久占位）；
    - ``pid_dead``：``holder_pid`` 有值且探不到，或与 reap 判死的槽位 pid 相同。
    ``holder_pid=0`` 一律不动——这是 q-504 的教训：q-477 正在跑，12:43 巡检把
    「无宿主」误当「已死」，租约被清成 pending、槽位被抢，认领者无法留痕。
    抢单时 holder 记的是**抢单方**，被回收的受害路不该替别人放锁，所以 pid 不同且仍活着
    一律不动。
    """
    if not task_id:
        return False
    item = next((i for i in data.get("items") or []
                 if str(i.get("id") or "") == task_id), None)
    if item is None or str(item.get("status") or "") != "in_progress":
        return False
    death = lease_death(item, expect_pid=expect_pid, alive=alive, at=at)
    if death is None:
        return False                           # 没有死亡证据（holder_pid=0 就属此类）：不动
    try:
        holder = int(item.get("holder_pid") or 0)
    except (TypeError, ValueError):
        holder = 0
    claimed = str(item.get("claimed_by") or "")
    cur = at or datetime.now()
    why = reason or LEASE_RELEASE_REASON
    alive_flag = False
    if holder > 0:
        try:
            alive_flag = bool((alive or pid_alive)(holder))
        except Exception:  # noqa: BLE001 —— 探活失败按「不确定」记
            alive_flag = False
    log = item.get("stale_log")
    log = log if isinstance(log, list) else []
    log.append({"ts": cur.isoformat(timespec="seconds"), "holder_pid": holder,
                "alive": alive_flag, "reason": why, "death": death})
    item["stale_log"] = log[-MAX_STALE_LOG:]
    item["status"] = "pending"
    item["stale"] = int(item.get("stale", 0)) + 1
    item["note"] = (item.get("note") or "") + f" | {now()} {why}"
    item["claimed_by"] = None
    item["claimed_at"] = None
    item["holder_pid"] = None
    item.pop("lease_renewed", None)
    item.pop("lease_renewed_at", None)
    # q-504 验收④：谁清的、清的是谁、凭什么，必须一条可查。
    jlog("reclaim",
         f"{death}｜{why}｜原因={reason or '缺省'}｜原 claimed_by={claimed or '?'}"
         f"｜holder_pid={holder or 0}｜expect_pid={int(expect_pid or 0)}",
         task_id, by=by or "queue:release")
    return True


def release_lease(task_id: str, *, expect_pid: int = 0, reason: str = "",
                  by: str = "") -> bool:
    """带锁落盘版（派工器 reap 收口用）：读队列 → 还回租约 → 写盘 → 摘黑板/唤醒派工器。

    读盘与写盘都在 ``.queue.lock`` 临界区内：queue.json 只由本模块写（ops/README 的硬规则），
    派工器不许绕过这里直接改文件。
    """
    ok = False
    try:
        with lock():
            data = load()
            ok = release_dead_lease(data, task_id, expect_pid=expect_pid, reason=reason, by=by)
            if ok:
                save(data)
    except Exception:  # noqa: BLE001 —— 还容量失败不能把派工器带崩
        return False
    if ok:
        board_leave(task_id)
        wake_dispatcher()
        jlog("release", f"死租约还回队列：{reason or LEASE_RELEASE_REASON}"
                        f"（expect_pid={expect_pid or 0}）", task_id, by=by)
    return ok


def running_files(data: dict[str, Any]) -> set[str]:
    busy: set[str] = set()
    for item in data["items"]:
        if item.get("status") == "in_progress":
            busy.update(_real_files(item.get("files")))
    return busy


SCHEDULE_FIELDS = ("not_before", "defer_until")


def _sched_stamp(value: Any) -> str:
    """把「日期」或「日期时间」统一成可比较的 ISO 字符串。

    只写日期的（``2026-12-08``）按当天 00:00 起算；只比较、不改原值。
    """
    s = str(value).strip()
    if len(s) <= 10:
        s += "T00:00:00"
    return s


def not_yet(item: dict[str, Any], at: str | None = None) -> str | None:
    """这条任务是不是「执行时点还没到」；是就返回挡住的字段名，否则 None。

    两个字段语义一样、来源不同：
    - ``not_before``：任务自己带的「最早开工时间」（从 backlog 排期抄过来的）；
    - ``defer_until``：跑起来之后由 tick 用 ``queue.py defer`` 延出去的「先别派我」。

    2026-12-07 之前 ``pick`` 只看 ``defer_until``，于是「今晚 22:20 才该跑」的
    q-196 在 02:45 被 ``next`` 发放——排期只活在验收文字里，机器读不到。
    """
    stamp = at or datetime.now().isoformat(timespec="seconds")
    for field in SCHEDULE_FIELDS:
        value = item.get(field)
        if value and _sched_stamp(value) > stamp:
            return field
    return None


# 时点词（q-294）：标题/验收口径里写着「17:30 后」「22:30 落盘后」「收盘后」「次日」这类
# 开工前提，却没写 not_before 时，派工器只看到 pending 就派人，白烧一次唤起——q-275 就是这样：
# accept 写「12-07 17:30 链跑完后…」，07:17 被派，07:21 才发现前置未到点、只能延后。
# 所以只拦**新增**入口：写了时点词就必须同时给 not_before，排期才落到机器可读的字段上。
# 口径本身在 ops/timegate.py（q-320：refill 自动灌入也要过同一道闸，两边各抄一份正则会漂）。
def _load_timegate():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ops_timegate", Path(__file__).resolve().parent / "timegate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_timegate = _load_timegate()
TIME_HINT_RE = _timegate.TIME_HINT_RE
time_hint = _timegate.time_hint
add_time_gate = _timegate.add_time_gate


def pick(data: dict[str, Any], exclude: set[str] | None = None, *, by: str = "",
         slots: Path | None = None, alive: Any = None) -> dict[str, Any] | None:
    """下一条可认领的活；被标「对象不存在」的跳过，文件恢复了再自动复活。

    q-548：只靠 claim 时判死还不够——`next` 每次都把同一条幽灵发出去，
    tick 认领→拒绝→回落，还是每次烧一个来回。标记过的在这里先筛掉，
    让幽灵彻底退出轮转；谁把文件恢复回来，这里立刻重新放它出去。

    q-611：派工器已经把「这条派给谁」写进槽位表，`next` 以前不读它，于是发出一堆
    被别的路预留（但那一路上一条还没跑完）的条目，认领必 rc=5——2026-12-07 实测
    q-605/q-603 就是这样被发出的。传了 `by` 就跳过「别的存活 pid 预留的」条目；
    预留者已死（探活为假）照常发放，免得死槽位把队列一起卡住。
    """
    busy = running_files(data)
    skip = exclude or set()
    reserved: dict[str, int] = {}
    if by:
        for item in data["items"]:
            tid = str(item.get("id") or "")
            if item.get("status") == "pending" and tid:
                pid = reserved_by_pid(tid, by, slots=slots, alive=alive)
                if pid:
                    reserved[tid] = pid
    cands = [i for i in data["items"]
             if i.get("status") == "pending" and i.get("id") not in skip
             and i.get("id") not in reserved and not object_still_gone(i)]
    cands.sort(key=lambda i: (i.get("priority", 9), i.get("created_at", "")))
    stamp = datetime.now().isoformat(timespec="seconds")
    for item in cands:
        files = set(_real_files(item.get("files")))
        # 与 claim 同一套语义：已声明的与在跑路径重叠才跳过；未声明不再因 busy 存在
        # 被「全仓独占」挡下（两条未声明互踩由 claim 侧无声明并发上限兜底）。
        if files and any(_overlaps(f, b) for f in files for b in busy):
            continue
        # 执行时点未到的先不发放：not_before（排期）与 defer_until（临时延后）都算
        if not_yet(item, stamp):
            continue
        return item
    return None


GHOST_STALE_MIN = 2      # 被回收 >=2 次还挂在 pending，才算「幽灵常客」，单次回收是正常抖动

MAX_STALE_LOG = 3        # q-385：每个条目只留最近三次回收证据，防历史无限膨胀


def stale_evidence(item: dict[str, Any]) -> str:
    """幽灵常客那一行的来源证据（q-385）：最近一次回收的时间 + pid + 活/死。

    没有 ``stale_log`` 的老条目（q-385 之前回收的）显示「无记录」，不猜 pid——
    猜错比留白更贵。
    """
    log = item.get("stale_log")
    if not isinstance(log, list) or not log:
        return "最近 无记录"
    last = log[-1] if isinstance(log[-1], dict) else {}
    ts = str(last.get("ts") or "")
    when = ts[11:16] if len(ts) >= 16 else (ts or "?")
    try:
        pid = int(last.get("holder_pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if not pid:
        return f"最近 {when} 无 pid"
    return f"最近 {when} pid={pid} {'存活' if last.get('alive') else '已死'}"


def ghost_regulars(data: dict[str, Any], min_stale: int = GHOST_STALE_MIN) -> list[dict[str, Any]]:
    """反复被回收、又回到 pending 的条目（q-379）。

    `stale` 只在回收时 +1，正常任务最多撞一次；撞两次以上说明认领者总是提前退出，
    每次回收都白烧一轮派工，得在 stats 里单独点名。只认当前 pending：
    已 done/failed 的条目再怎么回收过也不再影响发放。
    """
    out = [i for i in data["items"]
           if i.get("status") == "pending" and int(i.get("stale", 0) or 0) >= min_stale]
    return sorted(out, key=lambda i: (-int(i.get("stale", 0) or 0), str(i.get("id"))))


def claimable_ids(data: dict[str, Any], *, by: str = "") -> list[str]:
    """当前真正发得出去的 pending 清单（与 `pick` 同一套过滤，q-871）。

    不用纯 status 计数：`pick` 还会跳过文件冲突、未到执行时点（not_before / defer）、
    对象已不存在的条目。派工器对账要看的就是这个数字，不是 pending 总数。
    `by` 传空 = 不看槽位预留（只回答「池子里还剩多少能派的」）。
    """
    ids: list[str] = []
    seen: set[str] = set()
    while True:
        item = pick(data, exclude=seen, by=by)
        if item is None:
            return ids
        tid = str(item.get("id") or "")
        if not tid or tid in seen:      # 防御：pick 契约坏了也别死循环
            return ids
        seen.add(tid)
        ids.append(tid)


def cmd_stats(args: argparse.Namespace) -> int:
    data = load()
    with lock():
        stale = reclaim_stale(data, by="queue:stats")
        if stale:
            save(data)
    counts: dict[str, int] = {}
    for item in data["items"]:
        counts[item.get("status", "?")] = counts.get(item.get("status", "?"), 0) + 1
    running = [i for i in data["items"] if i.get("status") == "in_progress"]
    if getattr(args, "json", False):
        # q-871：机器可读口径。文本分支一行不动，保证现口径逐字不变。
        ids = claimable_ids(data)
        print(json.dumps({
            "done": counts.get("done", 0),
            "failed": counts.get("failed", 0),
            "pending": counts.get("pending", 0),
            "in_progress": counts.get("in_progress", 0),
            "claimable": len(ids),
            "claimable_ids": ids,
            "in_progress_tasks": [
                {"id": i.get("id"), "owner": i.get("claimed_by"), "since": i.get("claimed_at")}
                for i in running
            ],
            "counts": counts,
        }, ensure_ascii=False))
        return 0

    print(f"队列：{counts}")
    if running:
        r = running[0]
        print(f"在跑：{r['id']} {r['title']}（{r.get('claimed_by')} @ {r.get('claimed_at')}）")
    else:
        print("在跑：无")
    print(f"已完成：{counts.get('done', 0)}｜待办：{counts.get('pending', 0)}"
          f"｜失败：{counts.get('failed', 0)}"
          + (f"｜剔除：{counts['dropped']}" if counts.get("dropped") else ""))
    ghosts = ghost_regulars(data)
    if ghosts:
        print("幽灵常客：" + "｜".join(
            f"{i['id']}(stale={int(i.get('stale', 0) or 0)} {stale_evidence(i)})" for i in ghosts))
    gone = _object_stale_list(data)
    if gone:
        print(f"对象不存在：{len(gone)} 条待清理（"
              + "｜".join(str(i["id"]) for i in gone[:8]) + "）"
              "——files 全没了，pick/next 已跳过；恢复文件或 claim --force 可复活")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    data = load()
    for item in data["items"]:
        st = item.get("status")
        if not args.all and st in {"done"}:
            continue
        mark = {"pending": "·", "in_progress": ">", "done": "✓", "failed": "×",
                "dropped": "⌫"}.get(st, "?")
        extra = ""
        if st == "pending":
            field = not_yet(item)
            if field:
                extra = f"（{field} 未到 {item[field]}）"
        elif st == "dropped":
            # 软删除条目要自证清白：谁剔的、为什么、冷却从哪一刻起算（q-461）
            extra = (f"（{item.get('closed_at') or '?'} 剔除"
                     f"{'：' + item['closed_reason'] if item.get('closed_reason') else ''}"
                     f"{'，by ' + item['dropped_by'] if item.get('dropped_by') else ''}）")
        print(f"{mark} {item['id']} P{item.get('priority', 9)} {st:<11} {item['title']}{extra}")
    return 0


def _print_next(item: dict[str, Any]) -> None:
    print(item["id"])
    print(item["title"])
    for line in item.get("accept") or []:
        print(f"验收：{line}")
    if item.get("files"):
        print("独占文件：" + ", ".join(item["files"]))


def cmd_next(args: argparse.Namespace) -> int:
    caller = _actor(args)
    dry = bool(getattr(args, "dry_run", False))
    if dry:
        # 探针只读：不回收、不占用、不写队列；前后 mtime/内容必须一致。
        data = load()
        item = pick(data, by=caller)
        if not item:
            print("EMPTY")
            waiting = [i for i in data.get("items") or []
                       if i.get("status") == "pending" and not_yet(i)]
            if waiting:
                marks = "、".join(f"{i['id']}@{i[not_yet(i)]}" for i in waiting)
                print(f"（未到点 {len(waiting)} 条不计：{marks}）", file=sys.stderr)
            return 0
        _print_next(item)
        print(f"PROBE: dry-run 只读，未占用、未写队列｜by={caller or '?'}")
        gone = _object_stale_list(data)
        if gone:
            print(f"（对象不存在跳过 {len(gone)} 条：{'、'.join(str(i['id']) for i in gone[:8])}）",
                  file=sys.stderr)
        return 0
    data = load()
    with lock():
        stale = reclaim_stale(data, by=caller or "queue:next")
        if stale:
            save(data)
        item = pick(data, by=caller)
    gone = _object_stale_list(data)
    if not item:
        print("EMPTY")                                  # 第一行契约不变（脚本按行首判断）
        waiting = [i for i in data.get("items") or [] if i.get("status") == "pending" and not_yet(i)]
        if waiting:
            marks = "、".join(f"{i['id']}@{i[not_yet(i)]}" for i in waiting)
            print(f"（未到点 {len(waiting)} 条不计：{marks}）", file=sys.stderr)
        if gone:
            print(f"（对象不存在跳过 {len(gone)} 条：{'、'.join(str(i['id']) for i in gone[:8])}"
                  "；文件恢复或 claim --force 可复活）", file=sys.stderr)
        return 0
    _print_next(item)
    if gone:
        print(f"（对象不存在跳过 {len(gone)} 条：{'、'.join(str(i['id']) for i in gone[:8])}"
              "；文件恢复或 claim --force 可复活）", file=sys.stderr)
    return 0


def _real_files(files: Any) -> list[str]:
    """把 files 声明里的「占位词」清掉，只留真路径（q-611）。

    来历：tick 习惯性写 `--files none` 表示「这一轮不动文件」，登记侧也出现过
    `files: ["none"]`；`_overlaps("none", "none")` 判成完全相等，于是两路被一条
    根本不存在的文件互相挡住（2026-12-07 15:42 实测 q-600 因此 rc=6 空转一枪）。
    占位词一律当未声明处理，不参与独占/重叠判定。
    """
    out: list[str] = []
    for raw in files or []:
        text = str(raw).strip()
        if not text or text.lower() in _FILES_PLACEHOLDERS:
            continue
        out.append(text)
    return out


#: files 里「没写文件」的占位写法（q-611）：登记 `files=['none']` 曾被当成一条独占路径，
#: 于是两条什么都没声明的任务互相判冲突、`--files none` 也永远 rc=6。
_FILES_PLACEHOLDERS = frozenset({"none", "null", "nil", "n/a", "na", "-", "—", "–"})


def _placeholder_only(files: Any) -> bool:
    """声明了但全是占位词（`none` / `-` / `—`）：这轮明确不动文件，不是「没声明」。"""
    raw = [f for f in (files or []) if str(f).strip()]
    return bool(raw) and not _real_files(raw)


def _overlaps(mine: str, theirs: str) -> bool:
    """两条 files 声明是否指向同一批文件。

    精确相等之外还要认「目录级声明」：`strategy_lab/` 必须挡住
    `strategy_lab/e01_score_ema/base_strategy.py`，否则「并行」就变成两个 tick
    同时往一个目录里写（2026-12-06 23:50 实测：q-082 声明 `strategy_lab/`、
    q-081 声明 `strategy_lab/turnover_decomp/`，纯字符串比较判定为不冲突，
    两路同时开工）。路径按仓库相对路径、正斜杠书写；只认前缀，不做通配展开。
    """
    if mine == theirs:
        return True
    for outer, inner in ((mine, theirs), (theirs, mine)):
        if outer.endswith("/") and inner.startswith(outer):
            return True
    return False


# ── 任务对象存在性（q-548）：files 全消失的任务不是活，是幽灵 ────────────────
# q-536 复盘：refill 13:59 登记 8 个 tmp 探针脚本，认领 14:03 时其中 6 个已被写它的
# 那一路自己删掉（tmp_* 从未入库、git 无痕）。后续每次认领都得先在盘上找一遍这些
# 文件，找不到再换活——连探针空转，一天的白班预算就这么烧掉了。
#
# 判据三条同时成立才算「对象已不存在」：
#   1) 声明里有**非通配**的 files（`ops/*`、`ops/jobs/*.py` 这类通配不参与）；
#   2) 这些文件现在**全部**不存在（部分缺还够跑，放行）；
#   3) **首次探到**时至少有一个存在过（首见即全缺 = 本任务要新建的产物）。
# 第 3 条是护栏：本仓最常见的「scripts/+tests/+reports/ 三件套」任务登记的全是新
# 文件，若只按「全缺」一刀切，q-551/q-553 这类准备件会被永远判死、供应直接断。
OBJECT_SIGHT = "files_at_first_sight"
GLOB_CHARS = "*?["


def _is_glob(path: str) -> bool:
    return any(ch in str(path) for ch in GLOB_CHARS)


def _repo_file(path: str) -> Path:
    """仓库相对路径按 ROOT 解析：tick 的 cwd 不一定在仓库根，按 cwd 判存在会误判。"""
    p = Path(str(path))
    return p if p.is_absolute() else ROOT / p


def declared_real_files(item: dict[str, Any]) -> list[str]:
    """任务 files 里能落到盘上的那些（去掉空串、占位词和通配）。"""
    real = _real_files(item.get("files"))
    return [f for f in real if not _is_glob(f)]


def record_first_sight(item: dict[str, Any]) -> bool:
    """首次认领尝试时记下「登记的文件当时哪些在盘上」；已有记录就不动。

    纯读盘，返回值只表示「有没有写这个字段」，落盘由调用方统一 save。
    """
    if item.get(OBJECT_SIGHT):
        return False
    files = declared_real_files(item)
    if not files:
        return False
    present = [f for f in files if _repo_file(f).exists()]
    item[OBJECT_SIGHT] = {
        "at": now(), "present": present,
        "missing": [f for f in files if f not in present],
    }
    return True


def missing_object(item: dict[str, Any]) -> list[str] | None:
    """任务对象是否已不存在；是就返回缺失的 files 清单，否则 None。"""
    files = declared_real_files(item)
    if not files:
        return None
    if any(_repo_file(f).exists() for f in files):
        return None
    sight = item.get(OBJECT_SIGHT) or {}
    if not sight.get("present"):
        return None
    return files


def object_still_gone(item: dict[str, Any]) -> bool:
    """被标过 stale 的任务现在还缺不缺（文件被恢复就不用再跳过它）。"""
    marker = item.get("object_stale_files")
    if not marker:
        return False
    return not any(_repo_file(f).exists() for f in marker)


def mark_object_stale(item: dict[str, Any], dec: dict[str, Any]) -> None:
    """把「对象不存在」写进条目：stale_log 证据 + 计数 + 跳过标记（锁内调用）。"""
    missing = [str(f) for f in (dec.get("missing") or [])]
    sight = item.get(OBJECT_SIGHT) or {}
    log = list(item.get("stale_log") or [])
    log.append({
        "ts": now(), "reason": "object_missing",
        "holder_pid": item.get("holder_pid"), "alive": None,
        "present_at_sight": len(sight.get("present") or []),
        "files": missing[:8],
    })
    item["stale_log"] = log[-MAX_STALE_LOG:]
    item["stale"] = int(item.get("stale", 0) or 0) + 1
    item["object_stale_at"] = now()
    item["object_stale_files"] = missing


def _object_stale_list(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in data.get("items") or []
            if i.get("status") == "pending" and object_still_gone(i)]



def _overlap_files(mine: list[str], theirs: list[str]) -> list[str]:
    """q-665：把两路声明里真正重叠的路径挑出来，供 edit_collision 留痕点名。"""
    out: list[str] = []
    for m in mine:
        for t in theirs:
            if _overlaps(m, t):
                for x in (m, t):
                    if x and x not in out:
                        out.append(x)
    return out


def _conflict(target: dict[str, Any], running: list[dict[str, Any]]) -> dict[str, Any] | None:
    """本法与在跑任务是否抢同一批文件。

    并行认领的边界：两边都声明了 files 且路径不重叠才允许同时跑；两边都已声明却
    重叠 → 冲突。**一方未声明（files 为空 / 全占位）不再天然按「全仓独占」判冲突**：
    没主张文件不等于会踩别人，旧口径任一方空即 BUSY，一条空声明在跑就把所有候选
    挡死（2026-12-07 q-478 空 files 饿死 7 个槽位）。两条都未声明的互踩风险由
    无声明并发上限兜底（见 `_decide_claim` 的 UNDECLARED_PARALLEL_MAX 闸）。
    q-611：`none` 之类的占位词先按「未声明」清掉，别让一条不存在的文件把两路互相挡住。
    """
    mine = set(_real_files(target.get("files")))
    mine_placeholder = _placeholder_only(target.get("files"))
    for r in running:
        theirs = set(_real_files(r.get("files")))
        theirs_placeholder = _placeholder_only(r.get("files"))
        # 占位词（none/-/—）= 这一轮明确不动文件，不是「不敢赌」，不该按独占挡人。
        if mine_placeholder or theirs_placeholder:
            continue
        if mine and theirs:
            if any(_overlaps(m, t) for m in mine for t in theirs):
                return r
            continue
        # 一方未声明：不按全仓独占判冲突；互踩交给无声明并发上限闸。
    return None


def _same_lease(args: argparse.Namespace, target: dict[str, Any]) -> bool:
    """本次 --by 是不是这条 in_progress 任务的原租约持有者。

    判据两条，任一成立即「同一个人」：`--by` 与记录里的 `claimed_by` 相同；
    或者本路自己的宿主 pid（`self_lane_pid`：只按派给我的号/ASTOCK_TASK 取）与记录里的
    `holder_pid` 相同。Windows 的 CLI→PowerShell 链路会把 ASTOCK_ACTOR 洗掉，
    `--by` 可能传不进来，但槽位 pid 是探出来的、不会丢。

    q-469：这里**不能用 `resolve_holder_pid`**——它会退到「目标任务号」的槽位 pid，
    于是任何一路拿 q-B 的身份去认领 q-A，都会解析出「占位者 q-A 那一路的 pid」，
    与记录里的 holder_pid 相等，被当成同一条租约，直接走 ALREADY 幂等返回 0。
    实跑留证就栽在这：抢单方 rc=0、队列记着 claimed_by=tick:q-A，谁也没发现它白捡了。

    q-555：裸任务号（`--by q-A`，不带 `tick:` 前缀）同样会自我认领。归一化后它正好是
    目标任务号，`self_lane_pid(q-A)` 必然返回「真持有者 q-A 那一路的槽位 pid」，与记录里
    的 holder_pid 相等——pid 兜底再把它当成同租约。合法持有身份是与 `claimed_by` **逐字
    相同**的 `tick:q-A`（派工器就是这么派号的）；裸号只该判 TAKEN_BY。所以逐字相同之外，
    只要 `by` 归一化后等于目标自己的任务号，就不许走 pid 兜底。
    """
    by = _actor(args)
    claimed = str(target.get("claimed_by") or "")
    if by and by == claimed:
        return True
    # 裸号 == 目标自己的任务号，且与 claimed_by 不逐字相同 → 不是持有者，别用槽位 pid 兜底。
    if by and str(target.get("id") or "") and _normalize_task(by) == str(target.get("id") or ""):
        return False
    pid = self_lane_pid(by) if by else 0
    return bool(pid and pid == target.get("holder_pid"))


def _title_grams(s: str) -> set[str]:
    """中文标题的字符二元组。不分词也能比较，够用且不依赖任何词典。"""
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", str(s or ""))
    if len(s) > 1:
        return {s[i:i + 2] for i in range(len(s) - 1)}
    return {s} if s else set()


def _title_sim(a: str, b: str) -> float:
    ga, gb = _title_grams(a), _title_grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _strip_id(title: str) -> str:
    """去掉「（q-123）」这类任务号，免得同一个号把相似度抬高。"""
    return re.sub(r"[（(]\s*q-\d+\s*[）)]", "", str(title or ""))


def dupe_hint(target: dict[str, Any], items: list[dict[str, Any]],
              *, days: int = 7, floor: float = 0.55) -> str | None:
    """claim 前自检：这条活是不是已经有人干过/正在干。

    2026-12-07 复盘：q-240 和 q-241 是同一件事（claim 要过时点闸门），各自 claim，
    白烧一路。黑板只按 files 判冲突，判不出「标题说的是同一件事」。

    只提示、不阻断：误判一枪会把正常任务卡死，提示错了人看一眼就过去了。
    比对范围 = 正在跑的 + 近 7 天完成的（陈旧的老活不算，否则池子里反复出现的同类词会天天报警）。
    """
    tid = str(target.get("id") or "")
    t_title = _strip_id(target.get("title"))
    t_files = {str(f) for f in (target.get("files") or []) if str(f).strip()}
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    best: tuple[float, dict[str, Any], float, set[str]] | None = None
    for it in items:
        oid = str(it.get("id") or "")
        if not oid or oid == tid:
            continue
        st = str(it.get("status") or "")
        if st == "in_progress":
            pass
        elif st == "done" and str(it.get("closed_at") or "") >= cutoff:
            pass
        else:
            continue
        sim = _title_sim(t_title, _strip_id(it.get("title")))
        shared = t_files & {str(f) for f in (it.get("files") or []) if str(f).strip()}
        if sim >= floor or shared:
            score = max(sim, 0.99 if shared else 0.0)
            if best is None or score > best[0]:
                best = (score, it, sim, shared)
    if best is None:
        return None
    _, it, sim, shared = best
    why = []
    if sim >= floor:
        why.append(f"标题相似 {sim:.2f}")
    if shared:
        why.append("同 files：" + "、".join(sorted(shared)[:3]))
    return (f"SAME_AS {it['id']}（{it.get('status')}）{('｜'.join(why))}"
            f"\n  {str(it.get('title') or '')[:60]}"
            f"\n  提示：可能是同一件事。确认是重复劳动 → `claim --force`（journal 会留痕）；"
            f"是接着它往下干 → 在任务里写清「与 {it['id']} 的分工」")


def _decide_claim(args: argparse.Namespace, target: dict[str, Any],
                  data: dict[str, Any], running: list[dict[str, Any]]) -> dict[str, Any]:
    """纯判定（不写盘、不刷黑板）：返回认领决策字典。

    协议 v2 退出码：0 成功 / 5 TAKEN_BY:<actor>（已被他人持有）/
    6 NOT_CLAIMABLE:<reason>（defer、依赖未满足、文件冲突、黑板撞车、已关闭）/ 7 并发已满。
    """
    caller = _actor(args)
    # 1. 同一条租约的重复认领：幂等返回 0，**不重写** claimed_at/holder_pid。
    # 2026-12-07 q-171：两路用同一个 --by，后一路顶掉 claimed_at，前一路 90 分钟计时被重置。
    if target.get("status") == "in_progress" and _same_lease(args, target):
        return {"ok": True, "already": True, "rc": RC_OK, "target": target,
                "holder": str(target.get("claimed_by") or "")}

    # 1.5 身份闸：--by 不能是一条已结束/不可认领的任务身份（q-631/q-632 事故）。
    gate = _identity_gate(caller, data, str(target.get("id") or ""))
    if not gate["ok"]:
        return {"ok": False, "rc": gate["rc"], "holder": "",
                "reason": gate["reason"], "message": gate["message"]}

    holder = str(target.get("claimed_by") or "")
    # 2. 这条已经在跑：先认身份（TAKEN_BY），别让文件冲突把「已被他人持有」盖过去。
    #    抢单防护（q-469）：派工器把「这条派给谁」写进槽位表，claim 必须认它。
    if target.get("status") == "in_progress":
        owner = reserved_by_pid(target["id"], caller)
        if owner and not getattr(args, "force", False):
            return {"ok": False, "rc": RC_TAKEN, "holder": f"pid:{owner}",
                    "reason": f"reserved_by_other pid={owner}",
                    "message": f"TAKEN_BY:pid:{owner}｜RESERVED_BY task={target['id']} pid={owner}\n"
                               "这条活派给另一路了：别抢。先认领派给你的那条；确认抢它有意义 → "
                               "`claim --force`（journal 记一条 warn）"}
        holder_name = holder or f"pid:{target.get('holder_pid') or 0}"
        return {"ok": False, "rc": RC_TAKEN, "holder": holder_name,
                "reason": f"already_in_progress claimed_by={holder or '?'}",
                "message": f"TAKEN_BY:{holder_name}｜{target['id']} 已被他人持有"}

    # 2.5 q-665：--files 硬闸（require 模式）。没带真实路径就不许开工——
    #     审计模式（默认）照旧放行，只把声明落进 files_at_claim 供事后对账。
    if claim_files_mode() == "require" and not _cli_files(args):
        return {"ok": False, "rc": RC_MISSING_FILES, "holder": "",
                "reason": "MISSING_FILES",
                "message": "REFUSE: MISSING_FILES｜claim 必须带 --files 真实路径"
                           "（当前 AQS_CLAIM_FILES_MODE=require）：把这一轮实际要动的文件"
                           "逐条写上，目录/通配不算"}

    # 3. 待决/关闭任务的抢单防护：被派给别路的先拦在容量闸之前。
    forced_reserve = ""
    owner = reserved_by_pid(target["id"], caller)
    if owner:
        if not getattr(args, "force", False):
            return {"ok": False, "rc": RC_TAKEN, "holder": f"pid:{owner}",
                    "reason": f"reserved_by_other pid={owner}",
                    "message": f"TAKEN_BY:pid:{owner}｜RESERVED_BY task={target['id']} pid={owner}\n"
                               "这条活派给另一路了：别抢。先认领派给你的那条；确认抢它有意义 → "
                               "`claim --force`（journal 记一条 warn）"}
        forced_reserve = f"越过 RESERVED_BY {target['id']} pid={owner}"

    # 3.5 任务对象已不存在（q-548）：登记的 files 全没了就先判死，别把空转算成开工。
    #     首见即全缺的不算（那是任务要新建的产物），见 missing_object 三条判据。
    miss = missing_object(target)
    forced_object = miss if (miss and getattr(args, "force", False)) else None
    if miss and not getattr(args, "force", False):
        sight = target.get(OBJECT_SIGHT) or {}
        return {"ok": False, "rc": RC_STALE_OBJECT, "holder": "", "missing": miss,
                "reason": f"object_missing {len(miss)}/{len(declared_real_files(target))} files",
                "message": f"STALE_OBJECT:{target['id']}｜登记的 {len(miss)} 个文件现在全部不在盘上"
                           f"（首次探到时还有 {len(sight.get('present') or [])} 个在）："
                           + "、".join(miss[:5]) + ("…" if len(miss) > 5 else "")
                           + "\n这些文件是本任务要**新建**的产物 → `claim --force`（会留痕）；"
                             "确属文件被删的旧任务 → `queue.py drop --id "
                           + f"{target['id']} --reason object_missing`"}

    # 4. 容量闸（最后一道原子闸，锁内按实时在跑数重数）：已满就拒，不许第 9 路被唤起。
    cap = max_parallel()
    if len(running) >= cap:
        return {"ok": False, "rc": RC_FULL, "holder": "",
                "reason": f"并发已满 {len(running)}/{cap}",
                "message": f"REFUSE: 并发已满 {len(running)}/{cap}"
                           "（槽位占满，等在跑任务收工再认领）"}

    # 5. 文件冲突：两边都声明 files 且路径不重叠才并行；重叠才判冲突。
    clash = _conflict(_with_declared_files(args, target), running) if running else None
    if clash is not None:
        mine = _declared_files(args, target)
        return {"ok": False, "rc": RC_NOT_CLAIMABLE, "holder": "",
                "reason": f"file_conflict BUSY {clash['id']}",
                "message": f"NOT_CLAIMABLE:file_conflict BUSY {clash['id']} {clash['title']}",
                "collision": {"winner": str(clash.get("id") or ""), "kind": "queue",
                              "files": _overlap_files(mine, list(clash.get("files") or []))}}

    # 5b. 无声明并发上限（安全阀）：候选自己未声明 files 时，池里未声明在跑已达
    # UNDECLARED_PARALLEL_MAX 就拒，避免两条都没声明的任务真互踩。已声明候选不受此限。
    if not _declared_files(args, target):
        undeclared_running = sum(1 for r in running if not _real_files(r.get("files")))
        if undeclared_running >= UNDECLARED_PARALLEL_MAX:
            return {"ok": False, "rc": RC_NOT_CLAIMABLE, "holder": "",
                    "reason": f"undeclared_parallel_full {undeclared_running}/{UNDECLARED_PARALLEL_MAX}",
                    "message": f"NOT_CLAIMABLE:undeclared_parallel_full 未声明 files 任务并发已达 "
                               f"{UNDECLARED_PARALLEL_MAX} 路上限，排队等槽"}

    # 6. 已关闭（done/failed/dropped）→ NOT_CLAIMABLE。
    if target.get("status") != "pending":
        return {"ok": False, "rc": RC_NOT_CLAIMABLE, "holder": "",
                "reason": f"closed:{target.get('status')}",
                "message": f"NOT_CLAIMABLE:closed:{target.get('status')} {target['id']}"}

    # 7. 时点闸：defer_until / not_before 未到点先不发放（2026-12-07 q-099 抢 GPU 事故）。
    field = not_yet(target)
    if field and not getattr(args, "force", False):
        return {"ok": False, "rc": RC_NOT_CLAIMABLE, "holder": "",
                "reason": f"not_yet {field}={target.get(field)}",
                "message": f"NOT_CLAIMABLE:not_yet {target['id']} {field}={target.get(field)}\n"
                           "执行时点未到：确要提前干 → `queue.py undefer --id "
                           f"{target['id']}` 或 `claim --force`（留痕写明为什么提前）"}

    # 7. 黑板撞车（q-406）：两条不同任务改同一个文件，撞了就拒，把白干挡在动笔之前。
    declared_now = _declared_files(args, target)
    soft_undeclared: list[str] = []
    if declared_now and not getattr(args, "no_check_board", False):
        all_hits = board_conflicts(declared_now, target["id"])
        hard = [h for h in all_hits if h.get("files")]
        if hard:
            rows = "；".join(f"{h.get('task')}={','.join(h.get('files') or []) or '独占'}"
                             f"（{h.get('reason')}）" for h in hard)
            hit = _overlap_files(declared_now, [f for h in hard for f in (h.get("files") or [])])
            return {"ok": False, "rc": RC_NOT_CLAIMABLE, "holder": "",
                    "reason": "board_clash " + "、".join(str(h.get("task")) for h in hard),
                    "message": f"NOT_CLAIMABLE:board_clash BUSY_BOARD {target['id']}｜撞车：{rows}\n"
                               "确认真能并行 → `claim --no-check-board` 并写明为什么",
                    "collision": {"winner": str(hard[0].get("task") or ""), "kind": "board",
                                  "files": hit or [f for h in hard for f in (h.get("files") or [])]}}
        # 对方只是未声明 files：缺声明不连坐，不按独占挡本路；软命中留痕由汇报层打印。
        soft_undeclared = [str(h.get("task")) for h in all_hits if not h.get("files")]

    return {"ok": True, "already": False, "rc": RC_OK, "target": target,
            "holder": holder, "forced_reserve": forced_reserve, "field": field,
            "forced_object": forced_object, "soft_undeclared": soft_undeclared}


def _apply_claim(args: argparse.Namespace, target: dict[str, Any],
                 data: dict[str, Any], dec: dict[str, Any]) -> None:
    """把判定通过的认领落进条目（调用方负责在锁内 save）。"""
    caller = _actor(args)
    target["status"] = "in_progress"
    target["claimed_by"] = caller
    target["claimed_at"] = now()
    # 记下真正会活过 90 分钟的宿主 pid：回收时先探它，别把还在跑的活当僵尸。
    target["holder_pid"] = resolve_holder_pid(caller, target["id"]) or None
    if dec.get("forced_reserve"):
        # 抢了别人派定额度时，绝不能把**被抢那条的**槽位 pid 记成自己 holder（q-469）。
        target["holder_pid"] = self_lane_pid(caller) or target.get("holder_pid")
    # 显式宿主句柄：调用方传了 --pid 就记这个；没传记 null，不允许凭空编造（q-631/q-632
    # 失账条目 pid=None 占槽、dispatcher 无法回收的根因之一）。
    raw_pid = str(getattr(args, "pid", "") or "").strip()
    if raw_pid.isdigit() and int(raw_pid) > 0:
        target["claimed_pid"] = int(raw_pid)
    else:
        target["claimed_pid"] = None
    target.pop("lease_renewed", None)
    target.pop("lease_renewed_at", None)
    # 认领成功（含 --force 越过「对象不存在」）就把跳过标记清掉，否则下一次 pick 还躲它（q-548）。
    target.pop("object_stale_at", None)
    target.pop("object_stale_files", None)
    cli_declared = _cli_files(args)
    declared = _declared_files(args, target)
    # q-665：无论哪种口径，都把「认领这一刻声明了哪些文件、声明来自哪」留在条目里。
    # 事后追「这路到底改了什么」不用翻命令行；未声明的也会留下 source=none 的痕迹。
    target["files_at_claim"] = {
        "at": now(),
        "by": caller,
        "declared": list(declared),
        "source": "cli" if cli_declared else ("task" if declared else "none"),
        "cli_raw": str(getattr(args, "files", "") or "").strip(),
    }
    if declared and declared != list(target.get("files") or []):
        # 认领时把本次实际要动的文件落进任务：files 长期为空会被按独占反复派（q-102 三路）。
        target["files"] = declared


def _report_claim_success(args: argparse.Namespace, target: dict[str, Any],
                          data: dict[str, Any], dec: dict[str, Any]) -> None:
    """认领落盘后的对外汇报 + 留痕（锁外）。"""
    caller = _actor(args)
    if dec.get("already"):
        print(f"ALREADY {target['id']} {target['title']}")
        print(f"租约：claimed_by={target.get('claimed_by') or '?'}"
              f"｜claimed_at={target.get('claimed_at')}｜holder_pid={target.get('holder_pid') or 0}（未重写）")
        return
    field = dec.get("field")
    forced = (f"（--force 跳过 {field}={target.get(field)}）"
              if field and getattr(args, "force", False) else "")
    evt_log(EVT_CLAIM, caller, target["id"], RC_OK,
            detail=f"{target['title']} {forced}".strip())
    if dec.get("forced_reserve"):
        # 抢了别人派定额度：必须留痕，否则「谁把谁的活抢了」事后无人可查（q-469 复盘底账）。
        jlog("warn", f"{dec['forced_reserve']}（{caller or '?'}，{target['title']}）",
             target["id"], by=caller)
        print(f"WARN {dec['forced_reserve']}（已留痕；该路起来会撞 TAKEN_BY）")
    if dec.get("forced_object"):
        # q-548：--force 越过「files 全缺」——要么是新建产物，要么明知文件被删还要干，两种都得留痕。
        miss = dec["forced_object"]
        jlog("warn", f"claim --force 越过对象不存在：{target['id']} 的 {len(miss)} 个 files 全缺"
                     f"（{'、'.join(str(f) for f in miss[:5])}）", target["id"], by=caller)
        print(f"WARN 越过对象不存在：{len(miss)} 个 files 全缺（已留痕；多为本任务要新建的产物）")
    for tid in dec.get("soft_undeclared") or []:
        print(f"SOFT_UNDECLARED {tid}｜对方未声明 files，不按独占挡本路")
    board_join(target["id"], _declared_files(args, target),
               f"认领｜{str(target.get('title') or '')[:40]}")
    print(f"CLAIMED {target['id']} {target['title']}")
    hint = dupe_hint(target, data["items"])
    if hint:
        print(hint)
    if target.get("holder_pid"):
        print(f"租约：holder_pid={target['holder_pid']}（存活，90 分钟线上延租到 {LEASE_MAX_MIN} 分钟）")
    else:
        print(f"租约：holder_pid=0（无可探宿主，按 {LEASE_MAX_MIN} 分钟硬线回收）")
    _print_board_hint(target["id"])


def cmd_claim(args: argparse.Namespace) -> int:
    """认领一条任务（协议 v2）。

    - 失败只报失败，**绝不自动去拿别的活**；只有显式 `--fallback` 才允许回落，
      且必须打印 `FALLBACK_CLAIMED: <id>` 并记 journal 的 fallback 行。
    - `--dry-run` 只读回显：不写占用、不写队列、不留痕，探针产物落 data/probe/。
    - 状态账在 `.queue.lock` 临界区内改；journal/黑板写锁挪到锁外，避免两锁交叉持有死锁。
    """
    caller = _actor(args)
    args.by = caller
    dry = bool(getattr(args, "dry_run", False))
    fallback = bool(getattr(args, "fallback", False))
    with lock():
        # 读盘必须在锁内：锁外先 load 会拿到别人写盘前的旧快照（q-179 实测 [0,0]）。
        data = load()
        reclaim_stale(data, by=caller)
        target = next((i for i in data["items"] if i["id"] == args.id), None)
        if not target:
            dec: dict[str, Any] = {
                "ok": False, "rc": RC_NOT_FOUND, "target": None,
                "reason": "NOT_FOUND", "message": f"NOT_FOUND {args.id}",
            }
        else:
            # q-548：先记「首见快照」——第一次尝试认领时盘上有哪些登记文件，就是后面
            # 判断「文件后来被删」还是「本来就要新建」的基线。dry-run 只改内存不落盘。
            if target.get("status") == "pending":
                record_first_sight(target)
            running = [i for i in data["items"] if i.get("status") == "in_progress"]
            dec = _decide_claim(args, target, data, running)
            if dec["rc"] == RC_STALE_OBJECT and not dry:
                mark_object_stale(target, dec)

        if dry:
            # 探针：只读，不改队列、不留痕。
            if dec["ok"]:
                t = dec["target"]
                print(f"WOULD_CLAIM {t['id']} {t['title']}")
                for line in t.get("accept") or []:
                    print(f"验收：{line}")
                if t.get("files"):
                    print("独占文件：" + ", ".join(t["files"]))
            else:
                print(dec["message"])
            return dec["rc"]

        if dec["ok"] and not dec.get("already"):
            _apply_claim(args, dec["target"], data, dec)
        save(data)

        # 回落：显式 --fallback，或任务对象已不存在（q-548，无条件回落，不烧空转）；
        # 并发已满（7）不回落——再换一条照样满。
        fallback_item: dict[str, Any] | None = None
        fallback_dec: dict[str, Any] | None = None
        primary_id = target["id"] if target else args.id
        auto_next = (dec["rc"] == RC_STALE_OBJECT
                     and not getattr(args, "stale_no_next", False))
        if not dec["ok"] and (fallback or auto_next) and dec["rc"] != RC_FULL:
            cand = pick(data, exclude={str(primary_id)}, by=caller)
            if cand and cand["id"] != primary_id:
                # 回落的那条也要记首见快照，否则它以后同样查不出「文件曾被删」（q-548）。
                if cand.get("status") == "pending":
                    record_first_sight(cand)
                running_now = [i for i in data["items"] if i.get("status") == "in_progress"]
                dec2 = _decide_claim(args, cand, data, running_now)
                if dec2["ok"]:
                    fallback_item, fallback_dec = cand, dec2
                    _apply_claim(args, cand, data, dec2)
                    save(data)

    # ── 锁外：留痕、黑板、对外汇报 ──────────────────────────────────────────
    if dec["ok"]:
        _report_claim_success(args, dec["target"], data, dec)
        return RC_OK
    if fallback_item is not None:
        stale_obj = dec["rc"] == RC_STALE_OBJECT
        if stale_obj:
            sight = (target or {}).get(OBJECT_SIGHT) or {}
            jlog("warn", f"任务对象不存在：{primary_id} 的 {len(dec.get('missing') or [])} 个 files "
                         f"全缺（首见时还有 {len(sight.get('present') or [])} 个在），"
                         f"标 stale 并自动回落 {fallback_item['id']}", primary_id, by=caller)
        evt_log(EVT_FALLBACK, caller, fallback_item["id"], RC_OK,
                reason=f"primary={primary_id} rc={dec['rc']}", action=EVT_FALLBACK,
                detail=dec["message"])
        board_join(fallback_item["id"], _declared_files(args, fallback_item),
                   f"回落认领｜{str(fallback_item.get('title') or '')[:40]}")
        if stale_obj:
            print(f"STALE_OBJECT {primary_id}｜{dec['reason']}｜已标 stale，自动回落")
            print(f"STALE_OBJECT_FALLBACK: {fallback_item['id']} {fallback_item['title']}")
        else:
            print(f"FALLBACK_CLAIMED: {fallback_item['id']} {fallback_item['title']}")
        hint = dupe_hint(fallback_item, data["items"])
        if hint:
            print(hint)
        _print_board_hint(fallback_item["id"])
        return RC_OK

    if dec["rc"] == RC_STALE_OBJECT:
        # 标记已经落盘（锁内），这里只留痕 + 汇报「没得回落」。
        jlog("warn", f"任务对象不存在：{args.id} 的 {len(dec.get('missing') or [])} 个 files 全缺，"
                     f"标 stale 且队列里没有可回落任务", args.id, by=caller)
        print(dec["message"])
        print("（已标 stale，pick/next 会跳过它；队列里没有可回落任务）")
        return RC_STALE_OBJECT

    # 失败留痕：claim_fail 必须带 rc 与短原因，禁止只记一行 failed。
    evt_log(EVT_CLAIM_FAIL, caller, args.id, dec["rc"], dec["reason"],
            action="claim_refused", detail=f"{dec['message']}｜caller={caller or '?'}")
    col = dec.get("collision") or {}
    if col:
        # q-665：同文件双写不止「拒掉」——把谁撞谁、撞在哪些文件上写进 journal，
        # 否则事后只能看到一条 NOT_CLAIMABLE，查不出 loser 是被哪一路挡下的。
        files = ",".join(str(f) for f in (col.get("files") or []))
        winner = str(col.get("winner") or "")
        evt_log("edit_collision", caller, args.id, dec["rc"],
                reason=f"collision_{col.get('kind') or ''} winner={winner}",
                detail=f"files={files} by={caller or '?'} loser={args.id} winner={winner}")
    print(dec["message"])
    return dec["rc"]


def _print_board_hint(task: str) -> None:
    """claim 成功后顺手把「别人在改什么」打出来。

    派工器的 TICK_PROMPT 是进程启动时读进内存的——提示词改了也得重启派工器才生效，
    而正在跑的 tick 用的还是旧版。claim 的输出是每个 tick 必看的一行，把协作提醒
    挂在这里，不依赖派工器重启就能传到下一路。
    """
    try:
        rows = [r for r in board().active() if str(r.get("task")) != task]
    except Exception:  # noqa: BLE001 —— 提示失败不能挡住认领
        return
    if not rows:
        return
    print("同跑：" + "｜".join(
        f"{r.get('task')}={','.join(r.get('files') or []) or '独占'}" for r in rows[:8]))
    print(f'进度：python ops/board.py step --task {task} --note "..."')


def _cli_files(args: argparse.Namespace) -> list[str]:
    """命令行显式带的真实文件（占位词已剔除；``--files none`` 视同没带）。"""
    raw = str(getattr(args, "files", "") or "")
    return _real_files(re.split(r"[,;]", raw)) if raw.strip() else []


def _declared_files(args: argparse.Namespace, target: dict[str, Any]) -> list[str]:
    """本次要动的文件：命令行显式传的优先，否则用任务登记的 files。

    files 为空时黑板会按「独占」处理——不声明就不赌，这是并行下的默认。
    """
    declared = _cli_files(args)
    if declared:
        return declared
    # --files 全是占位词（none / - / — 等）等于没传：落到任务登记的 files，
    # 同样清掉占位词；两边都空才按「独占」串行（q-611）。
    return _real_files(target.get("files"))


def _with_declared_files(args: argparse.Namespace, target: dict[str, Any]) -> dict[str, Any]:
    """按本次声明的文件复份一份 target，只用于冲突判定（不改磁盘上的条目）。

    以前 `_conflict` 只看 `target["files"]`，`--files` 只进黑板不参与判定：任务登记时
    files 为空就永远按独占处理，队列里有任何一条在跑就 BUSY——2026-12-07 q-102 因此
    三路同时被派、三路都 claim 失败（见该条 progress 留痕）。
    """
    declared = _declared_files(args, target)
    if not declared:
        return target
    return {**target, "files": declared}


def cmd_progress(args: argparse.Namespace) -> int:
    """给长作业记进展但不关闭，也不占互斥锁。

    为什么不用 claim：claim 是排他锁，长作业占着会让整个 tick 发不出别的任务，
    要等 90 分钟 stale 回收。progress 只追加一条进展（可带 defer_until），
    让 next 在到点前跳过它，其余任务照常发放。
    """
    data = load()
    with lock():
        target = next((i for i in data["items"] if i["id"] == args.id), None)
        if not target:
            print(f"NOT_FOUND {args.id}")
            return 4
        if target.get("status") not in {"pending", "in_progress"}:
            print(f"NOT_OPEN {target['status']}")
            return 5
        target.setdefault("progress", []).append({"ts": now(), "note": args.note})
        if args.defer_until:
            target["defer_until"] = args.defer_until
        if getattr(args, "release", False):
            # 长作业跑完一段就把锁还回去，否则 90 秒 stale 回收前整个队列发不出别的任务
            target["status"] = "pending"
            target["claimed_by"] = None
            target["claimed_at"] = None
            target["holder_pid"] = None
        save(data)
    tail = f"（延至 {args.defer_until}）" if args.defer_until else ""
    jlog("progress", f"{args.note}{tail}", args.id, by=_actor(args))
    if getattr(args, "release", False):
        board_leave(args.id)   # 让出槽位，黑板同步摘掉
        wake_dispatcher()      # 主动让出槽位后，派工器应立即接手
    print(f"PROGRESS {args.id} {args.note}{tail}")
    return 0


def cmd_done(args: argparse.Namespace) -> int:
    return _close(args.id, "done", args.note, _actor(args))


def cmd_finish(args: argparse.Namespace) -> int:
    """协议 v2 对外别名：收口一条任务（EVT=finish）；journal 动作名仍记 `done` 兼容既有审计。"""
    return _close(args.id, "done", args.note, _actor(args), evt=EVT_FINISH)


def cmd_fail(args: argparse.Namespace) -> int:
    """关失败前先确认认领者真的不在了（q-268 竞态误关事故）。

    2026-12-07 实测：A 路还在跑 q-268，B 路以为它僵死，一条 `fail` 就把任务关了；
    claim 时记的 holder_pid 本来就是「这个人还活着」的证据，fail 不看它等于把
    90 分钟租约白设。所以 in_progress + holder_pid 探活为 True 时必须 --force。
    探活失败（进程已退出/权限不足/平台不支持）与无 pid 的旧记录仍按原规则直接关。
    """
    data = load()
    target = next((i for i in data["items"] if i["id"] == args.id), None)
    if target and target.get("status") == "in_progress":
        pid = int(target.get("holder_pid") or 0)
        if pid > 0 and pid_alive(pid) and not getattr(args, "force", False):
            print(f"REFUSE {args.id} in_progress 且 holder_pid={pid} 仍存活（认领者还在跑）："
                  "确认对方真的收了工再加 --force")
            return 3
    return _close(args.id, "failed", args.note, _actor(args))


_EVIDENCE_SCAN: Any = None


def _evidence_scan() -> Any:
    """按路径加载 scripts/queue_evidence_scan.py（只借它的 judge，不把 scripts/ 塞进 sys.path）。"""
    global _EVIDENCE_SCAN
    if _EVIDENCE_SCAN is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "queue_evidence_scan_for_queue",
            Path(__file__).resolve().parents[1] / "scripts" / "queue_evidence_scan.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EVIDENCE_SCAN = mod
    return _EVIDENCE_SCAN


def _warn_weak_done_note(item_id: str, note: str, by: str = "") -> None:
    """done 收口提醒（q-848）：复用 queue_evidence_scan.judge，弱证据只提醒、不阻断。

    判据与 `scripts/queue_evidence_scan.py` 同一把尺子（len<80 或五类证据全无），
    这里不另写阈值。**不改 rc、不改队列状态、不改 note**：只在 stderr 打一行
    WARN，并记一条 journal `warn`（含 id/len/min_chars/why/缺类），方便事后反查。
    巡检模块加载失败时静默放过——提醒不该把收口本身搞挂。
    """
    try:
        verdict = _evidence_scan().judge(note)
    except Exception:  # noqa: BLE001 —— 提醒失败不影响 done
        return
    if not verdict.get("weak"):
        return
    missing = ",".join(verdict.get("missing") or []) or "-"
    print(
        f"WARN {item_id} done note 证据弱：len={verdict['length']} "
        f"（下限 {verdict['min_chars']}）why={verdict['why']} 缺类={missing}；"
        "已按 done 关闭，不阻断（补证据请改 note 或 journal）",
        file=sys.stderr,
    )
    jlog(
        "warn",
        f"done note 弱证据 id={item_id} len={verdict['length']} "
        f"min_chars={verdict['min_chars']} why={verdict['why']} missing={missing}",
        item_id,
        by=by,
    )


def _close(item_id: str, status: str, note: str, by: str = "", evt: str = "") -> int:
    data = load()
    with lock():
        target = next((i for i in data["items"] if i["id"] == item_id), None)
        if not target:
            print(f"NOT_FOUND {item_id}")
            return RC_NOT_FOUND
        target["status"] = status
        target["closed_at"] = now()
        target["claimed_by"] = None
        target["holder_pid"] = None
        if note:
            target["note"] = note
        effective_note = target.get("note") or ""
        save(data)
    actor = by or ""
    detail = note or target.get("title", "")
    if evt:
        detail = (f"EVT={evt} by={actor or '?'} id={item_id} rc={RC_OK} at={now()}｜{detail}")
    jlog(status, detail, item_id, by=actor)
    if status == "done":
        # q-848：收口提醒只喊不改——rc/状态/note 都不动，判据复用巡检脚本。
        _warn_weak_done_note(item_id, effective_note, by=actor)
    board_leave(item_id)       # 从黑板摘掉这一路，别让别人以为还占着文件
    wake_dispatcher()          # 收工立即通知派工器补位，别等下一轮体检
    print(f"{status.upper()} {item_id}")
    return RC_OK


def _yield_lease(args: argparse.Namespace, evt: str) -> int:
    """主动把一条在跑租约还回 pending（协议 v2：release=事件线归还 / relinquish=持有者让出）。

    与 `release_dead_lease` 的分工：那条是 reap 摸到死亡证据后还容量；本条是持有者（或
    派工器显式指令）知情让出。主动让出不计 stale（不是卡死回收），但必须留痕谁让的、为什么。
    """
    caller = _actor(args)
    reason = str(getattr(args, "reason", "") or getattr(args, "note", "") or "").strip()
    with lock():
        data = load()
        target = next((i for i in data["items"] if i["id"] == args.id), None)
        if not target:
            save(data)
            print(f"NOT_FOUND {args.id}")
            return RC_NOT_FOUND
        if target.get("status") != "in_progress":
            save(data)
            print(f"NOT_CLAIMABLE:not_in_progress {args.id} status={target.get('status')}")
            return RC_NOT_CLAIMABLE
        was = str(target.get("claimed_by") or "")
        # q-709：在跑租约只能由持有者交还。此前 `release --id X --by Y` 不校验归属，
        # 任何一路都能把别人的在跑租约静默清成 pending；2026-12-08 01:35 实测同一任务号
        # 两路并发（派工器在旧 tick 未退出时又唤起一条），老 tick 收工 release 掉了新 tick
        # 34 秒前的认领，新路只能从头再 claim。这里按「署名归一化后必须等于 claimed_by」
        # 挡住跨路代交；确要代交（如人工清理）走 --force 并留痕。
        holder = 0
        try:
            holder = int(target.get("holder_pid") or 0)
        except (TypeError, ValueError):
            holder = 0
        if not getattr(args, "force", False):
            if not caller:
                print(f"REFUSE {args.id} in_progress（claimed_by={was or '?'}）："
                      "交还在跑租约必须 --by 署名；确要匿名代交加 --force")
                return RC_NOT_OWNER
            if was and _actor_key(was) != _actor_key(caller):
                print(f"REFUSE {args.id} in_progress 由 {was} 持有，{caller} 不是持有者："
                      "换持有人交还须 --force 并写明原因")
                return RC_NOT_OWNER
        elif was and _actor_key(was) != _actor_key(caller):
            jlog("warn", f"release --force 代交：{args.id} 原 claimed_by={was}，代交人={caller}",
                 args.id, by=caller)
        target["status"] = "pending"
        target["note"] = (target.get("note") or "") + (
            f" | {now()} {evt}：{reason or '主动让出'}"
            + (f"（持有人 {was}" if was else "")
            + (f"，holder_pid={holder}" if holder else "")
            + ("）" if was else "")
        )
        target["claimed_by"] = None
        target["claimed_at"] = None
        target["holder_pid"] = None
        target.pop("lease_renewed", None)
        target.pop("lease_renewed_at", None)
        save(data)
    forced = bool(getattr(args, "force", False)) and was and _actor_key(was) != _actor_key(caller)
    evt_log(evt, caller, args.id, RC_OK, reason=reason or "主动让出", action="release",
            detail=f"原 claimed_by={was or '?'}"
                   + (f"｜holder_pid={holder}" if holder else "")
                   + ("｜FORCED 代交" if forced else ""))
    board_leave(args.id)
    wake_dispatcher()
    label = "RELEASED" if evt == EVT_RELEASE else "RELINQUISHED"
    print(f"{label} {args.id}｜{reason or '主动让出'}")
    return RC_OK


def cmd_release(args: argparse.Namespace) -> int:
    return _yield_lease(args, EVT_RELEASE)


def cmd_relinquish(args: argparse.Namespace) -> int:
    return _yield_lease(args, EVT_RELINQUISH)


def cmd_add(args: argparse.Namespace) -> int:
    allow_early = bool(getattr(args, "allow_early", False))
    not_before = getattr(args, "not_before", None)
    matched = add_time_gate(args.title, getattr(args, "accept", None), not_before, allow_early)
    early_note = ""
    if matched:
        print(f"REJECT 时点闸：出现「{matched}」却没写 --not-before —— 派工器会在时点前白派一次"
              "（q-275 07:17 就是这么白烧的）。补 --not-before，如 2026-12-07T17:35；"
              "确属误判用 --allow-early 知情放行")
        return 2
    if allow_early and not not_before:
        matched = time_hint(args.title, getattr(args, "accept", None))
        if matched:
            early_note = f"allow_early：时点词「{matched}」知情放行"
            print(f"WARN 时点闸：{early_note}（派工器读不到排期）")
    if not_before:
        try:
            not_before = parse_until(not_before).isoformat(timespec="seconds")
        except ValueError:
            print(f"BAD_TIME {not_before!r}｜not_before 要 ISO 时间，如 2026-12-07T17:35 或 2026-12-08")
            return 2
    data = load()
    with lock():
        data["seq"] = int(data.get("seq", 0)) + 1
        item_id = f"q-{data['seq']:03d}"
        data["items"].append(
            {
                "id": item_id,
                "title": args.title,
                "priority": args.priority,
                "files": [f.strip() for f in re.split(r"[,;]", args.files or "") if f.strip()],
                "accept": [a for a in (args.accept or []) if a],
                "status": "pending",
                "created_at": now(),
                "claimed_by": None,
                "claimed_at": None,
                "note": early_note,
            }
        )
        if not_before:
            data["items"][-1]["not_before"] = not_before
        save(data)
    wake_dispatcher()
    jlog("add", args.title, item_id, by=_actor(args))
    print(f"ADDED {item_id} {args.title}")
    return 0


def cmd_stamp(args: argparse.Namespace) -> int:
    data = load()
    with lock():
        data["meta"][args.key] = date.today().isoformat()
        save(data)
    print(f"STAMPED {args.key}={date.today().isoformat()}")
    return 0


def due_keys() -> list[tuple[str, str]]:
    """返回今天还没跑的定时职责 [(key, 描述), ...]。

    抽成函数是为了让外部脚本（如 scripts/night_train.ps1 -IfDue）按 key 精确查询，
    不必对中文描述做子串匹配——描述改一个字就会让门控静默失效。
    """
    data = load()
    meta = data.get("meta") or {}
    today = date.today()
    duties: list[tuple[str, str]] = []

    if meta.get("daily") != today.isoformat() and datetime.now().hour >= 8:
        duties.append(("daily", "daily｜读昨夜训练结果、查服务存活、跑分组测试、写三行日报"))
    if today.weekday() == 0 and meta.get("weekly") != today.isoformat():
        duties.append(("weekly", "weekly｜12 轮回归哨兵，与上周基线比对"))
    if today.day == 1 and meta.get("monthly") != today.isoformat():
        duties.append(("monthly", "monthly｜holdout 月度揭封，重算 OOS，更新 reports/oos_ledger_2026.md"))
    if today.weekday() < 5 and datetime.now().hour >= 15 and meta.get("ledger") != today.isoformat():
        duties.append(("ledger", "ledger｜确认 forward ledger 已落盘当日预测"))

    # 特调模型：每 14 天一次批量训练，见 docs/特调模型路线.md
    if not MODELTRAIN_PAUSE.exists():
        last_train = meta.get("modeltrain")
        try:
            gap = (today - date.fromisoformat(last_train)).days if last_train else 999
        except ValueError:
            gap = 999
        if gap >= 14:
            duties.append(("modeltrain", "modeltrain｜批量特调（离线蒸馏 + 三切分 + 回放集），训完复测三项指标再定是否发布"))

    return duties


def cmd_due(args: argparse.Namespace) -> int:
    duties = due_keys()
    if getattr(args, "key", None):
        if args.key == "modeltrain" and MODELTRAIN_PAUSE.exists():
            print(f"DUE modeltrain paused｜{MODELTRAIN_PAUSE.name} 在，训练/蒸馏线已停（GOAL §5）；删哨兵才恢复")
            return 1
        hit = next((d for k, d in duties if k == args.key), None)
        if hit:
            print(f"DUE {args.key} yes｜{hit}")
            return 0
        print(f"DUE {args.key} no")
        return 1
    if not duties:
        print("NONE")
        return 0
    for _, d in duties:
        print(d)
    return 0


# ops/ 不是包。**不能**把 ops/ 塞进 sys.path：本文件叫 queue.py，一旦 ops/ 在路径上，
# 任何 `import queue`（multiprocessing / logging.handlers 等标准库都会）会解析到这个文件，
# 子进程直接 ImportError: cannot import name 'Empty' from 'queue'。按文件路径加载即可。
def _load_refill():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ops_refill", Path(__file__).resolve().parent / "refill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_refill = _load_refill()
REFILL_COOLDOWN_DAYS = _refill.REFILL_COOLDOWN_DAYS
REFILL_MAX_ADD = _refill.REFILL_MAX_ADD
apply_candidates = _refill.apply_candidates
refill_candidates = _refill.refill_candidates


def _load_plan():
    """按路径加载 ops/plan.py（待办池供给侧）。

    必须延迟加载：plan.py 会反过来加载本文件，两个模块在顶层互相 import 会无限递归。
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ops_plan", Path(__file__).resolve().parent / "plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 22:30 快照链路的 22:35 验收（q-128） ─────────────────────────────────────
# 为什么探测器放在 queue.py 而不是 refill.py：这条活要「先读判定记录、再补任务」，
# 记录本身就是队列的账（哪天的验收做过了）。口径跟队列放一起，才不会两边各写一份。
# 探测器只读，补任务仍走 apply_candidates（不落盘以外的任何副作用）。
FORWARD_CHECK_PIVOT = (22, 35)   # 22:30 起跑，留 5 分钟给 record/verify/score
FORWARD_STATE = Path(__file__).resolve().parent / ".forward_chain_state.json"
FORWARD_CHECK_ACCEPT = ("跑 scripts/check_forward_chain.py，PASS 则 done 并记 forward 计数，"
                        "FAIL 则写 incidents 并保留证据行")


def forward_state_path() -> Path:
    """判定记录文件；`ASTOCK_FORWARD_STATE` 供单测注入临时路径，生产用 ops/.forward_chain_state.json。"""
    raw = os.environ.get("ASTOCK_FORWARD_STATE", "").strip()
    return Path(raw) if raw else FORWARD_STATE


def load_forward_state(path: Path | None = None) -> dict[str, Any]:
    """{日期: {state, forward, reason, at}}；读不出/半截 JSON 一律按空处理，不让探测器崩。"""
    try:
        data = json.loads((path or forward_state_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record_forward_check(day: str, state: str, forward: int = 0,
                         reason: str = "", path: Path | None = None) -> dict[str, Any]:
    """记一天的验收判定，返回该行。

    FAIL 也要记：不记的话同一晚会反复补任务，把「补一条验收」变成「补到天亮」。
    写入走临时文件 + os.replace，refill 读到半截 JSON 的概率为零。
    """
    if state not in {"PASS", "FAIL"}:
        raise ValueError(f"state 只能是 PASS/FAIL：{state!r}")
    target = path or forward_state_path()
    data = load_forward_state(target)
    row = {"state": state, "forward": int(forward), "reason": reason, "at": now()}
    data[day] = row
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, target)
    return row


def forward_check_candidate(root: Path = ROOT, at: datetime | None = None) -> dict[str, Any] | None:
    """22:35 后当天还没判过，就补一条 priority 1 的验收任务；一天最多一条。

    - 只认交易日：22:30 那条只在交易日有 END 行，周末/节假日补一条只会天天判 FAIL；
      日历缺年份时退回「周一~周五」，宁可多补一次也不静默不补。
    - 22:35 前不补：快照还没跑完，补了也只能拿到 PENDING。
    - 当日已有判定记录（PASS 或 FAIL）就不补：做过的事不重复做。
    - refill_key 带日期 + 7 天冷却：任务被 drop 或失败也不会同日再补。
    """
    at = at or datetime.now()
    day = at.date()
    try:
        from utils.trading_calendar import is_trading_day
        trading = is_trading_day(day)
    except Exception:  # noqa: BLE001 —— 日历没覆盖该年也不能让整条补货链停摆
        trading = day.weekday() < 5
    if not trading or (at.hour, at.minute) < FORWARD_CHECK_PIVOT:
        return None
    stamp = day.isoformat()
    if stamp in load_forward_state():
        return None
    return {
        "key": f"forward-check:{stamp}",
        "title": f"22:35 快照验收 {stamp}：跑 check_forward_chain 并记账",
        "priority": 1,
        "files": ["ops/.forward_chain_state.json", "reports/incidents.md"],
        "accept": [FORWARD_CHECK_ACCEPT],
    }


def forward_chain_candidates(at: datetime | None = None) -> list[dict[str, Any]]:
    """给 cmd_refill 用的探测器入口（列表形状与 refill.py 的候选一致）。"""
    cand = forward_check_candidate(at=at)
    return [cand] if cand else []


def cmd_forward_record(args: argparse.Namespace) -> int:
    """手动记一条验收判定：跑完 check_forward_chain 之后由 tick 自己写。"""
    day = args.date or date.today().isoformat()
    try:
        row = record_forward_check(day, args.state, args.forward, args.reason or "")
    except ValueError as exc:
        print(f"BAD_STATE {exc}")
        return 2
    jlog("forward-record", f"{day} {row['state']} forward={row['forward']}", day,
         by=_actor(args))
    print(f"FORWARD_CHECK {day} {row['state']} forward={row['forward']}｜{forward_state_path()}")
    return 0


def cmd_refill(args: argparse.Namespace) -> int:
    """只做零成本的本地扫描，不联网、不跑测试。

    backlog 候选排在探测器后面、但共用同一次补货：探测器是"救火"（服务掉线、
    日志异常），必须先占名额；backlog 是"赶路"（盈利证据链、alpha 质量），
    在救完火之后把队列补到 floor。两者各跑一次 apply_candidates，互不抢预算。
    """
    caller = _actor(args)
    det_cands = refill_candidates()
    try:
        # 22:35 验收排在最前：它是当天的 A 级证据闸门，不能被补单测这类产线顶掉名额。
        det_cands = forward_chain_candidates() + det_cands
    except Exception as exc:  # noqa: BLE001 —— 探测失败不该让整次补货饿死
        print(f"WARN refill forward-chain: {exc}", file=sys.stderr)
    plan = None
    supply: list[dict[str, Any]] = []
    estimated = len(det_cands)
    added = 0
    skips: list[dict[str, Any]] = []   # q-814：逐候选记「被哪条落库闸挡下」
    with lock():
        data = load()  # 拿锁后重读，避免覆盖并发写入
        added = apply_candidates(data, det_cands, skips=skips)
        if added:
            save(data)
        try:
            plan = _load_plan()
            # 先收口「队列已有同题任务」的 backlog 条目，否则它会永远 open：
            # 既不灌（plan_supply 跳过），又被 pool_health 当成可发放缓冲。
            plan.close_duplicated_backlog(data)
            supply = plan.plan_supply(data)  # 按探测器补完后的队列现状算
            estimated += len(supply)
            if supply:
                added += apply_candidates(data, supply, skips=skips)
                save(data)
            plan.mark_queued(data)
            plan.sync(data)
        except Exception as exc:  # noqa: BLE001 - 待办池坏了不该让整条补货链停摆
            print(f"WARN backlog 失败：{exc}", file=sys.stderr)
    if added:
        wake_dispatcher()  # 新活灌进队列后立即踢派工器，别等下一个完整体检周期
        jlog("refill", f"补货 +{added}", "", by=caller)
    if added == 0:
        # q-474：+0 不许静默。health 报 LOW 而这句话写「队列已够 floor」时，
        # 看日志的人会以为还有货在路上；把真实卡点（候选没落库 / 结构性无货）打出来。
        parts: list[str] = []
        if estimated:
            parts.append(f"候选 {estimated} 条未落库（同题/冷却/文件冲突）")
        try:
            rp = plan.refill_plan(data) if plan else {}
        except Exception as exc:  # noqa: BLE001 —— 补货说明打不出来不该让 refill 崩
            rp = {"error": str(exc)}
        if rp.get("gap"):
            rows = "；".join(f"{b['id']} {b['reason']}" for b in (rp.get("blocked") or [])[:5])
            parts.append(f"结构性无货：可派 {rp['ready']}/{rp['floor']}、缺 {rp['gap']} 条"
                         f"（{rows or 'backlog 无 open 条目'}）")
        elif rp.get("error"):
            parts.append(f"结构性无货（原因算不出来：{rp['error']}）")
        if not parts:
            parts.append("队列已够 floor")
        # q-814：把「同题/冷却」从三合一文本里拆出来（分桶要能分开记），
        # 并在下面逐条打印是哪个 key 被哪条闸挡下、挡它的是哪条旧账。
        n_q, n_c = refill_skip_counts(skips)
        field = f"｜skipped 同题 {n_q}/冷却 {n_c}" if skips else ""
        print("REFILL +0（探测器干净）｜" + "｜".join(parts) + field)
        print_refill_skips(skips)
        return 0
    print(f"REFILL +{added}（候选 {estimated}：{', '.join(c['title'][:18] for c in supply + det_cands)}）")
    print_refill_skips(skips)
    return 0


REFILL_SKIP_LABEL = {"queued": "同题已在队列", "cooldown": "冷却期内"}


def refill_skip_counts(skips: list[dict[str, Any]]) -> tuple[int, int]:
    """(同题条数, 冷却条数)；未知原因的跳过不计进这两桶（宁可少算，别硬塞）。"""
    n_q = sum(1 for s in skips if s.get("reason") == "queued")
    n_c = sum(1 for s in skips if s.get("reason") == "cooldown")
    return n_q, n_c


def print_refill_skips(skips: list[dict[str, Any]]) -> None:
    """逐条打印被挡下的候选：key + 闸名 + 挡它的旧账（q-814 的「留痕」本体）。"""
    for s in skips:
        label = REFILL_SKIP_LABEL.get(str(s.get("reason")), str(s.get("reason") or "?"))
        who = ""
        if s.get("closed_by"):
            who = f"（{s['closed_by']} closed_at {s.get('closed_at') or '?'}）"
        print(f"  SKIP {s.get('key') or s.get('title')}｜{label}{who}")


DROP_CLOSED_REASON_MAX = 160


def cmd_drop(args: argparse.Namespace) -> int:
    """剔除一条队列条目（只用于重复补货、录错等自伤，不用于抹掉失败记录）。

    2026-12-07（q-461）从硬删除改**软删除**：硬删把条目连同 `closed_at` 一起删掉，
    `refill._closed_recently` 只认 closed_at，于是「队列里没有这条」=「从来没补过」，
    同一批 tmp 探针 20 分钟内被 q-448→q-453→q-454→q-459 连补四次（四连复燃）。
    现在条目留在 `items` 里，写 `status=dropped` + `closed_at` + `closed_reason`：
    - 冷却期照旧按 closed_at 生效（`_d_tmp_scripts` 24h，缺省 7 天）；
    - `list --all` 还查得到是谁、什么时候、为什么剔除；
    - pick / claim / stats 的在跑判定都只认 pending/in_progress，dropped 不会复活。
    """
    data = load()
    with lock():
        target = next((i for i in data["items"] if i.get("id") == args.id), None)
        if not target:
            print(f"NOT_FOUND {args.id}")
            return 4
        if target.get("status") == "dropped":
            print(f"ALREADY_DROPPED {args.id}｜closed_at={target.get('closed_at') or '?'}"
                  f"｜{target.get('closed_reason') or ''}")
            return 5
        was_running = target.get("status") == "in_progress"
        target["status"] = "dropped"
        target["closed_at"] = now()
        target["closed_reason"] = str(args.reason or "")[:DROP_CLOSED_REASON_MAX]
        target["dropped_by"] = _actor(args)
        target["claimed_by"] = None
        target["claimed_at"] = None
        target["holder_pid"] = None
        save(data)
    reason = target["closed_reason"]
    jlog("drop", f"软删除：{reason}", args.id, by=_actor(args))
    board_leave(args.id)       # 剔除后从黑板摘掉，别让别人以为文件还被占着
    wake_dispatcher()          # 占槽的任务被剔除要立即让人补位
    print(f"DROPPED {args.id}｜{reason}（软删除，closed_at={target['closed_at']}，"
          f"冷却期内 refill 不再补同 key）")
    if was_running:
        print("注意：它在跑，锁已强制释放；认领者若还在写文件，下一轮 claim 会按 files 重新避让")
    return 0


def parse_until(raw: str) -> datetime:
    """把 `--until` 归一化成「本地、无时区、精确到秒」的 datetime。

    为什么入口必须解析、不能把字符串原样存进去：pick / handoff / orchestrator / plan /
    dispatcher 五处都拿 `defer_until` 与当前时间**按字符串比大小**，那只在「同格式、
    零填充」时才正确。`2026-12-8T9:40`、`2026-12-08 09:40:00+08:00` 这类写法会静默比错，
    而且错的方向是「该延的没延」或「延了永远不放」——两种都不会报错，只会让队列发不出活。
    所以统一在入口收敛成 `YYYY-MM-DDTHH:MM:SS`，下游的字符串比较才站得住。

    接受的写法（其余一律 ValueError）：ISO 日期时间、ISO 日期（按 00:00 算）、
    空格代替 T、斜杠代替横杠、带时区偏移（先折算成本地时间）。
    """
    txt = (raw or "").strip().replace("/", "-")
    if not txt:
        raise ValueError("空时间")
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def cmd_defer(args: argparse.Namespace) -> int:
    """给一条任务设延期：到点前 next/pick 跳过它，其余任务照常发放。

    和 `progress --defer-until` 的分工：progress 是「长作业记一段进展顺便延后」，
    本命令只管延期、不写进展，给「数据还没到」这类纯等待的活（q-106 等 12-08 开盘、
    q-101 等 22:30 快照）用——不然它们每个 tick 都被 next 顶到最前，把能做的活全挡掉。
    """
    try:
        until = parse_until(args.until)
    except ValueError:
        print(f"BAD_TIME {args.until!r}｜要 ISO 时间，如 2026-12-08T09:40 或 2026-12-08")
        return 2
    stamp = until.isoformat(timespec="seconds")
    past = until <= datetime.now()
    data = load()
    with lock():
        target = next((i for i in data["items"] if i["id"] == args.id), None)
        if not target:
            print(f"NOT_FOUND {args.id}")
            return 4
        status = target.get("status")
        if status not in {"pending", "in_progress"}:
            print(f"NOT_OPEN {status}｜{args.id} 已关闭，延期没有意义")
            return 5
        # 两个字段语义不同：defer_until 是「跑到一半临时延后」，not_before 是「排期本来就没到」。
        # 排期型的活（q-196 等今晚 22:20）该写 not_before，否则 handoff/plan 读不到它的排期。
        field = "not_before" if getattr(args, "not_before", False) else "defer_until"
        old = target.get(field)
        target[field] = stamp
        # 只留最近 10 条：queue.json 是每次读写整文件的，别让审计尾巴长成负担
        log = target.setdefault("defer_log", [])
        log.append({"ts": now(), "by": _actor(args), "field": field, "until": stamp, "prev": old})
        del log[:-10]
        save(data)
    jlog("defer", f"{field} 至 {stamp}" + (f"（原 {old}）" if old else ""), args.id, by=_actor(args))
    label = "NOT_BEFORE" if field == "not_before" else "DEFER"
    print(f"{label} {args.id} → {stamp}" + (f"（原 {old}）" if old else ""))
    if past:
        print("注意：该时刻已过，等同于立即解禁——next 会照常发放")
    if status == "in_progress":
        print("注意：它在跑，锁还没放；defer 只约束下一次发放，要让出槽位用 progress --release")
    return 0


def cmd_undefer(args: argparse.Namespace) -> int:
    """解除某条任务的 defer_until，让它重新参与发放（长作业提前续跑时用）。"""
    data = load()
    with lock():
        target = next((i for i in data["items"] if i["id"] == args.id), None)
        if not target:
            print(f"NOT_FOUND {args.id}")
            return 4
        had = target.pop("defer_until", None)
        save(data)
    jlog("undefer", f"解除延期（原 {had or '无'}）", args.id, by=_actor(args))
    print(f"UNDEFER {args.id}（原 {had or '无'}）")
    return 0


def cmd_reclaim(args: argparse.Namespace) -> int:
    """认租约体检：列出「会被回收 / 该延租」的条目（含 holder_pid 已死、未到 90 分钟的）。

    默认只读（和 --dry-run 等价），要真回收必须显式 --apply——体检顺手把正在跑
    的长作业踢掉，比不体检更糟。
    """
    data = load()
    rows = _reclaim_would(data)
    if not rows:
        print("RECLAIM none：没有需要回收或延租的认领")
        return 0
    for r in rows:
        item = r["item"]
        print(f"{r['action']:<7} {item['id']} by={item.get('claimed_by') or '?'}"
              f" claimed_at={item.get('claimed_at')} 已持 {r['age_min']} 分钟"
              f" holder_pid={r['pid'] or '—'} 存活={r['alive']}｜{r['reason']}")
    if not getattr(args, "apply", False):
        print("（只读；要真回收加 --apply）")
        return 0
    with lock():
        data = load()          # 体检不持锁，执行前重读一次，别把展示结果当成事实
        notes = reclaim_stale(data, by=_actor(args) or "queue:reclaim")
        save(data)
    jlog("reclaim", f"回收集 {notes}", by=_actor(args) or "queue:reclaim")
    print(f"RECLAIMED {len(notes)}：{', '.join(notes) if notes else '无（存活项已延租）'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="持续优化任务队列")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stats = sub.add_parser("stats")
    p_stats.add_argument("--json", action="store_true",
                         help="机器可读：done/failed/pending/in_progress/claimable + 在跑名单")
    p_stats.set_defaults(func=cmd_stats)

    p_list = sub.add_parser("list")
    p_list.add_argument("--all", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_next = sub.add_parser("next")
    p_next.add_argument("--by", default="", help="留痕署名（回落认领时反查归属）")
    p_next.add_argument("--actor", dest="actor", default="", help="--by 的别名；同时给以 --by 为准")
    p_next.add_argument("--dry-run", action="store_true",
                        help="只读选活：不占用、不写队列；候选与理由打到 stdout")
    p_next.set_defaults(func=cmd_next)

    p_claim = sub.add_parser("claim")
    p_claim.add_argument("--id", required=True)
    p_claim.add_argument("--by", default="tick")
    p_claim.add_argument("--actor", dest="actor", default="", help="--by 的别名；同时给以 --by 为准")
    p_claim.add_argument("--pid", default="", help="显式绑定宿主 pid；不传则 claimed_pid=null，不编造")
    p_claim.add_argument("--files", default="",
                        help="逗号分隔；本次实际要改的文件，缺省用任务登记的 files。"
                             "两条以上并行任务在同一目录写，这里要写细到文件")
    p_claim.add_argument("--force", action="store_true",
                         help="跳过执行时点闸门（not_before/defer_until）提前认领；留痕记 who/why")
    p_claim.add_argument("--no-check-board", action="store_true",
                         help="跳过 claim 前的黑板撞车检查（默认查；确要认真能并行才用）")
    p_claim.add_argument("--fallback", action="store_true",
                         help="主认领失败时显式允许回落选下一条可认领活；打印 FALLBACK_CLAIMED: <id>")
    p_claim.add_argument("--stale-no-next", action="store_true",
                         help="任务对象不存在（rc=3）时只标 stale、不自动回落 next（默认回落）")
    p_claim.add_argument("--dry-run", action="store_true",
                         help="探针：只回显将要发生的认领/拒绝，不写占用、不写队列、不留痕")
    p_claim.set_defaults(func=cmd_claim)

    p_progress = sub.add_parser("progress")
    p_progress.add_argument("--id", required=True)
    p_progress.add_argument("--note", required=True)
    p_progress.add_argument("--by", default="", help="留痕署名（tick 自报任务号，如 q-070）")
    p_progress.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_progress.add_argument("--defer-until", default=None, help="ISO 时间；到点前 next 不发放")
    p_progress.add_argument("--release", action="store_true", help="记进展后把锁还回队列")
    p_progress.set_defaults(func=cmd_progress)

    p_done = sub.add_parser("done")
    p_done.add_argument("--id", required=True)
    p_done.add_argument("--note", default="")
    p_done.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p_done.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_done.set_defaults(func=cmd_done)

    p_finish = sub.add_parser("finish")
    p_finish.add_argument("--id", required=True)
    p_finish.add_argument("--note", default="")
    p_finish.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p_finish.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_finish.set_defaults(func=cmd_finish)

    p_fail = sub.add_parser("fail")
    p_fail.add_argument("--id", required=True)
    p_fail.add_argument("--note", default="")
    p_fail.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p_fail.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_fail.add_argument("--force", action="store_true",
                       help="in_progress 且认领者进程仍存活时才需要：明确确认要强行关")
    p_fail.set_defaults(func=cmd_fail)

    p_release = sub.add_parser("release")
    p_release.add_argument("--id", required=True)
    p_release.add_argument("--reason", default="", help="归还租约的原因（事件线归还）")
    p_release.add_argument("--note", default="", help="--reason 的别名")
    p_release.add_argument("--by", default="", help="留痕署名")
    p_release.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_release.add_argument("--force", action="store_true",
                           help="以非持有者身份代交在跑租约（默认拒绝；会落 warn 留痕）")
    p_release.set_defaults(func=cmd_release)

    p_relinquish = sub.add_parser("relinquish")
    p_relinquish.add_argument("--id", required=True)
    p_relinquish.add_argument("--note", default="", help="持有者让出槽位的原因")
    p_relinquish.add_argument("--reason", default="", help="--note 的别名")
    p_relinquish.add_argument("--by", default="", help="留痕署名")
    p_relinquish.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_relinquish.add_argument("--force", action="store_true",
                              help="以非持有者身份代交在跑租约（默认拒绝；会落 warn 留痕）")
    p_relinquish.set_defaults(func=cmd_relinquish)

    p_add = sub.add_parser("add")
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--priority", type=int, default=5)
    p_add.add_argument("--files", default="")
    p_add.add_argument("--accept", action="append")
    p_add.add_argument("--not-before", default=None,
                       help="最早执行时点（ISO，如 2026-12-07T22:20）；未到点 next 不发放")
    p_add.add_argument("--allow-early", action="store_true",
                       help="知情的时点例外：标题/验收写了时点词也不要求 --not-before（记 note 留痕）")
    p_add.add_argument("--by", default="", help="留痕署名（谁补的这条任务）")
    p_add.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_add.set_defaults(func=cmd_add)

    p_stamp = sub.add_parser("stamp")
    p_stamp.add_argument("--key", required=True)
    p_stamp.set_defaults(func=cmd_stamp)

    p_due = sub.add_parser("due")
    p_due.add_argument("--key", default=None, help="只查某一项职责；到期退出 0，未到期退出 1")
    p_due.set_defaults(func=cmd_due)
    p_refill = sub.add_parser("refill")
    p_refill.add_argument("--by", default="", help="留痕署名（谁触发的补货）")
    p_refill.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p_refill.set_defaults(func=cmd_refill)
    p = sub.add_parser("defer")
    p.add_argument("--id", required=True)
    p.add_argument("--until", required=True, help="ISO 时间；到点前 next 不发放（如 2026-12-08T09:40）")
    p.add_argument("--not-before", action="store_true",
                   help="写任务级 not_before（排期没到）而不是 defer_until（跑到一半临时延后）")
    p.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p.set_defaults(func=cmd_defer)
    p = sub.add_parser("undefer")
    p.add_argument("--id", required=True)
    p.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p.set_defaults(func=cmd_undefer)
    p = sub.add_parser("drop")
    p.add_argument("--id", required=True)
    p.add_argument("--reason", default="")
    p.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p.set_defaults(func=cmd_drop)

    p = sub.add_parser("reclaim")
    p.add_argument("--dry-run", action="store_true", help="只列出可回收/可延租项（默认即只读）")
    p.add_argument("--apply", action="store_true", help="真的按判定回收；不加则只打印")
    p.add_argument("--by", default="", help="留痕署名")
    p.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p.set_defaults(func=cmd_reclaim)

    p = sub.add_parser("forward-record")
    p.add_argument("--date", default=None, help="交易日 YYYY-MM-DD，默认今天")
    p.add_argument("--state", required=True, choices=["PASS", "FAIL"])
    p.add_argument("--forward", type=int, default=0, help="当日 forward 记录条数")
    p.add_argument("--reason", default="", help="判定理由（PASS/FAIL 的原文）")
    p.add_argument("--by", default="", help="留痕署名（tick 自报任务号）")
    p.add_argument("--actor", dest="actor", default="", help="--by 的别名")
    p.set_defaults(func=cmd_forward_record)

    args = parser.parse_args()
    try:
        return args.func(args)
    except (json.JSONDecodeError, OSError) as exc:
        # F-12：队列库损坏/不可读必须显式告警并非零退出。损坏被上层降级成 items=[]
        # 再报 FAMINE/claimable=0，是最坏兜底（把故障伪装成正常饥荒）。
        print(f"ERROR｜队列库读取失败（{type(exc).__name__}）：{exc}", file=sys.stderr)
        print("queue.json 可能损坏：先备份并修复队列，不要按空队列/饥荒处理", file=sys.stderr)
        return RC_CORRUPT


if __name__ == "__main__":
    raise SystemExit(main())
