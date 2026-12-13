"""只读诊断：派工器为什么卡在 1/8、每条候选被哪道闸挡住。

用法：
    .\\.venv\\Scripts\\python.exe scripts\\_diag_dispatch_gate.py

不写队列、不改状态、不唤起任何子进程。复算 orchestrator.plan 与 queue._conflict，
逐条打印候选的 files 声明、与在跑任务的路径重叠、以及被拦的具体规则和输入值。
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops"


def _load(mod_name: str, rel: str):
    spec = importlib.util.spec_from_file_location(mod_name, OPS / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


orch = _load("orch_diag", "orchestrator.py")
qmod = _load("queue_diag", "queue.py")

QUEUE = OPS / "queue.json"
STATE = OPS / ".dispatcher_state.json"
SLOTS = OPS / ".dispatcher_slots.json"


def pid_alive(pid: int) -> bool | None:
    """Windows 上探 pid 是否存活；pid<=0 返回 None（无宿主可探）。"""
    pid = int(pid or 0)
    if pid <= 0:
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    alive = ctypes.c_bool()
    kernel32.GetExitCodeProcess(handle, ctypes.byref(alive))
    # STILL_ACTIVE=259；退出码不是 259 即已退出。
    code = ctypes.c_ulong()
    kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel32.CloseHandle(handle)
    return code.value == 259


def main() -> int:
    data = json.loads(QUEUE.read_text(encoding="utf-8"))
    items = data.get("items") or []
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    slots = json.loads(SLOTS.read_text(encoding="utf-8")) if SLOTS.exists() else []

    running = [i for i in items if i.get("status") == "in_progress"]
    stamp = datetime.now().isoformat(timespec="seconds")

    print("=" * 72)
    print(f"在跑（in_progress）{len(running)} 条")
    busy: set[str] = set()
    undeclared_running: list[str] = []
    for r in running:
        files = qmod._real_files(r.get("files"))
        pid = int(r.get("holder_pid") or 0)
        alive = pid_alive(pid)
        if not files:
            undeclared_running.append(str(r.get("id")))
        else:
            busy |= set(files)
        print(f"  · {r.get('id')}  files={files or '[]（未声明）'}  "
              f"holder_pid={pid} 宿主存活={alive}  claimed_by={r.get('claimed_by')}")
        print(f"      title={str(r.get('title'))[:50]}")

    print("=" * 72)
    print(f"槽位表 {len(slots)} 条：")
    for s in slots:
        print(f"  · task={s.get('task')} pid={s.get('pid')} source={s.get('source')} "
              f"stale={s.get('stale')} log={Path(str(s.get('log'))).name if s.get('log') else '-'}")

    # 候选：pending 且未到点
    pending = [i for i in items if i.get("status") == "pending"]
    claimable = [i for i in pending
                 if not any(str(i.get(f) or "") > stamp for f in ("not_before", "defer_until"))]
    deferred = [i for i in pending if i not in claimable]
    print("=" * 72)
    print(f"pending={len(pending)}  claimable={len(claimable)}  deferred={len(deferred)}")

    # 复算统筹计划（生产口径参数）
    last_launch = None
    try:
        last_launch = datetime.fromisoformat(state.get("last_launch_at"))
    except (KeyError, TypeError, ValueError):
        pass
    launches = int((state.get("launches") or {}).get(datetime.now().date().isoformat(), 0) or 0)
    budget = int(state.get("budget_today") or 0) or 1000
    plan = orch.plan(
        items,
        running_count=len(running),
        now=datetime.now(),
        last_launch=last_launch,
        launches_today=launches,
        max_parallel=8,
        max_per_day=budget,
        slot_tasks=[str(s.get("task") or "") for s in slots],
        assigned_at=state.get("assigned") or {},
    )
    print("=" * 72)
    print(f"orchestrator.plan 复算：verdict={plan['verdict']} reason={plan['reason']}")
    print(f"  launch={[j['id'] for j in plan['launch']]}")
    for h in plan["hold"]:
        print(f"  hold · {h['id']}：{h['reason']}")

    print("=" * 72)
    print("逐候选闸位诊断（旧口径复算）：")
    for c in claimable:
        cid = str(c.get("id") or "")
        mine = set(qmod._real_files(c.get("files")))
        placeholder = qmod._placeholder_only(c.get("files"))
        clash_running = []
        for r in running:
            theirs = set(qmod._real_files(r.get("files")))
            if mine and theirs:
                hit = [f for m in mine for t in theirs if qmod._overlaps(m, t)]
                if hit:
                    clash_running.append((str(r.get("id")), hit))
        # 旧 orchestrator 规则复现
        old_block: str | None = None
        if placeholder:
            old_block = "占位词（明确不动文件），按旧口径本应放行"
        elif not mine and (busy or [x for x in running]):
            old_block = "files 为空：旧口径视为独占，要等队列清空"
        elif undeclared_running:
            old_block = f"在跑 {undeclared_running} 未声明 files，旧口径置 exclusive，后选一律算冲突"
        elif clash_running:
            old_block = f"文件路径重叠：{clash_running}"
        # claim 侧 _conflict 复算
        clash = qmod._conflict(c, running) if running else None
        conf = "无冲突" if clash is None else f"被 {clash.get('id')} 挡（claim 侧 _conflict）"
        print(f"  · {cid}  files={sorted(mine) or '[]（未声明）'}  占位词={placeholder}")
        print(f"      路径重叠={clash_running or '无'}  claim 侧判定={conf}")
        print(f"      旧派发口径：{old_block or '放行'}")

    print("=" * 72)
    print("state 残留：")
    print(f"  drain_timed_out={state.get('drain_timed_out')}  residual={state.get('residual')}")
    print(f"  assigned={state.get('assigned')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
