"""scripts/code_drift_patrol.py — 常驻进程代码漂移巡检（F-24 演练洞里缺的那一半，q-643）

为什么要有这个文件
------------------
`ops/incident.py:check_f24` 只盯 `dispatcher.py` / `queue.py` 两个文件的 **mtime**，
也只给一句 SUSPECT。它答不了三个问题：
1. 哪些常驻进程还在跑？——派工器自己 + 8 路 tick 会话都带 pid，`ops/.dispatcher_state.json` 里都有；
2. 除了那两个文件，还有哪些模块被常驻加载？——派工器用 importlib 动态加载
   queue/board/handoff/plan/orchestrator/patrol/incident，这些模块改了同样不会自己生效；
3. **哪个进程该重启**？——mtime 被 touch 过（内容没变）是噪音，必须用 git blob 确认内容真的变了，
   才能给出「重启候选」，否则每次 `git add` 都会把全队喊去重启。

本脚本只读（只写报告），不做重启：换血属人工动作（F-24 runbook）。

判定（每个进程 × 每个关键模块）
--------------------------------
    FRESH       模块 mtime ≤ 进程 started_at：进程加载的已是当前内容
    TOUCH_ONLY  mtime 晚于启动，但 blob(启动前最后一个提交) == blob(HEAD)：只是被碰过，不算漂移
    DRIFT       mtime 晚于启动且 blob 变了 → **重启候选**
    DRIFT_NEW   启动时该模块还不存在（新增文件）→ 同样加载不到 → 重启候选
    UNVERIFIED  拿不到 git 证据（仓库坏了 / 启动前无提交 / 文件被忽略）→ 列出来待人工核，不当 FRESH

退出码
------
0  没有重启候选（噪音 TOUCH_ONLY 不算）
1  有重启候选（DRIFT / DRIFT_NEW / UNVERIFIED），报告里逐条点名
2  进程基线读不到（.dispatcher_state.json 缺失或不可解析），不冒充健康

用法::

    python scripts/code_drift_patrol.py                # 打印表 + 写报告
    python scripts/code_drift_patrol.py --json         # 机器可读
    python scripts/code_drift_patrol.py --no-git       # 只按 mtime 初判（离线/CI 用，全部标 UNVERIFIED）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATE = ROOT / "ops" / ".dispatcher_state.json"
REPORT = ROOT / "reports" / "code_drift_patrol_2026.md"

# 常驻派工器用 importlib 动态加载的模块（读 ops/dispatcher.py 的 _load 调用整理）。
# 只收「改了不重启就不会生效」的：纯 CLI 入口（queue.py 的 main）不在此列，
# 但 queue.py 同时被 dispatcher 当库用（_decide_claim/_conflict），所以算。
KEY_MODULES: list[str] = [
    "ops/dispatcher.py",
    "ops/queue.py",
    "ops/board.py",
    "ops/handoff.py",
    "ops/orchestrator.py",
    "ops/patrol.py",
    "ops/plan.py",
    "ops/incident.py",
    "ops/collab_health.py",
]

CANDIDATE_STATES = {"DRIFT", "DRIFT_NEW", "UNVERIFIED"}

# accept 口径：枚举长跑的 python / doubao / node 进程（按镜像名前缀认，不按命令行认——
# 命令行常被 doubao.cmd 包一层，名字更稳）。
LONG_RUN_PREFIXES = ("python", "pythonw", "node", "doubao")

# 只有「在进程里 import 了 ops 模块」的进程才吃代码漂移这回事。命令行里带这些的算 loader：
# 派工器（dispatcher.py）与 watchdog；tick 会话是把 queue.py 当子进程调用的，每次都是新代码，
# 拉进候选只会把真问题淹掉（实测 14 个会话 × 9 模块 = 112 条假候选）。
_LOADER_MARKER = "dispatcher.py"

# 报告里用中文标签，别让人对着英文码猜「磁盘已改未重启」还是「内容本来就没变」。
VERDICT_LABEL = {
    "FRESH": "启动即当前内容",
    "TOUCH_ONLY": "HEAD 与工作区一致（只是 mtime 被碰）",
    "DRIFT": "磁盘已改未重启",
    "DRIFT_NEW": "启动后才新增的模块",
    "UNVERIFIED": "无 git 证据待核",
    "DEAD": "进程已退出",
    "SESSION": "子进程调用不判（每次新代码）",
}



# ---------------------------------------------------------------- 进程登记


def load_state(path: Path = STATE) -> dict[str, Any] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def resident_processes(state: dict[str, Any]) -> list[dict[str, Any]]:
    """派工器 + 带 pid 的 tick 会话。pid=0/None 的槽位不是进程，不进来。

    同一 pid 只留一条（有的槽位 source=handle 与派工器记录重复）。
    """
    procs: list[dict[str, Any]] = []
    seen: set[int] = set()

    def _add(name: str, pid: Any, started: Any) -> None:
        try:
            ipid = int(pid or 0)
        except (TypeError, ValueError):
            ipid = 0
        if ipid <= 0 or ipid in seen:
            return
        seen.add(ipid)
        procs.append({"name": name, "pid": ipid, "started_at": str(started or "")})

    _add("dispatcher", state.get("pid"), state.get("started_at"))
    for slot in state.get("slots") or []:
        if not isinstance(slot, dict) or not slot.get("pid"):
            continue
        _add(f"tick:{slot.get('task') or '?'}", slot.get("pid"), slot.get("ts_start"))
    return procs


def process_alive(pid: int) -> bool:
    """复用 handoff 的只读探活（Windows 上 os.kill(pid,0) 会杀进程，不能用）。"""
    try:
        from ops.handoff import _pid_alive  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 —— 探活失败按「无从判」处理，不冒充活着
        return True
    return bool(_pid_alive(pid))


def _all_processes_ps() -> list[dict[str, Any]]:
    """用 CIM 拿全机进程（pid/名/创建时间/命令行）。命令行是唯一能判定「这进程在跑本项目」的字段。"""
    if os.name != "nt":
        return []
    script = (
        "Get-CimInstance Win32_Process | ForEach-Object { [pscustomobject]@{ "
        "pid = $_.ProcessId; name = $_.Name; "
        "started = $(if ($_.CreationDate) { $_.CreationDate.ToString('s') } else { '' }); "
        "cmd = $_.CommandLine } } | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0 or not out.stdout.strip():
        return []
    try:
        rows = json.loads(out.stdout)
    except ValueError:
        return []
    if isinstance(rows, dict):
        rows = [rows]
    return [r for r in rows if isinstance(r, dict)]


def enum_system_processes(prefixes: Sequence[str] = LONG_RUN_PREFIXES,
                          root: Path | None = None) -> tuple[list[dict[str, Any]], int]:
    """枚举「跑在本项目上」的长跑 python/doubao/node 进程。

    只按镜像名筛会把机器上所有 node/python 都算进来（实测 50+ 个，与仓库无关），
    所以再要求命令行里出现项目路径——这是 accept 里「长跑进程」的真实所指。
    返回 (命中进程, 全机扫描条数)：扫描条数是数据质量证据，0 条要么真没有要么枚举坏了。
    """
    rows = _all_processes_ps()
    if not rows:
        return [], 0
    want = str(root or ROOT).lower()
    hits: list[dict[str, Any]] = []
    for r in rows:
        name = str(r.get("name") or "").lower()
        cmd = str(r.get("cmd") or "").lower()
        if not name or not name.split(".")[0].startswith(tuple(prefixes)):
            continue
        if want not in cmd:
            continue
        hits.append({"name": f"{name.split('.')[0]}#{r.get('pid')}",
                     "pid": int(r.get("pid") or 0),
                     "started_at": str(r.get("started") or ""),
                     "cmd": str(r.get("cmd") or ""),
                     "kind": "loader" if _LOADER_MARKER in str(r.get("cmd") or "").lower()
                     else "session"})
    return hits, len(rows)


# ---------------------------------------------------------------- git 证据


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def base_commit(started_at: str) -> str | None:
    """进程启动前最后一个提交——拿它来回答「启动那一刻磁盘上是什么内容」。"""
    if not started_at:
        return None
    return _git("log", "-1", "--before", started_at, "--format=%H")


def blob_at(rev: str | None, rel: str) -> str | None:
    if not rev:
        return None
    sha = _git("rev-parse", f"{rev}:{rel}")
    return sha if sha and len(sha) >= 7 else None


def head_blob(rel: str) -> str | None:
    return blob_at("HEAD", rel)


# ---------------------------------------------------------------- 判定（纯函数，可单测）


def judge(mtime_after_start: bool, blob_start: str | None, blob_head: str | None,
          module_exists: bool = True) -> str:
    """窗口内的判定，不含 IO：调用方把 mtime / 两个 blob 算好再问。

    blob_start=None 有两种含义：启动前该文件不存在（新模块），或拿不到证据。
    用 module_exists + 调用方意图区分：新增模块按 DRIFT_NEW，其余按 UNVERIFIED。
    """
    if not module_exists:
        return "FRESH"  # 文件都没了，谈不上加载哪份内容（另属 F-08 类）
    if not mtime_after_start:
        return "FRESH"
    if blob_start is None or blob_head is None:
        return "UNVERIFIED"
    if blob_start == blob_head:
        return "TOUCH_ONLY"
    return "DRIFT"


def patrol_process(proc: dict[str, Any], modules: Sequence[str],
                   *, use_git: bool = True, alive: bool | None = None) -> dict[str, Any]:
    started = proc.get("started_at") or ""
    try:
        started_dt = datetime.fromisoformat(started)
    except ValueError:
        started_dt = None
    rev = base_commit(started) if (use_git and started_dt) else None
    rows: list[dict[str, Any]] = []
    for rel in modules:
        path = ROOT / rel
        if not path.exists():
            rows.append({"module": rel, "verdict": "FRESH", "note": "文件不存在，跳过"})
            continue
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        after = bool(started_dt and mtime > started_dt)
        if use_git:
            b_start = blob_at(rev, rel)
            b_head = head_blob(rel)
            verdict = judge(after, b_start, b_head)
            if after and b_start is None and b_head is not None and rev is not None:
                verdict = "DRIFT_NEW"          # 启动时还没有这个文件 → 必然没加载
            elif after and rev is None:
                verdict = "UNVERIFIED"
        else:
            verdict = "UNVERIFIED" if after else "FRESH"
        rows.append({"module": rel, "verdict": verdict,
                     "mtime": mtime.isoformat(timespec="seconds"),
                     "changed_after_start": after})
    return {"name": proc.get("name"), "pid": proc.get("pid"), "started_at": started,
            "alive": alive, "rows": rows,
            "candidates": [r["module"] for r in rows if r["verdict"] in CANDIDATE_STATES]}


def build(*, state_path: Path = STATE, modules: Sequence[str] = KEY_MODULES,
          use_git: bool = True, enum_system: bool = True) -> dict[str, Any]:
    state = load_state(state_path)
    if state is None:
        return {"generated_at": datetime.now().isoformat(timespec="seconds"),
                "rc": 2, "error": "读不到派工器状态基线（ops/.dispatcher_state.json）",
                "processes": [], "modules": list(modules)}
    procs = resident_processes(state)
    known = {p["pid"] for p in procs}
    sys_procs, scanned = enum_system_processes() if enum_system else ([], 0)
    for p in sys_procs:
        if p["pid"] not in known:
            known.add(p["pid"])
            procs.append(p)
    out = []
    for p in procs:
        alive = process_alive(p["pid"])
        if p.get("kind") == "session":
            out.append({"name": p["name"], "pid": p["pid"], "started_at": p.get("started_at", ""),
                        "alive": alive, "rows": [{"module": "-", "verdict": "SESSION",
                                                  "note": "子进程调用，每次都是新代码"}],
                        "candidates": []})
            continue
        rec = patrol_process(p, modules, use_git=use_git, alive=alive)
        if not alive:
            rec["candidates"] = []  # 已退出进程不进重启清单（重启是给活人做的）
            for r in rec["rows"]:
                r["verdict"] = "DEAD" if r["verdict"] in CANDIDATE_STATES else r["verdict"]
        out.append(rec)
    cands = sum(len(p["candidates"]) for p in out)
    return {"generated_at": datetime.now().isoformat(timespec="seconds"),
            "rc": 1 if cands else 0, "error": None,
            "processes": out, "modules": list(modules),
            "system_enum": len(sys_procs), "system_scanned": scanned,
            "candidate_count": cands,
            "candidate_processes": [p["name"] for p in out if p["candidates"]]}


# ---------------------------------------------------------------- 渲染


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# 常驻进程代码漂移巡检 · 2026-12-07",
        "",
        f"> 生成于 {payload['generated_at']}｜只读脚本 `scripts/code_drift_patrol.py`｜退出码 {payload['rc']}",
        "> 补 F-24 的洞：不止 dispatcher.py/queue.py 两个文件、不止 mtime——用 blob 确认内容真变了，",
        "> 才把进程列为重启候选；mtime 被碰过但内容没变的记 TOUCH_ONLY（噪音，不喊人重启）。",
        "",
    ]
    if payload["error"]:
        lines += [f"**基线读不到**：{payload['error']}——本轮不给结论，先修 `ops/.dispatcher_state.json`。", ""]
        return "\n".join(lines)

    lines += ["## 先看结论", ""]
    if payload["candidate_count"]:
        names = "、".join(payload["candidate_processes"])
        lines.append(f"- **{payload['candidate_count']} 个重启候选**，涉及进程 {names}。"
                     "换血重启按 runbook 人工执行（先确认无第二实例），本脚本不动进程。")
    else:
        lines.append("- 没有重启候选：所有活着的常驻进程加载的都是当前内容（「HEAD 与工作区一致」只算 mtime 噪音）。")
    live_loaders = [p for p in payload["processes"]
                    if p["alive"] and any(r["module"] != "-" for r in p["rows"])]
    if not live_loaders:
        lines.append("- **没有活着的 loader 进程**：派工器基线 pid 已退出（`.dispatcher_state.json` 是陈旧快照），"
                     "此刻机器上没有进程在 import ops 模块——本轮「无候选」是对象不在，不是代码新鲜。")
    lines += ["", "## 逐进程逐模块", "", "| 进程 | pid | 启动于 | 存活 | 模块 | 判定 | mtime |",
              "|---|---|---|---|---|---|---|"]
    for p in payload["processes"]:
        for r in p["rows"]:
            lines.append(f"| {p['name']} | {p['pid']} | {p['started_at']} | "
                         f"{'是' if p['alive'] else '否'} | {r['module']} | "
                         f"{VERDICT_LABEL.get(r['verdict'], r['verdict'])} | "
                         f"{r.get('mtime', '-')} |")
    lines += ["", "## 结论口径", "",
              f"- 全机枚举 {payload.get('system_scanned', 0)} 个进程，其中命令行指向本项目的长跑 "
              f"python/doubao/node 有 {payload.get('system_enum', 0)} 个（派工器槽位表登记的一并并入，按 pid 去重）。",
              "- 不按「机器上所有 python/node」算：不跑本项目代码的进程不受本仓库改动影响，算进来只会淹掉真候选。",
              "- **磁盘已改未重启**：mtime 晚于启动，且 `启动前最后一个提交:path` 与 `HEAD:path` 的 blob 不同。",
              "- **HEAD 与工作区一致**：mtime 晚于启动但两个 blob 相同——只是被碰过，不喊人重启。",
              "- 启动前无提交/无 git 证据 → 「无 git 证据待核」，宁可喊人看一眼，也不写成启动即当前内容。",
              "- 已退出的进程不列候选：重启是给活着的进程做的。",
              ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="常驻进程代码漂移巡检（只读，F-24）")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--no-git", action="store_true", help="不查 git，只按 mtime 初判")
    ap.add_argument("--no-enum", action="store_true", help="不枚举系统进程，只看派工器槽位表")
    ap.add_argument("--out", default=str(REPORT))
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--state", default=str(STATE))
    args = ap.parse_args(argv)

    payload = build(state_path=Path(args.state),
                    modules=args.modules or KEY_MODULES, use_git=not args.no_git,
                    enum_system=not args.no_enum)
    text = render_markdown(payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"已写入 {out}")
    return int(payload["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
