#!/usr/bin/env python
"""scripts/dashboard_pid_audit.py — 看板 pid 台账 vs 8091 端口 holder 对账（只读，q-561）

要解决的问题：launcher_state.json 里的 pid 到底是不是 8091 的持有者？

台账由 qwen_tuning/start_dashboard.ps1 写：

    pids.dashboard   = Start-Process 返回的 pid
    ports["8091"]    = { pid, listening }，pid 同上是启动器，listening 是等 bind 时探到的

真机 2026-12-07 的形状（不是错账，但「pid 相等」这个判据会把正常账判成错账）：

    34308  .venv\\Scripts\\python.exe    启动器（Start-Process 拿到、记进台账的就是它）
    24736  D:\\Python\\Python314\\python.exe  实际 LISTENING 的 holder，34308 的子进程，
           命令行逐字继承父进程（q-559 已把这对钉成「一个实例」）

所以本脚本判的是**进程树关系**，不是 pid 相等：
    台账 pid 自己监听            → exact       一致
    台账 pid 是 holder 的祖先      → ancestor    一致（报深度；真机是深度 1）
    台账 pid 是 holder 的后代      → descendant  一致（仍在持有树里）
    台账 pid 活着但跟 holder 无关  → unrelated   不一致（pid 复用 / 记错）
    台账 pid 已不在进程表、端口仍有人听 → dead    不一致（台账 stale）

为什么这层对账值得单独做（真正的风险不是显示不好看）：
  1. start_dashboard 的重启判据是 Test-PidAlive(台账 pid) + Test-PortListening(端口)。
     台账 pid 死后被系统复用给无关进程 → 端口空着也判「alive」→ launcher 永远 skip，看板再也起不来。
  2. ports["8091"].listening 是 bind 时写下的布尔，看板事后崩了它仍是 true → 只读台账会当「在跑」。

只读：不启动、不重启、不杀进程，不改 launcher_state.json / watchdog 的任何判定。

用法：
    python scripts/dashboard_pid_audit.py                     # 实时采集 + 摘要
    python scripts/dashboard_pid_audit.py --json              # 机器可读
    python scripts/dashboard_pid_audit.py --state <path> --port 8091
    python scripts/dashboard_pid_audit.py --table procs.json --ports netstat.txt   # 离线对账

退出码：0 账实一致（含「看板没在跑且台账 pid 已死」）｜1 账实不一致｜3 无法审计（采集失败/台账不完整/端口 holder 不在进程表）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "data" / "logs" / "launcher_state.json"

PS_QUERY = (
    "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
    "Get-CimInstance Win32_Process | "
    "Select-Object ProcessId,ParentProcessId | "
    "ConvertTo-Json -Compress"
)


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int


def load_procs(payload) -> list[Proc]:
    """把 Get-CimInstance … | ConvertTo-Json 的结果（单对象或数组）转 Proc 列表。

    兼容 Win32_Process 字段名与简写两种键，方便 --table 直接吃导出文件。
    """
    if payload is None:
        return []
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return []
    out: list[Proc] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        try:
            pid = int(row.get("ProcessId") or row.get("pid") or 0)
            ppid = int(row.get("ParentProcessId") or row.get("ppid") or 0)
        except (TypeError, ValueError):
            continue
        if pid <= 0:
            continue
        out.append(Proc(pid, ppid))
    return out


def collect_procs_via_powershell(timeout: int = 60) -> list[Proc]:
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cp = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_QUERY],
        capture_output=True, timeout=timeout, **kwargs,
    )
    text = cp.stdout.decode("utf-8", errors="replace").strip()
    if not text:
        tail = cp.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"进程表为空（rc={cp.returncode}）：{tail}")
    return load_procs(json.loads(text))


def parse_netstat(text: str, port: int) -> list[int]:
    """从 `netstat -ano -p TCP` 输出里挑出该端口 LISTENING 的 owning pid（去重排序）。

    只认本地端口的最后一段数字，避免 80910 被 8091 的子串匹配；IPv6 的 [::1]:8091 同样命中。
    """
    want = str(port)
    pids: set[int] = set()
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        if parts[0].upper() != "TCP" or parts[3].upper() != "LISTENING":
            continue
        local = parts[1]
        if local.rsplit(":", 1)[-1] != want:
            continue
        try:
            pid = int(parts[4])
        except ValueError:
            continue
        if pid > 0:
            pids.add(pid)
    return sorted(pids)


def collect_ports(port: int, timeout: int = 60) -> list[int]:
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cp = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"], capture_output=True, timeout=timeout, **kwargs,
    )
    text = cp.stdout.decode("utf-8", errors="replace")
    if not text.strip():
        tail = cp.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"端口表为空（rc={cp.returncode}）：{tail}")
    return parse_netstat(text, port)


def load_state(path: Path) -> dict | None:
    """读台账；文件不存在 → None（区别于「读到但内容坏」，后者抛 ValueError）。"""
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8-sig")
    if not raw.strip():
        raise ValueError(f"台账为空：{path}")
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError(f"台账不是 JSON 对象：{path}")
    return doc


def ancestors(pid: int, table: dict[int, int]) -> list[int]:
    """沿 ppid 往上的祖先链（不含自己）。父子表成环时按已访问集合停下，不无限循环。"""
    chain: list[int] = []
    seen = {pid}
    cur = pid
    while True:
        parent = table.get(cur)
        if not parent or parent in seen:
            return chain
        chain.append(parent)
        seen.add(parent)
        cur = parent


def _tree_relation(a: int, listeners: list[int], table: dict[int, int]) -> tuple[str, int | None]:
    """`a` 与监听者集合的关系：exact / ancestor / descendant / unrelated。

    table 里查不到 a 的情况由调用方先判 dead，这里只管「都在表里」的关系。
    """
    if a in listeners:
        return "exact", None
    for listener in listeners:
        chain = ancestors(listener, table)
        if a in chain:
            return "ancestor", chain.index(a) + 1
    for listener in listeners:
        if listener in ancestors(a, table):
            return "descendant", None
    return "unrelated", None


def audit(state: dict | None, listeners: list[int], procs: list[Proc], port: int) -> dict:
    """纯函数对账：台账 vs 端口 holder + 进程树。不碰系统，便于用假数据钉口径。"""
    table = {p.pid: p.ppid for p in procs}
    listeners = sorted({int(p) for p in listeners if int(p) > 0})
    issues: list[dict] = []
    result: dict = {
        "port": port,
        "listeners": listeners,
        "state_path_loaded": state is not None,
        "dashboard_pid": None,
        "port_record_pid": None,
        "listening_flag": None,
        "dashboard_verdict": "absent",
        "ancestor_depth": None,
        "issues": issues,
    }

    def issue(code: str, detail: str, severity: str = "error") -> None:
        issues.append({"code": code, "detail": detail, "severity": severity})

    if state is None:
        result["dashboard_verdict"] = "no_ledger"
        if listeners:
            issue("no_ledger_port_served",
                  f"台账文件不存在但 {port} 正被 pid {listeners} 监听，无法对账", "unknown")
        result["exit_code"] = 3 if listeners else 0
        return result

    pids = state.get("pids") if isinstance(state.get("pids"), dict) else {}
    ports = state.get("ports") if isinstance(state.get("ports"), dict) else {}
    try:
        dashboard_pid = int(pids.get("dashboard") or 0)
    except (TypeError, ValueError):
        dashboard_pid = 0
    result["dashboard_pid"] = dashboard_pid or None

    rec = ports.get(str(port))
    if isinstance(rec, dict):
        try:
            result["port_record_pid"] = int(rec.get("pid") or 0) or None
        except (TypeError, ValueError):
            result["port_record_pid"] = None
        flag = rec.get("listening")
        result["listening_flag"] = bool(flag) if flag is not None else None
    elif isinstance(rec, (str, int)):
        result["listening_flag"] = None  # 旧格式只有 pid，不猜 listening

    if not dashboard_pid:
        result["dashboard_verdict"] = "ledger_incomplete"
        issue("ledger_incomplete", "台账存在但 pids.dashboard 缺失/非正整数", "unknown")
        result["exit_code"] = 3
        return result

    if not listeners:
        # 端口空着：台账该说「没在跑」，pid 也该已经没了。
        if result["listening_flag"] is True:
            issue("stale_listening_flag",
                  f"台账记 listening=true，但端口 {port} 当前没有 LISTENING")
        if dashboard_pid in table:
            issue("pid_alive_no_bind",
                  f"台账 pid {dashboard_pid} 仍活着，但端口 {port} 无人监听——"
                  "launcher 的 Test-PidAlive 会一直 skip，看板不会被拉起来")
            result["dashboard_verdict"] = "alive_no_listener"
        else:
            result["dashboard_verdict"] = "down_consistent"
        result["exit_code"] = 1 if issues else 0
        return result

    # 端口有人听：先确认 holder 在进程表里，否则父子关系无从判 → 不猜。
    if not any(pid in table for pid in listeners):
        result["dashboard_verdict"] = "listener_unknown"
        issue("listener_unknown",
              f"{port} 的 holder {listeners} 都不在进程表里，无法判父子关系", "unknown")
        result["exit_code"] = 3
        return result

    if dashboard_pid not in table:
        result["dashboard_verdict"] = "dead_pid_port_served"
        issue("ledger_pid_dead",
              f"台账 pid {dashboard_pid} 已不在进程表，{port} 仍由 pid {listeners} 提供服务")
    else:
        rel, depth = _tree_relation(dashboard_pid, listeners, table)
        result["dashboard_verdict"] = rel
        result["ancestor_depth"] = depth
        if rel == "unrelated":
            issue("ledger_pid_unrelated",
                  f"台账 pid {dashboard_pid} 活着，但不与 {port} holder {listeners} 同树"
                  "（pid 复用或记错）")

    if result["listening_flag"] is False:
        issue("stale_listening_flag_false",
              f"台账记 listening=false，但端口 {port} 正被 pid {listeners} 监听")

    port_rec_pid = result["port_record_pid"]
    if port_rec_pid:
        if port_rec_pid not in table:
            issue("port_record_dead",
                  f"ports.{port}.pid={port_rec_pid} 已不在进程表，端口由 {listeners} 监听")
        else:
            rel2, depth2 = _tree_relation(port_rec_pid, listeners, table)
            result["port_record_verdict"] = rel2
            result["port_record_depth"] = depth2
            if rel2 == "unrelated":
                issue("port_record_unrelated",
                      f"ports.{port}.pid={port_rec_pid} 与 holder {listeners} 不同树")
    else:
        result["port_record_verdict"] = "absent"

    if any(i["severity"] == "unknown" for i in issues):
        result["exit_code"] = 3
    else:
        result["exit_code"] = 1 if issues else 0
    return result


def render(r: dict) -> str:
    listeners = r["listeners"]
    lines = [f"端口 {r['port']} holder={listeners if listeners else '<无监听者>'}｜"
             f"台账 dashboard pid={r['dashboard_pid']}"]
    v = r["dashboard_verdict"]
    rel_txt = {
        "exact": "台账 pid 自己就是 holder，账实一致",
        "ancestor": f"台账 pid 是 holder 的祖先（深度 {r['ancestor_depth']}，启动器→解释器），"
                    "同一进程树，判一致",
        "descendant": "台账 pid 是 holder 的后代，仍在持有树里，判一致",
        "unrelated": "台账 pid 与 holder 不同树——pid 复用或记错",
        "dead_pid_port_served": "台账 pid 已死，端口仍有人听——台账 stale",
        "alive_no_listener": "台账 pid 活着但端口没人听——launcher 会一直 skip，看板起不来",
        "down_consistent": "端口空着且台账 pid 已死，账实一致（看板确实没在跑）",
        "ledger_incomplete": "台账缺 pids.dashboard，无法对账",
        "no_ledger": "台账文件不存在",
        "listener_unknown": "holder 不在进程表里，无法判关系",
        "absent": "无台账记录",
    }.get(v, v)
    lines.append(f"结论：{rel_txt}")
    if r.get("port_record_pid"):
        pv = r.get("port_record_verdict")
        extra = (f"（深度 {r['port_record_depth']}）" if pv == "ancestor" else "")
        lines.append(f"端口记录 ports.{r['port']}.pid={r['port_record_pid']} → {pv}{extra}")
    if r["listening_flag"] is not None:
        lines.append(f"台账 listening={str(r['listening_flag']).lower()}")
    for i in r["issues"]:
        lines.append(f"问题[{i['severity']}] {i['code']}：{i['detail']}")
    return "\n".join(lines)


def main(argv=None, *, collect_procs=None, collect_ports_fn=None) -> int:
    ap = argparse.ArgumentParser(description="看板 pid 台账 vs 端口 holder 对账（只读）")
    ap.add_argument("--state", default=str(DEFAULT_STATE), help="launcher_state.json 路径")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--table", default=None, help="离线进程表（Get-CimInstance … | ConvertTo-Json 导出）")
    ap.add_argument("--ports", default=None, help="离线端口表（netstat -ano -p TCP 的文本输出）")
    args = ap.parse_args(argv)

    try:
        state = load_state(Path(args.state))
        if args.table:
            procs = load_procs(json.loads(Path(args.table).read_text(encoding="utf-8-sig")))
        else:
            procs = (collect_procs or collect_procs_via_powershell)()
        if args.ports:
            listeners = parse_netstat(Path(args.ports).read_text(encoding="utf-8-sig"), args.port)
        else:
            listeners = (collect_ports_fn or collect_ports)(args.port)
    except Exception as exc:  # noqa: BLE001 - 采集失败必须显式 rc=3，不能静默当健康
        print(f"collect failed: {exc}", file=sys.stderr)
        return 3

    result = audit(state, listeners, procs, args.port)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
