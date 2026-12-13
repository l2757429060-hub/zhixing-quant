#!/usr/bin/env python
"""scripts/dashboard_instance_count.py — 8091 看板实例计数（只读，q-559）

为什么不能用「命令行里有几个 web_dashboard」当实例数：
    本机 8091 常年是**一对**进程，命令行逐字相同：

        34308  .venv\\Scripts\\python.exe   -m qwen_tuning.web_dashboard --port 8091 …
        24736  D:\\Python\\Python314\\python.exe  -m qwen_tuning.web_dashboard --port 8091 …

    .venv 的 python.exe 在本机是个**启动器**（exec 出真正的解释器），子进程继承父进程
    的命令行，所以按 CommandLine 数永远是 2。把它当「双开」，就会在 q-542 这类
    「并发起看板」的排查里把正常的一对判成两次启动，反过来也看不出真的双开。
    （decisions_log 2026-12-07T01:52 已经把这对称作「启动器 exec 出解释器」的同一实例。）

本脚本的口径（只认可执行文件，不认命令行）：
    total = 命令行匹配 `qwen_tuning[./\\]web_dashboard` 的全部进程
    root  = 可执行文件就是 `<repo>\\.venv\\Scripts\\python.exe`，且父进程不在上述集合里
            —— 即「启动器自己没有父看板」，这才是真正的实例入口
    roots > 1 才算疑似双开（rc=1）；roots=1 时剩下的进程是它 exec 出的解释器，不算

可解释的边界（宁可说「不知道」也不猜）：
    - ExecutablePath 读不到（权限不足）→ 该进程既不记 root 也不猜，单列 exe=unknown，
      rc 仍是 0/1 按 roots 走，但输出会点明「有 N 个看不懂，roots 可能低报」；
    - 父进程不在表里（已被回收 / 表被裁剪）→ 仍算 root（父不是看板），这是有意的；
    - 表里 pid 重复 → 按 pid 去重，重复条数单独报。

只读：不启动、不重启、不杀任何进程，也不改 watchdog / service_down_audit 的判定。

用法：
    python scripts/dashboard_instance_count.py            # 摘要 + 每个进程一行
    python scripts/dashboard_instance_count.py --json     # 机器可读
    python scripts/dashboard_instance_count.py --table dump.json   # 离线用导出的进程表

退出码：0 单实例或未运行｜1 roots>1 疑似双开｜3 进程表读不到（无法审计，不等于健康）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
DASHBOARD_PATTERN = re.compile(r"qwen_tuning[./\\]web_dashboard(?![A-Za-z0-9_])")

PS_QUERY = (
    "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
    "Get-CimInstance Win32_Process | "
    "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine | "
    "ConvertTo-Json -Compress"
)


@dataclass(frozen=True)
class Proc:
    """进程表的一行。字段名刻意和 Win32_Process 对齐，方便 --table 直接吃导出文件。"""

    pid: int
    ppid: int
    exe: str = ""
    cmdline: str = ""


def norm_path(value: str) -> str:
    """纯字符串归一（不落盘、不 resolve）：统一分隔符、去重、去引号、小写。

    真实表里 D:\\x\\y 与 D:/x/y 混用，resolve() 对不存在的测试路径会抛，故不用它。
    """
    s = (value or "").strip().strip('"')
    s = s.replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    return s.rstrip("/").lower()


def load_procs(payload) -> list[Proc]:
    """把 Get-CimInstance 的 ConvertTo-Json 结果（单对象或数组，两种都见过）转 Proc 列表。"""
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
        exe = row.get("ExecutablePath") or row.get("exe") or ""
        cmd = row.get("CommandLine") or row.get("cmdline") or ""
        out.append(Proc(pid, ppid, str(exe or ""), str(cmd or "")))
    return out


def collect_via_powershell(timeout: int = 60) -> list[Proc]:
    """默认采集：`Get-CimInstance Win32_Process`（存活性不靠映像名，python.exe 是多路共用的）。"""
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


def count(procs, *, venv_python=VENV_PYTHON, pattern=DASHBOARD_PATTERN) -> dict:
    """按「可执行文件 + 父子链」判根。纯函数，不碰系统，便于用假进程表钉口径。"""
    seen: set[int] = set()
    dash: list[Proc] = []
    duplicates = 0
    for p in procs:
        if not pattern.search(p.cmdline or ""):
            continue
        if p.pid in seen:
            duplicates += 1
            continue
        seen.add(p.pid)
        dash.append(p)
    dash.sort(key=lambda p: p.pid)

    ids = {p.pid for p in dash}
    want = norm_path(str(venv_python))
    rows = []
    for p in dash:
        is_venv = norm_path(p.exe) == want
        root = bool(is_venv and p.ppid not in ids)
        rows.append({
            "pid": p.pid,
            "ppid": p.ppid,
            "exe": p.exe,
            "root": root,
            "role": ("root" if root else
                     "child" if is_venv else
                     "interpreter" if p.exe else "unknown"),
        })

    roots = [r for r in rows if r["root"]]
    unknown = [r for r in rows if not r["exe"]]
    return {
        "roots": len(roots),
        "total": len(rows),
        "exit_code": 1 if len(roots) > 1 else 0,
        "venv_python": str(venv_python),
        "root_pids": [r["pid"] for r in roots],
        "unknown_exe": [r["pid"] for r in unknown],
        "duplicates": duplicates,
        "procs": rows,
    }


def render(r: dict) -> str:
    lines = [f"roots={r['roots']} total={r['total']}"]
    for p in r["procs"]:
        lines.append(f"  pid={p['pid']} {p['role']} ppid={p['ppid']} exe={p['exe'] or '<读不到>'}")
    if r["roots"] > 1:
        lines.append(f"结论：疑似双开——{r['roots']} 个独立 root（pid {r['root_pids']}），"
                     f"看板启动可能被并发触发，先看 launcher_state.json 与 q-542 的互斥是否生效")
    elif r["roots"] == 1:
        extra = r["total"] - 1
        detail = f"，其余 {extra} 个同命令行进程是启动器 exec 出的解释器" if extra else ""
        lines.append(f"结论：单实例（root pid {r['root_pids'][0]}）{detail}，不是双开")
    else:
        lines.append("结论：未见 web_dashboard 进程——看板未运行或进程表被裁剪，不判双开")
    if r["unknown_exe"]:
        lines.append(f"注意：{len(r['unknown_exe'])} 个进程 ExecutablePath 读不到（pid "
                     f"{r['unknown_exe']}），无法判断是否为 root，roots 可能低报")
    if r["duplicates"]:
        lines.append(f"注意：进程表有 {r['duplicates']} 条重复 pid，已按 pid 去重")
    return "\n".join(lines)


def main(argv=None, *, collect=None) -> int:
    ap = argparse.ArgumentParser(description="8091 看板实例计数（只读，按 .venv shim root 判）")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--table", default=None,
                    help="离线进程表（Get-CimInstance … | ConvertTo-Json 的导出），不传就实时采集")
    ap.add_argument("--venv-python", default=str(VENV_PYTHON),
                    help="判定 root 用哪个启动器可执行文件（默认仓库 .venv\\Scripts\\python.exe）")
    args = ap.parse_args(argv)

    try:
        if args.table:
            payload = json.loads(Path(args.table).read_text(encoding="utf-8-sig"))
            procs = load_procs(payload)
        else:
            procs = (collect or collect_via_powershell)()
    except Exception as exc:  # noqa: BLE001 - 采集失败要显式 rc=3，不能静默当「没有双开」
        print(f"collect failed: {exc}", file=sys.stderr)
        return 3

    result = count(procs, venv_python=args.venv_python)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
