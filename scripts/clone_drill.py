#!/usr/bin/env python
"""scripts/clone_drill.py —— §13.7 克隆体检（每周一次的常备检查）。

在临时目录做一次**真克隆**（不许在本仓库原地跑测试冒充）：
    1. 本地路径克隆 ``git clone <本仓库> <临时目录>``（网络不可用时的等效判据，见 §13.7 第 5 条）；
    2. 跑 ``scripts/bootstrap.ps1``；
    3. 跑核心单测：``test_round / test_cycle / test_incident``，克隆里若存在
       ``test_sync_guard / test_data_guard`` 一并跑；
    4. 跑 ``ops/plan.py health``（只读，出供给口径结论；等价于协议里的 ``plan.py status``）；
    5. 清理临时目录（失败时保留供排查，并把路径打出来）。

产出：``data/probe/clone_drill_<ts>/``（每步 rc、耗时、stdout/stderr 摘要 + result.json）。
结论一行：``CLONE OK`` 或 ``CLONE BROKEN step=<step>``。
BROKEN 时写 ``EVT=clone_broken step=<step>`` 到 ``data/logs/journal.jsonl``。

退出码：0 = OK；1 = BROKEN；2 = 环境不具备（如 git 不可用）。

用法：
    python scripts/clone_drill.py [--keep] [--timeout-s 600] [--root <源仓库>]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "data" / "probe"
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
LAST_JSON = PROBE / "clone_drill_last.json"

CORE_TESTS = ["tests/test_round.py", "tests/test_cycle.py", "tests/test_incident.py"]
EXTRA_TESTS = ["tests/test_sync_guard.py", "tests/test_data_guard.py"]


def run_step(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str, float]:
    """跑一步，返回 (rc, 合并输出, 耗时秒)。超时记 rc=-2，不抛异常。"""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        rc = proc.returncode
        out = (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        rc = -2
        out = f"TIMEOUT after {timeout}s: {exc}"
    except OSError as exc:
        rc = -1
        out = f"OSError: {exc}"
    return rc, out, round(time.monotonic() - t0, 2)


def shell_cmd(script_path: Path) -> list[str]:
    """优先 pwsh 7，退回 Windows PowerShell 5.1。"""
    if shutil.which("pwsh"):
        return ["pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path)]
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path)]


def _summary(out: str, limit: int = 1200) -> str:
    tail = out.strip().splitlines()[-25:]
    text = "\n".join(tail)
    return text[-limit:]


def append_journal(line: str) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="§13.7 克隆体检：临时目录真克隆 → bootstrap → 单测 → plan 结论")
    ap.add_argument("--keep", action="store_true", help="保留临时克隆目录（默认成功后清理；失败一律保留）")
    ap.add_argument("--timeout-s", type=int, default=600, help="单步超时秒数（默认 600）")
    ap.add_argument("--root", default=str(ROOT), help="源仓库根（默认本仓库）")
    args = ap.parse_args(argv)

    source = Path(args.root).resolve()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    drill_dir = PROBE / f"clone_drill_{ts}"
    clone_dir = drill_dir / "clone"
    drill_dir.mkdir(parents=True, exist_ok=True)

    steps: list[dict] = []

    # 环境自检：git 必须可用，否则退出码 2。
    git = shutil.which("git")
    if not git:
        print("CLONE BROKEN step=env（找不到 git，环境不具备）")
        append_journal(f"EVT=clone_broken step=env rc=2 at={datetime.now().isoformat(timespec='seconds')}")
        return 2

    def record(name: str, rc: int, out: str, dur: float) -> None:
        steps.append({"step": name, "rc": rc, "duration_s": dur, "summary": _summary(out)})
        with (drill_dir / f"step_{len(steps):02d}_{name}.log").open("w", encoding="utf-8") as fh:
            fh.write(out)
        print(f"[{name}] rc={rc} 耗时={dur}s")

    broken_step: str | None = None

    # 1) 真克隆（本地路径）。
    rc, out, dur = run_step(["git", "clone", str(source), str(clone_dir)], source, args.timeout_s)
    record("clone", rc, out, dur)
    if rc != 0:
        broken_step = "clone"

    # 2) bootstrap.ps1（建/复用 venv、装依赖、生成本地路径、清僵尸租约）。
    #    跳过 bootstrap 内置单测：单测由本脚本第 3 步统一跑并记录 rc/耗时。
    if broken_step is None:
        bootstrap = clone_dir / "scripts" / "bootstrap.ps1"
        cmd = shell_cmd(bootstrap) + ["-SkipTests"]
        rc, out, dur = run_step(cmd, clone_dir, args.timeout_s)
        record("bootstrap", rc, out, dur)
        if rc != 0:
            broken_step = "bootstrap"

    # 3) 核心单测（存在的额外守卫测试一并跑）。
    if broken_step is None:
        py = clone_dir / ".venv" / "Scripts" / "python.exe"
        tests = list(CORE_TESTS)
        for extra in EXTRA_TESTS:
            if (clone_dir / extra).exists():
                tests.append(extra)
        rc, out, dur = run_step([str(py), "-m", "pytest", *tests, "-q"], clone_dir, args.timeout_s)
        record("pytest", rc, out, dur)
        if rc != 0:
            broken_step = "pytest"

    # 4) plan 只读结论（health 出 VERDICT；协议口径的 plan.py status 等价只读命令）。
    if broken_step is None:
        py = clone_dir / ".venv" / "Scripts" / "python.exe"
        rc, out, dur = run_step([str(py), "ops/plan.py", "health"], clone_dir, args.timeout_s)
        record("plan_health", rc, out, dur)
        if rc != 0:
            broken_step = "plan_health"

    # 落结构化结果。
    result = {
        "ts": ts,
        "source": str(source),
        "clone_dir": str(clone_dir),
        "broken": broken_step is not None,
        "broken_step": broken_step,
        "steps": steps,
    }
    with (drill_dir / "result.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    if broken_step is not None:
        append_journal(
            f"EVT=clone_broken step={broken_step} at={datetime.now().isoformat(timespec='seconds')}"
        )
        print(f"CLONE BROKEN step={broken_step}")
        print(f"临时克隆目录已保留：{clone_dir}")
        return 1

    # 成功：记 last_ok_at，供 watchdog 7 天闸门跳过。
    LAST_JSON.parent.mkdir(parents=True, exist_ok=True)
    last = {"last_ok_at": datetime.now().isoformat(timespec="seconds"),
            "drill_dir": str(drill_dir), "conclusion": "CLONE OK"}
    with LAST_JSON.open("w", encoding="utf-8") as fh:
        json.dump(last, fh, ensure_ascii=False, indent=2)

    # 清理临时克隆（--keep 保留；失败路径上面已 return，不会走到这里）。
    if not args.keep:
        shutil.rmtree(clone_dir, ignore_errors=True)
        print(f"已清理临时克隆目录：{clone_dir}")

    print("CLONE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
