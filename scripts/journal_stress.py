#!/usr/bin/env python
"""scripts/journal_stress.py — ops/journal.py 并发追加压测（新旧两臂对照）

为什么有这份脚本：q-356 的核心结论是「旧实现 4 进程 × 400 行只剩 1248 行 / 20 坏行（丢 352 行），
新实现同样压测 1600 行 / 0 坏行」，但那两个臂当时只活在工作区根目录的
`tmp_stress_journal.py` / `tmp_old_writer.py` 里（未跟踪，随时会被清掉）；
而仓库正式测试 `tests/test_journal.py` 只覆盖「两进程各 100 行」这一档，
复现不出丢行那一档。所以把两只臂合成一个可重复运行、带判定与退出码的正式入口（q-442）。

两臂：
  new —— 走 `ops/journal.py` 的 `write()`：`<journal>.lock` 跨进程锁 + 整行 bytes 单次
          `os.write(O_APPEND|O_BINARY)`，这是 q-356 修复后的生产写法。
  old —— q-356 修复前的写法：`open("a")` 追加，无跨进程锁、走 CRT 缓冲
          （Windows 上 `_O_APPEND` 是先 seek 再 write，多进程并发会互相截断）。

判定（`judge()` 是纯函数，单测覆盖）：
  new 臂必须 `lines == procs*lines` 且 `bad == 0`，否则 rc=2（生产写法回归）；
  old 臂本来就是用来复现丢行的，不要求它通过；只有它「一行都没丢」时判 rc=3 并提示
  「对照组没拉开差距，这一组数字不可引用」——宁可说数字不可用，也不假装对照成立。

用法：
  python scripts/journal_stress.py                                  # 默认 4 进程 × 400 行、两臂
  python scripts/journal_stress.py --procs 2 --lines 50 --arm new   # 快速自检
  python scripts/journal_stress.py --json                           # 机器可读摘要

产物落在 `--workdir`（默认系统临时目录的新建子目录），脚本不写仓库内任何路径。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "ops" / "journal.py"
sys.path.insert(0, str(ROOT / "ops"))
import proc as P  # noqa: E402 — 子进程隐藏窗口统一助手

DEFAULT_PROCS = 4
DEFAULT_LINES = 400

# 子进程：arm / journal 路径 / 输出文件 / 进程标签 / 每进程行数
_CHILD = '''
import importlib.util, json, os, sys
from pathlib import Path

arm, journal_path, out, tag, count = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
out = Path(out)
if arm == "new":
    spec = importlib.util.spec_from_file_location("journal_under_test", journal_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for i in range(count):
        m.write({"action": "note", "detail": f"{tag}-{i}:" + "x" * 300, "actor": tag}, out)
else:
    for i in range(count):
        rec = {"ts": "2026-12-07T09:00:00", "actor": tag, "task": "", "action": "note",
               "target": "", "detail": f"{tag}-{i}:" + "x" * 300, "pid": os.getpid(),
               "host": "DESKTOP-XXXXXXX"}
        with out.open("a", encoding="utf-8", newline="\\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")
'''

_JOURNAL_MOD = None


def _journal():
    """按路径加载 ops/journal.py（不依赖 cwd / sys.path）。"""
    global _JOURNAL_MOD
    if _JOURNAL_MOD is None:
        spec = importlib.util.spec_from_file_location("journal_stress_target", JOURNAL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _JOURNAL_MOD = mod
    return _JOURNAL_MOD


def planned_lines(procs: int, lines: int) -> int:
    """应落盘行数 = 进程数 × 每进程行数。"""
    if procs < 1 or lines < 1:
        raise ValueError(f"procs/lines 必须 ≥1（收到 {procs}/{lines}）")
    return procs * lines


def count_lines(path: Path) -> int:
    """数文件里非空行（空行不算写入成功，也不算坏行）。"""
    if not path.exists():
        return 0
    return sum(1 for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())


def tags_for(procs: int) -> list[str]:
    """进程标签：a/b/c… 超过 26 路后退回 p0/p1/…，只为压测里区分谁写的。"""
    if procs <= 26:
        return [chr(ord("a") + i) for i in range(procs)]
    return [f"p{i}" for i in range(procs)]


def run_arm(arm: str, procs: int, lines: int, workdir: Path) -> dict:
    """跑一只臂，返回实测数字（行数 / 坏行 / 子进程退出码 / stderr）。"""
    if arm not in {"new", "old"}:
        raise ValueError(f"未知臂：{arm}")
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"journal_stress_{arm}.jsonl"
    for f in (out, Path(str(out) + ".lock")):
        if f.exists():
            f.unlink()
    total = planned_lines(procs, lines)
    children = [
        P.Popen(
            [sys.executable, "-c", _CHILD, arm, str(JOURNAL), str(out), tag, str(lines)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for tag in tags_for(procs)
    ]
    rcs, errs = [], []
    for p in children:
        _out, err = p.communicate()
        rcs.append(p.returncode)
        if (err or "").strip():
            errs.append(err.strip()[:300])
    return {
        "arm": arm,
        "procs": procs,
        "lines_per_proc": lines,
        "expect": total,
        "lines": count_lines(out),
        "bad": len(_journal().scan_bad_lines(out)),
        "rc": rcs,
        "stderr": errs,
        "path": str(out),
    }


def judge(arms: dict[str, dict]) -> dict:
    """纯函数：按 new/old 两臂的实测数字出判定与退出码。"""
    verdict, rc, notes = "ok", 0, []
    new = arms.get("new")
    old = arms.get("old")
    if new is not None:
        if new["lines"] != new["expect"] or new["bad"] != 0 or any(r != 0 for r in new["rc"]):
            verdict, rc = "new-arm-regression", 2
            notes.append(
                f"新臂异常：expect {new['expect']} 行，实落 {new['lines']} 行、{new['bad']} 坏行，"
                f"子进程 rc={new['rc']}——生产写法回归，先查跨进程锁与单次 os.write"
            )
        else:
            notes.append(f"新臂 OK：{new['lines']}/{new['expect']} 行、{new['bad']} 坏行")
    if old is not None:
        lost = old["expect"] - old["lines"]
        if old["lines"] >= old["expect"] and old["bad"] == 0:
            if rc == 0:
                verdict, rc = "control-arm-clean", 3
            notes.append("旧臂一行没丢：这组参数拉不开差距，旧臂数字不可引用（加大 --procs/--lines 重跑）")
        else:
            notes.append(f"旧臂复现：丢 {lost} 行、{old['bad']} 坏行（对照组有效）")
    return {"verdict": verdict, "rc": rc, "notes": notes, "arms": arms}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ops/journal.py 并发追加压测（新旧两臂对照）")
    ap.add_argument("--procs", type=int, default=DEFAULT_PROCS, help=f"并发进程数（默认 {DEFAULT_PROCS}）")
    ap.add_argument("--lines", type=int, default=DEFAULT_LINES, help=f"每进程行数（默认 {DEFAULT_LINES}）")
    ap.add_argument("--arm", choices=("new", "old", "both"), default="both", help="跑哪只臂（默认 both）")
    ap.add_argument("--workdir", type=Path, default=None, help="输出目录（默认系统临时目录下新建）")
    ap.add_argument("--json", action="store_true", help="只打印机器可读摘要")
    args = ap.parse_args(argv)

    total = planned_lines(args.procs, args.lines)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="journal_stress_"))
    arms = ("new", "old") if args.arm == "both" else (args.arm,)
    results = {arm: run_arm(arm, args.procs, args.lines, workdir) for arm in arms}
    verdict = judge(results)

    if args.json:
        print(json.dumps({"expect": total, "workdir": str(workdir), **verdict}, ensure_ascii=False, indent=1))
    else:
        print(f"压测：{args.procs} 进程 × {args.lines} 行 = {total} 行，目录 {workdir}")
        for arm, r in results.items():
            print(f"  {arm:3s}: {r['lines']:5d}/{r['expect']} 行  bad={r['bad']:3d}  rc={r['rc']}")
        for note in verdict["notes"]:
            print(f"  - {note}")
        print(f"判定 {verdict['verdict']}（rc={verdict['rc']}）")
    return verdict["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
