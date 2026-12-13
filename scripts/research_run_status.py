"""q-387：看「正在跑的研究回测」跑到第几天——别再盲等、也别重复起一条。

背景（2026-12-07 实测）：全池 A/B 单臂约 100 分钟，脚本只在 run 结束后才 print，
中途 log 完全空白。结果同一个任务被 3 个进程并行跑（两臂各一条 + 一条 8 策略双臂），
谁也不知道跑到哪，交接只能写「还在跑」；有个 tick 直接在 60 分钟处重起一条，
白烧一个核。这个工具把内存里的循环下标读出来（py-spy dump --locals），
把「跑到第几天 / 还要多久 / 落地后该 merge 哪个文件」一行报清。

用法::

    python scripts/research_run_status.py --pid 12456 --total 1213
    python scripts/research_run_status.py --dump-file data/logs/spy.txt --ref-dump data/logs/q387_nav.json

解析失败（进程刚起、还没进 run 帧）返回 rc=2，不猜数字。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# py-spy 的行尾不一定有收尾引号（可执行路径带引号、参数裸写），故分两段取
_PROC = re.compile(r"^Process (\d+): \"([^\"]*)\"(.*)$")
_INT = re.compile(r"^\s*i: (\d+)\s*$")
_FLOAT = re.compile(r"^\s*started: ([0-9.]+)\s*$")
_EVAL = re.compile(r"^\s*eval_start: \"([0-9-]+)\"\s*$")
_DUMP = re.compile(r"--dump-nav (\S+)")


class ParseError(Exception):
    pass


def parse_dump(text: str) -> dict:
    """从 py-spy dump --locals 的文本里取 pid/命令行/i/起跑时刻/评估起点/落地路径。

    i 只在同时出现 trade_days 与 baseline 的 Locals 块里取（那是 BacktestEngine.run 帧），
    避免把别的帧里的同名变量当成进度。
    """
    pid = None
    cmd = ""
    i = None
    started = None
    eval_start = None
    in_run_frame = False
    for line in text.splitlines():
        m = _PROC.match(line)
        if m:
            pid, exe, rest = int(m.group(1)), m.group(2), m.group(3)
            cmd = f"{exe}{rest}"
            continue
        if "BacktestEngine.run (" in line:
            in_run_frame = True
            continue
        if in_run_frame and re.match(r"^    \S.*\(.*\.py:\d+\)\s*$", line):
            in_run_frame = False  # 走到下一帧头，run 帧结束
        if in_run_frame:
            mi = _INT.match(line)
            if mi and i is None:
                i = int(mi.group(1))
        mf = _FLOAT.match(line)
        if mf and started is None:
            started = float(mf.group(1))
        me = _EVAL.match(line)
        if me and eval_start is None:
            eval_start = me.group(1)
    if i is None:
        raise ParseError("没在 BacktestEngine.run 帧里找到 i（进程可能还没进 run，或不是这个脚本）")
    arm = None
    for a in ("cash", "nav"):
        if f"--grid {a}" in cmd:
            arm = a
    dump_path = None
    md = _DUMP.search(cmd)
    if md:
        dump_path = md.group(1)
    return {"pid": pid, "cmd": cmd, "i": i, "started": started,
            "eval_start": eval_start, "arm": arm, "dump_path": dump_path}


def total_from_ref(path: str) -> int | None:
    """从已完成的 dump json 里抄同一个窗口的交易日数（meta.days）。"""
    try:
        meta = json.loads(Path(path).read_text(encoding="utf-8")).get("meta") or {}
        days = meta.get("days")
        return int(days) if days else None
    except Exception:
        return None


def summarize(st: dict, total: int | None, now: float | None = None) -> dict:
    started = st.get("started")
    if now is None:
        # research_journal 存的是 time.monotonic()（约 1e4 量级），不是 epoch
        now = time.monotonic() if (started or 0) < 1e9 else time.time()
    i = st["i"]
    out = {"pid": st["pid"], "arm": st["arm"], "i": i, "total": total,
           "pct": None, "elapsed_s": None, "rate_dpm": None, "eta_min": None}
    if st.get("started"):
        out["elapsed_s"] = round(max(now - st["started"], 0.0), 1)
    if total:
        out["pct"] = round(min(i / total, 1.0) * 100, 1)
    if out["elapsed_s"] and i > 0:
        out["rate_dpm"] = round(i / (out["elapsed_s"] / 60), 2)
        if total and total > i and out["rate_dpm"] > 0:
            out["eta_min"] = round((total - i) / out["rate_dpm"], 1)
    return out


def render(sum_: dict, st: dict) -> str:
    arm = sum_["arm"] or "?"
    if sum_["total"]:
        prog = f"{sum_['i']}/{sum_['total']} ({sum_['pct']}%)"
    else:
        prog = f"{sum_['i']}/?（未给 --total）"
    eta = f"{sum_['eta_min']}min" if sum_["eta_min"] is not None else "?"
    rate = f"{sum_['rate_dpm']}d/min" if sum_["rate_dpm"] else "?"
    el = f"{sum_['elapsed_s']}s" if sum_["elapsed_s"] is not None else "?"
    return (f"pid={sum_['pid']} arm={arm} day={prog} elapsed={el} rate={rate} "
            f"eta={eta} dump={st.get('dump_path') or '-'}")


def spy_dump(pid: int, timeout: int = 30) -> str:
    exe = sys.executable
    py_spy = Path(exe).with_name("py-spy.exe" if sys.platform == "win32" else "py-spy")
    candidate = str(py_spy) if py_spy.exists() else "py-spy"
    r = subprocess.run([candidate, "dump", "--pid", str(pid), "--locals"],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise ParseError(f"py-spy 退出码 {r.returncode}: {(r.stderr or '').strip()[:200]}")
    return r.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="正在跑的研究回测进度/ETA")
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--dump-file", default="", help="已抓好的 py-spy dump 文本")
    ap.add_argument("--total", type=int, default=0, help="窗口内交易日总数")
    ap.add_argument("--ref-dump", default="", help="用已完成 dump json 的 meta.days 当总数")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if not args.pid and not args.dump_file:
        print("要么 --pid，要么 --dump-file", file=sys.stderr)
        return 2
    try:
        text = Path(args.dump_file).read_text(encoding="utf-8", errors="replace") \
            if args.dump_file else spy_dump(args.pid)
        st = parse_dump(text)
    except (ParseError, OSError, subprocess.TimeoutExpired) as e:
        print(f"读不到进度：{e}", file=sys.stderr)
        return 2

    total = args.total or (total_from_ref(args.ref_dump) if args.ref_dump else None)
    sum_ = summarize(st, total)
    if args.json:
        print(json.dumps({**st, **sum_}, ensure_ascii=False))
    else:
        print(render(sum_, st))
    return 0


if __name__ == "__main__":
    sys.exit(main())
