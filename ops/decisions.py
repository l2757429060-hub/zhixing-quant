"""decisions_log 的只追加写入口（q-176）。

`reports/decisions_log.md` 是自主决策的唯一人读台账，`AUTONOMY.md` §1.4 要求
「只追加，不改旧行」。但今晚并发 8 路 tick 时暴露了两个真实问题：

1. **时间戳靠手写**：两路各自凭上下文里的时间写字，出现 02:10/02:12 的条目
   早于真实系统时钟（01:57），顺序自证失效；
2. **并发追加会粘行**：上一路写完时文件末行没有换行，下一路直接拼上去，
   两行变成一行。

所以把「追加」收成一个工具：时间戳取**系统时钟**（`--at` 只用于转录旧事件，
且晚于系统时钟 2 分钟直接拒写），落盘用文件锁串行化，写前补末行换行，
写只用 `ab` 模式——任何情况下都不读回、不重写已有内容。

用法::

    python ops/decisions.py append --decision "改了什么" \
        --evidence "依据/数字" --impact "影响范围" --rollback "回滚方式"
    python ops/decisions.py append --decision "..." --at 2026-12-06T23:10+08:00 --note-transcribed
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = PROJECT_ROOT / "reports" / "decisions_log.md"
SEP = "｜"
FUTURE_TOL = timedelta(minutes=2)
LOCK_TIMEOUT = 60.0   # 等锁上限：真实持锁最长不足 1 秒（8 路实测），60s 是保守余量
LOCK_STALE = 60.0     # 锁文件比这更老视为僵尸锁


# ── 时钟 ────────────────────────────────────────────────────────────────────


def now_local() -> datetime:
    """系统本地时钟（带时区）；工具里所有默认时间都从这里取。"""
    return datetime.now().astimezone()


def parse_when(text: str, tz: timezone | None = None) -> datetime:
    """解析 ISO 时间；无时区的按本地时区理解（不是 UTC，避免差 8 小时）。"""
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz or datetime.now().astimezone().tzinfo)
    return dt


def _stamp(dt: datetime) -> str:
    return dt.replace(second=0, microsecond=0).isoformat(timespec="minutes")


def is_future(stamp: datetime, now: datetime, tol: timedelta = FUTURE_TOL) -> bool:
    return stamp > now + tol


# ── 文件锁（跨进程） ────────────────────────────────────────────────────────


def acquire_lock(lock_path: Path, timeout: float = LOCK_TIMEOUT,
                 stale: float = LOCK_STALE) -> bool:
    """O_EXCL 起锁文件；僵尸锁按 mtime 回收。超时返回 False，不抛异常。"""
    deadline = time.monotonic() + float(timeout)
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()}\n{time.time():.3f}\n".encode())
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > stale:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)


def release_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


# ── 追加 ────────────────────────────────────────────────────────────────────


def build_line(decision: str, evidence: str = "", impact: str = "",
               rollback: str = "", stamp: datetime | None = None) -> str:
    """按 §1.4 的五段式拼一行；空段不占位，避免出现「｜｜」。"""
    if not decision or not decision.strip():
        raise ValueError("决策内容不能为空")
    parts = [decision.strip()]
    for seg in (evidence, impact, rollback):
        if seg and seg.strip():
            parts.append(seg.strip())
    return f"{_stamp(stamp or now_local())}{SEP}{SEP.join(parts)}"


def append(decision: str, evidence: str = "", impact: str = "", rollback: str = "",
           *, at: str | datetime | None = None, transcribed: bool = False,
           path: Path | str = DEFAULT_PATH, now: datetime | None = None,
           timeout: float = LOCK_TIMEOUT) -> dict[str, Any]:
    """只追加一行到 decisions_log；返回结构化结果，不做退出/不抛业务异常。

    - ``at`` 给定时是转录旧事件：晚于系统时钟 2 分钟直接拒写，并在行尾标「转录」；
    - 写前若现有文件末行缺换行，先补一个换行再写——旧行内容一个字都不改；
    - 全程 ``ab`` 追加，不读回全文重写。
    """
    target = Path(path)
    clock = now or now_local()
    if isinstance(at, str):
        at = parse_when(at)
    stamp = at or clock
    if is_future(stamp, clock):
        return {"ok": False, "reason": f"时间戳 {_stamp(stamp)} 晚于系统时钟 {_stamp(clock)} 超过 "
                                      f"{int(FUTURE_TOL.total_seconds() // 60)} 分钟：时间戳取系统时钟，"
                                      "或确认是本机时钟漂移后人工处理",
                "path": str(target)}
    line = build_line(decision, evidence, impact, rollback, stamp=stamp)
    if transcribed and at is not None:
        line += "（转录）"

    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(target.name + ".lock")
    if not acquire_lock(lock_path, timeout=timeout):
        return {"ok": False, "reason": f"等锁超时（{timeout:.0f}s）：{lock_path}", "path": str(target)}
    try:
        prefix = ""
        if target.exists() and target.stat().st_size > 0:
            with target.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    prefix = "\n"
        with target.open("ab") as fh:
            fh.write((prefix + line + "\n").encode("utf-8"))
    finally:
        release_lock(lock_path)
    return {"ok": True, "path": str(target), "line": line}


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="decisions_log 只追加写入口")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("append", help="追加一条决策留痕")
    p.add_argument("--decision", required=True, help="决策/改动本身")
    p.add_argument("--evidence", default="", help="依据（可复现的数字或报告路径）")
    p.add_argument("--impact", default="", help="影响范围")
    p.add_argument("--rollback", default="", help="回滚方式")
    p.add_argument("--at", default=None, help="转录旧事件的时间（ISO）；默认系统时钟")
    p.add_argument("--transcribed", action="store_true", help="标注为转录（配合 --at）")
    p.add_argument("--path", default=str(DEFAULT_PATH))
    p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        stamp = parse_when(args.at) if args.at else now_local()
        if is_future(stamp, now_local()):
            print(f"REFUSE：时间戳 {_stamp(stamp)} 晚于系统时钟超过 "
                  f"{int(FUTURE_TOL.total_seconds() // 60)} 分钟", flush=True)
            return 1
        print(build_line(args.decision, args.evidence, args.impact, args.rollback, stamp=stamp))
        return 0
    result = append(args.decision, args.evidence, args.impact, args.rollback,
                    at=args.at, transcribed=args.transcribed, path=args.path)
    if not result["ok"]:
        print(f"REFUSE：{result['reason']}", flush=True)
        return 1
    print(f"APPENDED {result['path']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
