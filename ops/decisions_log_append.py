#!/usr/bin/env python3
"""ops/decisions_log_append.py — `reports/decisions_log.md` 的单行原子追加器（q-860）

背景：2026-12-08 本 tick 实测，PowerShell ``Add-Content``/``Out-File`` 写中文会带上
BOM 或按控制台编码转码，直写会把 decisions_log 的中文行毁掉；手工 ``echo >>`` 还有
两个进程同时写时半行交错的风险。本模块只做一件事：

* 把**一行**文本以 UTF-8（无 BOM）追加到目标文件，结尾固定一个 ``\\n``；
* 追加前既有内容一个字节不改（不重写文件、不带 BOM、不做转义）；
* 两个进程同时各追加一行 → 结果恰好两行、每行完整，不交错；
* 中文/引号/反引号/``$`` 原样保留；空行与 2000 字长行同样处理。

做法：``O_APPEND`` 单次 ``os.write`` 写整行；另加同目录短锁（``<file>.append.lock``，
超 60 秒视为崩溃残留可回收）把两次追加串行化——Windows 上大行（2000 字）单次写
不保证不会与另一写者交错，加锁比「赌 OS 原子性」可靠。

用法::

    .venv\\Scripts\\python.exe ops/decisions_log_append.py --text "<一行中文>"
    .venv\\Scripts\\python.exe ops/decisions_log_append.py --text ""            # 追加空行
    .venv\\Scripts\\python.exe ops/decisions_log_append.py --text "<...>" --path reports/x.md

退出码：0 追加成功｜2 参数/IO/文本含换行（拒绝把一行拆成多行）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "reports" / "decisions_log.md"
LOCK_STALE_SEC = 60.0


class AppendError(Exception):
    """参数/IO/单行约束不满足——rc=2，不写半行。"""


@contextmanager
def _append_lock(path: Path, timeout: float) -> Iterator[None]:
    """同目录短锁：O_CREAT|O_EXCL；超时/崩溃残留（>60s）按可回收处理。"""
    lock = path.with_name(path.name + ".append.lock")
    deadline = time.time() + max(1.0, float(timeout))
    fd = -1
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_SEC:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.time() >= deadline:
                raise AppendError(f"等待追加锁超时（{lock}）：确认没有卡死的写者，或删掉该锁")
            time.sleep(0.02)
    try:
        yield
    finally:
        try:
            os.close(fd)
        finally:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass


def normalize_text(text: Any) -> str:
    """只接受单行：含 \\n/\\r 直接拒绝，别把一行拆成多行。"""
    value = "" if text is None else str(text)
    if "\n" in value or "\r" in value:
        raise AppendError("只接受单行文本：text 里不许含换行（要写多行请分多次调用）")
    return value


def append_line(path: str | Path = DEFAULT_PATH, text: Any = "", *,
                timeout: float = 20.0) -> dict[str, Any]:
    """把一行 UTF-8（无 BOM）追加到 ``path``，返回字节账。"""
    text = normalize_text(text)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _append_lock(target, timeout):
        before_size = target.stat().st_size if target.exists() else 0
        prefix = b""
        if before_size:
            last = target.read_bytes()[-1:]
            if last != b"\n":
                prefix = b"\n"      # 既有文件不以换行结尾：先补一个，避免两行粘在一起
        payload = prefix + text.encode("utf-8") + b"\n"
        # Windows 的 CRT open 默认文本模式，会把 \n 翻成 \r\n；O_BINARY 才能按字节原样写 LF。
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        fd = os.open(target, flags, 0o644)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        after_size = target.stat().st_size
    return {
        "path": str(target),
        "bytes_before": before_size,
        "bytes_written": len(payload),
        "bytes_after": after_size,
        "text": text,
        "prefix_newline": bool(prefix),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="decisions_log 单行原子追加（UTF-8/LF，不转义）")
    parser.add_argument("--text", required=True, help="要追加的一行；空串=追加空行")
    parser.add_argument("--path", default=str(DEFAULT_PATH))
    parser.add_argument("--timeout", type=float, default=20.0, help="等锁秒数")
    args = parser.parse_args(argv)
    try:
        result = append_line(args.path, args.text, timeout=args.timeout)
    except AppendError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"ERROR IO：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"APPENDED {result['path']} bytes_before={result['bytes_before']} "
          f"written={result['bytes_written']} after={result['bytes_after']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
