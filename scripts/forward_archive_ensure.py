#!/usr/bin/env python
"""scripts/forward_archive_ensure.py — 当日 selection 归档「在位或生成」兜底（q-395）。

问题（q-395 原话）：22:30 前瞻落盘前必须先有当天 selection.json，否则首条 A 级记录
必被 ``archive_not_found`` 拦下，并被 ``(trade_date, model_fingerprint)`` 幂等键钉死。
2026-12-07 实测：17:30 的 AShare-DailyPipeline 计划任务上次 12-04 就返回 1，
今天 16:20 selections 最新仍是 12-04 —— 也就是说「谁在什么时刻生成当日归档」一直没人排班。

本器只做两件事，边界写死：

1. **核对**：直接复用 q-573 只读核对器的口径
   （``scripts/forward_archive_presence_gate.check``：按目录名倒序取最新**生产**归档，
   核 ``signal_date`` / ``point_in_time_complete`` / ``consensus>=1``）；
2. **兜底生成**：只有「缺 / 不合格」**且**显式给了 ``--generate`` 时，才跑一次
   ``cmd /c daily_pipeline.bat``（与 q-566/q-567/q-573 打印的补救命令同一入口），
   跑完再核一遍。**已有当日生产归档就跳过**——不重跑管线、不重复花 AI 审核的钱、
   不重推钉钉。

为什么不是「无条件先跑管线」：daily_pipeline 会做数据增量更新 + AI 复核（DeepSeek 计费）
+ 钉钉推送，22:30 每次都跑等于把漂移和花费翻倍；只有当日的生产归档真的缺了才值得付。

退出码：
  0 PRESENT / GENERATED  当日生产归档在位且字段齐全（forward 能落出首条 A 级记录）
  1 BAD                  当日目录有，但最新生产归档字段不合格（forward 会写出不合格记录）
  2 MISSING / STILL_MISSING  会 archive_not_found
  3 GENERATE_FAILED      生成命令非 0 / 超时，且复核仍不过
  4 CANNOT_COMPUTE       日历不可用 / selections 根目录取不到，判不了

用法：
    python scripts/forward_archive_ensure.py                    # 只核对，不生成
    python scripts/forward_archive_ensure.py --generate         # 缺了才生成
    python scripts/forward_archive_ensure.py --as-of 2026-12-07 --json
    python scripts/forward_archive_ensure.py --generate --generate-cmd "cmd /c daily_pipeline.bat"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

#: 默认生成入口：与 forward_archive_prep / presence_gate 打印的补救命令同一个。
DEFAULT_GENERATE_CMD = "cmd /c daily_pipeline.bat"
#: 兜底生成的上限。scheduled task 的“超过 20 分钟停止”是硬顶，这里留出落盘/校验的时间。
DEFAULT_TIMEOUT = 600.0

try:  # 只读核对口径唯一来源：q-573
    from scripts.forward_archive_presence_gate import (  # type: ignore
        check as presence_check,
        expected_trading_day,
        parse_as_of,
    )
except ImportError:  # 脚本形态（python scripts/xxx.py）下 sys.path[0] 是 scripts/，退回按路径加载
    _SCRIPT_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    from forward_archive_presence_gate import (  # type: ignore
        check as presence_check,
        expected_trading_day,
        parse_as_of,
    )


def run_generate(cmd: str, cwd: Path, timeout: float) -> dict[str, Any]:
    """跑一次生成命令；超时不抛，统一折成 dict（便于单测注入假 runner）。

    走 shell 而不是 ``shlex.split``：命令里全是 Windows 反斜杠路径
    （``.venv\\Scripts\\python.exe``），posix 分词会把 ``\\`` 吃掉；这里只把整条
    命令行交给 COMSPEC，与 ``forward_ledger_daily_run.bat`` 里的写法同一语义。
    """
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=True,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return {
            "cmd": cmd,
            "rc": proc.returncode,
            "timeout": False,
            "error": "",
            "seconds": round(time.monotonic() - started, 1),
            "output_tail": out[-600:].strip(),
        }
    except subprocess.TimeoutExpired as exc:
        out = ""
        for chunk in (exc.stdout, exc.stderr):
            if chunk:
                out += chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace")
        return {
            "cmd": cmd,
            "rc": None,
            "timeout": True,
            "error": f"timeout>{timeout:g}s",
            "seconds": round(time.monotonic() - started, 1),
            "output_tail": out[-600:].strip(),
        }
    except Exception as exc:  # noqa: BLE001 — 生成入口起不来也必须留痕，不许静默
        return {
            "cmd": cmd,
            "rc": None,
            "timeout": False,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.monotonic() - started, 1),
            "output_tail": "",
        }


def ensure(
    selections: Path,
    expected: date,
    *,
    generate: bool,
    generate_cmd: str = DEFAULT_GENERATE_CMD,
    cwd: Path = ROOT,
    timeout: float = DEFAULT_TIMEOUT,
    runner: Callable[[str, Path, float], dict[str, Any]] = run_generate,
) -> dict[str, Any]:
    """核对 →（必要时）生成 → 复核。纯编排，判定全部委托 presence_check。"""
    before = presence_check(selections, expected)
    result: dict[str, Any] = {
        "expected": expected.isoformat(),
        "state": "PRESENT" if before["rc"] == 0 else ("BAD" if before["rc"] == 1 else "MISSING"),
        "rc": int(before["rc"]),
        "generated": False,
        "generate_cmd": generate_cmd,
        "before": _summary(before),
        "after": None,
        "notes": list(before.get("notes") or []),
        "remediation": [] if before["rc"] == 0 else [generate_cmd],
    }
    if before["rc"] == 0:
        return result
    if not generate:
        result["notes"].append("未带 --generate：只核对不生成（缺就保持缺失，交给 22:30 链里的兜底段）")
        return result

    gen = runner(generate_cmd, cwd, timeout)
    result["generated"] = True
    result["gen"] = gen
    after = presence_check(selections, expected)
    result["after"] = _summary(after)

    ok_gen = gen.get("rc") == 0 and not gen.get("timeout")
    if after["rc"] == 0:
        result["state"] = "GENERATED"
        result["rc"] = 0
        result["notes"].append(
            f"生成命令 rc={gen.get('rc')} 用时 {gen.get('seconds')}s，复核通过"
        )
        return result

    result["state"] = "STILL_MISSING" if ok_gen else "GENERATE_FAILED"
    result["rc"] = 3 if not ok_gen else int(after["rc"])
    reason = "超时" if gen.get("timeout") else f"rc={gen.get('rc')}"
    if gen.get("error") and not gen.get("timeout"):
        reason = gen["error"]
    result["notes"].append(f"生成命令 {reason}，复核仍判 {after['status']}（forward 会 archive_not_found / 写不合格记录）")
    return result


def _summary(chk: dict[str, Any]) -> dict[str, Any]:
    """presence_check 结果里 forward 真正关心的几个键，别把整份 rows 塞进日志。"""
    return {
        "status": chk.get("status"),
        "rc": chk.get("rc"),
        "named": chk.get("named"),
        "production": chk.get("production"),
        "chosen": chk.get("chosen"),
        "fields": chk.get("chosen_fields"),
        "notes": list(chk.get("notes") or []),
    }


def render(result: dict[str, Any], verbose: bool = False) -> str:
    state = result["state"]
    head = {
        "PRESENT": f"PRESENT {result['expected']}",
        "GENERATED": f"GENERATED {result['expected']}",
        "BAD": f"BAD {result['expected']} 字段不合格｜forward 会照抄坏字段",
        "MISSING": f"MISSING {result['expected']} 会 archive_not_found",
        "STILL_MISSING": f"STILL_MISSING {result['expected']} 生成后仍会 archive_not_found",
        "GENERATE_FAILED": f"GENERATE_FAILED {result['expected']} 生成命令失败，forward 会 archive_not_found",
    }.get(state, state)
    summary = result["after"] or result["before"]
    fields = summary.get("fields") or {}
    if summary.get("chosen"):
        head += (
            f" ← {summary['chosen']}（signal_date={fields.get('signal_date')}"
            f"｜pit={fields.get('point_in_time_complete')}"
            f"｜consensus={fields.get('consensus_count')}）"
        )
    gen = result.get("gen")
    if gen:
        head += f"｜生成 rc={gen.get('rc')} {gen.get('seconds')}s"
    lines = [head]
    if verbose:
        for note in result["notes"]:
            lines.append(f"注意：{note}")
        for cmd in result["remediation"]:
            lines.append(f"补救：{cmd}")
        if gen and gen.get("output_tail"):
            lines.append("生成输出（末 600 字符）：")
            lines.append(gen["output_tail"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="当日 selection 归档在位核对 + 兜底生成（q-395）")
    ap.add_argument("--as-of", default=None, help="日期或时间戳，默认今天；期望交易日=不晚于它的最近交易日")
    ap.add_argument("--data-dir", default=None, help="数据根目录，默认 data；归档目录取 <data-dir>/reports/selections")
    ap.add_argument("--selections-dir", default=None, help="归档根目录，显式给了就覆盖 --data-dir 推导")
    ap.add_argument("--generate", action="store_true", help="缺/不合格时才跑一次生成命令")
    ap.add_argument("--generate-cmd", default=DEFAULT_GENERATE_CMD, help=f"生成命令（默认 {DEFAULT_GENERATE_CMD}）")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"生成命令超时秒数（默认 {DEFAULT_TIMEOUT:g}）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--verbose", action="store_true", help="展开注意/补救/生成输出")
    args = ap.parse_args(argv)

    as_of = parse_as_of(args.as_of)
    if as_of is None:
        print(f"CANNOT_COMPUTE --as-of 无法解析：{args.as_of!r}")
        return 4
    try:
        expected = expected_trading_day(as_of)
    except Exception as exc:  # noqa: BLE001 — 日历没覆盖就不能假装算得出
        print(f"CANNOT_COMPUTE 期望交易日：{type(exc).__name__}: {exc}")
        return 4

    if args.selections_dir:
        selections = Path(args.selections_dir)
    else:
        data_dir = Path(args.data_dir) if args.data_dir else ROOT / "data"
        selections = data_dir / "reports" / "selections"
    result = ensure(
        selections,
        expected,
        generate=args.generate,
        generate_cmd=args.generate_cmd,
        timeout=max(1.0, args.timeout),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result, verbose=args.verbose))
    return int(result["rc"])


if __name__ == "__main__":
    sys.exit(main())
