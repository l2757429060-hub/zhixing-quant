#!/usr/bin/env python3
"""ops/forward_first_snapshot_run.py — 首条真实前瞻快照落盘后的「三闸一条命令」（q-650 / b-534 准备件）

22:30 那条快照落盘之后，要按顺序过三道**各自独立**的闸：

  闸1 ``scripts/first_snapshot_gate.py``           这条到底算不算「首条真实前瞻」（三闸投影 + 名单自洽）
  闸2 ``scripts/check_forward_chain.py --record``  22:35 验收并把判定记进 ``ops/.forward_chain_state.json``
  闸3 ``scripts/selection_vs_snapshot_diff.py``    归档 selection.json ↔ 台账快照 逐位对账

手工连跑这三条有三个坑，所以才有这一件：

1. **日期串不起来**：三个脚本的默认日期口径各不相同（闸1=今天、闸2=最近已收盘交易日、闸3=今天），
   零点前后或非交易日跑，三条会对着三个不同的日子各判一次；
2. **前一条没过还接着跑**：闸1 FAIL 之后闸3 照样能出「PASS/DEGRADED」，那份对账会被当成落盘证据；
3. **没人能自证那晚跑没跑过**：手工三行命令不留统一输出。

所以本脚本**只做编排**：同一个 ``--date`` 串给三条、按序执行、任一非 0 立即停并原样返回该 rc、
把三条的 stdout 与 rc 一起落屏。判据一条都不复制——三闸口径、22:35 时点、逐位对账规则全部仍由原脚本给；
这里只在失败行里附一句各脚本自己文档化的状态字（仅显示用）。

**不设时点**：本脚本不判断「该不该现在跑」。22:30 落盘后由人/下一 tick 直接跑这一条；
22:30 之前想预演，用 ``--no-incident``，免得闸1 把还没到点的 PENDING 写进真事故账。

用法::

    .venv\\Scripts\\python.exe ops/forward_first_snapshot_run.py --dry-run        # 只打印将执行的三行
    .venv\\Scripts\\python.exe ops/forward_first_snapshot_run.py                  # 今天，真跑三闸
    .venv\\Scripts\\python.exe ops/forward_first_snapshot_run.py --date 2026-12-07
    .venv\\Scripts\\python.exe ops/forward_first_snapshot_run.py --no-incident    # 22:30 前预演

退出码：全过 0；任一闸非 0 立即停并返回该 rc（3=PENDING/NOT_READY、1=FAIL 都原样透出）；
命令或解释器缺失 2；单条超时 2。

``--evidence DIR``（可选，缺省不写任何文件）：每条闸的 stdout+stderr 写
``DIR/<step>.log``，三条的 rc 与时点写 ``DIR/summary.json``（任一非 0 时记
``stopped_at`` 为该步 key，未跑到的闸不出现在 steps 里也不落 log）。事后查「那晚
到底跑没跑、跑到哪」只看这个目录；最后一行输出仍只打 PASS/STOP，不掺路径。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_TIMEOUT = 300


@dataclass(frozen=True)
class Step:
    """一条闸：脚本 + 参数 + 退出码→状态字（只用于显示，判定仍归脚本自己）。"""

    key: str
    label: str
    script: str
    args: tuple[str, ...]
    labels: dict[int, str]


GATE_LABELS = {0: "PASS", 1: "FAIL", 2: "CANNOT_RUN", 3: "PENDING"}
RECORD_LABELS = {0: "PASS", 1: "FAIL", 2: "PENDING"}          # PENDING=未到 22:35，拒绝记账
DIFF_LABELS = {0: "PASS/DEGRADED", 1: "FAIL", 2: "ABORT", 3: "NOT_READY"}


def today_shanghai() -> str:
    """与闸1 的默认口径一致：上海时区的今天。"""
    from datetime import datetime
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    except Exception:  # noqa: BLE001 —— 没有 tzdata 就退回系统本地时间，不猜时区
        return datetime.now().astimezone().date().isoformat()


def steps_for(target: str, *, no_incident: bool = False) -> list[Step]:
    """三条闸的固定顺序（唯一编排知识；判据不在这里）。"""
    gate_args = ("--date", target) + (("--no-incident",) if no_incident else ())
    return [
        Step("gate", "闸1 首条快照三闸", "scripts/first_snapshot_gate.py", gate_args, GATE_LABELS),
        Step("record", "闸2 22:35 验收记账", "scripts/check_forward_chain.py",
             ("--date", target, "--record"), RECORD_LABELS),
        Step("diff", "闸3 名单逐位对账", "scripts/selection_vs_snapshot_diff.py",
             ("--date", target), DIFF_LABELS),
    ]


def python_exe(root: Path, override: str | None = None) -> Path:
    """优先仓库 venv：摊在这里的三条脚本要 import pandas，裸 python 起不来。"""
    if override:
        return Path(override)
    cand = root / ".venv" / ("bin/python" if os.name != "nt" else "Scripts/python.exe")
    return cand if cand.exists() else Path(sys.executable)


def command_for(py: Path, root: Path, step: Step) -> list[str]:
    return [str(py), str(root / step.script), *step.args]


def format_command(cmd: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in cmd)


def run_step(cmd: list[str], root: Path, timeout: int) -> tuple[int, str]:
    """跑一条命令，stdout+stderr 合成一段文本；超时/起不来都归 2，不抛。"""
    try:
        proc = subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        head = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return 2, (head + f"\n超时：单条闸超过 {timeout}s 未结束，已放弃（后续闸不跑）").strip()
    except OSError as exc:
        return 2, f"启动失败：{type(exc).__name__}: {exc}"
    return int(proc.returncode), ((proc.stdout or "") + (proc.stderr or "")).strip()


def _rc_summary(rcs: dict[str, int]) -> str:
    order = [key for key in ("gate", "record", "diff") if key in rcs]
    return "rc: " + " ".join(f"{key}={rcs[key]}" for key in order)


def _now_iso() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_summary(evidence: Path, payload: dict) -> None:
    """summary.json 先写 .tmp 再 replace：崩在中途也不会留半截 JSON。"""
    evidence.mkdir(parents=True, exist_ok=True)
    tmp = evidence / "summary.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(evidence / "summary.json")


def run(root: Path, py: Path, steps: list[Step], target: str, *, timeout: int = DEFAULT_TIMEOUT,
        evidence: Path | None = None) -> int:
    """顺序跑三条闸：全过打一行 PASS，任一非 0 立刻停并返回该 rc。

    evidence 给定时每步落一份 ``<key>.log``（stdout+stderr 原样）并在每次停/完时
    刷新 ``summary.json``，所以「跑了一半崩掉」也能从 summary 看出停在哪一步。
    """
    rcs: dict[str, int] = {}
    records: list[dict] = []
    started = _now_iso()

    def flush(stopped_at: str | None) -> None:
        if evidence is None:
            return
        write_summary(evidence, {
            "date": target, "started_at": started, "finished_at": _now_iso(),
            "verdict": "PASS" if stopped_at is None and len(records) == len(steps) else "STOP",
            "stopped_at": stopped_at, "steps": records,
        })

    flush(None)
    for index, step in enumerate(steps, 1):
        script_path = root / step.script
        if not script_path.is_file():
            records.append({"key": step.key, "script": step.script, "rc": 2,
                            "state": "命令缺失", "at": _now_iso()})
            flush(step.key)
            print(f"STOP 命令缺失：{step.script}（{index}/{len(steps)} {step.label}）；"
                  f"{_rc_summary(rcs) if rcs else '尚未开始'}")
            return 2
        cmd = command_for(py, root, step)
        print(f"=== {index}/{len(steps)} {step.label} ===")
        print(f"$ {format_command(cmd)}", flush=True)
        at = _now_iso()
        rc, text = run_step(cmd, root, timeout)
        if text:
            print(text)
        state = step.labels.get(rc, f"rc={rc}")
        rcs[step.key] = rc
        records.append({"key": step.key, "script": step.script, "args": list(step.args),
                        "rc": rc, "state": state, "at": at, "finished_at": _now_iso()})
        if evidence is not None:
            (evidence / f"{step.key}.log").write_text(text + ("\n" if text else ""),
                                                     encoding="utf-8")
            flush(step.key if rc != 0 else None)
        print(f"rc={rc}（{state}）", flush=True)
        if rc != 0:
            print(f"STOP 闸{index}/{len(steps)} 未过（{state}），后续闸不跑：{step.label}｜"
                  f"{_rc_summary(rcs)}")
            return rc
    print(f"PASS 三闸全过 date={target}｜{_rc_summary(rcs)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首个真实快照落盘后的三闸一条命令（只编排，不改台账）")
    ap.add_argument("--date", default=None, help="三条闸共用的目标交易日（YYYY-MM-DD；缺省=上海今天）")
    ap.add_argument("--dry-run", action="store_true", help="只打印将执行的三行命令，不执行")
    ap.add_argument("--no-incident", action="store_true",
                    help="只给闸1：不写 incidents（22:30 前预演用，避免把 PENDING 写进真事故账）")
    ap.add_argument("--python", default=None, help="解释器路径（缺省=仓库 .venv，其次当前解释器）")
    ap.add_argument("--root", default=None, help="仓库根（测试注入用；缺省=本文件上一级）")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单条闸超时秒数")
    ap.add_argument("--evidence", default=None,
                    help="把每条闸的 stdout+stderr 与 rc/时点落到该目录（缺省不写文件）")
    args = ap.parse_args(argv)

    target = args.date or today_shanghai()
    try:
        date.fromisoformat(target)
    except ValueError:
        print(f"CANNOT_RUN --date 必须是 YYYY-MM-DD：{target!r}")
        return 2
    root = Path(args.root).resolve() if args.root else ROOT
    py = python_exe(root, args.python)
    steps = steps_for(target, no_incident=args.no_incident)

    if args.dry_run:
        print(f"DRY-RUN date={target}｜cwd={root}｜python={py}")
        for index, step in enumerate(steps, 1):
            print(f"[{index}/{len(steps)}] {step.label}｜{format_command(command_for(py, root, step))}")
        print(f"DRY-RUN 未执行任何命令（{len(steps)} 条）")
        return 0

    if not py.exists():
        print(f"STOP 解释器缺失：{py}（闸一条都不会跑）")
        return 2
    evidence = Path(args.evidence).resolve() if args.evidence else None
    return run(root, py, steps, target, timeout=args.timeout, evidence=evidence)


if __name__ == "__main__":
    raise SystemExit(main())
