#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/forward_first_snapshot_runbook.py — 12-08 首条快照夜班 runbook（q-695）

夜班要回答的问题只有一句话：**12-08 那条 forward 快照到底开张了没有、账实一致吗**。
答案拆在三个只读校验器里，过去要人肉依次跑、再自己合 rc：

1. ``scripts/forward_ledger_opening_audit.py``  —— 该日有没有记录、是不是真实前瞻；
2. ``scripts/audit_forward_snapshot.py``       —— 覆盖门禁 + 独立重算逐位比对；
3. ``scripts/forward_snapshot_consistency.py`` —— 快照持仓 vs 归档 selection 对账。

本脚本把三条串成一次执行，并把退出码收敛成一个三值裁决：

    0 PASS        三器全部 PASS
    1 FAIL        至少一器 FAIL，且没有任何 NOT_READY
    3 NOT_READY   任一器无法给出结论（无记录/覆盖不足/缺器/超时/异常）

**优先级 NOT_READY > FAIL > PASS**：NOT_READY 表示证据链没闭合，既不能当 PASS，
也不该被同轮的 FAIL 顶掉——夜班必须显式看到「今天还判不了」。

缺器、超时、子进程异常一律落 NOT_READY 并把原因写进摘要，不向调用方抛栈。

只读守卫（q-710）：跑三器**之前/之后**各取一次台账与归档的 sha256——
``data/reports/forward_ledger/daily_snapshots.json`` 与
``data/reports/selections/<date>_*/selection.json``。字节有任何变化（含出现/消失）
即判 NOT_READY(3)，理由写明「只读守卫失败」，绝不让一次改过账的校验被判 PASS：
校验器一旦写盘，前后比对的前提就没了，结论不可信。

只读：三个子校验器本身只读；本脚本只按需写一份聚合 JSON（``--out``）。
用法::

    .venv\\Scripts\\python.exe scripts\\forward_first_snapshot_runbook.py --date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_first_snapshot_runbook.py --date 2026-12-08 --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]

PASS = "PASS"
FAIL = "FAIL"
NOT_READY = "NOT_READY"

#: 聚合优先级：数值越大越优先，NOT_READY 永远压住 FAIL / PASS。
_PRECEDENCE = {PASS: 0, FAIL: 1, NOT_READY: 2}
#: 对外退出码（沿用 audit_forward_snapshot.py 的 0/1/3 约定）。
RC_OF = {PASS: 0, FAIL: 1, NOT_READY: 3}

#: 只读守卫覆盖的两个真值源（q-710）：台账 + 当日归档 selection.json。
LEDGER_REL = "data/reports/forward_ledger/daily_snapshots.json"
SELECTIONS_REL = "data/reports/selections"
GUARD_NAME = "readonly_guard"


def guard_targets(date: str, root: Path = ROOT) -> list[Path]:
    """守卫要取指纹的文件：台账1份 + ``<date>_*/selection.json`` 当日全部归档。

    归档按日期前缀取整批（不止 consistency 器实际读的那一份）：夜班期间任何
    一份当日归档被改写，账实比对的前提都已被破坏。
    """
    root = Path(root)
    targets = [root / LEDGER_REL]
    selections = root / SELECTIONS_REL
    if selections.is_dir():
        targets.extend(sorted(selections.glob(f"{date}_*/selection.json")))
    return targets


def _fingerprint(path: Path, root: Path) -> dict[str, Any]:
    """单个文件的字节指纹；读不到记 sha256=None（缺文件不该让守卫崩掉）。"""
    path = Path(path)
    try:
        blob = path.read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError):
        digest: str | None = None
        size: int | None = None
    else:
        digest, size = hashlib.sha256(blob).hexdigest(), len(blob)
    try:
        rel = path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        rel = path.as_posix()
    return {"path": rel, "sha256": digest, "size": size}


def snapshot(paths: Sequence[Path], root: Path = ROOT) -> dict[str, dict[str, Any]]:
    """一次读前/读后的指纹表，键=仓库相对路径（纯 stdlib、不抛栈）。"""
    table: dict[str, dict[str, Any]] = {}
    for path in paths:
        fp = _fingerprint(path, root)
        table[fp["path"]] = fp
    return table


def compare_guards(before: dict[str, dict[str, Any]],
                   after: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """逐文件比 sha256/size；出现、消失、字节变化都算违规。"""
    changed: list[dict[str, Any]] = []
    for rel in sorted(set(before) | set(after)):
        was, now = before.get(rel), after.get(rel)
        was_sha = was["sha256"] if was else None
        now_sha = now["sha256"] if now else None
        if was_sha is None and now_sha is None:
            continue                      # 缺→缺：没有可得比对的字节，不算改动
        if was_sha is None:
            changed.append({"path": rel, "why": "APPEARED",
                            "before": None, "after": now_sha})
        elif now_sha is None:
            changed.append({"path": rel, "why": "DISAPPEARED",
                            "before": was_sha, "after": None})
        elif was_sha != now_sha or was["size"] != now["size"]:
            changed.append({"path": rel, "why": "BYTES_CHANGED",
                            "before": was_sha, "after": now_sha})
    present = sum(1 for fp in after.values() if fp["sha256"])
    if changed:
        summary = (f"台账/归档被改动：{len(changed)} 个文件"
                   f"（首个 {changed[0]['path']} {changed[0]['why']}）")
    else:
        summary = f"台账/归档 sha256 前后一致（{present} 个文件在场）"
    return {"status": PASS if not changed else NOT_READY,
            "checked": len(set(before) | set(after)),
            "present": present, "unchanged": not changed,
            "changed": changed, "files": after, "summary": summary}


@dataclass
class Step:
    """一个子校验器的调用定义。"""

    name: str
    script: str
    extra_args: list[str] = field(default_factory=list)
    #: 子进程 rc → 步状态。未列出的 rc 一律 NOT_READY（宁可判不了，不许猜 PASS）。
    rc_map: dict[int, str] = field(default_factory=dict)
    #: 从子进程 JSON 输出抽取一句摘要；拿不到就退回首行文本。
    summarizer: Callable[[dict[str, Any]], str] | None = None


def _sum_opening(payload: dict[str, Any]) -> str:
    return (f"{payload.get('verdict')}｜{payload.get('reason')}"
            f"｜该日 {payload.get('records_on_date')} 条"
            f"（真实前瞻 {payload.get('forward_on_date')}）")


def _sum_audit(payload: dict[str, Any]) -> str:
    coverage = payload.get("coverage") or {}
    ratio = coverage.get("ratio")
    cov = f"{coverage.get('with_bar')}/{coverage.get('total')}"
    if isinstance(ratio, (int, float)):
        cov += f"（{ratio:.2%}）"
    return (f"{payload.get('status')}"
            + (f"｜{payload.get('reason')}" if payload.get("reason") else "")
            + f"｜日线 {cov}")


def _sum_consistency(payload: dict[str, Any]) -> str:
    # FAIL_KINDS 的真源在 forward_snapshot_consistency.py，这里不复制一份，
    # 只如实转述该器自己的 passed 与 findings 种类。
    findings = payload.get("findings") or []
    kinds = ",".join(sorted({str(f.get("kind")) for f in findings if f.get("kind")})) or "无"
    return (f"{'PASS' if payload.get('passed') else 'FAIL'}"
            f"｜持仓 {payload.get('holdings')}/{payload.get('top_n')}"
            f"｜findings: {kinds}")


STEPS: tuple[Step, ...] = (
    Step("opening_audit", "scripts/forward_ledger_opening_audit.py",
         rc_map={0: PASS, 1: NOT_READY, 2: NOT_READY}, summarizer=_sum_opening),
    Step("audit_forward_snapshot", "scripts/audit_forward_snapshot.py",
         rc_map={0: PASS, 1: FAIL, 3: NOT_READY}, summarizer=_sum_audit),
    Step("snapshot_consistency", "scripts/forward_snapshot_consistency.py",
         rc_map={0: PASS, 1: FAIL, 2: NOT_READY}, summarizer=_sum_consistency),
)


def _first_line(text: str, limit: int = 160) -> str:
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line[:limit]
    return ""


def _summarize(payload: Any, step: Step, stdout: str) -> str:
    if isinstance(payload, dict) and step.summarizer:
        try:
            return step.summarizer(payload)
        except Exception:  # noqa: BLE001 — 摘要失败不该改判
            pass
    return _first_line(stdout) or "(无输出)"


def _default_runner(cmd: Sequence[str], timeout: float) -> tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd), cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def run_step(step: Step, *, python: str, date: str, top_n: int,
             timeout: float,
             runner: Callable[[Sequence[str], float], tuple[int, str, str]] | None = None) -> dict[str, Any]:
    """跑一个子校验器，任何异常都折成 NOT_READY，不向上抛。"""
    script_path = ROOT / step.script
    base = {"name": step.name, "script": step.script, "rc": None, "status": NOT_READY}
    if not script_path.is_file():
        base.update({"reason": "MISSING_SCRIPT", "summary": f"缺器：{step.script}"})
        return base

    cmd = [python, str(script_path), "--date", date, *step.extra_args]
    if step.name == "audit_forward_snapshot":
        cmd += ["--top-n", str(top_n)]
    cmd += ["--json"]
    run = runner or _default_runner
    try:
        rc, stdout, stderr = run(cmd, timeout)
    except subprocess.TimeoutExpired:
        base.update({"reason": f"TIMEOUT>{timeout:g}s", "summary": f"超时（{timeout:g}s）未返回"})
        return base
    except Exception as exc:  # noqa: BLE001 — 子进程起不来也按 NOT_READY
        base.update({"reason": f"EXCEPTION:{type(exc).__name__}",
                     "summary": f"异常：{type(exc).__name__}: {exc}"})
        return base

    payload: Any = None
    try:
        payload = json.loads(stdout)
    except (ValueError, TypeError):
        payload = None

    status = step.rc_map.get(rc, NOT_READY)
    base.update({"rc": rc, "status": status})
    base["summary"] = _summarize(payload, step, stdout)
    if payload is not None:
        base["detail"] = payload
    if status == NOT_READY:
        base["reason"] = f"RC={rc}" + (f"｜{_first_line(stderr)}" if stderr.strip() else "")
    elif stderr.strip():
        base["stderr_head"] = _first_line(stderr)
    return base


def aggregate(steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """三值收敛：取最高优先级；空列表视为 NOT_READY。"""
    if not steps:
        return {"status": NOT_READY, "reason": "NO_STEPS", "rc": RC_OF[NOT_READY]}
    worst = max(steps, key=lambda s: _PRECEDENCE.get(s.get("status"), 99))
    status = worst.get("status") if worst.get("status") in _PRECEDENCE else NOT_READY
    blockers = [s["name"] for s in steps if s.get("status") == NOT_READY]
    fails = [s["name"] for s in steps if s.get("status") == FAIL]
    if status == NOT_READY:
        reason = "无法给出结论：" + "、".join(blockers)
    elif status == FAIL:
        reason = "可归因失败：" + "、".join(fails)
    else:
        reason = "三器全部 PASS"
    return {"status": status, "reason": reason,
            "not_ready": blockers, "failed": fails, "rc": RC_OF[status]}


def render(result: dict[str, Any]) -> str:
    lines = [f"FORWARD FIRST-SNAPSHOT RUNBOOK {result['date']}：{result['status']}｜{result['reason']}"]
    for step in result["steps"]:
        lines.append(f"  [{step['status']}] {step['name']} rc={step['rc']}｜{step['summary']}")
    guard = result.get("readonly")
    if guard:
        lines.append(f"  [{guard['status']}] {GUARD_NAME}｜{guard['summary']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None,
         runner: Callable[[Sequence[str], float], tuple[int, str, str]] | None = None,
         guard_paths: Sequence[Path] | None = None,
         guard_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条 forward 快照夜班 runbook（三器串联，只读）")
    ap.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    ap.add_argument("--top-n", type=int, default=20, help="重算审计比对前 N 名（默认 20）")
    ap.add_argument("--timeout", type=float, default=300.0, help="每器超时秒数（默认 300）")
    ap.add_argument("--python", default=sys.executable, help="子进程解释器（默认当前解释器）")
    ap.add_argument("--json", action="store_true", help="输出聚合 JSON")
    ap.add_argument("--out", help="把聚合 JSON 另存到该路径")
    args = ap.parse_args(argv)

    targets = [Path(p) for p in guard_paths] if guard_paths is not None \
        else guard_targets(args.date)
    guard_root_path = Path(guard_root) if guard_root is not None else ROOT
    before = snapshot(targets, root=guard_root_path)
    steps = [run_step(s, python=args.python, date=args.date, top_n=args.top_n,
                      timeout=args.timeout, runner=runner) for s in STEPS]
    guard = compare_guards(before, snapshot(targets, root=guard_root_path))

    # 守卫是第四道闸：违规直接按 NOT_READY 计入聚合，绝不被三器的 PASS 盖住。
    verdict_steps = steps + [{"name": GUARD_NAME, "status": guard["status"],
                              "rc": None, "summary": guard["summary"]}]
    agg = aggregate(verdict_steps)
    if guard["status"] != PASS:
        agg["reason"] = f"只读守卫失败：{guard['summary']}"

    result = {"date": args.date, "top_n": args.top_n,
              "steps": steps, "readonly": guard, **agg}

    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(render(result))
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
