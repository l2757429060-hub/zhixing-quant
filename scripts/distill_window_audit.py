#!/usr/bin/env python3
"""scripts/distill_window_audit.py — 04:10 蒸馏窗口「会不会空转」的开窗前后核对（q-674）

背景（q-556 预演 + 2026-12-07 实测）：``manifest.done=2000/2000`` 时，04:10 的
``AStock-Distill-Window`` 仍会先起 35B 老师（~45s、8G 显存），再跑 ``distill_batch``；
其主循环 ``while done < target`` 一次都不成立 → ``added=0 / exit=0``，台账写一条
「跑成功但零产出」。q-674 处置：把满批归档（只 Move 不删），让下一个窗口在新目录里
从 0 起跑；本脚本负责把「归档前后」判成一个可复核的判决。

判决四态（只读，不启动老师、不跑蒸馏、不动计划任务）：

* ``IDLE_RISK``：批次满（done ≥ target）且目录还在原地 → 下一窗必 ``added=0``；
* ``CONTINUE``：批次未满 → 下一窗续跑，预计 ``added>0``；
* ``READY_PENDING_WINDOW``：旧批已归档、新目录尚未生成 → 下一窗会新建批次，预计
  ``added>0``（开窗前无法证实，只能等台账）；
* ``VERIFIED``：归档之后台账里已有 ``added>0`` 的整窗轮次 → 验收闭环。

计划任务只读：用 ``schtasks /query`` 拿 ``Task To Run`` 命令行，解析 ``-Target/-Task/-Until/
-BudgetSeconds``。**本脚本不启用、不修改、不删除任何计划任务**（AUTONOMY 红线）。

用法::

    python scripts/distill_window_audit.py
    python scripts/distill_window_audit.py --json
    python scripts/distill_window_audit.py --task-command "powershell ... -File distill_window.ps1"

退出码：0 可开窗/已证实｜2 IDLE_RISK（必须处置）｜1 读不到数据。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.distill_rotate_prep import count_unique_hashes, load_manifest  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CST = timezone(timedelta(hours=8))
BATCH_DIR = ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch"
ARCHIVE_ROOT = ROOT / "data" / "reports" / "qwen_tuning" / "archive"
LEDGER = ROOT / "data" / "logs" / "distill_window_runs.jsonl"
TASK_NAME = "AStock-Distill-Window"
DEFAULT_TARGET = 2000
ALL_TASKS = "factor_expr,announcement_extract,kb_qa,ai_review"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def batch_snapshot(batch_dir: Path) -> dict[str, Any]:
    manifest = load_manifest(batch_dir / "manifest.json")
    done_hashes = count_unique_hashes(batch_dir / "hashes.jsonl")
    done = done_hashes or int((manifest or {}).get("done") or 0)
    target = int((manifest or {}).get("target") or DEFAULT_TARGET)
    state = "FRESH" if (manifest is None and done_hashes == 0) else ("FULL" if done >= target else "OPEN")
    return {
        "dir": batch_dir.as_posix(),
        "exists": batch_dir.exists(),
        "state": state,
        "done": done,
        "done_source": "hashes" if done_hashes else ("manifest" if manifest else "none"),
        "target": target,
        "completed": (manifest or {}).get("completed"),
        "finished_at": (manifest or {}).get("finished_at"),
        "by_task": (manifest or {}).get("by_task"),
        "leader_ready": [p.name for p in batch_dir.iterdir() if p.is_file()] if batch_dir.exists() else [],
    }


def archive_history(archive_root: Path) -> list[dict[str, Any]]:
    if not archive_root.exists():
        return []
    items = []
    for child in sorted(archive_root.iterdir()):
        if not child.is_dir():
            continue
        manifest = load_manifest(child / "manifest.json")
        done = count_unique_hashes(child / "hashes.jsonl") or int((manifest or {}).get("done") or 0)
        # 移动目录会保留原创建时间，st_ctime 不等于「归档发生的时刻」，所以只作兜底；
        # 真正的轮换边界优先用归档批 manifest.finished_at（旧批收尾时刻，最可信）。
        born = datetime.fromtimestamp(child.stat().st_ctime, CST)
        items.append({
            "name": child.name,
            "done": done,
            "completed": (manifest or {}).get("completed"),
            "finished_at": (manifest or {}).get("finished_at"),
            "born": born.isoformat(),
            "files": sorted(p.name for p in child.iterdir() if p.is_file()),
        })
    return items


def rotation_boundary(archives: list[dict[str, Any]]) -> str | None:
    stamps = [a["finished_at"] or a["born"] for a in archives]
    return max(stamps) if stamps else None


def parse_task_command(command: str) -> dict[str, Any]:
    """从计划任务命令行里读参数；--File 指向的脚本必须仍是 distill_window.ps1。"""
    args = re.findall(r"-(\w+)\s+([^\s-][^\s]*)", command)
    params = {k.lower(): v for k, v in args}
    target = int(params.get("target") or DEFAULT_TARGET)
    task = params.get("task") or ALL_TASKS
    return {
        "command": command.strip(),
        "script_is_window": "distill_window.ps1" in command,
        "target": target,
        "task": task,
        "until": params.get("until") or "",
        "budget_s": int(params.get("budgetseconds") or 0),
    }


def query_scheduled_command(name: str = TASK_NAME) -> str | None:
    """只读查询计划任务命令行；查不到就返回 None（调用方必须显式说明，不猜默认）。"""
    try:
        out = subprocess.run(["schtasks", "/query", "/tn", name, "/v", "/fo", "LIST"],
                             capture_output=True, text=True, timeout=20, encoding="utf-8",
                             errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.stdout.splitlines():
        if re.match(r"(Task To Run|任务要运行)\s*:", line):
            return line.split(":", 1)[1].strip()
    return None


def last_window(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    return rows[-1] if rows else None


def assess(batch: dict[str, Any], archives: list[dict[str, Any]],
           ledger_rows: list[dict[str, Any]], scheduled: dict[str, Any] | None) -> dict[str, Any]:
    boundary = rotation_boundary(archives)
    # 新批的判据：归档后（ts 晚于旧批 finished_at）且 done_before=0、added>0 的整窗轮次。
    # 单看时间会说谎（目录移动保留原创建时间），单看 added>0 会把旧批历史算进来，
    # 两个条件同时卡住才成立。
    after = [r for r in ledger_rows
             if boundary and str(r.get("ts", "")) > boundary
             and r.get("done_before") == 0 and int(r.get("added") or 0) > 0]
    verdict = {
        "FULL": "IDLE_RISK",
        "OPEN": "CONTINUE",
        "FRESH": "VERIFIED" if after else "READY_PENDING_WINDOW",
    }[batch["state"]]
    expected_target = (scheduled or {}).get("target") or DEFAULT_TARGET
    expected_task = (scheduled or {}).get("task") or ALL_TASKS
    return {
        "verdict": verdict,
        "batch": batch,
        "archives": archives,
        "rotation_boundary": boundary,
        "verified_runs_after_rotation": after[-3:],
        "last_window": last_window(ledger_rows),
        "scheduled": scheduled,
        "next_window_expectation": {
            "state": "新批从 0 起跑" if batch["state"] == "FRESH" else (
                "续跑剩余" if batch["state"] == "OPEN" else "必空转（done 已达 target）"),
            "target": expected_target,
            "task": expected_task,
            "added_positive_expected": verdict in ("READY_PENDING_WINDOW", "CONTINUE"),
        },
        "read_only": True,
    }


def render_text(result: dict[str, Any]) -> str:
    b, s = result["batch"], result["scheduled"]
    lines = [f"# 蒸馏窗口开窗前核对｜{datetime.now(CST).strftime('%Y-%m-%dT%H:%M')}", "",
             f"## 判决：{result['verdict']}", ""]
    lines.append(f"- 批次目录：{b['dir']}（state={b['state']}，done={b['done']}/{b['target']}，口径 {b['done_source']}）")
    lines.append(f"- completed={b['completed']} finished_at={b['finished_at']}")
    lines.append(f"- 归档边界：{result['rotation_boundary'] or '无归档记录'}")
    for a in result["archives"][-3:]:
        lines.append(f"  - 归档 {a['name']}：done={a['done']} completed={a['completed']}"
                     f"（finished_at={a.get('finished_at') or a.get('born')}）")
    lw = result["last_window"] or {}
    lines.append(f"- 最近窗口：{lw.get('ts')} exit={lw.get('exit')} added={lw.get('added')}"
                 f"（{lw.get('done_before')}→{lw.get('done_after')}）")
    if result["verified_runs_after_rotation"]:
        lines.append(f"- 归档后已证实 added>0 的轮次 {len(result['verified_runs_after_rotation'])} 条")
    if s:
        lines.append(f"- 计划任务（只读）：target={s['target']} task={s['task']} until={s['until'] or '-'}"
                     f" budget={s['budget_s']}s script_is_window={s['script_is_window']}")
    else:
        lines.append("- 计划任务：读不到命令行（本脚本不改计划任务，也不猜默认参数）")
    nx = result["next_window_expectation"]
    lines.append(f"- 下一窗预期：{nx['state']}；target={nx['target']}；added>0 预期={nx['added_positive_expected']}")
    lines.append("")
    if result["verdict"] == "IDLE_RISK":
        lines.append("处置：先按 q-556 归档旧批（只 Move 不删），否则 04:10 必空转。")
    elif result["verdict"] == "READY_PENDING_WINDOW":
        lines.append("处置：已归档，等 04:10 窗口真跑；跑完再执行本脚本，应转 VERIFIED。")
    elif result["verdict"] == "VERIFIED":
        lines.append("处置：验收闭环（归档后台账已有 added>0）。")
    else:
        lines.append("处置：批次未满，04:10 照常续跑，不要归档。")
    lines.append("")
    lines.append("边界：只读；未启动老师、未跑蒸馏、未启用/修改/删除计划任务。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="04:10 蒸馏窗口开窗前后核对（只读）")
    ap.add_argument("--batch-dir", default=str(BATCH_DIR))
    ap.add_argument("--archive-root", default=str(ARCHIVE_ROOT))
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--task-command", default=None, help="直接给计划任务命令行，跳过 schtasks 查询")
    ap.add_argument("--json", action="store_true")
    ns = ap.parse_args(argv)

    command = ns.task_command if ns.task_command else query_scheduled_command()
    scheduled = parse_task_command(command) if command else None
    batch = batch_snapshot(Path(ns.batch_dir))
    archives = archive_history(Path(ns.archive_root))
    rows = read_jsonl(Path(ns.ledger))
    if batch["state"] == "FRESH" and not archives:
        print("FAIL 批次目录为空且没有任何归档：无法判断是归档过还是数据丢了", file=sys.stderr)
        return 1
    result = assess(batch, archives, rows, scheduled)
    if ns.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_text(result))
    return 2 if result["verdict"] == "IDLE_RISK" else 0


if __name__ == "__main__":
    raise SystemExit(main())
