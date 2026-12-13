#!/usr/bin/env python3
"""scripts/worklog_backfill.py — 给「已收口但只有 open 段」的账补 checkpoint（q-813）。

## 为什么要有它

`ops/worklog.py` 只有真正写过 checkpoint 才算「能接手」：派工器自动 `open` 的账在
`data/worklog/` 里看着有文件，下一棒读 capsule 时却只有目标、没有「上一棒做到哪、
下一步做什么」。手抄一条 checkpoint 很容易写成编造，所以这里把证据来源钉死：

1. 任务必须在 `ops/queue.json` 里 `status=done` 且有 `note`（收口证据）；
2. `note` 里必须能找到一个**提交**（`git cat-file -t` == commit），且该提交的
   subject 含任务号。多个候选时按 subject 抽：抽不出唯一一条就 rc=1 拒绝，不猜；
3. 已写过 checkpoint 的账一律不动（幂等，防重复补、防覆盖更细的账）；
4. 只写 `data/worklog/<task>.json/.md`；`queue.json` 只读——本脚本不 import `ops.queue`，
   任何队列状态都不改。

## 用法

    python scripts/worklog_backfill.py --task q-146 --next "<下一棒第一步>" \
        [--next "..."] [--file a.py] [--test "cmd|rc|tail"] [--dry-run] \
        [--queue ops/queue.json] [--worklog-dir data/worklog] [--repo .]

## 退出码

0 = 已写 / SKIP（已是 covered）；1 = 证据不足（无 note、找不到唯一提交、歧义）；
2 = 参数问题 / queue.json 读不动 / 任务不存在或不是 done。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = REPO_ROOT / "ops" / "queue.json"
WORKLOG_DIR = REPO_ROOT / "data" / "worklog"

sys.path.insert(0, str(REPO_ROOT / "ops"))
import worklog  # noqa: E402 — 复用同一套写盘/渲染，避免两套 schema

SHA_RE = re.compile(r"(?i)\b([0-9a-f]{7,40})\b")


def git(repo: Path, *args: str) -> tuple[int, str]:
    """只读 git；返回 (rc, stdout.strip())。"""
    try:
        proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                              text=True, errors="replace", timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - 环境异常
        return 1, f"git 不可用：{exc}"
    return proc.returncode, (proc.stdout or "").strip()


def load_queue(path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("queue.json 缺 items 列表")
    return [row for row in items if isinstance(row, dict)]


def commit_candidates(note: str, repo: Path) -> list[dict[str, str]]:
    """note 里所有「确实指向一个提交」的 sha（tree/blob 之类不进候选）。"""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for match in SHA_RE.finditer(note or ""):
        sha = match.group(1).lower()
        if sha in seen:
            continue
        seen.add(sha)
        rc, kind = git(repo, "cat-file", "-t", sha)
        if rc != 0 or kind != "commit":
            continue
        rc, subject = git(repo, "log", "-1", "--format=%s", sha)
        rc2, message = git(repo, "log", "-1", "--format=%B", sha)
        out.append({"sha": sha,
                    "subject": subject if rc == 0 else "",
                    "message": message if rc2 == 0 else (subject if rc == 0 else "")})
    return out


def pick_commit(candidates: list[dict[str, str]], task: str) -> tuple[dict[str, str] | None, str]:
    """挑唯一提交：先按提交信息（含正文）里的任务号，再退「note 只指向一个提交」。

    2026-12-08 实测 q-670 的提交 8e16441 subject/正文都没写任务号，但 note 只点了这一个提交，
    这种情况下拒绝补账等于把「证据明确」误判成「证据不足」，所以允许唯一候选直接认。
    """
    if not candidates:
        return None, "（note 里没有指向任何提交的 sha）"
    hits = [c for c in candidates
            if task.lower() in (c.get("message") or c.get("subject") or "").lower()]
    if len(hits) == 1:
        return hits[0], ""
    if len(hits) > 1:
        listed = "；".join(f"{c['sha']} {c['subject'][:50]}" for c in hits[:5])
        return None, f"提交信息含 {task} 的不止一个，需人工指定：{listed}"
    if len(candidates) == 1:
        return candidates[0], "unique_candidate"
    listed = "；".join(f"{c['sha']} {c['subject'][:50]}" for c in candidates[:5])
    return None, f"note 里有多个提交但都不含任务号 {task}，需人工指定：{listed}"


def already_covered(data: dict[str, Any]) -> bool:
    """与 scripts/worklog_coverage.py 同一判据：state.last_checkpoint_at 或任一段带 phase。"""
    state = data.get("state") or {}
    if str(state.get("last_checkpoint_at") or "").strip():
        return True
    return any(str(seg.get("phase") or "").strip()
               for seg in (data.get("segments") or []) if isinstance(seg, dict))


def build_did(task: str, item: dict[str, Any], commit: dict[str, str]) -> str:
    note = str(item.get("note") or "").strip()
    head = (f"回填（事后补账，非当棒实做；证据=ops/queue.json note + 提交 "
            f"{commit['sha']} {commit['subject'][:80]}）：")
    return (head + note)[:800]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="给只有 open 段的账补 checkpoint（证据只取队列 note + 提交）")
    ap.add_argument("--task", required=True, help="队列任务号，如 q-146")
    ap.add_argument("--next", dest="next_actions", action="append", default=[],
                    help="下一棒可执行的动作，可重复；至少一条")
    ap.add_argument("--file", action="append", default=[], help="合并进账的涉及文件，可重复")
    ap.add_argument("--test", action="append", default=[], help="测试证据 cmd|rc|tail，可重复")
    ap.add_argument("--phase", default="handoff", help="checkpoint 阶段（默认 handoff）")
    ap.add_argument("--queue", default=str(QUEUE_PATH))
    ap.add_argument("--worklog-dir", default=os.environ.get("ASTOCK_WORKLOG_DIR") or str(WORKLOG_DIR))
    ap.add_argument("--repo", default=str(REPO_ROOT))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    acts = [str(x).strip() for x in args.next_actions if str(x).strip()]
    if not acts:
        print("BACKFILL_INVALID 缺 --next（下一棒第一步做什么，不能留空）", file=sys.stderr)
        return 2

    try:
        items = load_queue(Path(args.queue))
    except (OSError, ValueError) as exc:
        print(f"BACKFILL_QUEUE_UNREADABLE {exc}", file=sys.stderr)
        return 2
    item = next((row for row in items if str(row.get("id") or "") == args.task), None)
    if item is None:
        print(f"BACKFILL_NOT_IN_QUEUE {args.task}", file=sys.stderr)
        return 2
    status = str(item.get("status") or "")
    if status != "done":
        print(f"BACKFILL_NOT_DONE {args.task} status={status or '空'}（只给已收口的任务补账）",
              file=sys.stderr)
        return 2
    note = str(item.get("note") or "").strip()
    if not note:
        print(f"BACKFILL_NO_NOTE {args.task}（没有收口 note 就没有可引用的证据）", file=sys.stderr)
        return 1

    worklog.DIR = Path(args.worklog_dir)
    existing = worklog.load(args.task)
    if already_covered(existing):
        print(f"SKIP_ALREADY_COVERED {args.task}（已有 checkpoint，未动账）")
        return 0

    repo = Path(args.repo)
    candidates = commit_candidates(note, repo)
    commit, reason = pick_commit(candidates, args.task)
    if commit is None:
        print(f"BACKFILL_NO_COMMIT {args.task}：{reason}", file=sys.stderr)
        return 1
    files = [str(f) for f in (args.file or item.get("files") or []) if str(f).strip()]
    did = build_did(args.task, item, commit)
    note_text = (f"backfill：事后补账（非当棒实做）；queue status=done "
                 f"closed_at={item.get('closed_at') or '—'}；提交 {commit['sha']}")
    if args.dry_run:
        print(f"DRY_RUN {args.task} commit={commit['sha']} did={did[:120]}… next={acts[0][:80]}")
        return 0

    data = worklog.checkpoint(
        args.task, phase=args.phase, did=did, next_actions=acts, files=files,
        tests=worklog.parse_tests(args.test), note=note_text,
        platform="backfill", rc=0, actor=os.environ.get("ASTOCK_ACTOR", ""),
        status="done",
    )
    state = data.get("state") or {}
    print(f"BACKFILLED {args.task} commit={commit['sha']} status={state.get('status')} "
          f"phase={state.get('phase')} segments={len(data.get('segments') or [])} "
          f"next_actions={len(state.get('next_actions') or [])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
