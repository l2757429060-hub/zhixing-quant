#!/usr/bin/env python
"""scripts/commit_scope_audit.py — 提交越界常设审计（只读，q-487）。

背景（2026-12-07 12:28 事故提交 85a8ac0）：q-460 的一次提交被隔离索引扫入了
别人暂存区的条目，外带删掉 `ops/queue.py` 119 行、整文件删掉
`scripts/claim_steal_audit.py`（230 行）与 `tests/test_queue.py`（105 行），
三条路同时白干。事后靠人工 `git show` 才定位。这个脚本把那次判断固定成尺子：

口径（只读 `git log` + `ops/queue.json`，不猜、不改任何提交）：
- 从提交标题（`%s`）里取全部 `q-xxx`，命中多条时取并集作为**本提交的声明范围**；
  标题里一个都没有的提交进 `untagged` 桶，只报不判（无法核对声明）。
- 声明范围 = `queue.json` 里该任务 `files` 的并集（支持目录前缀）；再叠加
  `--shared` 共享治理文件（`reports/decisions_log.md` 等任何人都会写的账本）。
- 越界文件按破坏性分两级（声明本身很粗，全部按精确匹配会把三分之一的正常提交
  都标红，尺子就废了）：
  * **RED（破坏性越界）**：越界且 (整文件删除 `D`) 或 (净删 ≥20 行且删多于增)。
    只看破坏性——声明本身很粗，把「碰了别人声明过的文件」也算红会让三分之一的正常
    提交都标红，尺子就废了；这类只进 YELLOW 并在原因里注明时间窗内哪条任务也声明过它。
  * **YELLOW（扩展但非破坏）**：其余越界（新增/净增/小幅修改），逐条列出但不改 rc。
- 同一任务的测试文件视为范围内：`ops/foo.py` 声明后 `tests/test_foo.py` 不越界（反之亦然）。
- 提交号不在 `queue.json`（历史已清）→ `unknown_task` 桶，只报不判。
- 退出码：0 = 无 RED；1 = 有 RED；2 = 参数/仓库错误。

用法::

    .venv\\Scripts\\python.exe scripts/commit_scope_audit.py
    .venv\\Scripts\\python.exe scripts/commit_scope_audit.py --limit 200 --json
    .venv\\Scripts\\python.exe scripts/commit_scope_audit.py --since 2026-12-07T12:00

只读：不写队列、不写 journal、不碰工作区与索引。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_TZ = timezone(timedelta(hours=8))
DEFAULT_QUEUE = ROOT / "ops" / "queue.json"
DEFAULT_SHARED = (
    "reports/decisions_log.md",
    "reports/incidents.md",
    "ops/queue.json",
    "ops/backlog.json",
    "data/logs/",
)
TASK_RE = re.compile(r"q-\d+")


@dataclass
class Change:
    status: str          # A / M / D / T ...
    path: str
    added: int
    deleted: int


@dataclass
class Commit:
    sha: str
    at: datetime
    subject: str
    changes: list[Change] = field(default_factory=list)


@dataclass
class TaskDecl:
    task_id: str
    files: list[str]
    status: str
    start: datetime | None
    end: datetime | None


def _dt(raw: str) -> datetime | None:
    """queue.json 的时间是本地 naive，git %aI 带 +08:00；统一成本地时区。"""
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        value = datetime.fromisoformat(s)
    except ValueError:
        return None
    return value.replace(tzinfo=LOCAL_TZ) if value.tzinfo is None else value.astimezone(LOCAL_TZ)


def load_declarations(queue_path: Path) -> dict[str, TaskDecl]:
    data = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    out: dict[str, TaskDecl] = {}
    for item in data.get("items") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        start = _dt(item.get("claimed_at") or item.get("created_at") or "")
        end = _dt(item.get("closed_at") or "")
        out[str(item["id"])] = TaskDecl(
            task_id=str(item["id"]),
            files=[str(f) for f in item.get("files") or []],
            status=str(item.get("status") or ""),
            start=start,
            end=end,
        )
    return out


def _run_log(repo: Path, args: list[str], limit: int, since: str) -> str:
    cmd = [
        "git", "-c", "core.quotepath=false", "log", "--no-merges", "--no-renames",
        f"-n{int(limit)}", *args, "--format=__C__%H%x09%aI%x09%s",
    ]
    if since:
        cmd.append(f"--since={since}")
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git log failed")
    return proc.stdout


def _status_map(stdout: str) -> dict[str, dict[str, str]]:
    """sha → {path: A/M/D}（--name-status 给的真实状态，不靠增删行猜）。"""
    out: dict[str, dict[str, str]] = {}
    sha = ""
    for line in stdout.splitlines():
        if line.startswith("__C__"):
            sha = line[5:].split("\t")[0]
            out.setdefault(sha, {})
            continue
        parts = line.split("\t")
        if sha and len(parts) >= 2 and parts[0][:1] in "AMDRCT":
            out[sha]["\t".join(parts[1:])] = parts[0][:1]
    return out


def read_commits(repo: Path, limit: int, since: str = "") -> list[Commit]:
    proc_out = _run_log(repo, ["--numstat"], limit, since)
    statuses = _status_map(_run_log(repo, ["--name-status"], limit, since))
    commits: list[Commit] = []
    current: Commit | None = None
    for line in proc_out.splitlines():
        if line.startswith("__C__"):
            parts = line[5:].split("\t")
            if len(parts) < 3:
                current = None
                continue
            ts = _dt(parts[1])
            current = Commit(sha=parts[0], at=ts or datetime.now(LOCAL_TZ), subject="\t".join(parts[2:]))
            commits.append(current)
            continue
        if not line.strip() or current is None:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add, dele, path = parts[0], parts[1], "\t".join(parts[2:])
        current.changes.append(Change(
            status="A" if add == "-" else "",  # numstat 里二进制是 - -；状态靠 D 行单独判
            path=path,
            added=int(add) if add.isdigit() else 0,
            deleted=int(dele) if dele.isdigit() else 0,
        ))
    for c in commits:
        stats = statuses.get(c.sha, {})
        for ch in c.changes:
            if ch.path in stats:
                ch.status = stats[ch.path]
            elif ch.added == 0 and ch.deleted > 0:
                ch.status = "D"
            elif ch.added > 0 and ch.deleted == 0:
                ch.status = "A"
            else:
                ch.status = "M"
    return commits


def tasks_of(subject: str) -> list[str]:
    seen: list[str] = []
    for raw in TASK_RE.findall(subject or ""):
        if raw not in seen:
            seen.append(raw)
    return seen


def _in_scope(path: str, declared: list[str]) -> bool:
    for entry in declared:
        entry = entry.strip()
        if not entry:
            continue
        if path == entry:
            return True
        prefix = entry.rstrip("/") + "/"
        if path.startswith(prefix):
            return True
        # 同任务的测试文件算范围内：ops/foo.py ↔ tests/test_foo.py
        stem = Path(entry).stem
        if stem.startswith("test_"):
            module = stem[5:]
            if path in (f"ops/{module}.py", f"scripts/{module}.py", f"research/{module}.py"):
                return True
        elif path == f"tests/test_{stem}.py":
            return True
    return False


def _path_is_shared(path: str, shared: tuple[str, ...]) -> bool:
    for entry in shared:
        if path == entry or path.startswith(entry.rstrip("/") + "/"):
            return True
    return False


def _overlapping_tasks(decls: dict[str, TaskDecl], own: list[str],
                       at: datetime, window_hours: float) -> dict[str, list[str]]:
    """提交时刻前后 window 小时内、别的任务声明过的路径 → 任务号。"""
    window = timedelta(hours=window_hours)
    hits: dict[str, list[str]] = {}
    for tid, decl in decls.items():
        if tid in own or not decl.files:
            continue
        start = decl.start or decl.end
        end = decl.end or decl.start
        if start is None or end is None:
            continue
        if end < at - window or start > at + window:
            continue
        for path in decl.files:
            hits.setdefault(path, []).append(tid)
    return hits


def classify(commit: Commit, decls: dict[str, TaskDecl], shared: tuple[str, ...],
             window_hours: float) -> dict:
    own = tasks_of(commit.subject)
    known = [t for t in own if t in decls]
    declared: list[str] = []
    for t in known:
        declared.extend(decls[t].files)
    shown = ", ".join(own) or "-"
    if not own:
        return {"bucket": "untagged", "task": shown, "red": [], "yellow": [],
                "in_scope": 0, "shared": 0}
    if not known:
        return {"bucket": "unknown_task", "task": shown, "red": [], "yellow": [],
                "in_scope": 0, "shared": 0}
    others = _overlapping_tasks(decls, known, commit.at, window_hours)
    red, yellow, in_scope, shared_hits = [], [], 0, 0
    for ch in commit.changes:
        if _in_scope(ch.path, declared):
            in_scope += 1
            continue
        if _path_is_shared(ch.path, shared):
            shared_hits += 1
            continue
        other_tasks = others.get(ch.path, [])
        reason = ""
        if ch.status == "D":
            reason = "整文件删除"
        elif ch.deleted >= 20 and ch.deleted > ch.added:
            reason = f"净删 {ch.deleted} 行（+{ch.added}）"
        if reason:
            red.append({"path": ch.path, "type": ch.status, "added": ch.added,
                        "deleted": ch.deleted, "reason": reason})
        else:
            note = ""
            if other_tasks:
                note = "时间窗内他人任务也声明过：" + "、".join(other_tasks[:3])
            yellow.append({"path": ch.path, "type": ch.status, "added": ch.added,
                           "deleted": ch.deleted, "note": note})
    return {"bucket": "judged", "task": shown, "red": red, "yellow": yellow,
            "in_scope": in_scope, "shared": shared_hits}


def audit(repo: Path, queue_path: Path = DEFAULT_QUEUE, limit: int = 200,
          since: str = "", window_hours: float = 3.0,
          shared: tuple[str, ...] = DEFAULT_SHARED) -> dict:
    decls = load_declarations(queue_path)
    commits = read_commits(repo, limit, since)
    rows = []
    counts = {"judged": 0, "untagged": 0, "unknown_task": 0, "red_commits": 0,
              "red_files": 0, "yellow_files": 0, "in_scope_files": 0, "shared_files": 0}
    for c in commits:
        verdict = classify(c, decls, shared, window_hours)
        row = {"sha": c.sha, "at": c.at.strftime("%Y-%m-%d %H:%M:%S"),
               "subject": c.subject, **verdict}
        counts[verdict["bucket"]] += 1
        counts["in_scope_files"] += verdict["in_scope"]
        counts["shared_files"] += verdict["shared"]
        counts["yellow_files"] += len(verdict["yellow"])
        if verdict["red"]:
            counts["red_commits"] += 1
            counts["red_files"] += len(verdict["red"])
            rows.append(row)
    return {"repo": str(repo), "queue": str(queue_path), "limit": limit,
            "since": since, "window_hours": window_hours, "counts": counts,
            "red_rows": rows}


def _print_report(result: dict) -> None:
    counts = result["counts"]
    print(f"# 提交越界审计 · {result['repo']}（最近 {result['limit']} 条非合并提交）")
    print(f"扫描 {sum(counts[k] for k in ('judged', 'untagged', 'unknown_task'))} 条｜"
          f"可判 {counts['judged']}｜无任务号 {counts['untagged']}｜"
          f"任务号不在队列 {counts['unknown_task']}")
    print(f"声明范围内 {counts['in_scope_files']} 文件｜共享账本 {counts['shared_files']}｜"
          f"RED {counts['red_files']}（{counts['red_commits']} 提交）｜YELLOW {counts['yellow_files']}")
    if result["red_rows"]:
        print("\n## RED（破坏性越界）")
        for row in result["red_rows"]:
            print(f"- {row['sha'][:10]} {row['at']} {row['task']}  {row['subject'][:60]}")
            for item in row["red"]:
                print(f"    {item['type']} {item['path']}  (+{item['added']}/-{item['deleted']})  {item['reason']}")
    else:
        print("\nRED 0：没有跨任务删除/净删/扫入他人声明文件。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="提交越界常设审计（只读）")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--repo", default=str(ROOT))
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--since", default="", help="git --since，例如 2026-12-07T12:00")
    parser.add_argument("--window-hours", type=float, default=3.0)
    parser.add_argument("--shared", action="append", default=None,
                        help="共享治理文件/目录前缀，可多次传")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(args.repo)
    if not (repo / ".git").exists() and not (repo / "HEAD").exists():
        print(f"不是 git 仓库：{repo}", file=sys.stderr)
        return 2
    shared = tuple(args.shared) if args.shared else DEFAULT_SHARED
    try:
        result = audit(repo, Path(args.queue), args.limit, args.since,
                       args.window_hours, shared)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"审计失败：{exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_report(result)
    return 1 if result["counts"]["red_files"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
