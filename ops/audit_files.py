"""ops/audit_files.py — 队列 `files` 声明与实际提交的越界审计（q-090）

为什么需要：
    `files` 字段承担两个职责：独占切包（并行时不碰同一批文件）与越权预警。但它只是
    任务创建时的一张愿望清单——agent 干活时顺手改了声明外的文件，没有任何地方核对。
    本脚本把「声明 vs 实际」量化：按任务的认领/关闭窗口（或提交信息里的任务号）取出
    该 tick 的提交，把 `git show --name-only` 与声明逐条比对。

判定（三类，别混在一起读）：
    * `covered`   —— 落在声明的目录前缀内（声明 `docs/` 覆盖 `docs/x.md`）；
    * `bookkeeping` —— 队列/日志/决策留痕等系统伴随文件，不算越界（见 BOOKKEEPING）；
    * `out_of_scope` —— 其余：既不在声明前缀内，也不在伴随白名单，才是真越界。

用法::

    python ops/audit_files.py audit --date 2026-12-06
    python ops/audit_files.py audit --date 2026-12-06 --md-out reports/files_scope_audit_2026.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "ops" / "queue.json"

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", ROOT / "ops" / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD
BOOKKEEPING = {
    "ops/queue.json", "ops/backlog.json", "ops/.review_state.json",
    "reports/decisions_log.md", "reports/incidents.md", "CHANGELOG.md",
}


def _git(*args: str) -> str:
    proc = _proc().run(["git", "-c", "core.quotepath=false", *args], cwd=str(ROOT),
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        stdin=subprocess.DEVNULL)
    return proc.stdout if proc.returncode == 0 else ""


def norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def declared_hit(path: str, declared: Iterable[str]) -> bool:
    path = norm(path)
    for decl in declared:
        d = norm(str(decl))
        if not d:
            continue
        if d.endswith("/"):
            if path.startswith(d):
                return True
        elif path == d or path.startswith(d + "/"):
            return True
    return False


def commits_for(item: dict[str, Any]) -> list[dict[str, str]]:
    """优先按提交信息里的任务号；没有就用窗口兜底，但只认「确实改了声明文件」的提交。

    兜底必须收窄：并发 tick 的时间窗互相重叠，只按时间取会把别人的提交算进来，
    越界率就变成噪声。故窗口内提交若一个声明文件都没碰，视为无法归属、丢弃。
    """
    qid = item["id"]
    declared = [norm(str(x)) for x in (item.get("files") or [])]
    out = _git("log", "--all", "--format=%H|%cI|%s", f"--grep={qid}")
    rows = []
    for line in out.splitlines():
        parts = line.split("|", 2)
        if len(parts) == 3 and qid in parts[2]:
            rows.append({"sha": parts[0], "at": parts[1], "subject": parts[2]})
    if rows:
        return rows
    start, end = item.get("claimed_at"), item.get("closed_at")
    if not start or not end or not declared:
        return []
    s = (datetime.fromisoformat(start) - timedelta(minutes=2)).isoformat()
    e = (datetime.fromisoformat(end) + timedelta(minutes=2)).isoformat()
    for line in _git("log", "--all", "--format=%H|%cI|%s", f"--since={s}", f"--until={e}").splitlines():
        parts = line.split("|", 2)
        if len(parts) != 3:
            continue
        touched = files_for(parts[0])
        if any(declared_hit(f, declared) for f in touched):
            rows.append({"sha": parts[0], "at": parts[1], "subject": parts[2]})
    return rows


def files_for(sha: str) -> list[str]:
    out = _git("show", "--name-only", "--format=", sha)
    names = []
    for p in out.splitlines():
        p = p.strip().strip('"')
        if p:
            names.append(norm(p))
    return names


def audit_item(item: dict[str, Any]) -> dict[str, Any]:
    declared = [norm(str(x)) for x in (item.get("files") or [])]
    commits = commits_for(item)
    files: list[str] = []
    for c in commits:
        for f in files_for(c["sha"]):
            if f not in files:
                files.append(f)
    covered = [f for f in files if declared_hit(f, declared)]
    book = [f for f in files if f in BOOKKEEPING]
    out = [f for f in files if f not in covered and f not in book]
    missing = [d for d in declared if not any(declared_hit(f, [d]) for f in files)]
    return {"id": item["id"], "title": item.get("title", ""), "declared": declared,
            "commits": [c["sha"][:8] for c in commits], "files": files,
            "covered": covered, "bookkeeping": book, "out_of_scope": out, "missing": missing}


def audit(date: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        if item.get("status") != "done":
            continue
        closed = str(item.get("closed_at") or "")
        if date and closed and closed[:10] != date:
            continue
        row = audit_item(item)
        if row["commits"] or row["files"]:
            rows.append(row)
    return rows


def render(rows: Sequence[dict[str, Any]], date: str) -> str:
    with_commits = [r for r in rows if r["commits"]]
    dirty = [r for r in with_commits if r["out_of_scope"]]
    rate = len(dirty) / len(with_commits) * 100 if with_commits else 0.0
    counter = Counter(f for r in dirty for f in r["out_of_scope"])
    lines = [
        f"# 队列 files 声明 vs 实际提交：越界审计（{date}）",
        "",
        "> 自动生成，勿手改。重跑：`python ops/audit_files.py audit --date "
        f"{date}`。只读 git 历史，不改任何业务文件。",
        "",
        f"## 一句话：{len(dirty)}/{len(with_commits)} 个有提交的任务存在真越界，"
        f"越界率 {rate:.1f}%",
        "",
        f"- 当日 done：{len(rows)}；其中有提交可归属：{len(with_commits)}",
        f"- 无提交（纯记账/关闭重复项）：{len(rows) - len(with_commits)}",
        "- 口径：落在声明目录前缀内 = covered；队列/日志/决策留痕 = bookkeeping；"
        "其余 = out_of_scope（真越界）。",
        "- 归属：优先看提交信息里的任务号；没有任务号的，只在窗口内且确实改到声明文件时"
        "才认（并发 tick 时间窗重叠，纯按时间会把别人的提交算进来）。",
        "",
        "## 越界最多的路径",
        "",
        "| 路径 | 出现任务数 |",
        "|---|---|",
    ]
    for path, n in counter.most_common(12):
        lines.append(f"| `{path}` | {n} |")
    if not counter:
        lines.append("| （无） | 0 |")
    lines += ["", "## 逐任务", "",
              "| 任务 | 声明文件数 | 提交数 | 真越界 | 越界路径 |", "|---|---|---|---|---|"]
    for r in with_commits:
        paths = ", ".join(f"`{p}`" for p in r["out_of_scope"][:6]) or "—"
        lines.append(f"| {r['id']} | {len(r['declared'])} | {len(r['commits'])} | "
                     f"{len(r['out_of_scope'])} | {paths} |")
    lines += ["", "## 自动并入规则（建议，先审计后执行）", "",
              "1. **确定性并入**：越界路径若落在该任务已声明的目录前缀下（`docs/` ⊃ `docs/x.md`），"
              "说明是声明粒度太细，直接按目录并入，不需要人看。",
              "2. **共享伴随**：同一路径在 ≥2 个不同任务的当日提交里出现、且不在 BOOKKEEPING 白名单，"
              "登记成「共享文件」白名单（如 `ops/README.md`），后续任务默认声明它。",
              "3. **单次孤例**：其余只出现 1 次的越界路径一律按真越界处理——要么下个 tick 补进声明，"
              "要么在 decisions_log 写清为什么碰了它。",
              "4. 白名单只放系统伴随（queue/backlog/decisions/incidents/CHANGELOG），不放业务代码。",
              "",
              ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="队列 files 声明与实际提交的越界审计")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    p.add_argument("--md-out", default="")
    p.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    items = json.loads(QUEUE.read_text(encoding="utf-8"))["items"]
    rows = audit(args.date, items)
    md = render(rows, args.date)
    md_path = Path(args.md_out) if args.md_out else ROOT / "reports" / f"files_scope_audit_{args.date}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8", newline="\n")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"date": args.date, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    dirty = [r for r in rows if r["commits"] and r["out_of_scope"]]
    print(f"{len(dirty)}/{len([r for r in rows if r['commits']])} 个任务真越界｜写入 {md_path}")
    for r in dirty[:8]:
        print(f"  {r['id']}: {len(r['out_of_scope'])} 个 → {', '.join(r['out_of_scope'][:4])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
