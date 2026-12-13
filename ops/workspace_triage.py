"""ops/workspace_triage.py — 工作区脏文件归因器（q-693）。

背景：12-07 复核自动规则 `review.py` 只要 `git status --porcelain` 非空就发一条
WARN「工作区有未提交改动」，于是 refill 反复补出同名任务，而每条 task 都不说
"这些脏文件是谁的、该拿它们怎么办"。q-693 就是被这条 WARN 炸出来的：
67 个脏文件里既有运行态账本（queue.json 每次 claim/done 都变）、也有别的路
正在写的 WIP、还有历史遗留的 orphan 代码与一次性备份。

本模块只做归因 + 安全处置，不改任何业务代码：

分类（categ）
- `temp`     未跟踪的一次性备份/停机标记/锁文件 —— 可直接删（--clean-temp）
- `lane_wip` 被其它 in_progress 任务显式声明（或黑板占用）的文件 —— 一律不碰
- `runtime`  运行态账本/追加日志（状态机会自己改写，入库只会刷 diff）
- `generated` 自动生成的报告快照（下一次生成会覆盖）
- `orphan`   已跟踪的代码/测试/报告改动，但没有活跃持有者 —— 需要原主补测试后提交
- `unknown`  规则没覆盖到 —— 留给人工

结构体检（structural）
- `tracked_runtime_in_git`：本机运行态却在 git 里被跟踪的文件。忽略规则对已跟踪
  文件无效，所以只要它们在库里，复核 WARN 永远不会消；口径以 `git ls-files`
  （索引）为准，不看工作区脏不脏（q-753：q-714 撤出 queue/backlog 后，未改动的
  已跟踪运行态不会出现在 dirty 里，按 dirty 推导会假报「空」）。
  彻底解法是单独一条任务做 `git rm --cached` + .gitignore（会改变跨设备共享语义，
  必须单独立项，不在本模块里偷偷干）。
- `ignored_runtime`：已经被 .gitignore 覆盖的运行态路径（正常）。

用法：
    python ops/workspace_triage.py                      # 只读盘点，rc=0 干净 / 1 有脏
    python ops/workspace_triage.py --json x.json --md x.md
    python ops/workspace_triage.py --clean-temp        # 删 temp，别的类别绝不删
    python ops/workspace_triage.py --clean-temp --dry-run
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent

# --- 规则表（改口径只改这里；单测直接打这些常量） --------------------------------

# 未跟踪的一次性垃圾：停机标记 / 备份 / 锁 / 探针残留。
TEMP_PATTERNS = (
    ".dispatcher.stopped.*",
    ".dispatcher.stop.bak*",
    ".dispatcher_slots.bak*",
    "*.bak_*",
    "*.bak.*",
    "*.tmp",
    "nohup.out",
)

# 运行态：状态机自己写的账本与追加日志（入库只会刷 diff，没有评审价值）。
RUNTIME_EXACT = {
    "ops/queue.json",
    "ops/backlog.json",
    "ops/platforms.json",
    "ops/push_failures.jsonl",
    "ops/.git_write.lock.history.json",
    "ops/.cli_health.json",
    "ops/.dispatcher.stop",
    "ops/.dispatcher_slots.json",
    "reports/paper_ledger_2026.json",
    # 轮次锁：可能正被在跑的轮次持有，删了会破并发 —— 只能忽略，不能清
    "data/rounds/.round.lock",
}
RUNTIME_PREFIX = (
    "data/decisions/",      # ledger.jsonl / ticks.jsonl：追加式审计，机器写的
    "data/rounds/",         # 轮次目录：运行态
)

# 自动生成的报告快照：下一次生成会整份覆盖，内容不值得逐次入库。
GENERATED_PATTERNS = (
    "reports/collab_health.md",
    "reports/decision_digest_*.md",
    "reports/decision_tally_*.md",
    "reports/push_backlog_*.md",
    "reports/paper_ledger_2026.md",
    "reports/cost_reconcile_2026.md",
)

# orphan 只对"人写的东西"下判断：代码 / 测试 / 报告。
ORPHAN_PREFIX = ("ops/", "scripts/", "research/", "tests/", "strategy_lab/", "reports/", "webui/")
# 仓库级配置文件（谁改谁提交，同样不许被当垃圾清）
ORPHAN_EXACT = {".gitignore", ".gitattributes", "pyproject.toml", "pytest.ini", "requirements.txt"}

DISPOSITION = {
    "temp": "delete（--clean-temp 会删；否则只报）",
    "lane_wip": "leave（别的路在写，碰了就两边白干）",
    "runtime": "leave（运行态，不入库；结构问题见 structural）",
    "generated": "leave（下次生成覆盖）",
    "orphan": "escalate（无活跃持有者：需原主补测试后按路径提交，或并入专门清理任务）",
    "unknown": "human（规则未覆盖，人工判定）",
}


def _match_any(path: str, patterns: Iterable[str]) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(name, p) for p in patterns)


def is_temp_path(path: str) -> bool:
    return _match_any(path, TEMP_PATTERNS)


def is_runtime_path(path: str) -> bool:
    return path in RUNTIME_EXACT or any(path.startswith(pfx) for pfx in RUNTIME_PREFIX)


def is_generated_path(path: str) -> bool:
    return _match_any(path, GENERATED_PATTERNS)


# --- 脏文件读取 ---------------------------------------------------------------


def parse_porcelain(text: str) -> list[dict[str, str]]:
    """`git status --porcelain=v1` → [{status, path}]；重命名取新路径。"""
    out: list[dict[str, str]] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        status = raw[:2]
        rest = raw[3:] if len(raw) > 3 else ""
        if " -> " in rest:
            rest = rest.split(" -> ", 1)[1]
        rest = rest.strip().strip('"')
        if rest:
            out.append({"status": status, "path": rest})
    return out


def git_status(root: Path = ROOT) -> list[dict[str, str]]:
    proc = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git status rc={proc.returncode}: {proc.stderr.strip()[:200]}")
    # -z 用 NUL 分隔；重命名项是 "R  new\0old\0"
    items: list[dict[str, str]] = []
    parts = [p for p in proc.stdout.split("\0") if p]
    skip_next = False
    for raw in parts:
        if skip_next:
            skip_next = False
            continue
        status = raw[:2]
        path = raw[3:].strip().strip('"')
        if status[0] in ("R", "C"):
            skip_next = True
        if path:
            items.append({"status": status, "path": path})
    return items


def git_head(root: Path = ROOT) -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(root),
                              capture_output=True, text=True, timeout=15)
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def is_tracked(root: Path, path: str) -> bool:
    proc = subprocess.run(["git", "ls-files", "--error-unmatch", "--", path], cwd=str(root),
                          capture_output=True, text=True)
    return proc.returncode == 0


def tracked_paths(root: Path = ROOT) -> list[str]:
    """索引里真实跟踪的文件（与工作区脏不脏无关）。

    q-753：q-714 把 ops/queue.json / ops/backlog.json 撤出并 ignore 之后，
    结构体检不能只从 `git status` 的脏项推导——一份已跟踪但没被改动的运行态
    账本不会出现在 dirty 里，structural 就会假报「空」。以索引为唯一真值。
    """
    proc = subprocess.run(["git", "ls-files", "-z"], cwd=str(root),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files rc={proc.returncode}: {proc.stderr.strip()[:200]}")
    return [p for p in proc.stdout.split("\0") if p]


def is_ignored(root: Path, path: str) -> bool:
    """--no-index：只问规则，不看是否已跟踪（已跟踪会被 .gitignore 覆盖的正好是结构问题）。"""
    proc = subprocess.run(["git", "check-ignore", "--no-index", "-q", "--", path], cwd=str(root),
                          capture_output=True, text=True)
    return proc.returncode == 0


# --- 持有者 -----------------------------------------------------------------


def path_owned_by(path: str, files: Iterable[str]) -> bool:
    for decl in files or ():
        decl = (decl or "").strip()
        if not decl:
            continue
        if path == decl:
            return True
        if path.startswith(decl.rstrip("/") + "/"):
            return True
        if _match_any(path, (decl,)) or _match_any(path, (decl.rstrip("/") + "/*",)):
            return True
    return False


def load_owners(root: Path = ROOT, exclude: Iterable[str] = ()) -> dict[str, str]:
    """path -> 活跃任务 id（只认 in_progress/claim 中、且不是自己的）。"""
    qpath = root / "ops" / "queue.json"
    owners: dict[str, str] = {}
    try:
        data = json.loads(qpath.read_text(encoding="utf-8"))
    except Exception:
        return owners
    items = data.get("items", data if isinstance(data, list) else [])
    excluded = set(exclude)
    for it in items:
        if not isinstance(it, dict) or it.get("status") != "in_progress":
            continue
        tid = str(it.get("id") or "")
        if not tid or tid in excluded:
            continue
        for f in it.get("files") or ():
            for path in owners_paths(f):
                owners[path] = tid
    return owners


def owners_paths(decl: str) -> list[str]:
    return [decl.strip()] if decl and decl.strip() else []


def find_owner(path: str, owners: dict[str, str]) -> str | None:
    for decl, tid in owners.items():
        if path_owned_by(path, (decl,)):
            return tid
    return None


# --- 归因 -------------------------------------------------------------------


def classify_path(path: str, status: str, tracked: bool, owner: str | None) -> tuple[str, str]:
    """返回 (categ, reason)。顺序即优先级。"""
    if not tracked and is_temp_path(path):
        return "temp", "未跟踪 + 一次性备份/停机标记/锁文件"
    if owner:
        return "lane_wip", f"被 {owner} 声明"
    if is_runtime_path(path):
        return "runtime", "运行态账本/追加日志"
    if is_generated_path(path):
        return "generated", "自动生成的报告快照"
    if any(path.startswith(p) for p in ORPHAN_PREFIX) or path in ORPHAN_EXACT:
        if tracked:
            return "orphan", "已跟踪、无活跃持有者，需原主补测试后提交"
        return "orphan", "未跟踪产物、无活跃持有者：该入库的入库，该清的清"
    return "unknown", "规则未覆盖"


def triage(root: Path = ROOT, exclude: Iterable[str] = ()) -> dict[str, Any]:
    root = Path(root).resolve()
    owners = load_owners(root, exclude=exclude)
    items = []
    for it in git_status(root):
        path = it["path"]
        tracked = it["status"][0] != "?"
        owner = find_owner(path, owners)
        categ, reason = classify_path(path, it["status"], tracked, owner)
        items.append({
            "path": path,
            "status": it["status"],
            "tracked": tracked,
            "categ": categ,
            "owner": owner,
            "reason": reason,
            "disposition": DISPOSITION[categ],
        })

    counts: dict[str, int] = {k: 0 for k in DISPOSITION}
    for it in items:
        counts[it["categ"]] += 1

    tracked_runtime = sorted(p for p in tracked_paths(root) if is_runtime_path(p))
    ignored_runtime = sorted(p for p in RUNTIME_EXACT if is_ignored(root, p))

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root),
        "head": git_head(root),
        "total": len(items),
        "counts": counts,
        "items": items,
        "structural": {
            "tracked_runtime_in_git": tracked_runtime,
            "ignored_runtime": ignored_runtime,
        },
    }


def clean_temp(report: dict[str, Any], root: Path = ROOT, dry_run: bool = False) -> list[str]:
    """只删 categ=temp 的未跟踪路径；其它类别一律不动。"""
    root = Path(root).resolve()
    deleted: list[str] = []
    for it in report["items"]:
        if it["categ"] != "temp" or it["tracked"] or it["owner"]:
            continue
        target = (root / it["path"]).resolve()
        if not str(target).startswith(str(root)) or target == root:
            continue
        if not target.exists():
            continue
        if not dry_run:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        deleted.append(it["path"])
    return deleted


def render_md(report: dict[str, Any]) -> str:
    lines = [
        f"# 工作区脏文件归因（{report['generated_at']}）",
        "",
        f"- 仓库：`{report['root']}`　HEAD：`{report['head']}`",
        f"- 脏文件合计：**{report['total']}**　"
        + "／".join(f"{k}={v}" for k, v in report["counts"].items() if v),
        "",
        "## 逐项判定",
        "",
        "| 文件 | 状态 | 类别 | 持有者 | 依据 |",
        "|---|---|---|---|---|",
    ]
    order = {"temp": 0, "lane_wip": 1, "runtime": 2, "generated": 3, "orphan": 4, "unknown": 5}
    for it in sorted(report["items"], key=lambda x: (order.get(x["categ"], 9), x["path"])):
        lines.append(
            f"| `{it['path']}` | `{it['status'].strip()}` | {it['categ']} | "
            f"{it['owner'] or '—'} | {it['reason']} |"
        )
    st = report["structural"]
    lines += [
        "",
        "## 结构体检",
        "",
        "- 运行态却在 git 库里（忽略规则对已跟踪文件无效，只要它们在库，复核 WARN 永不消）：",
    ]
    lines += [f"  - `{p}`" for p in st["tracked_runtime_in_git"]] or ["  - 无"]
    lines += ["", "- 已被 .gitignore 覆盖的运行态："]
    lines += [f"  - `{p}`" for p in st["ignored_runtime"]] or ["  - 无"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="工作区脏文件归因（只读 + 安全清 temp）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--md", dest="md_out", default="")
    ap.add_argument("--clean-temp", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exclude", default="", help="逗号分隔，排除自己的任务号")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    try:
        report = triage(root, exclude=exclude)
    except RuntimeError as exc:
        print(f"ERROR {exc}")
        return 2

    deleted = clean_temp(report, root, dry_run=args.dry_run) if args.clean_temp else []
    if deleted:
        report["actions"] = {"deleted_temp": deleted, "dry_run": args.dry_run}

    counts = "，".join(f"{k}={v}" for k, v in report["counts"].items() if v) or "无"
    print(f"HEAD={report['head']} 脏文件={report['total']}（{counts}）")
    for it in sorted(report["items"], key=lambda x: (order_of(x["categ"]), x["path"])):
        owner = f" owner={it['owner']}" if it["owner"] else ""
        print(f"  [{it['categ']}] {it['path']} ({it['status'].strip()}){owner}")
    for path in report["structural"]["tracked_runtime_in_git"]:
        print(f"  [structural] 运行态入库：{path}")
    if args.clean_temp:
        verb = "将删除" if args.dry_run else "已删除"
        print(f"{verb} temp {len(deleted)} 项" + ("（dry-run）" if args.dry_run else ""))
        for p in deleted:
            print(f"  - {p}")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"JSON -> {args.json_out}")
    if args.md_out:
        Path(args.md_out).write_text(render_md(report), encoding="utf-8")
        print(f"MD -> {args.md_out}")

    remaining = report["total"] - len(deleted)
    return 0 if remaining == 0 else 1


def order_of(categ: str) -> int:
    return {"temp": 0, "lane_wip": 1, "runtime": 2, "generated": 3, "orphan": 4, "unknown": 5}.get(categ, 9)


if __name__ == "__main__":
    sys.exit(main())
