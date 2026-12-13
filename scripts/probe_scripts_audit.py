"""scripts/probe_scripts_audit.py — 根目录临时探针的只读归源 + 「任务是否已过期」体检（q-536）

为什么要有这个脚本：

`ops/refill.py::_d_tmp_scripts` 每 5 分钟扫一遍根目录 `tmp_*.py`，扫到就补一条
「核查工作区临时脚本归属并提出处置建议」。但探针的寿命常常只有几分钟——写完、跑完、
自己删掉，磁盘上就没了。于是任务派发下去时核查对象已经消失：
2026-12-07 的 q-536 就是 8 个文件里 6 个（tmp_e/tmp_h/tmp_pm/tmp_probe/tmp_r/tmp_w）
在 13:59 扫到、14:03 认领时已经不存在，整路 tick 只能对着空气写核查。

这个脚本把「人工翻 journal 找归属」变成一条只读命令：

1. 归源：每个 tmp 文件被哪些任务的 `files` 声明过（in_progress / pending / done）；
2. 过期判定：某个任务声明的 files 已有多少不在盘上（`--task`），或扫一遍所有
   open 任务里谁的对象已经全没了（`--all-tasks`）。

只读：不删、不移、不改任何被核查文件，也不写队列。

退出码：
    0  没有未归源文件、没有过期任务
    2  存在盘上但没有任何任务声明的文件（需要归源）
    3  存在「声明的文件已全不存在」的 open 任务（该任务应判 stale 而不是继续做）
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT / "ops" / "queue.json"

# 与 .gitignore「一次性探针与临时产物（q-442）」同一口径，另加 .q*dump.py：
# 旧规则写的是 `.q*_dump.py`，只认「_dump.py」结尾，实测 `.q215dump.py` 逃出规则、
# 一直挂在 git status 里（q-536 核查时仍在）。
JUNK_GLOBS = (
    "tmp_*.py", "tmp_*.json", "tmp_*.md", "tmp_*.txt", "tmp_*.log",
    ".q*_dump.py", ".q*dump.py",
)

OPEN_STATUSES = ("pending", "in_progress")

VERDICTS = {
    "claimed": "占用中：有 in_progress 任务声明它，别动",
    "pending": "排队中：已有 pending 任务要核查它，别重复开题",
    "covered": "已核查：done 任务的 files 里有它，按那条结论处置",
    "unowned": "未归源：没有任务声明过它，需要归源或直接判一次性",
}


def head_line(path: Path, maxlen: int = 90) -> str:
    """取文件第一行可读内容，用来在报告里认人（读不了就留空）。"""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for _ in range(5):
                line = fh.readline()
                if not line:
                    break
                line = line.strip().strip('"').strip("'")
                if line:
                    return line[:maxlen]
    except OSError:
        return ""
    return ""


def scan_junk(root: Path) -> list[dict[str, Any]]:
    """扫根目录下命中 JUNK_GLOBS 的文件（只看根目录，不进子目录）。"""
    seen: list[dict[str, Any]] = []
    for glob in JUNK_GLOBS:
        for path in sorted(root.glob(glob)):
            if not path.is_file():
                continue
            if any(entry["name"] == path.name for entry in seen):
                continue
            st = path.stat()
            seen.append({
                "name": path.name,
                "size": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                "head": head_line(path),
            })
    seen.sort(key=lambda e: (e["mtime"], e["name"]))
    return seen


def load_queue_items(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("items") or [])


def declares(tasks: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """哪些任务的 files 里点名了这个文件（通配符声明不算点名）。"""
    hits = []
    for task in tasks:
        files = [f for f in (task.get("files") or []) if "*" not in f]
        if name in files:
            hits.append({
                "id": task.get("id"),
                "status": task.get("status"),
                "title": task.get("title") or "",
            })
    return hits


def classify(declared: list[dict[str, Any]]) -> str:
    """按声明者状态给处置口径：in_progress > pending > done > 无。"""
    statuses = {d["status"] for d in declared}
    if "in_progress" in statuses:
        return "claimed"
    if "pending" in statuses:
        return "pending"
    if "done" in statuses:
        return "covered"
    return "unowned"


def task_existence(task: dict[str, Any], root: Path) -> dict[str, Any]:
    """任务声明的 files 里，哪些在盘上、哪些不在；全不在 = stale。"""
    files = [f for f in (task.get("files") or []) if "*" not in f and not f.startswith("/")]
    present = [f for f in files if (root / f).exists()]
    missing = [f for f in files if f not in present]
    return {
        "id": task.get("id"),
        "status": task.get("status"),
        "title": task.get("title") or "",
        "declared": len(files),
        "present": present,
        "missing": missing,
        "stale": bool(files) and not present,
        "partially_missing": bool(present) and bool(missing),
    }


def audit(root: Path = ROOT, queue_path: Path = QUEUE_PATH) -> dict[str, Any]:
    tasks = load_queue_items(queue_path)
    files = []
    for entry in scan_junk(root):
        declared = declares(tasks, entry["name"])
        entry["declared_by"] = declared
        entry["verdict"] = classify(declared)
        files.append(entry)
    stale_tasks = []
    for task in tasks:
        if task.get("status") not in OPEN_STATUSES:
            continue
        info = task_existence(task, root)
        if info["stale"]:
            stale_tasks.append(info)
    return {
        "root": str(root),
        "files": files,
        "stale_tasks": stale_tasks,
        "unowned": [f["name"] for f in files if f["verdict"] == "unowned"],
    }


def render(report: dict[str, Any]) -> str:
    lines = [f"根目录临时探针审计：{report['root']}"]
    files = report["files"]
    if not files:
        lines.append("  （没有命中 tmp_* / .q*dump.py 的文件）")
    else:
        lines.append(f"  {'文件':<24}{'字节':>8}  {'修改时间':<19} 处置")
        for entry in files:
            lines.append(
                f"  {entry['name']:<24}{entry['size']:>8}  {entry['mtime']:<19} "
                f"{entry['verdict']}｜{VERDICTS[entry['verdict']]}"
            )
            for d in entry["declared_by"]:
                lines.append(f"      ← {d['id']}({d['status']}) {d['title'][:60]}")
            if entry["head"]:
                lines.append(f"      首行：{entry['head']}")
    stale = report["stale_tasks"]
    if stale:
        lines.append("过期任务（声明的文件已全部不存在）：")
        for info in stale:
            lines.append(f"  {info['id']}({info['status']}) {info['title'][:60]}｜缺 {info['declared']} 个")
    return "\n".join(lines)


def judge(report: dict[str, Any]) -> int:
    if report["stale_tasks"]:
        return 3
    if report["unowned"]:
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="根目录临时探针只读归源 + 过期任务体检")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--queue", type=Path, default=QUEUE_PATH)
    parser.add_argument("--task", help="只判这条任务声明的文件是否还在（stale 时 rc=3）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--all-tasks", action="store_true",
                        help="扫所有 open 任务里 files 已全缺失的（rc=3）")
    args = parser.parse_args(argv)

    tasks = load_queue_items(args.queue)
    if args.task:
        target = next((t for t in tasks if t.get("id") == args.task), None)
        if target is None:
            print(f"NO_TASK {args.task}", file=sys.stderr)
            return 1
        info = task_existence(target, args.root)
        for name in info["present"]:
            print(f"PRESENT {name}")
        for name in info["missing"]:
            print(f"GONE    {name}")
        print(f"{info['id']} {info['status']}｜在 {len(info['present'])} / 缺 {len(info['missing'])}")
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
        return 3 if info["stale"] else 0

    report = audit(args.root, args.queue)
    if not args.all_tasks:
        # 不带 --all-tasks 时只做归源；过期任务要显式问才判（避免把 q-453 那类
        # 已经按建议处置完、文件按建议移走的 done 任务当成「漏做」）。
        report["stale_tasks"] = []
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print(render(report))
    return judge(report)


if __name__ == "__main__":
    sys.exit(main())
