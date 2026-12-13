"""ops/runtime_ledger_policy.py — 运行态账本入库策略（q-714）。

## 为什么要单独一条策略

`ops/queue.json` / `ops/backlog.json` 是状态机自己改写的运行态账本：每次
claim/done 都整份重写，`ops/workspace_triage.py` 早就把它们归到 `runtime`，
但归因只解决「复核要不要报警」，没解决「它们在 git 里」这件事本身。

2026-12-08 实测（本模块 `audit` 的同一口径）：

- HEAD 里的 queue.json 停在 12-07 01:11：142 条（done 124），工作区 738 条（done 705）
  —— 远端落后 596 条任务；backlog HEAD 187 vs 工作区 419。
- 工作区相对 HEAD 的 diff：queue.json +16078/−52 行、backlog +5327/−83 行。
- 于是任何一次 pull 都要合并两份互相矛盾的整份 JSON；任何一次按路径提交都可能
  把别路的运行态一起带走。而真正的事件流（journal / decisions_log）本来就已经
  有独立的追加账，运行态 JSON 不承担审计职责。

## 分层结论（不是「二选一」在三个文件上拍平，而是按职责分层）

- **runtime**（`ops/queue.json`、`ops/backlog.json`）：`git rm --cached` + .gitignore，
  由 `scripts/bootstrap.ps1` 在克隆后生成空账本（`ensure`）。缺失时 `queue.py` /
  `dispatcher.py` / `plan.py` 都已经按空账处理，不会起不来。
- **evidence**（`data/decisions/ledger.jsonl`）：只追加、98 行、单次提交，是「待拍板
  决定」的唯一真值（`ops/decision_ledger.py` 的 tally/report 都读它），继续入库。

回滚：`scripts/runtime_ledger_rollback.ps1`（= `rollback --apply`：删掉 .gitignore
标记块 + `git add` 两份账本），一条命令回到「维持入库」。

## 用法

    python ops/runtime_ledger_policy.py audit [--json x.json] [--md x.md]
    python ops/runtime_ledger_policy.py ensure        # bootstrap 用：缺了才建，绝不覆盖
    python ops/runtime_ledger_policy.py rollback --apply
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

RUNTIME_LEDGERS = ("ops/queue.json", "ops/backlog.json")
EVIDENCE_LEDGERS = ("data/decisions/ledger.jsonl",)

# 空账本模板：与 queue.py / plan.py 的缺省结构一致（version/seq/items/meta）。
EMPTY_TEMPLATES: dict[str, dict[str, Any]] = {
    "ops/queue.json": {"version": 1, "seq": 0, "items": [], "meta": {}},
    "ops/backlog.json": {"version": 1, "items": []},
}

GITIGNORE_MARK_BEGIN = "# ==== 运行态调度账本（q-714）===="
GITIGNORE_MARK_END = "# ==== 运行态调度账本结束 ===="


def _git(root: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=str(root), capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )


def _read_items(root: Path, path: str) -> int | None:
    """工作区账本的条目数；文件缺失/半截一律 None（半截 JSON 不许让审计崩）。

    JSONL（decisions/ledger.jsonl）按非空行计数，JSON 按 items 长度。
    """
    try:
        text = (root / path).read_text(encoding="utf-8")
    except OSError:
        return None
    if path.endswith(".jsonl"):
        return sum(1 for line in text.splitlines() if line.strip())
    try:
        data = json.loads(text)
    except ValueError:
        return None
    items = data.get("items", data) if isinstance(data, dict) else data
    return len(items) if isinstance(items, list) else None


def _head_items(root: Path, path: str) -> int | None:
    """HEAD 版本的条目数；未入库/读不出返回 None。"""
    proc = _git(root, "show", f"HEAD:{path}")
    if proc.returncode != 0:
        return None
    if path.endswith(".jsonl"):
        return sum(1 for line in proc.stdout.splitlines() if line.strip())
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None
    items = data.get("items", data) if isinstance(data, dict) else data
    return len(items) if isinstance(items, list) else None


def _diff_lines(root: Path, path: str) -> tuple[int, int]:
    """工作区相对 HEAD 的增/删行数（未入库则 0/0）。"""
    proc = _git(root, "diff", "--numstat", "--", path)
    if proc.returncode != 0 or not proc.stdout.strip():
        return 0, 0
    first = proc.stdout.strip().splitlines()[0].split("\t")
    try:
        return int(first[0]), int(first[1])
    except (ValueError, IndexError):
        return 0, 0


def is_tracked(root: Path, path: str) -> bool:
    return _git(root, "ls-files", "--error-unmatch", "--", path).returncode == 0


def is_ignored(root: Path, path: str) -> bool:
    """只问规则（--no-index），已跟踪时也照实回答「规则是否覆盖」。"""
    return _git(root, "check-ignore", "--no-index", "-q", "--", path).returncode == 0


def head(root: Path) -> str:
    proc = _git(root, "rev-parse", "--short", "HEAD")
    return proc.stdout.strip() or "unknown"


def _status_counts(root: Path, path: str) -> dict[str, int]:
    """工作区账本按 status 计数（只用于报告，读不出返回空）。"""
    try:
        data = json.loads((root / path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    items = data.get("items", data) if isinstance(data, dict) else data
    counts: dict[str, int] = {}
    for it in items if isinstance(items, list) else ():
        key = str(it.get("status") or "?") if isinstance(it, dict) else "?"
        counts[key] = counts.get(key, 0) + 1
    return counts


def ledger_state(root: Path, path: str, cls: str) -> dict[str, Any]:
    add, dele = _diff_lines(root, path)
    return {
        "path": path,
        "class": cls,
        "exists": (root / path).exists(),
        "tracked": is_tracked(root, path),
        "ignored": is_ignored(root, path),
        "items": _read_items(root, path),
        "head_items": _head_items(root, path),
        "diff_add": add,
        "diff_del": dele,
        "status_counts": _status_counts(root, path),
    }


def bootstrap_generates(root: Path) -> bool:
    """bootstrap 是否会在克隆后生成两份运行态账本（q-714 的 B 方案前提）。"""
    try:
        text = (root / "scripts" / "bootstrap.ps1").read_text(encoding="utf-8")
    except OSError:
        return False
    return all(p.rsplit("/", 1)[-1] in text for p in RUNTIME_LEDGERS)


def audit(root: Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    ledgers = [ledger_state(root, p, "runtime") for p in RUNTIME_LEDGERS]
    ledgers += [ledger_state(root, p, "evidence") for p in EVIDENCE_LEDGERS]
    runtime = [x for x in ledgers if x["class"] == "runtime"]
    evidence = [x for x in ledgers if x["class"] == "evidence"]
    checks = {
        "runtime_untracked": all(not x["tracked"] for x in runtime),
        "runtime_ignored": all(x["ignored"] for x in runtime),
        "bootstrap_generates_empty": bootstrap_generates(root),
        "evidence_tracked": all(x["tracked"] for x in evidence),
    }
    ok = all(checks.values())
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root),
        "head": head(root),
        "verdict": "B",
        "checks": checks,
        "ok": ok,
        "ledgers": ledgers,
    }


def ensure(root: Path = ROOT) -> list[str]:
    """缺了才建空账本，已有绝不覆盖（bootstrap 幂等）。"""
    root = Path(root).resolve()
    created: list[str] = []
    for path, template in EMPTY_TEMPLATES.items():
        target = root / path
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        created.append(path)
    return created


def _strip_ignore_block(text: str) -> tuple[str, bool]:
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    inside = False
    found = False
    for line in lines:
        strip = line.strip()
        if strip == GITIGNORE_MARK_BEGIN:
            inside = True
            found = True
            continue
        if inside and strip == GITIGNORE_MARK_END:
            inside = False
            continue
        if not inside:
            out.append(line)
    return "".join(out), found


def rollback(root: Path = ROOT, apply: bool = False) -> dict[str, Any]:
    """回滚到「维持入库」：删 .gitignore 标记块 + git add 运行态账本。"""
    root = Path(root).resolve()
    ignore = root / ".gitignore"
    result: dict[str, Any] = {"apply": apply, "gitignore_block_removed": False, "added": []}
    if ignore.exists():
        text = ignore.read_text(encoding="utf-8")
        new_text, found = _strip_ignore_block(text)
        result["gitignore_block_removed"] = found
        if apply and found:
            ignore.write_text(new_text, encoding="utf-8")
    if apply:
        proc = _git(root, "add", "--", *RUNTIME_LEDGERS)
        result["add_rc"] = proc.returncode
        if proc.returncode == 0:
            result["added"] = list(RUNTIME_LEDGERS)
    return result


def render_md(report: dict[str, Any]) -> str:
    lines = [
        f"# 运行态账本入库策略审计（{report['generated_at']}）",
        "",
        f"- 仓库：`{report['root']}`　HEAD：`{report['head']}`",
        f"- 结论：**{report['verdict']}**（runtime 不入库 + bootstrap 生成空账本；evidence 继续入库）",
        f"- 判定：{'PASS' if report['ok'] else 'FAIL'}",
        "",
        "| 账本 | 分层 | 入库 | 被忽略 | 工作区条目 | HEAD 条目 | diff 行 (+/−) |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in report["ledgers"]:
        lines.append(
            f"| `{x['path']}` | {x['class']} | {'是' if x['tracked'] else '否'} | "
            f"{'是' if x['ignored'] else '否'} | {x['items']} | {x['head_items']} | "
            f"+{x['diff_add']}/−{x['diff_del']} |"
        )
    lines += ["", "## 结构检查", ""]
    lines += [f"- {'PASS' if v else 'FAIL'}：{k}" for k, v in report["checks"].items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="运行态账本入库策略：审计 / 生成空账本 / 回滚")
    ap.add_argument("cmd", choices=("audit", "ensure", "rollback"))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--md", dest="md_out", default="")
    ap.add_argument("--apply", action="store_true", help="rollback 时真正执行（否则只演练）")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    if args.cmd == "audit":
        report = audit(root)
        print(f"VERDICT={report['verdict']} ok={report['ok']} head={report['head']}")
        for x in report["ledgers"]:
            print(
                f"  [{x['class']}] {x['path']} tracked={x['tracked']} ignored={x['ignored']} "
                f"items={x['items']} head={x['head_items']} diff=+{x['diff_add']}/-{x['diff_del']}"
            )
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if args.md_out:
            Path(args.md_out).write_text(render_md(report), encoding="utf-8")
        return 0 if report["ok"] else 1

    if args.cmd == "ensure":
        created = ensure(root)
        print("CREATED " + ", ".join(created) if created else "NOTHING（账本已存在，保留不动）")
        return 0

    result = rollback(root, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("add_rc", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
