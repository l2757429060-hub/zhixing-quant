"""scripts/orphan_owner_triage.py — orphan 项原主归因与处置清单（q-716）。

背景：ops/workspace_triage.py 把脏文件分成六类，`orphan` 那一类只写了
"已跟踪、无活跃持有者，需原主补测试后提交"，但没说原主是谁、这堆改动是
真代码还是纯编码噪声、该提交还是该还原。q-716 要求把 12-08 01:04 快照里的
33 个 orphan 逐项归到具体任务/提交者或无主，并给出处置建议。

判定口径（全部只读，不删、不改、不暂存任何文件）：
- `last_commit`：`git log -1 -- <path>`，任务号从 commit subject 里取
  （`feat(q-714): ...` / `q-604 夹具...` / `（q-130）` 三种写法都认）。
- `diff_kind`：未提交改动分三档
  - `bom_only` / `whitespace_only`：加删行去 BOM/空白后完全相同——是编码
    规范化噪声，不是内容改动（实测 12-08 工作区里十几个文件就是 BOM 被抹掉）。
  - `content`：有真改动。改动新增行里出现的任务号优先作为归属候选，
    没标任务号才退回最近提交任务。
- 未跟踪产物：没有 commit 可查，用 `git grep -l -F <path>` 找出引用它的
  已跟踪脚本，取这些脚本里最近一次提交的任务号；找不到就是无主。
- `ARTIFACT_RULES`：三个已知生成物的处置口径单独写死（README §13.2 的数据
  清单、限流期临时 slot 策略、forward 连续性追加报告），避免把"运行态生成物"
  和"人写的代码"混成一条建议。

用法：
    python scripts/orphan_owner_triage.py                      # 摘要打屏
    python scripts/orphan_owner_triage.py --md reports/x.md    # 出处置清单
    python scripts/orphan_owner_triage.py --json x.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT = ROOT / "reports" / "workspace_triage_2026.json"
DEFAULT_MD = ROOT / "reports" / "orphan_attribution_2026-12-08.md"
SELF = "scripts/orphan_owner_triage.py"

QID_RE = re.compile(r"\bq-(\d{3,4})\b")
# git author 全机都是同一个账号（Loading），真正的"提交者"只能从 subject 里的
# 任务号或车道标签认：m-main-R4 / main-orchestrator / sync-guard / clone-bootstrap。
ACTOR_RE = re.compile(r"(m-main-[A-Za-z0-9]+|main-orchestrator|clone-bootstrap|sync-guard)")
TS_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)?")
IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_][\w.]*))")

# 已知生成物的处置口径：path -> (归属说明, 建议, 依据)
ARTIFACT_RULES: dict[str, tuple[str, str, str]] = {
    "ops/data_manifest.json": (
        "无主（ops/data_guard.py scan 生成）",
        "提交（按 README §13.2 清单入库口径；12 MB 需按生成物上限另批）",
        "ops/README.md：入库的是清单不是 24 GB 数据本身；本项由 data_guard 每日重生成",
    ),
    "ops/slot_policy.limited.json": (
        "无主（限流期手工临时策略）",
        "清理（限流解除、恢复 slot_policy.json 后删；删前确认在跑实例未引用）",
        "文件 note：平台 710022004 限流避险 2 路配置，解除后恢复原策略",
    ),
    "reports/forward_continuity_2026.md": (
        "无主（scripts/forward_continuity.py 自动追加）",
        "保留（运行态追加报告，建议入 .gitignore 或由生成任务统一提交）",
        "q-130 建的脚本每次扫描 append；内容随台账变，逐次入库只会刷 diff",
    ),
    "strategy_lab/promotion.json": (
        "无主（晋升登记 sync 自动写入）",
        "提交（版本化的晋升登记状态，sync 自动登记后应随实验一起入库）",
        "diff 新增 e01_score_ema 登记项（created_at 12-06T23:49:41，reason=sync 自动登记）",
    ),
}

SUGGESTION_BY_KIND = {
    "content": "提交",
    "bom_only": "还原（git checkout -- <path>；仅 BOM 差异）",
    "whitespace_only": "还原（git checkout -- <path>；仅空白差异）",
    "timestamp_only": "保留（自动生成快照，仅刷新生成时间戳）",
}


def git_out(args: Sequence[str], root: Path = ROOT) -> str:
    proc = subprocess.run(["git", *args], cwd=str(root), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return ""
    return proc.stdout


def git_status(root: Path = ROOT) -> dict[str, str]:
    """path -> 两字符状态（`M` / `D` / `??` ...）。"""
    out = git_out(["status", "--porcelain=v1", "-z"], root)
    items: dict[str, str] = {}
    for raw in [p for p in out.split("\0") if p]:
        status, path = raw[:2], raw[3:].strip().strip('"')
        if path:
            items[path] = status.strip()
    return items


def extract_qids(text: str) -> list[str]:
    """按出现顺序去重提取任务号，统一成 `q-NNN`。"""
    seen: list[str] = []
    for m in QID_RE.finditer(text or ""):
        qid = f"q-{m.group(1)}"
        if qid not in seen:
            seen.append(qid)
    return seen


def last_commit(path: str, root: Path = ROOT) -> dict[str, str] | None:
    out = git_out(["log", "-1", "--format=%h%x1f%aI%x1f%s", "--", path], root).strip()
    if not out:
        return None
    parts = out.split("\x1f")
    if len(parts) != 3:
        return None
    sha, date, subject = parts
    qids = extract_qids(subject)
    actor = ACTOR_RE.search(subject)
    return {
        "sha": sha,
        "date": date,
        "subject": subject,
        "qid": qids[0] if qids else "",
        "actor": actor.group(1) if actor else "",
    }


def owner_of(commit: dict[str, str] | None) -> str:
    """提交记录 -> 归属标签：任务号优先，其次车道标签，最后无主。"""
    if not commit:
        return "无主"
    return commit.get("qid") or commit.get("actor") or "无主"


def group_key(owner: str) -> str:
    """所有 `无主（...）` 变体合并成一个组，明细留在逐项表的依据列。"""
    return "无主" if owner.startswith("无主") else owner


def diff_lines(path: str, root: Path = ROOT) -> tuple[list[str], list[str]]:
    """返回 (removed, added) 的原始行内容（不含 diff 头）。"""
    out = git_out(["-c", "core.safecrlf=false", "diff", "--no-color", "--unified=0",
                   "--", path], root)
    removed: list[str] = []
    added: list[str] = []
    for line in out.splitlines():
        if line.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if line.startswith("-"):
            removed.append(line[1:])
        elif line.startswith("+"):
            added.append(line[1:])
    return removed, added


def _norm(line: str) -> str:
    return line.lstrip("\ufeff").rstrip()


def _strip_bom(line: str) -> str:
    return line.lstrip("\ufeff")


def diff_kind(removed: Sequence[str], added: Sequence[str]) -> str:
    """none / bom_only / whitespace_only / timestamp_only / content。"""
    if not removed and not added:
        return "none"
    norm_removed = Counter(_norm(x) for x in removed if _norm(x))
    norm_added = Counter(_norm(x) for x in added if _norm(x))
    if norm_removed == norm_added:
        bom_removed = Counter(_strip_bom(x) for x in removed if _norm(x))
        bom_added = Counter(_strip_bom(x) for x in added if _norm(x))
        return "bom_only" if bom_removed == bom_added else "whitespace_only"
    # 自动生成报告只刷了「生成：<时间戳>」：把时间戳掩掉后完全相等就是快照刷新。
    mask_removed = Counter(_norm(TS_RE.sub("<TS>", x)) for x in removed if _norm(x))
    mask_added = Counter(_norm(TS_RE.sub("<TS>", x)) for x in added if _norm(x))
    if mask_removed == mask_added and mask_removed != norm_removed:
        return "timestamp_only"
    return "content"


def import_owner(added: Sequence[str], root: Path = ROOT) -> dict[str, str] | None:
    """新增行里的 `import X` → 找 `ops/X.py` 的最近提交，判这次改动随谁引入。"""
    best: dict[str, str] | None = None
    for line in added:
        m = IMPORT_RE.match(line)
        if not m:
            continue
        mod = (m.group(1) or m.group(2) or "").split(".")[0]
        candidate = f"ops/{mod}.py"
        if not git_out(["ls-files", "--error-unmatch", "--", candidate], root).strip():
            continue
        commit = last_commit(candidate, root)
        if commit and (best is None or (commit["date"], commit["sha"]) > (best["date"], best["sha"])):
            best = {**commit, "module": candidate}
    return best


def find_generator(path: str, root: Path = ROOT) -> dict[str, str] | None:
    """在已跟踪文件里找引用该路径的脚本，取最近一次提交（任务号优先）。"""
    hits = [h for h in git_out(["grep", "-l", "-F", "--", path], root).splitlines()
            if h and h != SELF and not h.startswith("reports/")]
    best: dict[str, str] | None = None
    for hit in hits:
        commit = last_commit(hit, root)
        if not commit:
            continue
        if best is None or (commit["date"], commit["sha"]) > (best["date"], best["sha"]):
            best = {**commit, "generator": hit}
    return best


def triage_item(path: str, snapshot_status: str, status: dict[str, str],
                root: Path = ROOT) -> dict[str, Any]:
    now = status.get(path, "CLEAN")
    tracked = not snapshot_status.startswith("?")
    commit = last_commit(path, root)
    item: dict[str, Any] = {
        "path": path,
        "snapshot_status": snapshot_status,
        "now_status": now,
        "tracked": tracked,
        "last_commit": commit or {},
        "last_commit_qid": (commit or {}).get("qid", ""),
        "diff_kind": "none",
        "added_qids": [],
    }

    if now == "CLEAN":
        item["owner"] = owner_of(commit)
        item["basis"] = "快照后已入库（clean），无需再处置"
        item["suggestion"] = "已完成（快照后已提交/清理）"
        return item

    if now.startswith("D"):
        item["owner"] = owner_of(commit)
        item["basis"] = "已跟踪文件被删，删除动作还留在工作区"
        item["suggestion"] = "提交删除（清理类改动，按路径提交）"
        return item

    rule = ARTIFACT_RULES.get(path)
    if rule:
        item["owner"], item["suggestion"], item["basis"] = rule
        return item

    if not tracked:
        gen = find_generator(path, root)
        item["generator"] = gen["generator"] if gen else ""
        item["owner"] = owner_of(gen)
        item["basis"] = (f"未跟踪产物；引用它的 {gen['generator']} 最近提交"
                         f"（{(gen or {}).get('sha', '')}，{owner_of(gen)}）" if gen
                         else "未跟踪产物；已跟踪文件里没有引用它的脚本")
        item["suggestion"] = ("提交（生成物，按原主口径入库）" if gen and owner_of(gen) != "无主"
                              else "保留待认领（先确认是否派生文件；无人认领再清）")
        return item

    removed, added = diff_lines(path, root)
    kind = diff_kind(removed, added)
    item["diff_kind"] = kind
    added_qids = extract_qids("\n".join(added))
    item["added_qids"] = added_qids

    if kind in ("bom_only", "whitespace_only"):
        item["owner"] = owner_of(commit)
        item["suggestion"] = SUGGESTION_BY_KIND[kind]
        item["basis"] = ("未提交改动仅编码/空白差异，非内容改动；文件原主"
                         f" {item['owner']} 不需补测试")
        return item

    if kind == "timestamp_only":
        item["owner"] = owner_of(commit)
        item["suggestion"] = SUGGESTION_BY_KIND[kind]
        item["basis"] = "未提交改动只刷新了生成时间戳；下次生成会覆盖，入库只会刷 diff"
        return item

    if added_qids:
        item["owner"] = added_qids[0]
        item["basis"] = f"未提交改动新增行点名 {added_qids[0]}（共 {len(added_qids)} 个任务号）"
        item["suggestion"] = "提交（原主补测试证据后按路径提交）"
        return item

    imp = import_owner(added, root)
    if imp:
        item["owner"] = owner_of(imp)
        item["basis"] = (f"改动随 {imp['module']} 的引入（`{imp['sha']}`，"
                         f"{owner_of(imp)}）一并调整；原主补跑相关测试后提交")
        item["suggestion"] = "提交（原主补测试证据后按路径提交）"
        return item

    item["owner"] = owner_of(commit)
    item["basis"] = "有内容改动但新增行未标任务号、也没引入新模块，按最近提交任务归属"
    item["suggestion"] = ("提交（原主确认改动意图后按路径提交）"
                          if item["owner"] != "无主"
                          else "保留待认领（改动意图不明，先别提交）")
    return item


def triage(root: Path = ROOT, snapshot: Path = DEFAULT_SNAPSHOT) -> dict[str, Any]:
    root = Path(root).resolve()
    snap = json.loads(Path(snapshot).read_text(encoding="utf-8"))
    orphans = [i for i in snap.get("items", []) if i.get("categ") == "orphan"]
    status = git_status(root)
    items = [triage_item(i["path"], i["status"], status, root) for i in orphans]

    groups: dict[str, int] = {}
    for it in items:
        key = group_key(it["owner"])
        groups[key] = groups.get(key, 0) + 1

    heads = {"snapshot_head": snap.get("head", ""), "now_head": git_out(
        ["rev-parse", "--short", "HEAD"], root).strip() or "unknown"}
    counts = Counter(it["suggestion"].split("（")[0] for it in items)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root),
        "snapshot": str(snapshot),
        "snapshot_generated_at": snap.get("generated_at", ""),
        "heads": heads,
        "total": len(items),
        "groups": groups,
        "suggestion_counts": dict(counts),
        "items": items,
    }


def render_md(report: dict[str, Any]) -> str:
    items = report["items"]
    heads = report["heads"]
    lines = [
        f"# orphan 原主处置清单（{report['generated_at']}）",
        "",
        f"- 仓库：`{report['root']}`　当前 HEAD：`{heads['now_head']}`",
        f"- 来源快照：`{report['snapshot']}`（{report['snapshot_generated_at']}，"
        f"HEAD `{heads['snapshot_head']}`）",
        f"- 范围：快照里 **{report['total']}** 个 orphan 项，逐项归因 + 处置建议；"
        "**本报告只读，未删除、未修改、未暂存任何文件**",
        "- 归因口径：git author 全机都是同一个账号（Loading），所以「最近提交者」按 commit "
        "subject 里的 `q-NNN` 任务号、其次车道标签（`m-main-R4` 等）认定；仍认不出的记无主",
        "",
        "## 按最近提交者分组",
        "",
        "| 归属（任务/无主） | 项数 | 文件 |",
        "|---|---|---|",
    ]
    order = sorted(report["groups"].items(), key=lambda kv: (-kv[1], kv[0]))
    for owner, count in order:
        paths = [f"`{it['path']}`" for it in items if group_key(it["owner"]) == owner]
        lines.append(f"| {owner} | {count} | {'、'.join(paths)} |")
    lines += [
        "",
        "## 处置建议汇总",
        "",
        "| 建议 | 项数 |",
        "|---|---|",
    ]
    for sug, count in sorted(report["suggestion_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {sug} | {count} |")
    lines += [
        "",
        "## 逐项判定",
        "",
        "| 文件 | 快照 | 现状 | 最近提交 | 改动性质 | 归属 | 建议 | 依据 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for it in items:
        commit = it["last_commit"]
        commit_txt = (f"`{commit.get('sha', '—')}` {commit.get('date', '')[:10]}"
                      f" {commit.get('subject', '')[:34]}" if commit else "无提交记录")
        kind = {"none": "—", "content": "内容", "bom_only": "仅 BOM",
                "whitespace_only": "仅空白", "timestamp_only": "仅时间戳"}[it["diff_kind"]]
        lines.append(
            f"| `{it['path']}` | `{it['snapshot_status'].strip()}` | `{it['now_status']}` | "
            f"{commit_txt} | {kind} | {it['owner']} | {it['suggestion']} | {it['basis']} |"
        )
    lines += [
        "",
        "## 下一步（按建议执行，不在本报告里动手）",
        "",
        "1. **内容改动**：由归属任务的原主补测试证据后 `git commit -- <path>`；"
        "多路并发时按路径提交，别用裸 `git commit` 带走别人的暂存。",
        "2. **仅 BOM/空白**：`git checkout -- <path>` 还原即可，不用补测试；"
        "不要为这类噪声单独开任务。",
        "3. **删除项**：`ops/.dispatcher.stopped.*` 与 `.dispatcher_slots.bak_*` "
        "是停机/备份标记，删除动作按清理类改动提交。",
        "4. **无主产物**：`ops/data_manifest.json` 按 README §13.2 清单入库口径处理"
        "（12 MB，按生成物上限另批）；`ops/slot_policy.limited.json` 待限流解除后删。",
        "5. 清完后重跑 `python ops/workspace_triage.py`，orphan 计数应归零或只剩已说明项。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="orphan 项原主归因与处置清单（只读）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--md", default=str(DEFAULT_MD))
    ap.add_argument("--json", dest="json_out", default="")
    args = ap.parse_args(argv)

    report = triage(Path(args.root), Path(args.snapshot))
    print(f"HEAD={report['heads']['now_head']} orphan={report['total']} "
          f"归因分组={len(report['groups'])}")
    for owner, count in sorted(report["groups"].items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {owner}: {count}")
    if args.md:
        Path(args.md).write_text(render_md(report), encoding="utf-8")
        print(f"MD -> {args.md}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON -> {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
