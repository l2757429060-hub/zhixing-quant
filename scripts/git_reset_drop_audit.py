"""scripts/git_reset_drop_audit.py — 并发 reset 掉账审计（只读，q-579）

为什么需要它：
    8 路并行共用一个工作区、一个 .git。q-561 今天 14:52 刚提交的 8e1b564
    （看板 pid 对账三件），被另一路的 `git reset HEAD~1` 从本地历史里静默掉掉：
    HEAD 回退后那笔账不在任何分支的可达历史里，`git log` 看不到、`git status`
    也不会报，只有 push 过的远端 blob 还能逐字节对上（reflog HEAD@{6}）。
    这不是哪一路手滑，是"多路共用一个 HEAD"的结构性后果：任何一路为撤自己
    的提交执行 reset，都会连带掉掉别人刚落的提交，而且没人会收到通知。

本脚本回答的问题（只读，不改历史、不动 reflog、不 gc、不 fetch）：
    1. HEAD reflog 里每一次 `reset` 到底掉掉了哪些 commit（old 可达、new 不可达）？
    2. 每个被掉的 commit 是"还能救"还是"已经丢"：
       - object 是否还在本地对象库（dangling 但 alive / 已被 gc 清掉）
       - 是否仍被别的 ref（分支 / tag / remote-tracking）引用
       - journal 里是否有它的 push 记录（"local <sha> → remote <sha>"）
       - 改动文件在远端跟踪 ref 上是否 blob 逐字节相同（"只剩远端 blob 可对"）
    3. 给出可执行结论：谁在什么时候掉的、掉了什么、还能不能按原样重登。

判定口径（写死在常量里，改口径要连报告一起重算）：
    - 只审 reflog 里 message 以 `reset` 开头的迁移；checkout / commit / merge 等
      默认跳过并计数（分支切换会把整条支线算成"掉账"，那是噪声不是事故）。
    - 一次 reset 的掉账 = `git rev-list <old> --not <new>`：从旧 HEAD 可达、
      从新 HEAD 不可达的 commit。old 是零 sha（首个提交）或 old==new（原地 reset）
      时无意义，跳过。
    - old 是 new 的祖先（向前 reset，比如 reset 到 origin/main 且本地无独有提交）
      = 没有掉账，跳过。
    - 掉账 commit 的状态按顺序判（先中先算）：
        lost            object 已不在本地（gc 清掉），内容也未必在远端 —— 真丢
        reachable_refs  仍被某个 ref 引用（分支/tag/remote），只是不在这个 HEAD 线上
        remote_pushed   journal 有它的 push 记录（提交本身到过远端）
        remote_content  改动文件在远端跟踪 ref 上 blob 全等（远端有内容、无提交）
        dangling_local  只在本地 dangling，gc 后即丢（最危险的一档）
    - 退出码：0 无掉账；1 有掉账但对象都还在本地（可恢复）；2 至少一个 commit 的对象
      已经不在本地；3 跑不起来（不是 git 仓库 / 没有 HEAD reflog / git 不可用）。
    - 归属口径（q-579 验收，2026-12-07 补）：`--by q-xxx` 声明本路，掉账 commit 的归属取
      提交标题里的 `q-xxx`。**给了 --by 时**：
        rc=0  只掉了本路自己的提交（掉别人的才叫事故，掉自己的是收尾）
        rc=1  有 foreign（标题写着别的任务号）或 unknown（没有任务号，无法归属）——
              两者都点名到「提交 + 文件」，因为没人负责的掉账同样是账
        rc=2  对象已丢，或 reflog 被裁剪（最旧一条的旧 sha 不是全 0，更早历史看不见：
              「没扫到」不能当「没有」，绝不冒充健康）
      不给 --by 时保持旧口径（掉账即 1），向后兼容既有调用方。

性能：git 调用按批合并（cat-file --batch-check 判活与比 blob、git log --no-walk 取标题、
git rev-list --all 判可达），210 个掉账 commit 在真机约 10 秒；不逐条起进程。

已知边界（不要拿它当"永久历史审计"用）：
    - reflog 会被 `gc.reflogExpire`（默认 90 天）清掉；清掉之后的掉账本脚本看不见，
      所以它是"最近 90 天的巡检"，不是永久账本。
    - 只看 HEAD reflog；直接改分支 ref（`git branch -f`）而不动 HEAD 的掉账看不见。
    - "remote_content 相同"只证同路径同 blob，不证"这笔提交被登记过"——重登仍需人工
      按 commit message / 文件清单核对归属（本脚本给出清单，不做自动重登）。

用法：
    python scripts/git_reset_drop_audit.py
    python scripts/git_reset_drop_audit.py --json
    python scripts/git_reset_drop_audit.py --since 2026-12-07 --kinds reset --show 5
    python scripts/git_reset_drop_audit.py --md-out reports/git_reset_drop_audit_2026.md
    python scripts/git_reset_drop_audit.py --self-check
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
JOURNAL_DEFAULT = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_REMOTE_REF = "refs/remotes/origin/main"

AUDIT_KINDS_DEFAULT = ("reset",)
MAX_COMMITS_DEFAULT = 50
SHOW_DEFAULT = 8

# 掉账状态（先中先算，顺序即优先级）
STATUS_LOST = "lost"
STATUS_REACHABLE = "reachable_refs"
STATUS_REMOTE_PUSHED = "remote_pushed"
STATUS_REMOTE_CONTENT = "remote_content"
STATUS_DANGLING = "dangling_local"

STATUS_NOTE = {
    STATUS_LOST: "已丢：对象不在本地，任何恢复都要先找回对象",
    STATUS_REACHABLE: "仍在某个 ref 上，只是不在这条 HEAD 线",
    STATUS_REMOTE_PUSHED: "提交到过远端（journal 有 push 记录），本地掉账不等于丢失",
    STATUS_REMOTE_CONTENT: "远端有同路径同 blob 的内容（提交没登记，内容还在）",
    STATUS_DANGLING: "只在本地悬空：gc 一跑就没了，且远端没有证据",
}

ZERO_SHA = re.compile(r"^0+$")
_RELOG_RE = re.compile(r"^([0-9a-fA-F]{40,64}) ([0-9a-fA-F]{40,64}) (.*?) (\d+) ([+-]\d{4})$")
_PUSH_LOCAL_RE = re.compile(r"local\s+([0-9a-fA-F]{7,40})")
# 归属口径：提交标题里的任务号（本仓约定 "q-580 ..."）。没有任务号 = unknown，不是 own。
_TASK_RE = re.compile(r"\bq-(\d+)\b")

OWNER_OWN = "own"
OWNER_FOREIGN = "foreign"
OWNER_UNKNOWN = "unknown"


def task_of(subject: str) -> str | None:
    """提交标题里的任务号；取不到返回 None（→ OWNER_UNKNOWN，不默认成 own）。"""
    m = _TASK_RE.search(subject or "")
    return f"q-{m.group(1)}" if m else None


def owner_of(subject: str, by: str) -> tuple[str | None, str]:
    """(任务号, 归属判定)。给了 --by 才分 own/foreign；没给时一律只报任务号。"""
    task = task_of(subject)
    if not by:
        return task, OWNER_UNKNOWN
    if task == by:
        return task, OWNER_OWN
    return task, OWNER_FOREIGN if task else OWNER_UNKNOWN


def reflog_is_truncated(repo: Path) -> bool:
    """reflog 是否被裁剪：最旧一条的**旧 sha**不是全 0 → 更早的历史不在日志里。

    这是「证明不了干净」的证据，不是「干净」的证据：裁剪过的 reflog 里没扫到 reset，
    只能说明这段时间之前的事看不见（gc.reflogExpire 默认 90 天，或人手工截断）。
    """
    try:
        first = reflog_path(repo).read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return True
    left = first.partition("\t")[0]
    m = _RELOG_RE.match(left)
    if not m:
        return True
    return not ZERO_SHA.match(m.group(1).lower())


@dataclass
class Transition:
    old: str
    new: str
    actor: str
    ts: int
    tz: str
    message: str
    lineno: int

    @property
    def kind(self) -> str:
        return self.message.split(":", 1)[0].strip().lower()

    @property
    def when(self) -> str:
        return datetime.fromtimestamp(self.ts).strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class DroppedCommit:
    sha: str
    subject: str
    committed_at: str
    files: list[str]
    alive: bool
    refs: list[str]
    journal_pushes: list[str]
    remote_content: bool
    remote_compared: int
    remote_matched: int
    status: str
    transitions: list[str] = field(default_factory=list)
    task: str | None = None      # 提交标题里的任务号（q-xxx），取不到为 None
    owner: str = OWNER_UNKNOWN   # own / foreign / unknown（依赖 --by）


class GitError(Exception):
    pass


def run_git(repo: Path, *args: str, check: bool = False, stdin_text: str | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} -> {proc.returncode}: {proc.stderr.strip()}")
    return proc


def reflog_path(repo: Path) -> Path:
    proc = run_git(repo, "rev-parse", "--git-path", "logs/HEAD")
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip() or "git rev-parse --git-path 失败")
    path = Path(proc.stdout.strip())
    if not path.is_absolute():
        path = repo / path
    return path


def parse_reflog_line(line: str, lineno: int = 0) -> Transition | None:
    """解析 `.git/logs/HEAD` 的一行：`<old> <new> <actor> <ts> <tz>\\t<message>`。"""
    line = line.rstrip("\n").rstrip("\r")
    if not line.strip():
        return None
    left, _, message = line.partition("\t")
    m = _RELOG_RE.match(left)
    if not m:
        return None
    old, new, actor, ts, tz = m.groups()
    return Transition(
        old=old.lower(),
        new=new.lower(),
        actor=actor,
        ts=int(ts),
        tz=tz,
        message=message,
        lineno=lineno,
    )


def load_reflog(repo: Path) -> list[Transition]:
    path = reflog_path(repo)
    if not path.exists():
        raise GitError(f"HEAD reflog 不存在：{path}")
    out: list[Transition] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for i, line in enumerate(fh, 1):
            tr = parse_reflog_line(line, i)
            if tr is not None:
                out.append(tr)
    return out


def is_ancestor(repo: Path, maybe_ancestor: str, descendant: str) -> bool:
    proc = run_git(repo, "merge-base", "--is-ancestor", maybe_ancestor, descendant)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise GitError(f"merge-base --is-ancestor {maybe_ancestor} {descendant} 失败：{proc.stderr.strip()}")


def rev_list(repo: Path, old: str, new: str, limit: int) -> tuple[list[str], bool]:
    proc = run_git(repo, "rev-list", f"--max-count={limit + 1}", old, "--not", new)
    if proc.returncode != 0:
        raise GitError(f"rev-list {old} --not {new} 失败：{proc.stderr.strip()}")
    shas = [s.strip() for s in proc.stdout.splitlines() if s.strip()]
    return shas[:limit], len(shas) > limit


def batch_check(repo: Path, specs: list[str]) -> list[str | None]:
    """一次 `git cat-file --batch-check` 取回每个 spec 的 object id（missing → None）。

    输出一行一个输入，顺序保持；解析从右往左切，spec 里带空格也不会切错。
    """
    if not specs:
        return []
    proc = run_git(repo, "cat-file", "--batch-check", stdin_text="\n".join(specs) + "\n")
    if proc.returncode != 0:
        raise GitError(f"cat-file --batch-check 失败：{proc.stderr.strip()}")
    oids: list[str | None] = []
    for line in proc.stdout.splitlines():
        if line.endswith(" missing"):
            oids.append(None)
            continue
        # 默认格式是 `<input> <type> <size>` 三个字段；从右切两刀，spec 带空格也不会切错
        parts = line.rsplit(" ", 2)
        if len(parts) != 3:
            oids.append(None)
            continue
        oids.append(parts[0])
    if len(oids) != len(specs):
        raise GitError(f"cat-file 输出行数 {len(oids)} != 输入 {len(specs)}")
    return oids


def batch_meta(repo: Path, shas: list[str]) -> dict[str, tuple[str, str]]:
    """一次 `git log --no-walk --stdin` 取回每个 commit 的 (标题, 提交时间)。"""
    if not shas:
        return {}
    proc = run_git(
        repo,
        "log",
        "--no-walk=unsorted",
        "--stdin",
        "--format=%H|%s|%cI",
        stdin_text="\n".join(shas) + "\n",
    )
    if proc.returncode != 0:
        raise GitError(f"git log --no-walk 失败：{proc.stderr.strip()}")
    meta: dict[str, tuple[str, str]] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        sha, _, rest = line.partition("|")
        subject, _, when = rest.rpartition("|")
        meta[sha.strip()] = (subject.strip(), when.strip())
    return meta


def changed_paths(repo: Path, sha: str) -> tuple[list[str], list[str]]:
    """返回 (可比的非删除路径, 全部改动路径)。用 -z 以兼容空格/非 ASCII 文件名。"""
    proc = run_git(repo, "diff-tree", "--no-commit-id", "-r", "--name-status", "-z", sha)
    if proc.returncode != 0:
        return [], []
    parts = [p for p in proc.stdout.split("\x00") if p]
    comparable: list[str] = []
    all_paths: list[str] = []
    i = 0
    while i + 1 < len(parts):
        status, path = parts[i], parts[i + 1]
        all_paths.append(path)
        if not status.startswith("D"):
            comparable.append(path)
        i += 2
    return comparable, all_paths


def load_journal_pushes(path: Path, sha: str) -> list[str]:
    """journal 里 detail 形如 "直连推送成功 local <sha> → remote <sha>" 的 push 记录。"""
    if not path.exists():
        return []
    hits: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"push"' not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("action") != "push":
                continue
            detail = str(row.get("detail") or "")
            m = _PUSH_LOCAL_RE.search(detail)
            if not m:
                continue
            prefix = m.group(1).lower()
            if sha.startswith(prefix) or prefix.startswith(sha[: len(prefix)]):
                hits.append(f"{row.get('ts', '')} {detail}")
    return hits


def classify_status(alive: bool, refs: list[str], pushes: list[str], content_ok: bool) -> str:
    """按死写死的优先级判一个掉账 commit 的状态（先中先算）。"""
    if not alive:
        return STATUS_LOST
    if refs:
        return STATUS_REACHABLE
    if pushes:
        return STATUS_REMOTE_PUSHED
    if content_ok:
        return STATUS_REMOTE_CONTENT
    return STATUS_DANGLING


def decide_rc(counts: dict[str, int], *, foreign_total: int = 0,
              truncated: bool = False, by: str = "") -> int:
    """退出码：0 干净 / 1 有掉账或别路掉账 / 2 对象已丢或 reflog 被裁剪。

    给了 ``by`` 才把「只掉自己的提交」算干净（rc=0）——那是收尾，不是事故；
    foreign/unknown 一律 rc=1 并点名，因为没人负责的掉账同样是账。
    ``truncated`` 是 reflog 被裁剪：此时「没扫到 reset」不构成干净证据，rc=2。
    """
    if counts.get(STATUS_LOST, 0):
        return 2
    if truncated:
        return 2
    if foreign_total:
        return 1
    if sum(counts.values()):
        return 0 if by and not foreign_total else 1
    return 0


def audit(
    repo: Path,
    *,
    journal: Path = JOURNAL_DEFAULT,
    kinds: tuple[str, ...] = AUDIT_KINDS_DEFAULT,
    since: str | None = None,
    max_commits: int = MAX_COMMITS_DEFAULT,
    remote_ref: str | None = DEFAULT_REMOTE_REF,
    by: str = "",
) -> dict:
    head = run_git(repo, "rev-parse", "HEAD")
    if head.returncode != 0:
        raise GitError(head.stderr.strip() or "git rev-parse HEAD 失败")
    head_sha = head.stdout.strip()
    branch = run_git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    transitions = load_reflog(repo)
    since_ts: int | None = None
    if since:
        since_ts = int(datetime.fromisoformat(since).timestamp())

    skipped_kinds: dict[str, int] = {}
    skipped_forward = 0
    skipped_noop = 0

    per_transition: list[dict] = []
    for tr in transitions:
        if since_ts is not None and tr.ts < since_ts:
            continue
        if ZERO_SHA.match(tr.old) or tr.old == tr.new:
            skipped_noop += 1
            continue
        if tr.kind not in kinds:
            skipped_kinds[tr.kind] = skipped_kinds.get(tr.kind, 0) + 1
            continue
        if is_ancestor(repo, tr.old, tr.new):
            skipped_forward += 1
            continue
        dropped, truncated = rev_list(repo, tr.old, tr.new, max_commits)
        per_transition.append(
            {
                "when": tr.when,
                "ts": tr.ts,
                "kind": tr.kind,
                "message": tr.message,
                "old": tr.old,
                "new": tr.new,
                "actor": tr.actor,
                "dropped": dropped,
                "truncated": truncated,
            }
        )

    # 按 sha 去重（同一 commit 可能被多次 reset 掉），保留最早一次迁移作为归属
    seen: dict[str, list[str]] = {}
    order: list[str] = []
    earliest: dict[str, str] = {}
    for row in sorted(per_transition, key=lambda r: r["ts"]):
        label = f"{row['when']} {row['message']}"
        for sha in row["dropped"]:
            if sha not in seen:
                seen[sha] = []
                order.append(sha)
                earliest[sha] = label
            seen[sha].append(label)

    all_shas = order
    alive_oids = batch_check(repo, all_shas)
    alive = {sha: oid is not None for sha, oid in zip(all_shas, alive_oids)}

    meta = batch_meta(repo, [s for s in all_shas if alive[s]])

    # 一次 rev-list --all 判"是否仍被任何 ref 可达"，避免每个 commit 起一次 for-each-ref
    proc = run_git(repo, "rev-list", "--all")
    if proc.returncode != 0:
        raise GitError(f"git rev-list --all 失败：{proc.stderr.strip()}")
    reachable_all = {s.strip() for s in proc.stdout.splitlines() if s.strip()}

    paths_map: dict[str, tuple[list[str], list[str]]] = {}
    for sha in all_shas:
        if alive[sha]:
            paths_map[sha] = changed_paths(repo, sha)

    # 一次 cat-file --batch-check 比 blob：每个 (commit, path) 与 (remote_ref, path) 同批取回
    blob_specs: list[str] = []
    for sha in all_shas:
        comparable, _ = paths_map.get(sha, ([], []))
        for path in comparable:
            blob_specs.append(f"{sha}:{path}")
    for sha in all_shas:
        comparable, _ = paths_map.get(sha, ([], []))
        for path in comparable:
            blob_specs.append(f"{remote_ref}:{path}")
    blob_oids = batch_check(repo, blob_specs) if blob_specs and remote_ref else []

    records: list[DroppedCommit] = []
    cursor = 0
    total_local_specs = sum(len(paths_map.get(sha, ([], []))[0]) for sha in all_shas)
    for sha in order:
        comparable, all_paths = paths_map.get(sha, ([], []))
        matched = 0
        if blob_oids and comparable:
            remote_start = total_local_specs + cursor
            for i, _ in enumerate(comparable):
                local_oid = blob_oids[cursor + i]
                remote_oid = blob_oids[remote_start + i]
                if local_oid and remote_oid and local_oid == remote_oid:
                    matched += 1
        cursor += len(comparable)
        content_ok = bool(comparable) and matched == len(comparable)
        subject, committed_at = meta.get(sha, ("", ""))
        pushes = load_journal_pushes(journal, sha)
        refs: list[str] = []
        if alive[sha] and sha in reachable_all:
            ref_proc = run_git(repo, "for-each-ref", "--contains", sha, "--format=%(refname)")
            refs = [r.strip() for r in ref_proc.stdout.splitlines() if r.strip()]

        status = classify_status(alive[sha], refs, pushes, content_ok)
        task, owner = owner_of(subject, by)

        records.append(
            DroppedCommit(
                sha=sha,
                subject=subject,
                committed_at=committed_at,
                files=all_paths,
                alive=alive[sha],
                refs=refs,
                journal_pushes=pushes,
                remote_content=content_ok,
                remote_compared=len(comparable),
                remote_matched=matched,
                status=status,
                transitions=seen[sha],
                task=task,
                owner=owner,
            )
        )

    records.sort(key=lambda c: c.committed_at, reverse=True)
    counts = {s: 0 for s in (STATUS_LOST, STATUS_REACHABLE, STATUS_REMOTE_PUSHED, STATUS_REMOTE_CONTENT, STATUS_DANGLING)}
    for c in records:
        counts[c.status] += 1

    # 归属统计（q-579 验收）：foreign/unknown 都算「不该掉的账」，点名到提交与文件
    foreign = [c for c in records if c.owner != OWNER_OWN]
    foreign_total = len(foreign) if by else 0
    truncated_reflog = reflog_is_truncated(repo)

    transitions_by_time = sorted(per_transition, key=lambda r: r["ts"], reverse=True)
    rc = decide_rc(counts, foreign_total=foreign_total, truncated=truncated_reflog, by=by)
    verdict = (
        "clean" if rc == 0 and not records
        else "own_only" if rc == 0
        else "foreign_dropped" if any(c.owner == OWNER_FOREIGN for c in foreign)
        else "unknown_dropped" if foreign_total
        else "lost_object" if counts.get(STATUS_LOST)
        else "truncated_reflog" if truncated_reflog
        else "dropped"
    )

    return {
        "repo": str(repo),
        "head": head_sha,
        "branch": branch,
        "by": by or None,
        "reflog_entries": len(transitions),
        "reflog_truncated": truncated_reflog,
        "audited_transitions": len(per_transition),
        "skipped_transitions_by_kind": skipped_kinds,
        "skipped_forward": skipped_forward,
        "skipped_noop": skipped_noop,
        "kinds": list(kinds),
        "since": since,
        "remote_ref": remote_ref,
        "transitions": transitions_by_time,
        "dropped_total": len(records),
        "foreign_total": foreign_total,
        "status_counts": counts,
        "dropped": [c.__dict__ for c in records],
        "verdict": verdict,
        "rc": rc,
    }


def render_text(result: dict, show: int = SHOW_DEFAULT) -> str:
    lines: list[str] = []
    lines.append(f"reflog 掉账审计｜{result['repo']}｜HEAD {result['head'][:8]} ({result['branch']})")
    lines.append(
        f"reflog {result['reflog_entries']} 条｜审 {result['audited_transitions']} 次 {'/'.join(result['kinds'])}"
        f"｜跳过：其它动作 {sum(result['skipped_transitions_by_kind'].values())}"
        f"、原地/零 sha {result['skipped_noop']}、向前 reset 无掉账 {result['skipped_forward']}"
    )
    if not result["dropped"]:
        lines.append("结论：没有 commit 被 reset 掉出可达历史（rc=0）")
        if result.get("reflog_truncated"):
            lines.append("警告：reflog 被裁剪（最旧一条的旧 sha 不是全 0），更早的历史看不见——"
                         "这里的 rc=0 只覆盖 reflog 保留期内的「没扫到」")
        return "\n".join(lines)

    lines.append(f"结论：{result['dropped_total']} 个 commit 被掉出可达历史")
    for status, n in result["status_counts"].items():
        if n:
            lines.append(f"  {status} {n}｜{STATUS_NOTE[status]}")
    for tr in result["transitions"]:
        lines.append(
            f"  掉账点 {tr['when']} {tr['message']}｜{len(tr['dropped'])} 个"
            f"{'（截断）' if tr['truncated'] else ''}"
        )
    lines.append("")
    shown = result["dropped"][:show]
    if len(result["dropped"]) > show:
        lines.append(f"明细（按提交时间倒序，只列 {show}/{len(result['dropped'])}；--json 取全量）：")
    for i, row in enumerate(shown, 1):
        files = row["files"]
        files_txt = "、".join(files[:3]) + (f" 等 {len(files)} 个" if len(files) > 3 else "")
        owner = row.get("owner") or OWNER_UNKNOWN
        owner_txt = {"own": "OWN", "foreign": "FOREIGN", "unknown": "UNKNOWN"}.get(owner, owner)
        task_txt = row.get("task") or "无任务号"
        lines.append(f"{i}. {row['sha'][:10]} {row['committed_at'][:19]} {row['subject'][:80]}")
        lines.append(f"   归属：{owner_txt} {task_txt}（本路 --by {result.get('by') or '未署名'}）")
        lines.append(f"   状态：{row['status']}｜{STATUS_NOTE[row['status']]}")
        lines.append(
            f"   object={'alive' if row['alive'] else 'GONE'}｜refs={len(row['refs'])}"
            f"｜journal_push={len(row['journal_pushes'])}"
            f"｜远端 blob {row['remote_matched']}/{row['remote_compared']}"
        )
        if files_txt:
            lines.append(f"   文件：{files_txt}")
        if row["refs"]:
            lines.append(f"   所在 ref：{'、'.join(row['refs'][:4])}")
        if row["journal_pushes"]:
            lines.append(f"   推送记录：{row['journal_pushes'][0][:140]}")
        lines.append(f"   掉出点：{row['transitions'][0][:140]}")
    lines.append("")
    bad = [row for row in result["dropped"] if (row.get("owner") or OWNER_UNKNOWN) != OWNER_OWN]
    if result["foreign_total"] and bad:
        names = "、".join(f"{r['sha'][:8]}({r.get('task') or 'unknown'})" for r in bad)
        files = "、".join(sorted({f for r in bad for f in r["files"]}))
        lines.append(f"点名：reset 掉的不是本路 --by {result['by']} 的账 —— {names}")
        lines.append(f"      被掉文件：{files or '（无文件差异）'}")
    if result["reflog_truncated"]:
        lines.append("警告：reflog 被裁剪（最旧一条的旧 sha 不是全 0），更早的历史看不见——"
                     "「没扫到」不能当「没有」")
    lines.append(f"rc={result['rc']}（{result['verdict']}：0 干净 / 1 有掉账或别路掉账 / "
                 f"2 对象已丢或 reflog 被裁剪 / 3 跑不起来）")
    return "\n".join(lines)


def render_md(result: dict) -> str:
    lines = ["# 并发 reset 掉账审计（只读）", "", f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines.append(f"- 仓库：`{result['repo']}`")
    lines.append(f"- HEAD：`{result['head'][:10]}`（分支 `{result['branch']}`）")
    lines.append(f"- 本路 `--by`：`{result.get('by') or '未署名'}`（别路掉账 {result.get('foreign_total', 0)} 条）")
    lines.append(f"- reflog {result['reflog_entries']} 条，其中审计 {result['audited_transitions']} 次 `{'/'.join(result['kinds'])}`")
    lines.append(
        f"- 跳过：其它动作 {sum(result['skipped_transitions_by_kind'].values())}"
        f"、原地/零 sha {result['skipped_noop']}、向前 reset {result['skipped_forward']}"
    )
    lines.append(f"- 远端跟踪 ref：`{result['remote_ref']}`")
    lines.append("")
    if not result["dropped"]:
        lines.append("**结论：最近 reflog 内没有 commit 被 reset 掉出可达历史。**")
        lines.append("")
        return "\n".join(lines)

    lines.append(f"**结论：{result['dropped_total']} 个 commit 被掉出可达历史。**")
    lines.append("")
    lines.append("| 状态 | 个数 | 含义 |")
    lines.append("| --- | --- | --- |")
    for status, n in result["status_counts"].items():
        if n:
            lines.append(f"| `{status}` | {n} | {STATUS_NOTE[status]} |")
    lines.append("")
    lines.append("## 掉账点（按时间倒序）")
    lines.append("")
    lines.append("| 时间 | reflog 动作 | old → new | 掉账数 |")
    lines.append("| --- | --- | --- | --- |")
    for tr in result["transitions"]:
        lines.append(
            f"| {tr['when']} | `{tr['message']}` | `{tr['old'][:8]}` → `{tr['new'][:8]}` "
            f"| {len(tr['dropped'])}{'（截断）' if tr['truncated'] else ''} |"
        )
    lines.append("")
    lines.append("## 明细")
    lines.append("")
    lines.append("| # | commit | 提交时间 | 标题 | 归属 | 状态 | object | refs | journal push | 远端 blob |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, row in enumerate(result["dropped"], 1):
        subject = row["subject"].replace("|", "\\|")[:60]
        owner = row.get("owner") or OWNER_UNKNOWN
        lines.append(
            f"| {i} | `{row['sha'][:10]}` | {row['committed_at'][:19]} | {subject} "
            f"| `{owner}`({row.get('task') or '无任务号'}) | `{row['status']}` "
            f"| {'alive' if row['alive'] else 'GONE'} | {len(row['refs'])} | {len(row['journal_pushes'])} "
            f"| {row['remote_matched']}/{row['remote_compared']} |"
        )
    lines.append("")
    for i, row in enumerate(result["dropped"], 1):
        lines.append(f"### {i}. `{row['sha'][:10]}` {row['subject'][:80]}")
        lines.append("")
        lines.append(f"- 状态：`{row['status']}` — {STATUS_NOTE[row['status']]}")
        if row["files"]:
            lines.append(f"- 改动文件（{len(row['files'])}）：" + "、".join(f"`{p}`" for p in row["files"][:10]))
        if row["refs"]:
            lines.append("- 仍在 ref：" + "、".join(f"`{r}`" for r in row["refs"][:5]))
        if row["journal_pushes"]:
            lines.append(f"- push 记录：{row['journal_pushes'][0][:200]}")
        for tr in row["transitions"][:3]:
            lines.append(f"- 掉出点：{tr[:160]}")
        lines.append("")
    lines.append("## 口径与边界")
    lines.append("")
    lines.append("- 掉账 = `git rev-list <old> --not <new>`；只审 reflog 里 `reset` 开头的迁移。")
    lines.append("- reflog 默认 90 天过期，清掉之后的掉账本脚本看不见。")
    lines.append("- 只读：不 fetch、不 gc、不写 reflog；远端判断只读本地 remote-tracking ref。")
    lines.append("- `remote_content` 只证同路径同 blob，不证该提交被登记过；重登仍需按文件清单核归属。")
    lines.append("")
    return "\n".join(lines)


def self_check() -> int:
    """在临时仓库里跑一遍真路径：造两个提交 → reset HEAD~1 → 必须抓到掉账。"""
    with tempfile.TemporaryDirectory(prefix="git_drop_selfcheck_") as tmp:
        repo = Path(tmp)
        run_git(repo, "init", "-q", check=True)
        run_git(repo, "config", "user.email", "selfcheck@example.com", check=True)
        run_git(repo, "config", "user.name", "selfcheck", check=True)
        (repo / "a.txt").write_text("one\n", encoding="utf-8")
        run_git(repo, "add", "a.txt", check=True)
        run_git(repo, "commit", "-q", "-m", "first", check=True)
        (repo / "b.txt").write_text("two\n", encoding="utf-8")
        run_git(repo, "add", "b.txt", check=True)
        run_git(repo, "commit", "-q", "-m", "second-dropped", check=True)
        dropped = run_git(repo, "rev-parse", "HEAD", check=True).stdout.strip()
        run_git(repo, "reset", "--hard", "HEAD~1", check=True)
        result = audit(repo, journal=Path(tmp) / "none.jsonl", remote_ref=None)
        ok = (
            result["rc"] == 1
            and result["dropped_total"] == 1
            and result["dropped"][0]["sha"] == dropped
            and result["dropped"][0]["status"] == STATUS_DANGLING
        )
        print(
            f"[self-check] dropped={dropped[:8]} rc={result['rc']} "
            f"status={result['dropped'][0]['status'] if result['dropped'] else '-'}"
        )
        print("[self-check] PASS" if ok else "[self-check] FAIL")
        return 0 if ok else 4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="并发 reset 掉账审计（只读）")
    ap.add_argument("--repo", default=str(ROOT), help="仓库路径（默认本仓库）")
    ap.add_argument("--journal", default=str(JOURNAL_DEFAULT), help="journal.jsonl 路径")
    ap.add_argument("--kinds", default="reset", help="审计哪些 reflog 动作，逗号分隔（默认 reset）")
    ap.add_argument("--since", default=None, help="只看该时间（YYYY-MM-DD[THH:MM]）之后的迁移")
    ap.add_argument("--max-commits", type=int, default=MAX_COMMITS_DEFAULT, help="单次 reset 最多列多少 commit")
    ap.add_argument("--remote-ref", default=DEFAULT_REMOTE_REF, help="远端跟踪 ref（空串=不比对远端）")
    ap.add_argument("--show", type=int, default=SHOW_DEFAULT, help="文本输出列多少条明细")
    ap.add_argument("--by", default="", help="本路署名（如 q-580）：掉账提交的任务号 ≠ 它即 foreign，点名并 rc=1")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--md-out", default=None, help="额外写一份 markdown 报告")
    ap.add_argument("--self-check", action="store_true", help="临时仓库演练")
    args = ap.parse_args(argv)

    if args.self_check:
        return self_check()

    repo = Path(args.repo).resolve()
    kinds = tuple(k.strip().lower() for k in args.kinds.split(",") if k.strip())
    remote_ref = args.remote_ref.strip() or None
    try:
        result = audit(
            repo,
            journal=Path(args.journal),
            kinds=kinds,
            since=args.since,
            max_commits=args.max_commits,
            remote_ref=remote_ref,
            by=args.by.strip(),
        )
    except (GitError, OSError) as exc:
        print(f"CANNOT_RUN: {exc}", file=sys.stderr)
        return 3

    if args.md_out:
        out = Path(args.md_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_md(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_text(result, show=args.show))
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
