"""ops/push_rebuild_rehearsal.py — push 分叉重建预演（q-763）

一句话：在**仓外临时 worktree** 上，以 origin/main 为基，只重放本地真独有补丁
（patch-id 过滤，双份 463 条自动跳过），结束后印三条硬指标：

  1. 重放条数（base..新HEAD 的提交数，必须等于独有集条数）
  2. `git diff --shortstat 旧HEAD..新HEAD`（必须 ⊆ 远端 4 条独有补丁碰过的文件，
     行数在 +189/−47 量级 ±10）
  3. 最终 tree 与旧 HEAD 的 blob 差异清单

任一条不符 rc=1 并**自动清理临时 worktree**。全程不改 main、不 fetch、不 push、
不建持久分支（worktree 用 --detach）。

背景：reports/push_divergence_2026-12-08.md —— 远端 468 条里 463 条是本地已有补丁的
另一份 sha（patch-id 相同），本地真独有 254 条；远端真独有 4 条（18 文件 +189/−47）
必须留住，所以「旧HEAD vs 新HEAD」的树差应该恰好只剩那 4 条的效果。

设计取舍：
- 独有集判据用 `git cherry`（git 自带的 patch-id 等价判定），再用 `git patch-id --stable`
  **逐条复算**，patch-id 为空的提交（空提交）单独剔除，不混进独有集。
- 允许路径集不写死：从远端独有提交的 `git diff-tree` 现算（等同报告 §6 的 18 个文件），
  同时要求条数等于 `--expect-files`（默认 18），防止基线漂移后闸门悄悄放水。
- 只碰 `.git/worktrees/<tmp>/` 与对象库，不碰共享索引；因此不需要持 git 写锁。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_PRECONDITION = 2


class GitError(RuntimeError):
    pass


def git(*args: object, cwd: Path | str = ROOT, input_text: str | None = None,
        timeout: int = 600, env: dict | None = None) -> subprocess.CompletedProcess:
    """跑一条 git；不抛异常（调用方看 returncode），但超时会转成失败结果。"""
    try:
        return subprocess.run(
            ["git", *[str(a) for a in args]],
            cwd=str(cwd), capture_output=True, text=True,
            encoding="utf-8", errors="replace", input=input_text, timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            ["git", *[str(a) for a in args]], 124, str(exc.stdout or ""),
            f"timeout after {timeout}s")


def must_git(*args: object, cwd: Path | str = ROOT, timeout: int = 600) -> str:
    p = git(*args, cwd=cwd, timeout=timeout)
    if p.returncode != 0:
        raise GitError(f"git {' '.join(map(str, args))} rc={p.returncode}: "
                       f"{(p.stderr or p.stdout).strip()[:400]}")
    return p.stdout


# ---------------------------------------------------------------- 纯函数（可单测）

def resolve_commit(ref: str, cwd: Path | str = ROOT) -> str | None:
    """把引用解析成 commit sha；坏引用/非 commit 返回 None。"""
    p = git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=cwd)
    sha = (p.stdout or "").strip()
    return sha or None


CHERRY_LINE = re.compile(r"([+-])\s+([0-9a-f]{7,40})")


def parse_cherry_output(text: str) -> dict[str, list[str]]:
    """`git cherry` 输出 → {'plus': [...], 'minus': [...]}（plus=上游没有，minus=同补丁已在上游）。"""
    plus: list[str] = []
    minus: list[str] = []
    for line in text.splitlines():
        m = CHERRY_LINE.match(line.strip())
        if not m:
            continue
        (plus if m.group(1) == "+" else minus).append(m.group(2))
    return {"plus": plus, "minus": minus}


def split_unique(plus: list[str], patch_ids: dict[str, str]) -> dict[str, list]:
    """把 plus 集合按 patch-id 分成「真独有」与「空提交」。

    patch-id 为空 = 无 diff 的空提交，不算内容，不进重放集；
    patch-id 缺失（没算出来）也按空处理，避免空 sha 混进来。
    """
    unique: list[tuple[str, str]] = []
    empty: list[str] = []
    for sha in plus:
        pid = (patch_ids.get(sha) or "").strip()
        if pid:
            unique.append((sha, pid))
        else:
            empty.append(sha)
    return {"unique": unique, "empty": empty}


SHORTSTAT_RE = re.compile(
    r"(\d+)\s+files? changed"
    r"(?:,\s*(\d+)\s+insertions?\(\+\))?"
    r"(?:,\s*(\d+)\s+deletions?\(-\))?"
)


def parse_shortstat(text: str) -> dict[str, int]:
    """`git diff --shortstat` → {'files','inserted','deleted'}；空 diff 全 0。"""
    m = SHORTSTAT_RE.search(text or "")
    if not m:
        return {"files": 0, "inserted": 0, "deleted": 0}
    return {"files": int(m.group(1)),
            "inserted": int(m.group(2) or 0),
            "deleted": int(m.group(3) or 0)}


def tree_gate(changed_paths: list[str], shortstat: dict[str, int],
              allowed_paths: set[str], expect_inserted: int = 189,
              expect_deleted: int = 47, tol: int = 10) -> dict:
    """树闸：路径必须 ⊆ 允许集，行数落在期望值 ±tol。

    允许集是「远端独有提交碰过的文件」，旧HEAD→新HEAD 的差只应剩这部分效果；
    出现允许集之外的路径，说明重放丢了/多带了他人的活，一律判失败。
    """
    reasons: list[str] = []
    changed = {p for p in changed_paths if p}
    extra = sorted(changed - allowed_paths)
    if extra:
        head = extra[:6]
        reasons.append(f"越界路径 {len(extra)} 个（不在远端独有提交碰过的文件里）: "
                       + ", ".join(head) + (" …" if len(extra) > len(head) else ""))
    if not changed and (shortstat.get("inserted") or shortstat.get("deleted")):
        reasons.append("shortstat 有行数但路径为空——对账口径不可信")
    ins, dele = shortstat.get("inserted", 0), shortstat.get("deleted", 0)
    if abs(ins - expect_inserted) > tol:
        reasons.append(f"新增行 {ins}，期望 {expect_inserted}±{tol}")
    if abs(dele - expect_deleted) > tol:
        reasons.append(f"删除行 {dele}，期望 {expect_deleted}±{tol}")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "changed_files": len(changed),
        "allowed_files": len(allowed_paths),
        "changed_paths": sorted(changed),
        "inserted": ins,
        "deleted": dele,
    }


RAW_DIFF_RE = re.compile(r":(\d{6})\s+(\d{6})\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([A-Z])\s+(.*)")


def parse_raw_diff(text: str) -> list[dict]:
    """`git diff-tree -r --raw --no-abbrev` 输出 → blob 差异条目。"""
    out: list[dict] = []
    for line in (text or "").splitlines():
        m = RAW_DIFF_RE.match(line.strip())
        if not m:
            continue
        out.append({
            "old_mode": m.group(1), "new_mode": m.group(2),
            "old_blob": m.group(3), "new_blob": m.group(4),
            "status": m.group(5), "path": m.group(6),
        })
    return out


def split_patch_lines(patch_text: str) -> tuple[list[str], int]:
    """一段 `git show` 的 diff → (新增行文本, 删除行条数)。header 行（+++/---）不计。"""
    added: list[str] = []
    removed = 0
    for line in (patch_text or "").splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed += 1
    return added, removed


def append_union_text(base_text: str, added_lines: list[str]) -> str:
    """纯追加型冲突的并集解：保留 base 原内容，把本条补丁新增的行追加到文件尾。"""
    out = base_text if (not base_text or base_text.endswith("\n")) else base_text + "\n"
    return out + "\n".join(added_lines) + "\n"


def preflight(base_sha: str | None, head_sha: str | None,
              unique: list[tuple[str, str]], merges: list[str]) -> tuple[int, list[str]]:
    """起跑前闸：坏基址/同一提交/空集/独有集里有 merge 都直接拒绝（不起 worktree）。"""
    reasons: list[str] = []
    if not base_sha:
        reasons.append("坏基址：基准引用解析不到 commit（可能没 fetch 过 origin/main）")
    if not head_sha:
        reasons.append("坏基址：待重建的 HEAD 解析不到 commit")
    if reasons:
        return EXIT_PRECONDITION, reasons
    if base_sha == head_sha:
        return EXIT_PRECONDITION, [f"基址与 HEAD 是同一个提交 {base_sha[:8]}，没有可重建的分叉"]
    if merges:
        return EXIT_PRECONDITION, [f"独有集里有 {len(merges)} 个 merge 提交 "
                                   f"({', '.join(s[:8] for s in merges[:4])})，cherry-pick 的 -m 口径需人工定"]
    if not unique:
        return EXIT_GATE_FAIL, ["空集：没有可重放的独有补丁（分叉可能已消失或被别路追平）"]
    return EXIT_OK, []


def order_by_position(unique: list[tuple[str, str]], order_list: list[str]) -> list[tuple[str, str]]:
    """按真实提交顺序（旧→新）排独有集。

    2026-12-08 实测教训：`git cherry` 的行序不是可靠的新旧序（首跑把 HEAD 最新那条
    排在第 1 位，decisions_log 的上下文还没重建出来 → 立刻冲突）。顺序一律取自
    `git rev-list --reverse`。
    """
    pos = {sha: i for i, sha in enumerate(order_list)}
    missing = [sha for sha, _ in unique if sha not in pos]
    if missing:
        raise GitError(f"独有集有 {len(missing)} 条不在 rev-list 区间里（区间口径不一致）: "
                       f"{', '.join(s[:8] for s in missing[:4])}")
    return sorted(unique, key=lambda t: pos[t[0]])


def order_unique(unique: list[tuple[str, str]], base: str, head: str,
                 cwd: Path | str = ROOT) -> list[tuple[str, str]]:
    rev = must_git("rev-list", "--no-merges", "--reverse", f"{base}..{head}", cwd=cwd)
    return order_by_position(unique, [ln.strip() for ln in rev.splitlines() if ln.strip()])


# ---------------------------------------------------------------- git 侧计算

def commit_patch_id(sha: str, cwd: Path | str = ROOT) -> str:
    show = git("show", "--no-color", "--format=", sha, cwd=cwd)
    if show.returncode != 0:
        return ""
    pid = git("patch-id", "--stable", cwd=cwd, input_text=show.stdout)
    first = (pid.stdout or "").strip().splitlines()
    return first[0].split()[0] if first and first[0].strip() else ""


def patch_id_map(range_spec: str, cwd: Path | str = ROOT, timeout: int = 300) -> dict[str, str]:
    """一次 `git log -p | git patch-id --stable` 拿整个区间的 {sha: patch-id}。

    注：不能在本进程里用 ThreadPoolExecutor——本仓根目录跑脚本时 `ops/` 会进
    sys.path，`ops/queue.py` 会遮蔽标准库 queue（2026-12-08 实测 AttributeError:
    SimpleQueue）。单进程一次管道既避开这个坑，也比 254 次 fork 快。
    """
    log = git("log", "--no-merges", "-p", "--format=commit %H", range_spec,
              cwd=cwd, timeout=timeout)
    if log.returncode != 0:
        return {}
    pid = git("patch-id", "--stable", cwd=cwd, input_text=log.stdout, timeout=timeout)
    mapping: dict[str, str] = {}
    for line in (pid.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-f]{40}", parts[1]):
            mapping[parts[1]] = parts[0]
    return mapping


def classify(base: str, head: str, cwd: Path | str = ROOT, log=print) -> dict:
    """本地侧分类：plus=上游没有（候选独有），minus=同补丁已在上游（双份）。"""
    raw = must_git("cherry", base, head, cwd=cwd)
    parsed = parse_cherry_output(raw)
    plus = parsed["plus"]
    pids = patch_id_map(f"{base}..{head}", cwd) if plus else {}
    missing = [s for s in plus if s not in pids]
    for sha in missing:  # 兜底：逐条复算（空提交拿不到 patch-id 就走这里）
        pids[sha] = commit_patch_id(sha, cwd)
    split = split_unique(plus, pids)
    log(f"分类：候选独有 {len(plus)}｜双份跳过 {len(parsed['minus'])}｜空提交 {len(split['empty'])}"
        f"｜patch-id 复算 {len(plus) - len(missing)}+{len(missing)} 逐条")
    return {"unique": split["unique"], "empty": split["empty"],
            "duplicate": len(parsed["minus"]), "candidates": len(plus)}


def remote_only_commits(base: str, head: str, cwd: Path | str = ROOT) -> list[str]:
    """远端侧独有提交（base 有、head 没有），用于现算允许路径集。"""
    raw = must_git("cherry", head, base, cwd=cwd)
    return parse_cherry_output(raw)["plus"]


def files_of_commits(shas: list[str], cwd: Path | str = ROOT) -> set[str]:
    files: set[str] = set()
    for sha in shas:
        out = must_git("diff-tree", "-r", "--no-commit-id", "--name-only", "--root", sha, cwd=cwd)
        files.update(p.strip() for p in out.splitlines() if p.strip())
    return files


def merge_commits_in(range_spec: str, cwd: Path | str = ROOT) -> list[str]:
    out = git("rev-list", "--merges", range_spec, cwd=cwd)
    if out.returncode != 0:
        return []
    return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]


def blob_diff(old: str, new: str, cwd: Path | str = ROOT) -> list[dict]:
    out = must_git("diff-tree", "-r", "--no-commit-id", "--raw", "--no-abbrev", old, new, cwd=cwd)
    return parse_raw_diff(out)


# ---------------------------------------------------------------- 预演主流程

def _cleanup_worktree(wt: Path, holder: Path, log=print) -> None:
    if wt.exists():
        r = git("worktree", "remove", "--force", "--force", str(wt))
        if r.returncode != 0:
            log(f"[cleanup] worktree remove rc={r.returncode}: {(r.stderr or '').strip()[:200]}")
    git("worktree", "prune")
    shutil.rmtree(holder, ignore_errors=True)


def _try_append_union(sha: str, wt: Path, base_sha: str, cwd, path: str, log=print) -> bool:
    """冲突文件恰好只有 path、且该提交对 path 是**纯追加**时，按并集解并 --continue。

    只解这一种形态（追加型 ini/env 块），其余冲突一律不碰——预演的价值是暴露冲突，
    不是替人改内容。解完的 tree 还会被树闸独立复核。
    """
    unmerged = [ln.strip() for ln in
                git("diff", "--name-only", "--diff-filter=U", cwd=wt).stdout.splitlines() if ln.strip()]
    if unmerged != [path]:
        return False
    try:
        patch = git("show", "--no-color", "--format=", sha, "--", path, cwd=cwd)
        added, removed = split_patch_lines(patch.stdout)
        if removed or not added:
            return False
        base_text = must_git("show", f"{base_sha}:{path}", cwd=cwd)
        target = Path(wt) / path
        target.write_text(append_union_text(base_text, added), encoding="utf-8")
    except (GitError, OSError):
        return False
    git("add", path, cwd=wt)
    cont = git("cherry-pick", "--continue", cwd=wt, timeout=120,
               env=dict(os.environ, GIT_EDITOR="true"))
    ok = cont.returncode == 0 and not git("status", "--porcelain", cwd=wt).stdout.strip()
    if ok:
        log(f"  冲突解（append-union）{sha[:8]} {path}：base 原文 + 追加 {len(added)} 行")
    return ok


def rehearse(base: str = "origin/main", head: str = "HEAD", *, keep: bool = False,
             expect_files: int = 18, expect_inserted: int = 189,
             expect_deleted: int = 47, tol: int = 10, cwd: Path | str = ROOT,
             resolve_append_union: str | None = None, log=print) -> dict:
    """跑一次预演。返回 {rc, metrics, reasons, ...}；不改 main/fetch/push。"""
    cwd = Path(cwd)
    result: dict = {"base": base, "head": head, "rc": EXIT_PRECONDITION,
                    "metrics": {}, "reasons": [], "worktree": None}
    base_sha = resolve_commit(base, cwd)
    head_sha = resolve_commit(head, cwd)
    unique: list[tuple[str, str]] = []
    if base_sha and head_sha and base_sha != head_sha:
        log(f"基址 {base}={base_sha[:8]}｜旧HEAD {head}={head_sha[:8]}")
        cls = classify(base_sha, head_sha, cwd=cwd, log=log)
        unique = cls["unique"]
        result["classified"] = {"unique": len(unique), "duplicate": cls["duplicate"],
                                "empty": len(cls["empty"])}
    merges = merge_commits_in(f"{base_sha}..{head_sha}", cwd) if base_sha and head_sha else []
    rc, reasons = preflight(base_sha, head_sha, unique, merges)
    if rc != EXIT_OK:
        result["rc"] = rc
        result["reasons"] = reasons
        if head_sha and base_sha and base_sha != head_sha and not merges and not unique:
            result["metrics"] = {"replayed": 0, "shortstat": "0 files changed",
                                 "blob_diff": []}
        return result

    allowed = files_of_commits(remote_only_commits(base_sha, head_sha, cwd), cwd)
    log(f"允许路径集：{len(allowed)} 个文件（来自远端独有提交）")
    if len(allowed) != expect_files:
        result["rc"] = EXIT_GATE_FAIL
        result["reasons"] = [f"允许路径集 {len(allowed)} 个，期望 {expect_files} 个——基线漂移，先重跑分叉报告"]
        result["metrics"] = {"replayed": 0, "shortstat": "0 files changed", "blob_diff": []}
        return result

    holder = Path(tempfile.mkdtemp(prefix="aqs_push_rebuild_"))
    wt = holder / "wt"
    if cwd.resolve() in wt.resolve().parents or wt.resolve() == cwd.resolve():
        shutil.rmtree(holder, ignore_errors=True)
        raise GitError("临时 worktree 落在了仓库内，拒绝执行")
    add = git("worktree", "add", "--detach", "--force", str(wt), base_sha, cwd=cwd)
    if add.returncode != 0:
        shutil.rmtree(holder, ignore_errors=True)
        result["rc"] = EXIT_PRECONDITION
        result["reasons"] = [f"worktree add 失败: {(add.stderr or add.stdout).strip()[:300]}"]
        return result
    result["worktree"] = str(wt)
    replayed = 0
    resolved: list[dict] = []
    result["resolved"] = resolved
    try:
        ordered = order_unique(unique, base_sha, head_sha, cwd)
        total = len(ordered)
        for i, (sha, _pid) in enumerate(ordered, 1):
            p = git("cherry-pick", "--no-gpg-sign", sha, cwd=wt, timeout=180)
            if (p.returncode != 0 and resolve_append_union
                    and _try_append_union(sha, wt, base_sha, cwd, resolve_append_union, log)):
                resolved.append({"sha": sha, "path": resolve_append_union,
                                 "mode": "append-union"})
                replayed += 1
                continue
            if p.returncode != 0:
                conflict_paths = [ln.strip() for ln in
                                  git("diff", "--name-only", "--diff-filter=U", cwd=wt).stdout.splitlines()
                                  if ln.strip()]
                git("cherry-pick", "--abort", cwd=wt)
                subject = (must_git("show", "-s", "--format=%s", sha, cwd=cwd) or "").strip()[:60]
                err_tail = [ln for ln in (p.stderr or p.stdout).strip().splitlines()
                            if not ln.startswith("hint:")][-4:]
                result["rc"] = EXIT_GATE_FAIL
                result["reasons"] = [
                    f"cherry-pick 冲突/失败 @{sha[:8]}（第 {i}/{total} 条，{subject}；"
                    f"冲突文件 {', '.join(conflict_paths) or '无'}）",
                    *err_tail,
                    "已 cherry-pick --abort 并清理临时 worktree；main 未动",
                ]
                result["metrics"] = {"replayed": replayed, "failed_at": sha,
                                     "conflict_paths": conflict_paths}
                return result
            replayed += 1
            if i % 25 == 0 or i == total:
                log(f"  重放 {i}/{total}")
        wt_head = must_git("rev-parse", "HEAD", cwd=wt).strip()
        commits = int(must_git("rev-list", "--count", f"{base_sha}..{wt_head}", cwd=wt).strip())
        shortstat_text = must_git("diff", "--shortstat", head_sha, wt_head, cwd=wt).strip()
        shortstat = parse_shortstat(shortstat_text)
        changed = [p for p in must_git("diff", "--name-only", head_sha, wt_head, cwd=wt).splitlines() if p.strip()]
        gate = tree_gate(changed, shortstat, allowed, expect_inserted, expect_deleted, tol)
        blobs = blob_diff(head_sha, wt_head, cwd=wt)
        result["metrics"] = {
            "replayed": replayed,
            "commits_base_to_new": commits,
            "new_head": wt_head,
            "shortstat": shortstat_text or "0 files changed",
            "shortstat_parsed": shortstat,
            "blob_diff": blobs,
            "gate": gate,
        }
        log("三条硬指标：")
        log(f"  1) 重放条数 = {replayed}（base..新HEAD 提交数 {commits}）")
        log(f"  2) shortstat 旧HEAD..新HEAD = {shortstat_text or '0 files changed'}")
        log(f"  3) blob 差异 {len(blobs)} 条：")
        for b in blobs:
            log(f"     {b['status']} {b['path']}  {b['old_blob'][:10]}→{b['new_blob'][:10]}")
        if commits != replayed:
            gate["ok"] = False
            gate["reasons"].append(f"base..新HEAD 提交数 {commits} ≠ 重放条数 {replayed}")
        if not blobs and (shortstat["files"] or shortstat["inserted"]):
            gate["ok"] = False
            gate["reasons"].append("shortstat 有变化但 blob 差异为空")
        result["rc"] = EXIT_OK if gate["ok"] else EXIT_GATE_FAIL
        result["reasons"] = gate["reasons"]
        return result
    finally:
        if keep and result.get("worktree"):
            log(f"[keep] 临时 worktree 保留在 {wt}（--keep 指定）")
        else:
            _cleanup_worktree(wt, holder, log=log)
            result["worktree"] = None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="push 分叉重建预演：仓外临时 worktree 只重放独有补丁 + 树闸对账（只读 main）")
    ap.add_argument("--base", default="origin/main", help="基址引用（默认 origin/main，不 fetch）")
    ap.add_argument("--head", default="HEAD", help="待重建的本地引用（默认 HEAD）")
    ap.add_argument("--keep", action="store_true", help="成功后保留临时 worktree（默认总是清理）")
    ap.add_argument("--expect-files", type=int, default=18)
    ap.add_argument("--expect-inserted", type=int, default=189)
    ap.add_argument("--expect-deleted", type=int, default=47)
    ap.add_argument("--tol", type=int, default=10, help="行数容差（同文件相邻 hunk，默认 ±10）")
    ap.add_argument("--resolve-append-union", default=None, metavar="PATH",
                    help="显式声明：仅当冲突文件恰是该 PATH 且本条补丁为纯追加时，按并集解"
                         "（base 原文 + 追加行），并在输出里逐条记录；其他冲突一律不碰")
    ap.add_argument("--json", default=None, help="把结果写到该 JSON 路径（便于报告引用）")
    ap.add_argument("--quiet", action="store_true", help="只印三条硬指标与结论")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        if not args.quiet or msg.startswith(("  1)", "  2)", "  3)", "     ")):
            print(msg, flush=True)

    res = rehearse(args.base, args.head, keep=args.keep, expect_files=args.expect_files,
                   expect_inserted=args.expect_inserted, expect_deleted=args.expect_deleted,
                   tol=args.tol, resolve_append_union=args.resolve_append_union, log=log)
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    m = res.get("metrics") or {}
    if res["rc"] == EXIT_OK:
        print("PASS 重建预演通过：树差恰好只剩远端独有补丁的效果，可安全追平（本工具不 push）")
    elif res["rc"] == EXIT_GATE_FAIL:
        print("FAIL 重建预演未通过（rc=1，临时 worktree 已清理，main 未动）")
    else:
        print("REFUSED 预演前置不成立（rc=2，未创建 worktree）")
    for r in res.get("reasons") or []:
        if r:
            print(f"  - {r}")
    for r in res.get("resolved") or []:
        print(f"  已解冲突：{r['sha'][:8]} {r['path']}（{r['mode']}）")
    if m:
        print(f"  重放条数={m.get('replayed')}｜shortstat={m.get('shortstat')}")
    return int(res["rc"])


if __name__ == "__main__":
    sys.exit(main())
