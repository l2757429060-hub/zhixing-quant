"""提交护栏：只提交本路 files，独立临时索引物理隔离，扫走/越界出告警（q-200 / 隔离改造）。

今天已经踩了同一个坑好几次：8 路 tick 共用同一个 ``.git/index``，
别人半成品已经 ``git add`` 进去，本路一条 ``git commit`` 就顺手带走（q-175/q-186/q-199 都是靠
``--no-verify -- <paths>`` 事后核对才发现）；更严重的一次（2026-12-07 B2 线）：本路准备好的
两个文件被并发提交 ``66f4e18`` 扫入 HEAD，归属和留痕整体错位。问题不在「忘了带 paths」，而在于：

1. **路径对不对没人验**：agent 报的 files 与 queue.json 里的 ``files`` 是否一致，没有强制检查；
2. **暂存区是共享的**：只要不用隔离索引/显式 pathspec，就会把别人的条目带进提交；
3. **加锁范围不完整**：add / commit / push 三段分开做，中间会被别的 tick 插进来。

本脚本把这几件事收成一条命令（``check`` 只判不写，``commit`` 锁内跑完）：

```
python ops/tick_commit.py check  --id q-200 --paths ops/tick_commit.py tests/test_tick_commit.py
python ops/tick_commit.py commit --id q-200 --paths ops/tick_commit.py tests/test_tick_commit.py \
       --message "feat(ops): ..." [--push] [--dry-run]
# 不带 --id 的统一入口：纯显式 pathspec，不对照队列清单（自测/补丁场景）
python ops/tick_commit.py commit --paths a.py b.py -m "..."
```

规则（写死，不随调用方口味改）：

- 带 ``--id`` 时：``--paths`` 必须是 queue.json 里该任务 ``files`` 的子集；多出来一条 → 退出码 3，不写仓库；
- 不带 ``--id`` 时：跳过队列校验，``--paths`` 即为显式提交清单（不许为空、不许重复）；
- **独立临时索引**：``GIT_INDEX_FILE`` 指向本路专属临时文件，先 ``read-tree HEAD`` 再 ``add``，
  add + commit 全程不碰共享 ``.git/index``——物理上不可能把别路已暂存的文件带走；提交后清理临时索引；
- ``add → commit_scale check --paths → commit`` 三步都在 ``ops/gitlock`` 写锁内，
  ``--push`` 时推送也在锁内（API 推送脚本，HTTPS git 端点走不通）；
- **索引来源必须干净（q-477）**：临时索引路径先删后建，绝不拷贝/播种共享 ``.git/index``；
  ``read-tree HEAD`` 之后立刻核对条目数与 ``ls-tree -r HEAD`` 相等，不等就判「索引被污染」直接拒；
- **提交前越界拦截（q-477）**：``git diff-index --cached --name-only HEAD``（临时索引）必须 ⊆ ``--paths``，
  多出任何一条（含删除）→ 不建提交，rc≠0 拒绝；
- **提交后自检（q-477）**：提交文件集合 ⊆ ``--paths``，越界时撤销自己的提交并 rc≠0（不再只 WARN 放行）；
- **提交后回写共享索引的本路条目（q-485）**：``git reset -q HEAD -- <paths>`` 只对齐这几条，
  别的路径一条不碰。不回写的话，新文件进了 HEAD 但共享索引没有它，``git status`` 会把它显示成
  staged 的 ``D``，下一次谁跑裸 ``git commit`` 就把本路新文件删掉（2026-12-07 12:59 实测
  ``tests/test_tick_commit_isolated.py``：提交成功却显示成待删除）；
- 另一类只告警：本路想提交的文件在 HEAD 已是当前内容、上次提交号不是自己（可能已被他人提交带走）；
- **空 diff 拒提交（q-485）**：本路 paths 相对 HEAD 一条改动都没有 → 不建提交、`rc=4 EMPTY`，
  journal 记一条 `commit_empty_refused`，并逐路径打「归属提示」（`git log -1` 的 sha/作者/日期）。
  空 tree 的 commit 在 GitHub 上必 422，一次空提交能把后面整条推送链卡死（8bf6079 实测）。
- ``--dry-run`` 只打印将要执行的命令，不 add、不 commit、不推。

``--push`` 缺 ``GH_TOKEN`` 时（q-280）：自动 ``git credential fill`` 取一次 token，
只注入推送子进程的 env——**不写文件、不打印**；已有 ``GH_TOKEN`` 时一次都不调 credential；
取不到才 rc≠0 并报「缺 GH_TOKEN」。credential 调用强制非交互（``GIT_TERMINAL_PROMPT=0`` /
``GCM_INTERACTIVE=never``）并带超时，避免无人值守 tick 卡在登录弹窗上。

样本外无意义：这是工程护栏，不碰策略与回测口径。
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
import time
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

QUEUE_PATH = PROJECT_ROOT / "ops" / "queue.json"
PUSH_SCRIPT = Path(os.environ.get(
    "ASTOCK_PUSH_SCRIPT",
    r"C:\Users\user\AppData\Local\doubao_cli\agent_mode\3230834229264240\workspace\push_via_api.py"))
RC_OK = 0
RC_FAIL = 1
RC_SCALE = 3
# q-485：本路路径相对 HEAD 一个改动都没有 —— 不是「提交成功」，是「没东西可交」。
# 以前这里返回 0，调用方接着就推送：空 tree 的 commit 在 GitHub 上必 422，
# 一次空提交能把后面整条推送链卡死（8bf6079 实测）。单开一个码，让上层能区分。
RC_EMPTY = 4

# 推送 token 的兜底来源（q-280）：环境变量优先，缺了才问 git credential
CRED_HOST = "github.com"
CRED_TIMEOUT_SEC = 30

# 最近一次 commit 产生的告警（测试/上层可读；每次 commit 开头清空）
COMMIT_WARNINGS: list[str] = []

# 瞬态锁竞争：ref/index 锁被别人短暂占住，隔一会儿重试通常能过；非锁类错误不重试
_TRANSIENT_LOCK_RE = re.compile(
    r"cannot lock ref|index\.lock|file exists|is at .* but expected|unable to create",
    re.IGNORECASE)
COMMIT_RETRIES = 1


class IsolationError(RuntimeError):
    """临时索引不干净 / 提交越界：必须中止提交，不许放行（q-477）。"""


def token_from_git_credential(repo: Path, *, host: str = CRED_HOST,
                              runner: Any = None, timeout: int = CRED_TIMEOUT_SEC,
                              base_env: dict[str, str] | None = None) -> str | None:
    """``git credential fill`` 取 password；取不到返回 None。

    非交互 + 超时：无人值守 tick 不能卡在 credential manager 的登录窗口上。
    返回值只在内存里，绝不打印、不落盘。
    """
    env = dict(os.environ if base_env is None else base_env)
    env["GIT_TERMINAL_PROMPT"] = "0"   # 不弹终端提示
    env["GCM_INTERACTIVE"] = "never"   # GCM 不弹 GUI
    payload = f"protocol=https\nhost={host}\n\n"
    run = runner or subprocess.run
    try:
        proc = run(["git", "credential", "fill"], cwd=str(repo), input=payload,
                   capture_output=True, text=True, env=env, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    for line in (getattr(proc, "stdout", "") or "").splitlines():
        key, sep, val = line.partition("=")
        if sep and key.strip() == "password":
            return val.strip() or None
    return None


def resolve_push_token(repo: Path, *, env: dict[str, str] | None = None,
                       runner: Any = None) -> tuple[str | None, str]:
    """返回 (token, 来源)；来源 ``env`` / ``credential`` / ``missing``。

    ``env`` 里已有 GH_TOKEN 就直接用，一次 credential 调用都不发。
    """
    environ = os.environ if env is None else env
    token = (environ.get("GH_TOKEN") or "").strip()
    if token:
        return token, "env"
    token = token_from_git_credential(repo, runner=runner, base_env=dict(environ))
    if token:
        return token, "credential"
    return None, "missing"


def _norm(path: str) -> str:
    return str(Path(path)).replace("\\", "/").lstrip("./")


def task_files(task_id: str, queue_path: Path = QUEUE_PATH) -> list[str]:
    """队列里该任务声明的独占文件（认领时可能被 --files 覆盖成更细清单）。"""
    blob = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    for item in blob.get("items", []):
        if item.get("id") == task_id:
            return [_norm(p) for p in (item.get("files") or [])]
    raise KeyError(f"队列里没有任务 {task_id}")


def validate(task_id: str, paths: Sequence[str],
             queue_path: Path = QUEUE_PATH) -> dict[str, Any]:
    """paths 必须是该任务 files 的子集；多出来的直接拒。"""
    declared = [_norm(str(p)) for p in paths]
    allowed = task_files(task_id, queue_path)
    extra = [p for p in declared if p not in allowed]
    missing = [p for p in allowed if p not in declared]
    dup = len(declared) != len(set(declared))
    ok = bool(declared) and not extra and not dup
    return {
        "id": task_id,
        "declared": declared,
        "allowed": allowed,
        "extra": extra,
        "missing": missing,
        "duplicate": dup,
        "ok": ok,
        "reason": ("空 paths" if not declared else
                   f"越界路径 {extra}" if extra else
                   "paths 有重复" if dup else "ok"),
    }


def validate_free(paths: Sequence[str]) -> dict[str, Any]:
    """无队列对照的显式 pathspec 校验：只查非空、不重复。"""
    declared = [_norm(str(p)) for p in paths]
    dup = len(declared) != len(set(declared))
    ok = bool(declared) and not dup
    return {"declared": declared, "ok": ok,
            "reason": "空 paths" if not declared else ("paths 有重复" if dup else "ok")}


def _git(repo: Path, *args: str, check: bool = True,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True,
                          check=check, env=env)


_GITLOCK = Path(__file__).resolve().parent / "gitlock.py"


def _lock(repo: Path, by: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(_GITLOCK),
                           "acquire", "--by", by], cwd=str(repo), capture_output=True, text=True)


def _unlock(repo: Path) -> None:
    subprocess.run([sys.executable, str(_GITLOCK), "release"],
                   cwd=str(repo), capture_output=True, text=True, check=False)


def _head_blob(repo: Path, path: str) -> str | None:
    """HEAD 里该路径的 blob 哈希；新文件（HEAD 不存在）返回 None。"""
    proc = _git(repo, "rev-parse", f"HEAD:{path}", check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _worktree_blob(repo: Path, path: str) -> str | None:
    proc = _git(repo, "hash-object", "--", path, check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _last_commit_for(repo: Path, path: str) -> str:
    proc = _git(repo, "log", "-1", "--format=%H", "--", path, check=False)
    return proc.stdout.strip()


def _sweep_check_before(repo: Path, paths: Sequence[str]) -> None:
    """提交前预判：文件在 HEAD 已是当前内容、上次提交不是自己 → 可能已被他人带走。

    真实事故（2026-12-07 B2）：本路备好的两个文件被并发提交 66f4e18 扫入 HEAD，
    工作区与 HEAD 一致，本路再提交时没有任何 diff。这里把这个信号显式打成 WARN。
    """
    for path in paths:
        head_blob = _head_blob(repo, path)
        work_blob = _worktree_blob(repo, path)
        if head_blob is None or work_blob is None:
            continue
        if head_blob != work_blob:
            continue
        last = _last_commit_for(repo, path)
        short = last[:7] if last else "未知"
        msg = (f"WARN: 你的 {path} 在 HEAD 已是当前内容（上次提交 {short}）；"
               f"若你本意是改动它，可能已被他人提交带走，归属/留痕请核对")
        COMMIT_WARNINGS.append(msg)
        print(msg)


def _ownership_hint(repo: Path, paths: Sequence[str]) -> list[str]:
    """空 diff 时给出「谁把它带走的」：逐路径取最后一次提交的 sha/作者/日期。

    只对「工作区内容 == HEAD 内容」的路径给线索；HEAD 没有该路径（新文件却没进树）
    说明是 add 没生效或文件被删了，交给调用方看 WARN。
    """
    out: list[str] = []
    for path in paths:
        head_blob = _head_blob(repo, path)
        work_blob = _worktree_blob(repo, path)
        if head_blob is None or work_blob is None or head_blob != work_blob:
            continue
        proc = _git(repo, "log", "-1", "--format=%h %an %ad", "--date=short", "--", path,
                    check=False)
        who = (proc.stdout or "").strip() or "未知提交"
        out.append(f"{path} 已在 {who}（本路无 diff，疑似被该提交带走）")
    return out


def _journal_empty_refused(repo: Path, task_id: str | None, paths: Sequence[str],
                           ownership: Sequence[str], *, runner: Any = None) -> None:
    """journal 记一条 commit_empty_refused；journal 坏了也不能让拒提交变成抛异常。"""
    detail = ("EMPTY 拒提交：本路路径相对 HEAD 无改动｜" +
              ("；".join(ownership) if ownership else "；".join(paths)))[:300]
    actor = f"tick:{task_id}" if (task_id or "").startswith("q-") else "tick:free"
    cmd = [sys.executable, str(repo / "ops" / "journal.py"), "log",
           "--action", "commit_empty_refused", "--actor", actor,
           "--target", ",".join(paths)[:200], "--detail", detail]
    if task_id:
        cmd += ["--task", task_id]
    run = runner or subprocess.run
    try:
        run(cmd, cwd=str(repo), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _shared_index_path(repo: Path) -> Path:
    """共享索引的绝对路径（``git rev-parse --git-path index``，兼容 worktree/submodule）。"""
    proc = _git(repo, "rev-parse", "--git-path", "index", check=False)
    raw = (proc.stdout or "").strip() or ".git/index"
    return Path(raw if Path(raw).is_absolute() else repo / raw).resolve()


def _fresh_index_env(repo: Path, index_file: Path) -> dict[str, str]:
    """给临时索引起一个「绝不存在」的路径，再把 GIT_INDEX_FILE 指过去。

    q-477：实测事故是隔离索引被共享 ``.git/index`` 的内容带进来，提交把别路的
    条目（乃至删除）一起带走。这里做两道闸：
    1) 临时索引文件先 unlink，绝不复用磁盘上已有内容（哪怕 mkdtemp 撞名）；
    2) 指过去的路径若解析后等于共享索引，直接拒——从根上排除「写的就是共享索引」。
    这样子进程拿到的索引只能靠 ``read-tree HEAD`` 自己长出条目。
    """
    shared = _shared_index_path(repo)
    target = Path(index_file)
    # 先比路径再动文件：指错到共享索引时只拒，绝不能先把共享索引 unlink 掉
    if target.resolve() == shared or target.resolve() == shared.parent:
        raise IsolationError(f"临时索引路径与共享索引相同：{target}（拒绝提交）")
    if target.exists() or target.is_symlink():
        target.unlink()
    env = dict(os.environ)
    env["GIT_INDEX_FILE"] = str(target)
    # 别让 GIT_WORK_TREE / 只读索引类环境变量把口径带偏
    env.pop("GIT_WORK_TREE", None)
    return env


def _tree_entry_count(repo: Path, rev: str = "HEAD") -> int:
    proc = _git(repo, "ls-tree", "-r", rev, check=False)
    if proc.returncode != 0:
        raise IsolationError(f"ls-tree {rev} 失败：{proc.stderr.strip()}")
    return len([ln for ln in proc.stdout.splitlines() if ln.strip()])


def _index_entry_count(repo: Path, env: dict[str, str]) -> int:
    proc = _git(repo, "ls-files", "--stage", check=False, env=env)
    if proc.returncode != 0:
        raise IsolationError(f"ls-files 失败：{proc.stderr.strip()}")
    return len([ln for ln in proc.stdout.splitlines() if ln.strip()])


def _staged_vs_head(repo: Path, env: dict[str, str]) -> list[str]:
    """临时索引相对 HEAD 的改动清单（A/M/D 都算），用来拦越界条目。"""
    proc = _git(repo, "diff-index", "--cached", "--name-only", "HEAD", check=False, env=env)
    if proc.returncode != 0:
        raise IsolationError(f"diff-index --cached 失败：{proc.stderr.strip()}")
    return [_norm(ln) for ln in proc.stdout.splitlines() if ln.strip()]


def _sync_shared_index(repo: Path, paths: Sequence[str]) -> None:
    """提交成功后把共享索引里「本路这几条」对齐到新 HEAD，别的路径一条不碰。

    隔离索引的副作用（q-485 实测）：新文件经 commit-tree 进 HEAD 后，共享 ``.git/index``
    没有它，``git status`` 把它显示成 staged 的 ``D``——下一次谁跑裸 ``git commit``
    就会删掉本路刚提交的文件（2026-12-07 12:59 实测 ``tests/test_tick_commit_isolated.py``）。
    ``git reset -q HEAD -- <paths>`` 只重写这几条索引条目，做不到就只告警不阻断。
    """
    proc = _git(repo, "reset", "-q", "HEAD", "--", *paths, check=False)
    if proc.returncode != 0:
        msg = f"WARN: 共享索引里本路路径没对齐（git reset 失败）：{(proc.stderr or proc.stdout).strip()}"
        COMMIT_WARNINGS.append(msg)
        print(msg)


def _isolated_commit(repo: Path, paths: Sequence[str], message: str) -> dict[str, Any]:
    """用独立临时索引完成 add + commit，全程不碰共享 ``.git/index``。

    步骤：私有临时目录建**全新**索引 → ``read-tree HEAD`` → 核对条目数 == HEAD 树条目数
    （不等即说明索引被污染，拒）→ 按显式 pathspec ``add`` → 核对暂存改动 ⊆ paths（越界拒）
    → ``write-tree`` → ``commit-tree`` → ``update-ref HEAD`` → 提交后校验文件集合 ⊆ paths
    （越界则撤销本次提交并 rc≠0）。返回 ``{"head":..., "files":[...], "warnings":[...]}``。
    """
    tmpdir = Path(tempfile.mkdtemp(prefix="astock-gitidx-"))
    index_file = tmpdir / "index"
    env = _fresh_index_env(repo, index_file)
    declared = [_norm(p) for p in paths]
    declared_set = set(declared)
    # 先做「可能被带走」的自检：空 diff 与正常提交都要这条线索（q-485 要归属提示）
    _sweep_check_before(repo, declared)
    try:
        if _index_entry_count(repo, env) != 0:
            raise IsolationError("新建的临时索引不是空的（来源不干净，拒绝提交）")

        base = _git(repo, "read-tree", "HEAD", check=False, env=env)
        if base.returncode != 0:
            raise IsolationError(f"read-tree HEAD 失败：{(base.stderr or base.stdout).strip()}")

        head_tree = _tree_entry_count(repo, "HEAD")
        got = _index_entry_count(repo, env)
        if got != head_tree:
            raise IsolationError(
                f"临时索引条目数 {got} != HEAD 树 {head_tree}：索引疑似被共享 .git/index 污染，拒绝提交")

        added = _git(repo, "add", "--", *declared, check=False, env=env)
        if added.returncode != 0:
            raise IsolationError(f"git add 失败：{added.stderr.strip()}")

        staged = _staged_vs_head(repo, env)
        extra = [p for p in staged if p not in declared_set]
        if extra:
            raise IsolationError(f"临时索引出现非本路条目：{extra}（越界，拒绝提交）")
        if not staged:
            ownership = _ownership_hint(repo, declared)
            msg = ("EMPTY: 本路路径相对 HEAD 无改动，不建空提交"
                   "（空 tree 的 commit 会在 GitHub 上报 422，卡死后续推送链）")
            COMMIT_WARNINGS.append(msg)
            print(msg)
            for line in ownership:
                COMMIT_WARNINGS.append("归属：" + line)
                print("归属：" + line)
            return {"empty": True, "head": None, "files": [], "ownership": ownership,
                    "warnings": list(COMMIT_WARNINGS)}

        # 显式建提交：write-tree 从临时索引出树 → commit-tree 建提交 → update-ref 挪 HEAD。
        # 不走 `git commit`：它在并发下会回写/刷新共享索引并内部重读 HEAD，
        # 多一路并发就可能把别路新文件从树里挤掉（实测 8 路出现跨文件删除/混入）。
        tree = _git(repo, "write-tree", check=False, env=env)
        if tree.returncode != 0:
            raise IsolationError(f"git write-tree 失败：{tree.stderr.strip()}")
        tree_oid = tree.stdout.strip()
        parent = _git(repo, "rev-parse", "HEAD", check=False).stdout.strip()

        new_commit = None
        for attempt in range(COMMIT_RETRIES):
            new_commit = _git(repo, "commit-tree", tree_oid, "-p", parent, "-m", message,
                              check=False, env=env)
            if new_commit.returncode == 0:
                break
            combined = (new_commit.stdout + new_commit.stderr).lower()
            if not _TRANSIENT_LOCK_RE.search(combined):
                break
            time.sleep(0.2 * (attempt + 1))
        if new_commit.returncode != 0:
            raise IsolationError(
                f"git commit-tree 失败：{(new_commit.stdout + new_commit.stderr).strip()}")

        commit_oid = new_commit.stdout.strip()
        upd = _git(repo, "update-ref", "HEAD", commit_oid, check=False, env=env)
        if upd.returncode != 0:
            raise IsolationError(f"git update-ref 失败：{upd.stderr.strip()}")

        show = _git(repo, "show", "--name-only", "--format=", commit_oid).stdout.split()
        committed = [_norm(p) for p in show]

        # 提交后自检：越界即撤销，rc≠0（不再 WARN 放行）
        out_of_scope = [p for p in committed if p not in declared_set]
        if out_of_scope:
            back = _git(repo, "update-ref", "HEAD", parent, commit_oid, check=False)
            if back.returncode != 0:
                hint = "撤销也失败（HEAD 已被他人移动），请人工核对"
            else:
                hint = f"已撤销提交 {commit_oid[:7]}，HEAD 回到 {parent[:7]}"
            msg = (f"提交 {commit_oid[:7]} 含未在 --paths 里的文件：{out_of_scope}"
                   f"（越界，拒绝）；{hint}")
            COMMIT_WARNINGS.append(msg)
            print(msg)
            raise IsolationError(msg)
        missing = [p for p in declared if p not in committed]
        if missing:
            msg = f"WARN: 以下路径本次没有进入提交（无 diff 或已被带走）：{missing}"
            COMMIT_WARNINGS.append(msg)
            print(msg)
        # 提交已落地：把共享索引里本路这几条对齐到新 HEAD（别的路径不碰）
        _sync_shared_index(repo, declared)
        return {"head": commit_oid, "files": committed, "warnings": list(COMMIT_WARNINGS)}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def commit(repo: Path, *, task_id: str | None = None, paths: Sequence[str], message: str,
           push: bool = False, dry_run: bool = False, lock: bool = True,
           queue_path: Path | None = None, credential_runner: Any = None,
           push_runner: Any = None) -> int:
    """锁内 add → 规模检查 → 隔离索引 commit → （可选）push。"""
    global COMMIT_WARNINGS
    COMMIT_WARNINGS = []
    repo = Path(repo).resolve()

    if task_id:
        verdict = validate(task_id, paths, queue_path or (repo / "ops" / "queue.json"))
        for line in (f"任务 {verdict['id']}：声明 {len(verdict['declared'])} 条路径",
                     f"  合法清单：{verdict['allowed']}",
                     f"  未提交（可留到下一批）：{verdict['missing'] or '无'}"):
            print(line)
        if not verdict["ok"]:
            print(f"拒绝：{verdict['reason']}")
            return RC_SCALE
        declared = verdict["declared"]
    else:
        free = validate_free(paths)
        if not free["ok"]:
            print(f"拒绝：{free['reason']}")
            return RC_SCALE
        declared = free["declared"]

    plan = [
        ["git", "add", "--", *declared],
        [sys.executable, str(repo / "ops" / "commit_scale.py"), "check", "--paths", *declared],
        ["git", "commit", "--no-verify", "-m", message, "--", *declared],
        ["push", "push_via_api.py"] if push else ["push", "跳过"],
    ]
    if dry_run:
        print("dry-run，不写仓库（独立临时索引，不碰共享 .git/index）：")
        for step in plan:
            print("  $ " + " ".join(step))
        return RC_OK

    # 推送 token 先解决：取不到就别白提交一次（q-280）。dry-run 已在上面返回，不取。
    token: str | None = None
    if push:
        token, source = resolve_push_token(repo, runner=credential_runner)
        if not token:
            print("拒绝：缺 GH_TOKEN（环境变量未设，git credential 也没取到）")
            return RC_FAIL
        if source == "credential":
            print("推送 token：取自 git credential（只注入子进程 env，未落盘、未打印）")

    locked = False
    try:
        if lock:
            by = f"tick:q-{task_id.split('-')[-1]}" if (task_id and task_id.startswith("q-")) else (task_id or "tick")
            got = _lock(repo, by)
            if got.returncode != 0:
                print(f"拿不到 git 写锁：{got.stdout.strip()} {got.stderr.strip()}")
                return RC_FAIL
            locked = True

        scale = subprocess.run([sys.executable, str(repo / "ops" / "commit_scale.py"),
                                "check", "--paths", *declared],
                               cwd=str(repo), capture_output=True, text=True)
        print(scale.stdout.strip())
        if scale.returncode == RC_SCALE:
            print("提交规模越线，拒绝提交（用 --dry-run 看清单，或拆批）")
            return RC_SCALE
        if scale.returncode not in (0, 1):
            print(f"规模检查异常 rc={scale.returncode}：{scale.stderr.strip()}")
            return RC_FAIL

        try:
            info = _isolated_commit(repo, declared, message)
        except IsolationError as exc:
            print(f"拒绝提交：{exc}")
            return RC_FAIL
        if info.get("empty"):
            # q-485：空提交不是「成功」——给 rc=4，并在 journal 留 commit_empty_refused，
            # 这样 dispatcher/tick 一看返回码就知道「这次没东西可交」，不会拿它当推送成功。
            _journal_empty_refused(repo, task_id, declared, info.get("ownership") or [])
            print(f"EMPTY：无新提交（rc={RC_EMPTY}；按纪律不推送，见上方归属提示）")
            return RC_EMPTY
        stat = _git(repo, "show", "--stat", "--oneline", info["head"]).stdout.strip()
        print(stat)
        print(f"提交 {info['head'][:7]} 完成（独立临时索引，只含本路 {len(declared)} 个路径）")

        if push:
            if not PUSH_SCRIPT.exists():
                print(f"找不到推送脚本 {PUSH_SCRIPT}")
                return RC_FAIL
            child_env = dict(os.environ)
            child_env["GH_TOKEN"] = token or ""      # 只在子进程里，进程自身 env 不改
            run_push = push_runner or subprocess.run
            pushed = run_push([sys.executable, str(PUSH_SCRIPT)], cwd=str(repo),
                              capture_output=True, text=True, env=child_env)
            tail = "\n".join((pushed.stdout or "").strip().splitlines()[-3:])
            print(tail)
            if pushed.returncode != 0:
                print(f"推送失败：{(pushed.stderr or '')[:500]}；按纪律记积压，不重试")
                return RC_FAIL
        return RC_OK
    finally:
        if locked:
            _unlock(repo)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="提交护栏（q-200，独立索引隔离）")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    sub = parser.add_subparsers(dest="cmd", required=True)

    chk = sub.add_parser("check", help="只判路径与任务 files 是否一致")
    chk.add_argument("--id", required=True, dest="task_id")
    chk.add_argument("--paths", nargs="+", required=True)

    cmt = sub.add_parser("commit", help="锁内 add+规模检查+隔离索引 commit(+push)")
    cmt.add_argument("--id", dest="task_id", default=None,
                     help="队列任务号；省略则按纯显式 pathspec 提交，不对照队列清单")
    cmt.add_argument("--paths", nargs="+", required=True)
    cmt.add_argument("--message", "-m", required=True)
    cmt.add_argument("--push", action="store_true")
    cmt.add_argument("--dry-run", action="store_true")
    cmt.add_argument("--no-lock", action="store_true")

    args = parser.parse_args(argv)
    repo = Path(args.root)
    if args.cmd == "check":
        verdict = validate(args.task_id, args.paths, repo / "ops" / "queue.json")
        print(json.dumps(verdict, ensure_ascii=False, indent=1))
        return RC_OK if verdict["ok"] else RC_SCALE
    return commit(repo, task_id=args.task_id, paths=args.paths, message=args.message,
                  push=args.push, dry_run=args.dry_run, lock=not args.no_lock)


if __name__ == "__main__":
    raise SystemExit(main())
