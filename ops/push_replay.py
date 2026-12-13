"""ops/push_replay.py — 「从哪个基点重放」的判定逻辑收进版本控制（q-426）。

背景：这台机器的 HTTPS git 端点被挡，推送靠 Git Data API 重放提交。2026-12-07 实测
一次推送把 **24 个待推提交算成 415 个**——根因是基点取的是 ``state.local_head``，
而那个记录比远端还早，于是早已推上去的提交被当成待推，重放等于在远端造重复历史。
workspace 里的 `push_via_api.py` 已经改成「远端能当祖先时一律以远端为基点」，
但那份脚本在仓库外、没有单测、没人能复跑。本模块只把那套**判定**收进来：

1. ``resolve_base``：远端是本地祖先 → 基点=远端；否则退回 state 的 local_head，
   对象不存在再按 tree 反查；都失败才退化成「全量历史」，且默认**拒绝**（要显式放行）。
2. ``plan``：给出 status / base / base_source / commits / count，供 dry-run 打印。
3. ``render`` / CLI：只读，**不写远端、不建 blob/tree/commit、不动 ref**。
   真正重放的写入路径仍留在 workspace 脚本，本模块不提供任何写 API。

用法::

    python ops/push_replay.py --dry-run                       # 基点与待推条数，纯本地
    python ops/push_replay.py --dry-run --remote-sha <sha>     # 远端 sha 从别处取到时
    python ops/push_replay.py --dry-run --json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_STATE = ".git/pushed_state.json"
STATUS_HELP = {
    "remote_ancestor": "远端是本地祖先 → 基点=远端，只重放远端之后的提交",
    "state_base": "远端不是本地祖先 → 基点取 state 的 local_head（对象仍在库内）",
    "tree_base": "state 基点不可用 → 按 tree 反查远端 head 对应的本地提交",
    "full_history": "基点彻底找不到 → 只能全量历史（需 allow_full 显式放行）",
    "full_history_denied": "基点找不到且未放行全量 → 拒绝，交人工判断",
    "in_sync": "基点=本地 HEAD 且 state 的 remote_head=远端 → 已经同步",
    "nothing_to_push": "基点之后没有提交 → 无可推送",
}


class GitError(RuntimeError):
    """git 子进程返回非零（判定逻辑靠它区分「对象不存在」与「对象存在」）。"""


def run_git(args: Sequence[str], repo_root: str | Path = ".") -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo_root), capture_output=True, text=True)
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} rc={proc.returncode}: {(proc.stderr or '').strip()[:200]}")
    return proc.stdout.strip()


def is_ancestor(git: Callable[..., str], a: str, b: str) -> bool:
    """``git merge-base --is-ancestor a b``：true 表示 a 是 b 的祖先（a 已在 b 的历史里）。"""
    if not a or not b:
        return False
    try:
        git(["merge-base", "--is-ancestor", a, b])
        return True
    except GitError:
        return False


def has_commit(git: Callable[..., str], sha: str) -> bool:
    if not sha:
        return False
    try:
        git(["cat-file", "-e", f"{sha}^{{commit}}"])
        return True
    except GitError:
        return False


def tree_of(git: Callable[..., str], sha: str) -> str | None:
    try:
        return git(["rev-parse", f"{sha}^{{tree}}"])
    except GitError:
        return None


def resolve_base(remote: str, local: str, state: Mapping[str, Any] | None,
                 git: Callable[..., str], api_get: Callable[[str], Mapping[str, Any]] | None = None,
                 *, allow_full: bool = False) -> dict[str, Any]:
    """决定重放基点。返回 ``{base, source, note, warning}``；``base=None`` 表示只能全量历史。

    顺序与 workspace 版一致，唯一的差别是把「全量历史」标成需要显式放行：
    远端是祖先时绝不再看 state —— 那条歧路正是 415 vs 24 的来源。
    """
    state = state or {}
    if is_ancestor(git, remote, local):
        return {"base": remote, "source": "remote_ancestor", "note": "远端已是本地祖先",
                "warning": None}

    base = state.get("local_head") or ""
    if has_commit(git, base):
        return {"base": base, "source": "state_base",
                "note": f"远端不是祖先，改用 state.local_head={base[:8]}（对象存在）",
                "warning": None}

    if api_get is not None:
        try:
            remote_tree = api_get(f"/git/commits/{remote}")["tree"]["sha"]
        except Exception as exc:                     # 网络/字段缺失都不许静默当成「找到了」
            remote_tree = None
            note = f"tree 反查失败：{type(exc).__name__}"
        else:
            note = "tree 反查"
        if remote_tree:
            for cand in git(["rev-list", "--reverse", "HEAD"]).splitlines():
                if tree_of(git, cand) == remote_tree:
                    return {"base": cand, "source": "tree_base",
                            "note": f"{note}：远端 tree 命中本地提交 {cand[:8]}", "warning": None}
    else:
        note = "未提供 API 读取器，跳过 tree 反查"

    if allow_full:
        return {"base": None, "source": "full_history",
                "note": "基点找不到，已放行全量历史", "warning": "全量历史重放会在远端造重复提交"}
    return {"base": None, "source": "full_history_denied",
            "note": f"基点找不到（{note}）且未放行全量历史", "warning": "拒绝全量历史重放"}


def pending_commits(git: Callable[..., str], base: str | None, local: str) -> list[str]:
    """``base..local`` 的提交（升序）。base=None 时只能给全量历史，调用方须先放行。"""
    rng = f"{base}..{local}" if base else "HEAD"
    out = git(["rev-list", "--reverse", rng])
    return [line.strip() for line in out.splitlines() if line.strip()]


def plan(remote_sha: str, local_sha: str, *,
         state: Mapping[str, Any] | None = None,
         git: Callable[..., str] | None = None,
         api_get: Callable[[str], Mapping[str, Any]] | None = None,
         allow_full: bool = False) -> dict[str, Any]:
    """完整判定（纯读）：status / base / base_source / commits / count。"""
    if not git:
        raise ValueError("plan() 需要注入 git 读取器（默认 CLI 用 run_git 包一层）")
    if not remote_sha or not local_sha:
        raise ValueError("remote_sha 与 local_sha 都必须给出")

    resolved = resolve_base(remote_sha, local_sha, state, git, api_get, allow_full=allow_full)
    base = resolved["base"]
    if resolved["source"] == "full_history_denied":
        return {**resolved, "status": "full_history_denied", "commits": [], "count": 0}

    commits = pending_commits(git, base, local_sha)
    if not commits:
        if base == local_sha and (state or {}).get("remote_head") == remote_sha:
            status = "in_sync"
        else:
            status = "nothing_to_push"
    else:
        status = resolved["source"]
    return {**resolved, "status": status, "commits": commits, "count": len(commits)}


def render(result: Mapping[str, Any], *, show_commits: int = 3) -> str:
    lines = [f"base={(result.get('base') or '(全量历史)')} source={result.get('source')} "
             f"pending={result.get('count')}"]
    note = STATUS_HELP.get(result.get("status") or "", "")
    if note:
        lines.append(f"status={result.get('status')}：{note}")
    if result.get("note"):
        lines.append(f"判定：{result['note']}")
    if result.get("warning"):
        lines.append(f"警告：{result['warning']}")
    for sha in list(result.get("commits") or [])[:show_commits]:
        lines.append(f"  {sha[:8]}")
    rest = max(0, int(result.get("count") or 0) - show_commits)
    if rest:
        lines.append(f"  … 另 {rest} 条")
    return "\n".join(lines)


def load_state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"WARN state 读不动（{type(exc).__name__}），按空处理：{p}")
        return {}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="推送基点判定（只读 dry-run）")
    ap.add_argument("--dry-run", action="store_true", help="只打印基点与待推条数（默认行为，纯读）")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--state", default=DEFAULT_STATE)
    ap.add_argument("--remote-sha", default="", help="远端 main 的 sha；不给则读 state 的 remote_head")
    ap.add_argument("--local-sha", default="", help="本地提交；不给则取 HEAD")
    ap.add_argument("--allow-full", action="store_true", help="放行全量历史重放（默认拒绝）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    repo_root = args.repo_root
    git = lambda a: run_git(a, repo_root)                        # noqa: E731
    state = load_state(Path(repo_root) / args.state) if not Path(args.state).is_absolute() \
        else load_state(args.state)
    local = args.local_sha or git(["rev-parse", "HEAD"])
    remote = args.remote_sha or state.get("remote_head") or ""
    if not remote:
        print("远端 sha 未知：先跑 `python ops/push_guard.py --status` 或传 --remote-sha <sha>")
        return 2

    result = plan(remote, local, state=state, git=git, api_get=None, allow_full=args.allow_full)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(render(result))
    return 0 if result["status"] not in ("full_history_denied",) else 3


if __name__ == "__main__":
    sys.exit(main())
