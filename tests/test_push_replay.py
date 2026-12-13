"""ops/push_replay.py 的单测（q-426）。

锁死五件事：
1. 远端是本地祖先时，基点必须是**远端**，不是 state 里的 local_head（415 vs 24 那个坑）；
2. 远端分叉时退回 state.local_head；对象不在库里再按 tree 反查，反查失败不许冒充成功；
3. 基点彻底找不到 → 默认拒绝全量历史，只有显式 allow_full 才给「全量 HEAD」；
4. 无新提交分清两种：in_sync（基点=HEAD 且 state.remote_head=远端）与 nothing_to_push；
5. 本模块只读：源码里不许出现 blob/tree/commit 写入或 ref PATCH。
"""
import inspect
from pathlib import Path

import pytest

from ops import push_replay as m

R1, R2, R3, R4 = ("a1" * 20), ("b2" * 20), ("c3" * 20), ("d4" * 20)
REMOTE = ("e5" * 20)          # 远端独有（分叉场景）
DEAD = ("ff" * 20)


class FakeGit:
    """只实现判定逻辑用到的四条命令：merge-base / cat-file / rev-parse / rev-list。"""

    def __init__(self, commits, ancestors, trees, head):
        self.commits = list(commits)
        self.anc = {k: set(v) for k, v in ancestors.items()}
        self.trees = dict(trees)
        self.head = head
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        cmd = args[0]
        if cmd == "merge-base":
            a, b = args[2], args[3]
            if a in self.anc.get(b, set()):
                return ""
            raise m.GitError("not ancestor")
        if cmd == "cat-file":
            sha = args[2].split("^")[0]
            if sha in self.trees:
                return ""
            raise m.GitError("no object")
        if cmd == "rev-parse":
            sha = args[1].split("^")[0]
            if sha not in self.trees:
                raise m.GitError("no object")
            return self.trees[sha]
        if cmd == "rev-list":
            spec = args[-1]
            if spec == "HEAD":
                return "\n".join(self.commits)
            lo, hi = spec.split("..")
            if hi != self.head:
                raise m.GitError("unknown range")
            return "\n".join(self.commits[self.commits.index(lo) + 1:])
        raise m.GitError(f"unexpected: {args}")


def linear_git(*, fork=False):
    commits = [R1, R2, R3, R4]
    anc = {R1: set(), R2: {R1}, R3: {R1, R2}, R4: {R1, R2, R3}}
    if fork:
        anc[R4] = {R1, R2}                            # R3 只是本地独有，REMOTE 不在其中
    trees = {R1: "t1", R2: "t2", R3: "t3", R4: "t4"}
    if fork:
        trees[REMOTE] = "t9"
    return FakeGit(commits, anc, trees, R4)


def api_returning(tree_sha, log=None):
    def _get(path):
        if log is not None:
            log.append(path)
        return {"tree": {"sha": tree_sha}}
    return _get


# ---------------------------------------------------------------- 1. 远端祖先
def test_remote_ancestor_wins_over_earlier_state_base():
    git = linear_git(fork=False)
    state = {"local_head": R1, "remote_head": R3}     # 旧 state 比远端还早：正是那个坑
    got = m.plan(R3, R4, state=state, git=git)
    assert got["source"] == "remote_ancestor"
    assert got["base"] == R3
    assert got["commits"] == [R4]                     # 只重放远端之后，不是 R1 之后的 3 条
    assert got["count"] == 1
    assert got["status"] == "remote_ancestor"


# ---------------------------------------------------------------- 2. 分叉 → state
def test_forked_remote_falls_back_to_state_base():
    git = linear_git(fork=True)
    state = {"local_head": R2, "remote_head": REMOTE}
    got = m.plan(REMOTE, R4, state=state, git=git)
    assert got["source"] == "state_base"
    assert got["base"] == R2
    assert got["commits"] == [R3, R4]
    assert got["count"] == 2


# ---------------------------------------------------------------- 3. state 对象缺失 → tree 反查
def test_missing_state_object_resolves_by_tree():
    git = linear_git(fork=True)
    log: list[str] = []
    state = {"local_head": DEAD, "remote_head": REMOTE}
    got = m.plan(REMOTE, R4, state=state, git=git, api_get=api_returning("t2", log))
    assert got["source"] == "tree_base"
    assert got["base"] == R2
    assert got["commits"] == [R3, R4]
    assert log == [f"/git/commits/{REMOTE}"]          # 只读 GET，没有别的调用


# ---------------------------------------------------------------- 4. 反查失败 → 拒绝全量
def test_unknown_base_denies_full_history_by_default():
    git = linear_git(fork=True)
    state = {"local_head": DEAD, "remote_head": REMOTE}
    got = m.plan(REMOTE, R4, state=state, git=git,
                 api_get=api_returning("t-unknown"))
    assert got["status"] == "full_history_denied"
    assert got["base"] is None
    assert got["count"] == 0                          # 拒绝时不产出提交清单
    assert got["warning"]


def test_api_failure_is_reported_not_swallowed():
    git = linear_git(fork=True)
    state = {"local_head": DEAD, "remote_head": REMOTE}

    def boom(path):
        raise RuntimeError("network down")

    got = m.plan(REMOTE, R4, state=state, git=git, api_get=boom)
    assert got["status"] == "full_history_denied"
    assert "tree 反查失败" in got["note"]


def test_allow_full_replays_whole_history():
    git = linear_git(fork=True)
    state = {"local_head": DEAD, "remote_head": REMOTE}
    got = m.plan(REMOTE, R4, state=state, git=git, api_get=api_returning("t-unknown"),
                 allow_full=True)
    assert got["source"] == "full_history"
    assert got["base"] is None
    assert got["commits"] == [R1, R2, R3, R4]


# ---------------------------------------------------------------- 5. 无新提交的两种情形
def test_in_sync_when_head_equals_remote_and_state_agrees():
    git = linear_git(fork=False)
    state = {"local_head": R4, "remote_head": R4}
    got = m.plan(R4, R4, state=state, git=git)
    assert got["status"] == "in_sync"
    assert got["count"] == 0


def test_nothing_to_push_when_state_disagrees():
    git = linear_git(fork=False)
    state = {"local_head": R4, "remote_head": R3}
    got = m.plan(R4, R4, state=state, git=git)
    assert got["status"] == "nothing_to_push"
    assert got["count"] == 0


# ---------------------------------------------------------------- 6. 渲染与只读
def test_render_reports_base_and_pending():
    got = m.plan(R3, R4, state={"local_head": R3}, git=linear_git(fork=False))
    text = m.render(got)
    assert f"base={R3}" in text and "pending=1" in text
    assert got["commits"][0][:8] in text


def test_module_is_read_only():
    src = inspect.getsource(m)
    for token in ('"/git/blobs"', '"/git/trees"', '"/git/commits", json', "PATCH", "POST"):
        assert token not in src, f"只读模块里出现了写入痕迹：{token}"
    # 没有 PATCH ref 的入口；CLI 也不联网（api_get=None）
    assert not hasattr(m, "patch_ref")


def test_plan_requires_sha_and_git():
    with pytest.raises(ValueError):
        m.plan("", R4, git=linear_git())
    with pytest.raises(ValueError):
        m.plan(R3, R4)


def test_cli_dry_run_is_local_only(monkeypatch, capsys):
    git = linear_git(fork=False)
    monkeypatch.setattr(m, "run_git", lambda args, root=".": git(args))
    rc = m.main(["--dry-run", "--remote-sha", R3, "--local-sha", R4,
                 "--state", ".git/does_not_exist.json"])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"base={R3}" in out and "pending=1" in out
