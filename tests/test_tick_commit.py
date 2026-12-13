"""q-200 的护栏测试：路径必须对上队列、别人的暂存不被带走、dry-run 不写仓库。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ops import tick_commit as tc  # noqa: E402


def _queue(tmp: Path, files: list[str], task_id: str = "q-200") -> Path:
    path = tmp / "ops" / "queue.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 2, "seq": 0,
                                "items": [{"id": task_id, "files": files}]},
                               ensure_ascii=False), encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "tick-test")
    (tmp_path / "a.txt").write_text("v1\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("v1\n", encoding="utf-8")
    _queue(tmp_path, ["a.txt"])
    stub = tmp_path / "ops" / "commit_scale.py"
    stub.parent.mkdir(parents=True, exist_ok=True)
    stub.write_text("import sys\nprint('scale-stub OK')\nsys.exit(0)\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "base")
    return tmp_path


# ——————————————— 1) 路径校验 ———————————————
def test_validate_accepts_subset_and_reports_missing(repo: Path) -> None:
    queue = repo / "ops" / "queue.json"
    _queue(repo, ["a.txt", "b.txt"])
    got = tc.validate("q-200", ["a.txt"], queue)
    assert got["ok"] and got["missing"] == ["b.txt"]

    got2 = tc.validate("q-200", ["./a.txt"], queue)
    assert got2["ok"] and got2["declared"] == ["a.txt"]


def test_validate_rejects_extra_path_with_rc3(repo: Path) -> None:
    queue = repo / "ops" / "queue.json"
    verdict = tc.validate("q-200", ["a.txt", "reports/x.md"], queue)
    assert not verdict["ok"]
    assert verdict["extra"] == ["reports/x.md"]
    code = tc.main(["--root", str(repo), "check", "--id", "q-200",
                    "--paths", "a.txt", "reports/x.md"])
    assert code == tc.RC_SCALE


def test_validate_rejects_empty_and_duplicate(repo: Path) -> None:
    queue = repo / "ops" / "queue.json"
    assert not tc.validate("q-200", [], queue)["ok"]
    assert not tc.validate("q-200", ["a.txt", "a.txt"], queue)["ok"]


def test_validate_unknown_task_raises(repo: Path) -> None:
    with pytest.raises(KeyError):
        tc.validate("q-999", ["a.txt"], repo / "ops" / "queue.json")


# ——————————————— 2) 提交隔离 ———————————————
def test_commit_does_not_carry_other_staged_files(repo: Path) -> None:
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    (repo / "b.txt").write_text("v2-other\n", encoding="utf-8")
    _git(repo, "add", "--", "b.txt")              # 模拟别路 tick 已暂存

    code = tc.commit(repo, task_id="q-200", paths=["a.txt"], message="own only",
                     lock=False, push=False)
    assert code == tc.RC_OK

    names = _git(repo, "show", "--name-only", "--format=", "HEAD").stdout.split()
    assert names == ["a.txt"]                     # 只带自己的文件
    status = _git(repo, "status", "--porcelain").stdout
    assert "M  b.txt" in status                    # 别人的暂存仍在暂存区，没被吞掉


def test_commit_rejects_extra_path_without_touching_head(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    code = tc.commit(repo, task_id="q-200", paths=["a.txt", "reports/x.md"],
                     message="bad", lock=False, push=False)
    assert code == tc.RC_SCALE
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head


def test_dry_run_prints_plan_and_writes_nothing(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    code = tc.commit(repo, task_id="q-200", paths=["a.txt"], message="dry",
                     dry_run=True, lock=False)
    assert code == tc.RC_OK
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head
    # dry-run 不 add：工作区改了但暂存区干净
    assert _git(repo, "status", "--porcelain").stdout.strip() == "M a.txt"


def test_commit_message_is_recorded(repo: Path) -> None:
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    assert tc.commit(repo, task_id="q-200", paths=["a.txt"],
                     message="feat: mine", lock=False) == tc.RC_OK
    assert _git(repo, "log", "-1", "--format=%s").stdout.strip() == "feat: mine"


# ——————————————— 3) 被扫走 / 无改动告警 ———————————————

def test_alert_when_file_already_matches_head(repo: Path) -> None:
    """文件内容已与 HEAD 一致（可能已被他人提交带走）：必须出归属提示并 rc=4 EMPTY。"""
    # a.txt 保持 base 提交时的 v1，工作区与 HEAD 一致——模拟 B2 被 66f4e18 扫走的场景
    code = tc.commit(repo, task_id="q-200", paths=["a.txt"],
                     message="already-in-head", lock=False)
    assert code == tc.RC_EMPTY
    assert tc.COMMIT_WARNINGS, "至少应有一条自检告警"
    assert any(("带走" in w or "已是当前内容" in w or "无改动" in w)
               for w in tc.COMMIT_WARNINGS)
    assert any(w.startswith("归属：a.txt 已在 ") for w in tc.COMMIT_WARNINGS)


def test_free_entry_without_queue_id(repo: Path) -> None:
    """统一入口不带 --id：纯显式 pathspec，跳过队列对照，照样隔离提交。"""
    (repo / "b.txt").write_text("v2-free\n", encoding="utf-8")
    code = tc.commit(repo, paths=["b.txt"], message="free pathspec", lock=False)
    assert code == tc.RC_OK
    names = _git(repo, "show", "--name-only", "--format=", "HEAD").stdout.split()
    assert names == ["b.txt"]


# ——————————————— 4) 共享索引污染防线（q-477） ———————————————
def _index_digest(repo: Path) -> str:
    return hashlib.sha256((repo / ".git" / "index").read_bytes()).hexdigest()


def test_shared_index_with_staged_deletion_is_not_swept(repo: Path) -> None:
    """共享索引里有别路的「删除」条目（85a8ac0 事故形态）：本路提交不许把它带走。

    事故里 queue.py / test_queue.py / claim_steal_audit.py 被一条别人的提交误删；
    这里把同样的形态复现成共享索引里 staged 的 D，只提交本路 a.txt，HEAD 里 c.txt 必须还在。
    """
    (repo / "c.txt").write_text("keep-me\n", encoding="utf-8")
    _git(repo, "add", "--", "c.txt")
    _git(repo, "commit", "-m", "add c")
    _git(repo, "rm", "--cached", "--", "c.txt")      # 共享索引：别路 staged 删除 c.txt
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")

    code = tc.commit(repo, task_id="q-200", paths=["a.txt"], message="own only again",
                     lock=False, push=False)
    assert code == tc.RC_OK

    shown = _git(repo, "show", "--name-status", "--format=", "HEAD").stdout.split()
    assert shown == ["M", "a.txt"], f"提交只能含本路文件，实际 {shown}"
    # c.txt 仍在 HEAD 里（没被删除）
    assert subprocess.run(["git", "cat-file", "-e", "HEAD:c.txt"], cwd=str(repo)).returncode == 0
    # 别路的 D 条目仍留在共享索引里，没被吞
    assert "D  c.txt" in _git(repo, "status", "--porcelain").stdout


def test_commit_leaves_foreign_index_entries_untouched(repo: Path) -> None:
    """隔离验收：本路提交后别的路径的暂存条目一条不动，本路自己那几条对齐到新 HEAD。

    q-485：早先这里断言「共享索引字节完全不变」，但那样新文件提交后会留下
    staged 的 ``D``（下一次裸 commit 会把它删掉）。改成按条目验收：别人的原样，
    自己的对齐。
    """
    (repo / "b.txt").write_text("v2-other\n", encoding="utf-8")
    _git(repo, "add", "--", "b.txt")
    foreign_before = _git(repo, "ls-files", "--stage", "--", "b.txt").stdout
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    before = _index_digest(repo)

    assert tc.commit(repo, task_id="q-200", paths=["a.txt"], message="isolated",
                     lock=False) == tc.RC_OK

    assert _git(repo, "ls-files", "--stage", "--", "b.txt").stdout == foreign_before, \
        "别路 b.txt 的索引条目被改了"
    assert "M  b.txt" in _git(repo, "status", "--porcelain").stdout
    status = _git(repo, "status", "--porcelain").stdout
    assert not [ln for ln in status.splitlines() if ln.endswith("a.txt")], \
        f"本路 a.txt 没对齐到新 HEAD，仍是暂存态：{status}"
    assert _index_digest(repo) != before, "本路条目没写回共享索引（隔离成了不回写）"


def test_new_file_commit_leaves_no_phantom_deletion(repo: Path) -> None:
    """新文件提交后共享索引不许把它显示成 staged 的 D（否则下一次裸 commit 会删掉它）。

    2026-12-07 12:59 实测：tests/test_tick_commit_isolated.py 刚通过隔离索引进 HEAD，
    ``git status`` 却显示 ``D  tests/test_tick_commit_isolated.py``。
    """
    (repo / "new.txt").write_text("brand new\n", encoding="utf-8")
    assert tc.commit(repo, paths=["new.txt"], message="add new", lock=False) == tc.RC_OK
    assert subprocess.run(["git", "cat-file", "-e", "HEAD:new.txt"],
                          cwd=str(repo)).returncode == 0, "新文件没进 HEAD"
    status = _git(repo, "status", "--porcelain").stdout
    assert not [ln for ln in status.splitlines() if ln.endswith("new.txt")], \
        f"新文件留成待删除/待提交状态：{status}"
    assert (repo / "new.txt").exists()


def test_two_files_commit_with_foreign_entries_still_in_index(repo: Path) -> None:
    """验收口径：共享索引预置他人条目，本路只提交 2 文件 → 提交只含这 2 个，他人条目仍在索引。"""
    (repo / "c.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "--", "c.txt")
    _git(repo, "commit", "-m", "add c")
    _queue(repo, ["a.txt", "c.txt"])
    (repo / "a.txt").write_text("v2-a\n", encoding="utf-8")
    (repo / "c.txt").write_text("v2-c\n", encoding="utf-8")
    (repo / "b.txt").write_text("v2-other\n", encoding="utf-8")
    _git(repo, "add", "--", "b.txt")             # 别路已暂存的他人条目

    code = tc.commit(repo, task_id="q-200", paths=["a.txt", "c.txt"],
                     message="two own files", lock=False, push=False)
    assert code == tc.RC_OK

    shown = _git(repo, "show", "--name-status", "--format=", "HEAD").stdout.split()
    assert shown == ["M", "a.txt", "M", "c.txt"], f"提交只该含本路 2 文件，实际 {shown}"
    assert "M  b.txt" in _git(repo, "status", "--porcelain").stdout


def test_fresh_index_env_refuses_shared_index_path(repo: Path) -> None:
    """临时索引若被指到共享 .git/index 上，必须直接拒（从根上排除污染）。"""
    shared = repo / ".git" / "index"
    before = _index_digest(repo)
    with pytest.raises(tc.IsolationError):
        tc._fresh_index_env(repo, shared)
    assert shared.exists() and _index_digest(repo) == before, "拒绝时不许碰共享索引"


def test_fresh_index_env_never_reuses_existing_file(repo: Path) -> None:
    """磁盘上已存在的临时索引文件先删掉，绝不播种/复用（哪怕 mkdtemp 撞名）。"""
    tmp_index = repo / "idx-scratch"
    tmp_index.write_text("garbage-not-an-index\n", encoding="utf-8")
    env = tc._fresh_index_env(repo, tmp_index)
    assert not tmp_index.exists(), "旧内容必须先删掉"
    assert env["GIT_INDEX_FILE"] == str(tmp_index)


def test_index_entry_mismatch_is_rejected(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """条目数 != HEAD 树（索引被污染的指纹）：拒提交，HEAD 不动，rc≠0。"""
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    real_tree_count = tc._tree_entry_count
    monkeypatch.setattr(tc, "_tree_entry_count", lambda *a, **k: real_tree_count(*a, **k) + 1)

    code = tc.commit(repo, task_id="q-200", paths=["a.txt"], message="polluted", lock=False)
    assert code == tc.RC_FAIL
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head


def test_post_commit_out_of_scope_is_reverted(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """提交后若发现越界文件：撤销本次提交、rc≠0（不再 WARN 放行）。"""
    (repo / "a.txt").write_text("v2-mine\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    real_git = tc._git

    class _P:
        returncode = 0
        stdout = "a.txt\nb.txt\n"     # 假装提交扫入了 b.txt
        stderr = ""

    def fake(repo_path: Path, *args: str, **kwargs):
        if args and args[0] == "show" and "--name-only" in args:
            return _P()
        return real_git(repo_path, *args, **kwargs)

    monkeypatch.setattr(tc, "_git", fake)
    code = tc.commit(repo, task_id="q-200", paths=["a.txt"], message="oops", lock=False)
    assert code == tc.RC_FAIL
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head, "越界提交必须被撤销"
    assert any("越界" in w for w in tc.COMMIT_WARNINGS)


def test_no_change_is_empty_not_an_empty_commit(repo: Path) -> None:
    """没有 diff 时不造空提交（4660078 的空 tree 422 教训），且返回 rc=4 而不是 0。"""
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    assert tc.commit(repo, task_id="q-200", paths=["a.txt"], message="noop",
                     lock=False) == tc.RC_EMPTY
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head


# ——————————————— 5) 空 diff 归属提示与留痕（q-485） ———————————————
def test_empty_refusal_writes_journal_event(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """空 diff 拒提交要留 commit_empty_refused，detail 里带「谁把它带走的」。"""
    seen: list[list[str]] = []

    def fake_journal(repo_path: Path, task_id, paths, ownership, *, runner=None):
        seen.append((task_id, list(paths), list(ownership)))

    monkeypatch.setattr(tc, "_journal_empty_refused", fake_journal)
    code = tc.commit(repo, task_id="q-200", paths=["a.txt"], message="noop2", lock=False)
    assert code == tc.RC_EMPTY
    assert seen and seen[0][0] == "q-200" and seen[0][1] == ["a.txt"]
    assert seen[0][2], "归属提示不该为空（a.txt 在 HEAD 已是当前内容）"


def test_journal_empty_refused_command_shape(repo: Path) -> None:
    """真实拼命令那次：action=commit_empty_refused、actor=tick:q-200、task 对得上。"""
    captured: list[list[str]] = []

    class _Done:
        returncode = 0
        stdout = ""
        stderr = ""

    def runner(cmd, **kwargs):
        captured.append(list(cmd))
        return _Done()

    tc._journal_empty_refused(repo, "q-200", ["a.txt"], ["a.txt 已在 abc1234 tick-test 2026-12-07"],
                              runner=runner)
    assert captured, "应该真跑一次 journal"
    cmd = captured[0]
    assert "log" in cmd and "commit_empty_refused" in cmd
    assert cmd[cmd.index("--actor") + 1] == "tick:q-200"
    assert cmd[cmd.index("--task") + 1] == "q-200"
    detail = cmd[cmd.index("--detail") + 1]
    assert "EMPTY" in detail and "abc1234" in detail
