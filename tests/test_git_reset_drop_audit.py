"""tests/test_git_reset_drop_audit.py — q-579 并发 reset 掉账审计单测。

每个用例在 tmp_path 里造一个真 git 仓库（不是 mock）：提交、reset、分支、bare 远端、
journal 假文件都是真的，验证的是 `git rev-list <old> --not <new>` 这条口径本身。
覆盖：掉账识别（hard/mixed）、原地与向前 reset 不算掉账、checkout 不计入、
仍被分支引用、远端同 blob（重登换 sha）、journal push 记录、多次 reset 去重、
since 过滤、截断、reflog 缺失/非仓库的 rc=3、JSON/markdown 输出、状态判定表。
"""

from __future__ import annotations

import json
import subprocess

import pytest

import scripts.git_reset_drop_audit as audit_mod


# ------------------------------------------------------------------ helpers
def _git(repo, *args, input_text=None, check=True):
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check:
        assert proc.returncode == 0, f"git {' '.join(args)} 失败：{proc.stderr}"
    return proc


def _repo(tmp_path, name="repo"):
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    for key, val in (
        ("user.name", "tester"),
        ("user.email", "tester@example.com"),
        ("commit.gpgsign", "false"),
        ("tag.gpgsign", "false"),
        ("core.autocrlf", "false"),
        ("gc.auto", "0"),
    ):
        _git(repo, "config", key, val)
    return repo


def _commit(repo, message, files: dict[str, str]) -> str:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _audit(repo, **kwargs):
    kwargs.setdefault("journal", repo.parent / "none.jsonl")
    kwargs.setdefault("remote_ref", None)
    return audit_mod.audit(repo, **kwargs)


# ------------------------------------------------------------------ 口径
def test_reflog_line_parser_and_zero_sha():
    line = (
        "0000000000000000000000000000000000000000 "
        "1111111111111111111111111111111111111111 "
        "tester <t@example.com> 1796626355 +0800\treset: moving to HEAD~1"
    )
    tr = audit_mod.parse_reflog_line(line)
    assert tr is not None
    assert tr.old.startswith("0")
    assert audit_mod.ZERO_SHA.match(tr.old)
    assert tr.new.startswith("1")
    assert tr.kind == "reset"
    assert tr.when == "2026-12-07 14:52:35"


def test_classify_status_order():
    assert audit_mod.classify_status(False, [], [], False) == audit_mod.STATUS_LOST
    assert audit_mod.classify_status(True, ["refs/heads/x"], [], False) == audit_mod.STATUS_REACHABLE
    assert audit_mod.classify_status(True, [], ["push"], False) == audit_mod.STATUS_REMOTE_PUSHED
    assert audit_mod.classify_status(True, [], [], True) == audit_mod.STATUS_REMOTE_CONTENT
    assert audit_mod.classify_status(True, [], [], False) == audit_mod.STATUS_DANGLING


def test_decide_rc():
    assert audit_mod.decide_rc({}) == 0
    assert audit_mod.decide_rc({audit_mod.STATUS_DANGLING: 2}) == 1
    assert audit_mod.decide_rc({audit_mod.STATUS_DANGLING: 1, audit_mod.STATUS_LOST: 1}) == 2


# ------------------------------------------------------------------ 掉账识别
def test_clean_repo_has_no_drops(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    _commit(repo, "second", {"b.txt": "two\n"})
    result = _audit(repo)
    assert result["rc"] == 0
    assert result["dropped_total"] == 0
    assert result["status_counts"][audit_mod.STATUS_DANGLING] == 0


def test_reset_hard_head1_detects_dropped_commit(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    dropped = _commit(repo, "second-dropped", {"b.txt": "two\n", "dir/c.txt": "three\n"})
    _git(repo, "reset", "--hard", "HEAD~1")

    result = _audit(repo)
    assert result["rc"] == 1
    assert result["dropped_total"] == 1
    row = result["dropped"][0]
    assert row["sha"] == dropped
    assert row["status"] == audit_mod.STATUS_DANGLING
    assert row["alive"] is True
    assert "second-dropped" in row["subject"]
    assert sorted(row["files"]) == ["b.txt", "dir/c.txt"]
    assert row["transitions"][0].endswith("reset: moving to HEAD~1")


def test_reset_mixed_also_detected(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    dropped = _commit(repo, "second", {"b.txt": "two\n"})
    _git(repo, "reset", "--mixed", "HEAD~1")
    result = _audit(repo)
    assert result["dropped_total"] == 1
    assert result["dropped"][0]["sha"] == dropped


def test_reset_to_same_head_is_skipped(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    _git(repo, "reset", "--hard", "HEAD")
    result = _audit(repo)
    assert result["dropped_total"] == 0
    assert result["skipped_noop"] >= 1


def test_forward_reset_is_not_a_drop(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    second = _commit(repo, "second", {"b.txt": "two\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    _git(repo, "reset", "--hard", second)  # 向前回到 second：old 是 new 的祖先
    result = _audit(repo)
    assert result["dropped_total"] == 1  # 只有最初那次向后 reset
    assert result["skipped_forward"] >= 1


def test_checkout_transition_not_audited(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "feature-work", {"b.txt": "two\n"})
    _git(repo, "checkout", "-q", "main")
    result = _audit(repo)
    assert result["dropped_total"] == 0
    assert result["rc"] == 0
    assert result["skipped_transitions_by_kind"].get("checkout", 0) >= 1


def test_commit_still_on_branch_counts_as_reachable(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    dropped = _commit(repo, "second", {"b.txt": "two\n"})
    _git(repo, "branch", "keep-me", dropped)
    _git(repo, "reset", "--hard", "HEAD~1")
    result = _audit(repo)
    row = result["dropped"][0]
    assert row["sha"] == dropped
    assert row["status"] == audit_mod.STATUS_REACHABLE
    assert "refs/heads/keep-me" in row["refs"]
    assert result["rc"] == 1


def test_journal_push_record_marks_remote_pushed(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    dropped = _commit(repo, "second", {"b.txt": "two\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        json.dumps(
            {
                "ts": "2026-12-07T14:52:07",
                "actor": "manual",
                "action": "push",
                "detail": f"直连推送成功 local {dropped[:8]} → remote a6e1c903（tree 一致）",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    result = _audit(repo, journal=journal)
    row = result["dropped"][0]
    assert row["status"] == audit_mod.STATUS_REMOTE_PUSHED
    assert len(row["journal_pushes"]) == 1


def test_remote_blob_match_after_reregistration(tmp_path):
    """掉账 commit 的内容以另一个 sha 重登过远端：同路径同 blob → remote_content。"""
    repo = _repo(tmp_path, "work")
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "-q", "--bare", "-b", "main")
    _git(repo, "remote", "add", "origin", str(origin))

    _commit(repo, "first", {"a.txt": "one\n"})
    dropped = _commit(repo, "second", {"a b.txt": "spaced v1\n", "dir/c.txt": "c1\n"})
    _git(repo, "push", "-q", "origin", "main")  # 远端先有 dropped 这个 sha

    _git(repo, "reset", "--hard", "HEAD~1")  # 本地掉掉 dropped
    # 同一棵树换个 message 重建：sha 变、blob 不变，再强推
    _commit(repo, "second-reregistered", {"a b.txt": "spaced v1\n", "dir/c.txt": "c1\n"})
    _git(repo, "push", "-q", "-f", "origin", "main")

    result = _audit(repo, remote_ref="refs/remotes/origin/main")
    row = result["dropped"][0]
    assert row["sha"] == dropped
    assert row["refs"] == []
    assert row["remote_content"] is True
    assert row["remote_compared"] == 2
    assert row["remote_matched"] == 2
    assert row["status"] == audit_mod.STATUS_REMOTE_CONTENT


def test_remote_blob_absent_without_match(tmp_path):
    repo = _repo(tmp_path, "work")
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "-q", "--bare", "-b", "main")
    _git(repo, "remote", "add", "origin", str(origin))
    _commit(repo, "first", {"a.txt": "one\n"})
    _commit(repo, "second", {"b.txt": "two\n"})
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "reset", "--hard", "HEAD~1")  # 远端 main 仍含 second → reachable_res
    _commit(repo, "third", {"c.txt": "different\n"})
    _git(repo, "push", "-q", "-f", "origin", "main")
    result = _audit(repo, remote_ref="refs/remotes/origin/main")
    row = result["dropped"][0]
    assert row["remote_content"] is False
    assert row["status"] == audit_mod.STATUS_DANGLING


def test_multiple_resets_each_transition_listed(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "c1", {"a.txt": "1\n"})
    c2 = _commit(repo, "c2", {"b.txt": "2\n"})
    c3 = _commit(repo, "c3", {"c.txt": "3\n"})
    _git(repo, "reset", "--hard", "HEAD~1")  # 掉 c3
    _git(repo, "reset", "--hard", "HEAD~1")  # 掉 c2
    result = _audit(repo)
    assert result["audited_transitions"] == 2
    assert {r["sha"] for r in result["dropped"]} == {c2, c3}
    assert len(result["transitions"]) == 2


def test_same_commit_dropped_twice_is_deduped(tmp_path):
    repo = _repo(tmp_path)
    c1 = _commit(repo, "c1", {"a.txt": "1\n"})
    c2 = _commit(repo, "c2", {"b.txt": "2\n"})
    c3 = _commit(repo, "c3", {"c.txt": "3\n"})
    _git(repo, "reset", "--hard", c2)  # 掉 c3
    _git(repo, "reset", "--hard", c3)  # 向前回去（skipped_forward）
    c4 = _commit(repo, "c4", {"d.txt": "4\n"})
    _git(repo, "reset", "--hard", c1)  # 掉 c2/c3/c4，c3 第二次被掉
    result = _audit(repo)
    shas = [r["sha"] for r in result["dropped"]]
    assert len(shas) == len(set(shas)) == 3
    c3_row = next(r for r in result["dropped"] if r["sha"] == c3)
    assert len(c3_row["transitions"]) == 2


def test_since_filter_skips_old_transitions(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "c1", {"a.txt": "1\n"})
    _commit(repo, "c2", {"b.txt": "2\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    assert _audit(repo, since="2030-01-01")["dropped_total"] == 0
    assert _audit(repo)["dropped_total"] == 1


def test_max_commits_truncates(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "c1", {"a.txt": "1\n"})
    c2 = _commit(repo, "c2", {"b.txt": "2\n"})
    _commit(repo, "c3", {"c.txt": "3\n"})
    _commit(repo, "c4", {"d.txt": "4\n"})
    _git(repo, "reset", "--hard", c2)
    result = _audit(repo, max_commits=1)
    assert result["dropped_total"] == 1
    assert result["transitions"][0]["truncated"] is True


# ------------------------------------------------------------------ CLI / rc
def test_cli_json_and_markdown(tmp_path, capsys):
    repo = _repo(tmp_path)
    _commit(repo, "c1", {"a.txt": "1\n"})
    _commit(repo, "c2", {"b.txt": "2\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    md = tmp_path / "out" / "report.md"
    rc = audit_mod.main(
        ["--repo", str(repo), "--journal", str(tmp_path / "none.jsonl"),
         "--json", "--md-out", str(md), "--remote-ref", ""]
    )
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert rc == payload["rc"] == 1
    assert payload["dropped_total"] == 1
    assert md.exists()
    assert "并发 reset 掉账审计" in md.read_text(encoding="utf-8")


def test_cli_text_output_limits_show(tmp_path, capsys):
    repo = _repo(tmp_path)
    _commit(repo, "c1", {"a.txt": "1\n"})
    for i in range(2, 6):
        _commit(repo, f"c{i}", {f"f{i}.txt": f"{i}\n"})
    _git(repo, "reset", "--hard", "HEAD~4")
    rc = audit_mod.main(
        ["--repo", str(repo), "--journal", str(tmp_path / "none.jsonl"),
         "--remote-ref", "", "--show", "2"]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "只列 2/4" in out
    assert out.count("状态：") == 2


def test_missing_reflog_returns_rc3(tmp_path, capsys):
    repo = _repo(tmp_path)
    _commit(repo, "c1", {"a.txt": "1\n"})
    reflog = repo / ".git" / "logs" / "HEAD"
    assert reflog.exists()
    reflog.unlink()
    rc = audit_mod.main(["--repo", str(repo), "--journal", str(tmp_path / "none.jsonl")])
    err = capsys.readouterr().err
    assert rc == 3
    assert "CANNOT_RUN" in err


def test_not_a_repo_returns_rc3(tmp_path, capsys):
    plain = tmp_path / "plain"
    plain.mkdir()
    rc = audit_mod.main(["--repo", str(plain), "--journal", str(tmp_path / "none.jsonl")])
    err = capsys.readouterr().err
    assert rc == 3
    assert "CANNOT_RUN" in err


def test_self_check_runs(tmp_path, capsys):
    assert audit_mod.self_check() == 0
    out = capsys.readouterr().out
    assert "[self-check] PASS" in out


# ------------------------------------------------------------------ 归属口径（q-579 验收）
# 验收要求：干净 rc=0、掉别路文件 rc=1 并点名、只掉自己文件 rc=0、reflog 被裁剪 rc=2。

def test_owner_parse_and_verdict():
    assert audit_mod.task_of("q-561 看板 pid 对账三件") == "q-561"
    assert audit_mod.task_of("feat(ops): warn 空 target 三档审计（q-570）") == "q-570"
    assert audit_mod.task_of("decisions_log: 收工留痕") is None
    assert audit_mod.owner_of("q-561 x", "q-561")[1] == audit_mod.OWNER_OWN
    assert audit_mod.owner_of("q-561 x", "q-580")[1] == audit_mod.OWNER_FOREIGN
    assert audit_mod.owner_of("no task id", "q-580")[1] == audit_mod.OWNER_UNKNOWN


def test_dropped_foreign_lane_rc1_and_names_files(tmp_path, capsys):
    """reset 掉的是**别路**（标题写着 q-561）而本路是 q-580：rc=1，点名提交与文件。"""
    repo = _repo(tmp_path)
    _commit(repo, "q-600 first", {"a.txt": "one\n"})
    dropped = _commit(repo, "q-561 看板 pid 对账三件", {"ops/board.py": "x\n", "reports/x.md": "y\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    result = _audit(repo, by="q-580")
    assert result["rc"] == 1
    assert result["foreign_total"] == 1
    row = next(r for r in result["dropped"] if r["sha"] == dropped)
    assert row["task"] == "q-561" and row["owner"] == audit_mod.OWNER_FOREIGN
    assert sorted(row["files"]) == ["ops/board.py", "reports/x.md"]

    rc = audit_mod.main(["--repo", str(repo), "--journal", str(tmp_path / "none.jsonl"),
                         "--remote-ref", "", "--by", "q-580"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "点名" in out and "q-561" in out and "ops/board.py" in out


def test_dropped_own_lane_only_is_rc0(tmp_path):
    """reset 掉的只有本路自己的提交：那是收尾，不是事故 → rc=0。"""
    repo = _repo(tmp_path)
    _commit(repo, "q-777 base", {"a.txt": "one\n"})
    _commit(repo, "q-777 本路补丁", {"b.txt": "two\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    result = _audit(repo, by="q-777")
    assert result["dropped_total"] == 1
    assert result["dropped"][0]["owner"] == audit_mod.OWNER_OWN
    assert result["rc"] == 0 and result["verdict"] == "own_only"


def test_reflog_truncated_is_rc2_not_healthy(tmp_path, capsys):
    """reflog 被裁剪（最旧一条旧 sha 不是全 0）→ rc=2：没扫到 ≠ 没有，不许冒充健康。"""
    repo = _repo(tmp_path)
    c1 = _commit(repo, "c1", {"a.txt": "1\n"})
    _commit(repo, "c2", {"b.txt": "2\n"})
    log = repo / ".git" / "logs" / "HEAD"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    # 把最旧一条的旧 sha 改成真实的 c1（模拟更早历史已被 gc.reflogExpire 裁掉）
    lines[0] = c1 + lines[0][40:]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = _audit(repo, by="q-580")
    assert result["reflog_truncated"] is True
    assert result["rc"] == 2 and result["verdict"] == "truncated_reflog"

    rc = audit_mod.main(["--repo", str(repo), "--journal", str(tmp_path / "none.jsonl"),
                         "--remote-ref", ""])
    out = capsys.readouterr().out
    assert rc == 2 and "reflog 被裁剪" in out


def test_without_by_keeps_old_rc(tmp_path):
    """不给 --by 时保持旧口径：有掉账就是 rc=1（既有调用方不受影响）。"""
    repo = _repo(tmp_path)
    _commit(repo, "q-777 base", {"a.txt": "one\n"})
    _commit(repo, "q-777 patch", {"b.txt": "two\n"})
    _git(repo, "reset", "--hard", "HEAD~1")
    result = _audit(repo)
    assert result["rc"] == 1
    assert result["foreign_total"] == 0
    assert result["dropped"][0]["owner"] == audit_mod.OWNER_UNKNOWN

