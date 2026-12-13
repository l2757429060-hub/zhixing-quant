"""q-813：worklog 回填脚本的测试。

覆盖三件事：①证据链（queue note + 唯一带任务号的提交）不成立就拒绝写；
②幂等（已有 checkpoint 不动账）；③补账后的账能被 coverage 判成 covered、且状态不回写成 in_progress。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "worklog_backfill.py"
sys.path.insert(0, str(REPO_ROOT / "ops"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import worklog  # noqa: E402
import worklog_backfill  # noqa: E402


def _git(repo: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} rc={proc.returncode}: {proc.stderr}")
    return (proc.stdout or "").strip()


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "tick")
    return path


def _commit(repo: Path, message: str) -> str:
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "--short=7", "HEAD")


def _queue(tmp_path: Path, **overrides) -> Path:
    item = {
        "id": "q-901", "status": "done", "note": "实判 FAIL=MISSING，产出报告并提交",
        "closed_at": "2026-12-07T22:57:47", "files": ["reports/audit.md"], "title": "审计",
    }
    item.update(overrides)
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"items": [item]}, ensure_ascii=False), encoding="utf-8")
    return path


def _run(tmp_path: Path, repo: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--task", "q-901",
         "--queue", str(tmp_path / "queue.json"),
         "--worklog-dir", str(tmp_path / "worklog"),
         "--repo", str(repo), *extra],
        capture_output=True, text=True,
    )


def test_backfill_end_to_end_writes_done_checkpoint(tmp_path, repo):
    sha = _commit(repo, "q-901 审计收口：判 MISSING 并产出报告")
    _queue(tmp_path, note=f"实判 FAIL=MISSING，产出报告；提交 {sha}")

    proc = _run(tmp_path, repo, "--next", "12-08 前复核日线覆盖", "--test", "pytest x|0|3 passed")

    assert proc.returncode == 0, proc.stderr
    assert "BACKFILLED q-901" in proc.stdout
    data = json.loads((tmp_path / "worklog" / "q-901.json").read_text(encoding="utf-8"))
    state = data["state"]
    assert state["last_checkpoint_at"]
    assert state["status"] == "done"          # 已收口的账不许被复活成 in_progress
    assert state["next_actions"] == ["12-08 前复核日线覆盖"]
    seg = data["segments"][-1]
    assert seg["phase"] == "handoff"
    assert sha in seg["did"] and "FAIL=MISSING" in seg["did"]
    assert seg["platform"] == "backfill"
    assert state["tests"][-1]["rc"] == 0
    assert (tmp_path / "worklog" / "q-901.md").read_text(encoding="utf-8").count("回填") >= 1


def test_skip_when_checkpoint_exists(tmp_path, repo):
    sha = _commit(repo, "q-901 已收口")
    _queue(tmp_path, note=f"提交 {sha}")
    wl = tmp_path / "worklog"
    wl.mkdir()
    existing = {"task": "q-901", "state": {"status": "done", "last_checkpoint_at": "2026-12-07T23:00:00"},
                "segments": [{"at": "2026-12-07T23:00:00", "phase": "handoff", "did": "原有"}]}
    (wl / "q-901.json").write_text(json.dumps(existing), encoding="utf-8")
    before = (wl / "q-901.json").read_bytes()

    proc = _run(tmp_path, repo, "--next", "复核")

    assert proc.returncode == 0
    assert "SKIP_ALREADY_COVERED" in proc.stdout
    assert (wl / "q-901.json").read_bytes() == before


def test_reject_when_note_has_multiple_untagged_commits(tmp_path, repo):
    a = _commit(repo, "chore: 本线与任务无关")
    b = _commit(repo, "docs: 另一条线")
    _queue(tmp_path, note=f"先后提交 {a} 和 {b}")

    proc = _run(tmp_path, repo, "--next", "复核")

    assert proc.returncode == 1
    assert "BACKFILL_NO_COMMIT" in proc.stderr
    assert not (tmp_path / "worklog" / "q-901.json").exists()


def test_unique_candidate_without_task_id_is_accepted(tmp_path, repo):
    # 2026-12-08 q-670 实测：提交 8e16441 的 subject/正文都不写任务号，note 只点这一个提交
    sha = _commit(repo, "fix(size-gate): 处置留痕 + 产物改逐条一行")
    _queue(tmp_path, note=f"保留不回滚，补留痕；commit {sha} 4 文件 146 行 PASS")

    proc = _run(tmp_path, repo, "--next", "复核 59 行版本")

    assert proc.returncode == 0, proc.stderr
    data = json.loads((tmp_path / "worklog" / "q-901.json").read_text(encoding="utf-8"))
    assert sha in data["segments"][-1]["did"]


def test_picks_matching_commit_among_many(tmp_path, repo):
    other = _commit(repo, "chore: 别的线")
    mine = _commit(repo, "q-901 审计收口")
    _queue(tmp_path, note=f"先推了 {other}，之后提交 {mine} 已上远端")

    proc = _run(tmp_path, repo, "--next", "复核")

    assert proc.returncode == 0, proc.stderr
    data = json.loads((tmp_path / "worklog" / "q-901.json").read_text(encoding="utf-8"))
    assert mine in data["segments"][-1]["did"]
    assert other not in data["segments"][-1]["did"].split("证据=")[0]


def test_reject_ambiguous_matching_commits(tmp_path, repo):
    a = _commit(repo, "q-901 第一次推进")
    b = _commit(repo, "q-901 收口")
    _queue(tmp_path, note=f"两次提交 {a} / {b}")

    proc = _run(tmp_path, repo, "--next", "复核")

    assert proc.returncode == 1
    assert "不止一个" in proc.stderr


def test_not_done_rc2(tmp_path, repo):
    sha = _commit(repo, "q-901 收口")
    _queue(tmp_path, status="pending", note=f"提交 {sha}")

    proc = _run(tmp_path, repo, "--next", "复核")

    assert proc.returncode == 2
    assert "BACKFILL_NOT_DONE" in proc.stderr
    assert not (tmp_path / "worklog" / "q-901.json").exists()


def test_missing_next_rc2(tmp_path, repo):
    sha = _commit(repo, "q-901 收口")
    _queue(tmp_path, note=f"提交 {sha}")

    proc = _run(tmp_path, repo)

    assert proc.returncode == 2
    assert "BACKFILL_INVALID" in proc.stderr
    assert not (tmp_path / "worklog" / "q-901.json").exists()


def test_queue_json_untouched(tmp_path, repo):
    sha = _commit(repo, "q-901 收口")
    queue = _queue(tmp_path, note=f"提交 {sha}")
    before = hashlib.sha256(queue.read_bytes()).hexdigest()

    assert _run(tmp_path, repo, "--next", "复核").returncode == 0

    assert hashlib.sha256(queue.read_bytes()).hexdigest() == before


def test_dry_run_writes_nothing(tmp_path, repo):
    sha = _commit(repo, "q-901 收口")
    _queue(tmp_path, note=f"提交 {sha}")

    proc = _run(tmp_path, repo, "--next", "复核", "--dry-run")

    assert proc.returncode == 0
    assert "DRY_RUN" in proc.stdout
    assert not (tmp_path / "worklog" / "q-901.json").exists()


def test_checkpoint_explicit_status(tmp_path):
    """worklog.checkpoint 的 status 参数：不传保持旧行为，传 done 则不被复活。"""
    old_dir = worklog.DIR
    worklog.DIR = tmp_path
    try:
        default = worklog.checkpoint("q-902", phase="recon", did="做了一段", next_actions=["继续"])
        assert default["state"]["status"] == "in_progress"
        fixed = worklog.checkpoint("q-902", phase="handoff", did="回填", next_actions=["复核"],
                                   status="done")
        assert fixed["state"]["status"] == "done"
        assert fixed["state"]["last_checkpoint_at"]
    finally:
        worklog.DIR = old_dir


def test_pick_commit_returns_none_on_empty():
    commit, reason = worklog_backfill.pick_commit([], "q-901")
    assert commit is None and "提交" in reason


def test_pick_commit_prefers_task_tag_over_unique_fallback():
    candidates = [{"sha": "aaaaaaa", "subject": "chore: x", "message": "chore: x"},
                  {"sha": "bbbbbbb", "subject": "q-903 收口", "message": "q-903 收口"}]
    commit, reason = worklog_backfill.pick_commit(candidates, "q-903")
    assert commit["sha"] == "bbbbbbb" and reason == ""
