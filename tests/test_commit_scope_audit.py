"""tests/test_commit_scope_audit.py — 提交越界审计（q-487）用例。

两个合成仓库（tmp_path + 真 git 命令）各跑一次：
- 干净仓库：提交只碰本任务声明文件 + 共享账本 → 无 RED，CLI rc=0；
- 带跨任务删除的仓库：提交里删掉别的任务的文件/净删内容 → 标红，CLI rc=1。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import commit_scope_audit as csa  # noqa: E402

T0 = "2026-12-07T10:00:00"
T1 = "2026-12-07T10:30:00"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


def _repo(tmp_path: Path, name: str) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "audit-test")
    _git(repo, "config", "user.email", "audit@test.local")
    _git(repo, "config", "commit.gpgsign", "false")
    return repo


def _commit(repo: Path, subject: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", subject, "--no-verify")


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _queue(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"version": 2, "seq": 9, "items": items}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _task(task_id: str, files: list[str], status: str = "done",
          start: str = T0, end: str = T1) -> dict:
    return {"id": task_id, "files": files, "status": status,
            "created_at": start, "claimed_at": start, "closed_at": end}


def _clean_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = _repo(tmp_path, "clean")
    _write(repo, "scripts/a.py", "print('a')\n")
    _commit(repo, "feat: a 脚本 (q-001)")
    _write(repo, "reports/decisions_log.md", "- 决策\n")
    _commit(repo, "docs(decisions): q-001 留痕")
    queue = _queue(tmp_path, [_task("q-001", ["scripts/a.py"])])
    return repo, queue


def _dirty_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = _repo(tmp_path, "dirty")
    _write(repo, "scripts/b.py", "\n".join(f"line {i}" for i in range(30)) + "\n")
    _commit(repo, "feat: b 脚本 (q-002)")
    _write(repo, "scripts/a.py", "print('a')\n")
    (repo / "scripts" / "b.py").unlink()
    _commit(repo, "feat: a 脚本 (q-001)")
    queue = _queue(tmp_path, [
        _task("q-001", ["scripts/a.py"]),
        _task("q-002", ["scripts/b.py"]),
    ])
    return repo, queue


def test_clean_repo_no_red(tmp_path):
    repo, queue = _clean_repo(tmp_path)
    result = csa.audit(repo, queue, limit=10, window_hours=0)
    assert result["counts"]["red_files"] == 0
    assert result["counts"]["red_commits"] == 0
    assert result["counts"]["untagged"] == 0
    assert result["counts"]["judged"] == 2
    assert result["counts"]["shared_files"] == 1    # decisions_log.md 是共享账本


def test_cross_task_deletion_is_red(tmp_path):
    repo, queue = _dirty_repo(tmp_path)
    result = csa.audit(repo, queue, limit=10, window_hours=0)
    assert result["counts"]["red_files"] == 1
    row = result["red_rows"][0]
    item = row["red"][0]
    assert item["path"] == "scripts/b.py"
    assert item["type"] == "D"
    assert "整文件删除" in item["reason"]
    assert row["task"] == "q-001"


def test_net_shrink_is_red(tmp_path):
    repo = _repo(tmp_path, "shrink")
    _write(repo, "ops/foo.py", "\n".join(f"x{i} = {i}" for i in range(40)) + "\n")
    _commit(repo, "feat: foo (q-002)")
    _write(repo, "ops/foo.py", "x0 = 0\nx1 = 1\n")
    _write(repo, "ops/bar.py", "y = 1\n")
    _commit(repo, "feat: bar (q-001)")
    queue = _queue(tmp_path, [_task("q-001", ["ops/bar.py"]),
                              _task("q-002", ["ops/foo.py"])])
    result = csa.audit(repo, queue, limit=10, window_hours=0)
    red = result["red_rows"][0]["red"][0]
    assert red["path"] == "ops/foo.py"
    assert red["type"] == "M"
    assert "净删" in red["reason"]


def test_sibling_test_in_scope(tmp_path):
    repo = _repo(tmp_path, "sibling")
    _write(repo, "ops/foo.py", "x = 1\n")
    _write(repo, "tests/test_foo.py", "def test_x():\n    assert True\n")
    _commit(repo, "feat: foo + 单测 (q-003)")
    queue = _queue(tmp_path, [_task("q-003", ["ops/foo.py"])])
    result = csa.audit(repo, queue, limit=10, window_hours=0)
    assert result["counts"]["red_files"] == 0
    assert result["counts"]["yellow_files"] == 0


def test_shared_and_untagged_not_flagged(tmp_path):
    repo = _repo(tmp_path, "shared")
    _write(repo, "reports/decisions_log.md", "- 决策\n")
    _write(repo, "data/logs/journal.jsonl", "{}\n")
    _commit(repo, "docs: 无任务号的杂项")
    queue = _queue(tmp_path, [_task("q-001", ["scripts/a.py"])])
    result = csa.audit(repo, queue, limit=10, window_hours=0)
    assert result["counts"]["untagged"] == 1
    assert result["counts"]["red_files"] == 0


def test_unknown_task_not_judged(tmp_path):
    repo = _repo(tmp_path, "unknown")
    _write(repo, "scripts/z.py", "z = 1\n")
    _commit(repo, "feat: z (q-999)")
    queue = _queue(tmp_path, [_task("q-001", ["scripts/a.py"])])
    result = csa.audit(repo, queue, limit=10, window_hours=0)
    assert result["counts"]["unknown_task"] == 1
    assert result["counts"]["red_files"] == 0


def test_cli_exit_codes(tmp_path):
    repo, queue = _clean_repo(tmp_path)
    assert csa.main(["--repo", str(repo), "--queue", str(queue), "--limit", "10"]) == 0
    repo2, queue2 = _dirty_repo(tmp_path)
    assert csa.main(["--repo", str(repo2), "--queue", str(queue2), "--limit", "10"]) == 1


def test_cli_rejects_non_git_dir(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    queue = _queue(tmp_path, [])
    assert csa.main(["--repo", str(plain), "--queue", str(queue)]) == 2
