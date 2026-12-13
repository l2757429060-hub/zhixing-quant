"""tests/test_runtime_ledger_policy.py — q-714 运行态账本入库策略。

覆盖：空账本生成（幂等/不覆盖）、审计的 tracked/ignored/drift 判定、
回滚脚本口径（.gitignore 标记块移除 + git add）。全部在 tmp 临时仓库里跑，
不碰生产 ops/queue.json 与 data/decisions/ledger.jsonl。
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops import runtime_ledger_policy as rlp  # noqa: E402


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=t@t", *args],
        cwd=str(root), capture_output=True, text=True, encoding="utf-8",
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "bootstrap.ps1").write_text(
        "# queue.json\n# backlog.json\n", encoding="utf-8"
    )
    (tmp_path / "data" / "decisions").mkdir(parents=True)
    return tmp_path


def _write_ledgers(root: Path, queue_items: int, backlog_items: int) -> None:
    queue = {"version": 1, "seq": 0, "meta": {}, "items": [
        {"id": f"q-{i}", "status": "done" if i % 2 else "pending"} for i in range(queue_items)
    ]}
    backlog = {"version": 1, "items": [{"id": f"b-{i}", "status": "open"} for i in range(backlog_items)]}
    (root / "ops").mkdir(exist_ok=True)
    (root / "ops" / "queue.json").write_text(json.dumps(queue, ensure_ascii=False), encoding="utf-8")
    (root / "ops" / "backlog.json").write_text(json.dumps(backlog, ensure_ascii=False), encoding="utf-8")


def _commit(root: Path, msg: str = "init") -> None:
    _git(root, "add", "-A")
    assert _git(root, "commit", "-q", "-m", msg).returncode == 0


def test_ensure_creates_empty_and_idempotent(repo: Path):
    created = rlp.ensure(repo)
    assert created == ["ops/queue.json", "ops/backlog.json"]
    queue = json.loads((repo / "ops" / "queue.json").read_text(encoding="utf-8"))
    backlog = json.loads((repo / "ops" / "backlog.json").read_text(encoding="utf-8"))
    assert queue == {"version": 1, "seq": 0, "items": [], "meta": {}}
    assert backlog == {"version": 1, "items": []}
    # 已存在：不覆盖、不重写
    (repo / "ops" / "queue.json").write_text('{"items":[{"id":"q-1"}]}', encoding="utf-8")
    assert rlp.ensure(repo) == []
    assert json.loads((repo / "ops" / "queue.json").read_text(encoding="utf-8"))["items"][0]["id"] == "q-1"


def test_audit_flags_tracked_runtime(repo: Path):
    _write_ledgers(repo, 2, 1)
    (repo / "data" / "decisions" / "ledger.jsonl").write_text('{"id":"d-1"}\n', encoding="utf-8")
    _commit(repo, "ledgers")
    # 忽略规则对已跟踪文件无效：这就是 q-714 要解决的结构问题
    (repo / ".gitignore").write_text(
        f"{rlp.GITIGNORE_MARK_BEGIN}\nops/queue.json\nops/backlog.json\n{rlp.GITIGNORE_MARK_END}\n",
        encoding="utf-8",
    )

    report = rlp.audit(repo)
    assert report["verdict"] == "B"
    runtime = [x for x in report["ledgers"] if x["class"] == "runtime"]
    assert all(x["tracked"] for x in runtime)
    assert all(x["ignored"] for x in runtime)
    assert report["checks"]["runtime_untracked"] is False
    assert report["ok"] is False


def test_audit_pass_after_untrack_and_drift(repo: Path):
    _write_ledgers(repo, 1, 1)
    (repo / "data" / "decisions" / "ledger.jsonl").write_text('{"id":"d-1"}\n', encoding="utf-8")
    _commit(repo, "ledgers")
    (repo / ".gitignore").write_text(
        f"{rlp.GITIGNORE_MARK_BEGIN}\nops/queue.json\nops/backlog.json\n{rlp.GITIGNORE_MARK_END}\n",
        encoding="utf-8",
    )
    _commit(repo, "ignore runtime ledgers")
    assert _git(repo, "rm", "--cached", "-q", "--", "ops/queue.json", "ops/backlog.json").returncode == 0
    _commit(repo, "untrack runtime ledgers")

    # 工作区账本继续被状态机改写：3 条 vs HEAD 无（未入库）
    _write_ledgers(repo, 3, 2)
    report = rlp.audit(repo)
    runtime = [x for x in report["ledgers"] if x["class"] == "runtime"]
    assert all(not x["tracked"] and x["ignored"] for x in runtime)
    assert all(x["head_items"] is None for x in runtime)
    assert report["checks"]["runtime_untracked"] and report["checks"]["runtime_ignored"]
    assert report["checks"]["bootstrap_generates_empty"] is True
    assert report["checks"]["evidence_tracked"] is True
    assert report["ok"] is True


def test_drift_lines_and_counts(repo: Path):
    _write_ledgers(repo, 1, 1)
    _commit(repo)
    _write_ledgers(repo, 2, 3)
    state = rlp.ledger_state(repo, "ops/queue.json", "runtime")
    assert state["items"] == 2 and state["head_items"] == 1
    assert state["diff_add"] > 0
    assert rlp.ledger_state(repo, "ops/backlog.json", "runtime")["items"] == 3


def test_jsonl_ledger_counts_lines(repo: Path):
    ledger = repo / "data" / "decisions" / "ledger.jsonl"
    ledger.write_text('{"id":"d-1"}\n{"id":"d-2"}\n', encoding="utf-8")
    _commit(repo, "ledger")
    ledger.write_text('{"id":"d-1"}\n{"id":"d-2"}\n{"id":"d-3"}\n\n', encoding="utf-8")
    state = rlp.ledger_state(repo, "data/decisions/ledger.jsonl", "evidence")
    assert state["items"] == 3 and state["head_items"] == 2
    assert state["tracked"] is True and state["ignored"] is False


def test_rollback_removes_block_and_readds(repo: Path):
    _write_ledgers(repo, 1, 1)
    _commit(repo, "ledgers")
    (repo / ".gitignore").write_text(
        "*.log\n"
        f"{rlp.GITIGNORE_MARK_BEGIN}\nops/queue.json\nops/backlog.json\n{rlp.GITIGNORE_MARK_END}\n"
        "tmp/\n",
        encoding="utf-8",
    )
    _commit(repo)
    assert _git(repo, "rm", "--cached", "-q", "--", "ops/queue.json", "ops/backlog.json").returncode == 0

    dry = rlp.rollback(repo, apply=False)
    assert dry["gitignore_block_removed"] is True and dry["added"] == []
    assert rlp.GITIGNORE_MARK_BEGIN in (repo / ".gitignore").read_text(encoding="utf-8")

    applied = rlp.rollback(repo, apply=True)
    assert applied["gitignore_block_removed"] is True
    assert applied["added"] == ["ops/queue.json", "ops/backlog.json"]
    text = (repo / ".gitignore").read_text(encoding="utf-8")
    assert rlp.GITIGNORE_MARK_BEGIN not in text and "*.log" in text and "tmp/" in text
    assert rlp.is_tracked(repo, "ops/queue.json")
    assert rlp.is_ignored(repo, "ops/queue.json") is False
