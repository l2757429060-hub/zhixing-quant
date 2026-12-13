"""§10 提交集中制（ops/submit.py）单测。

覆盖：
- 包结构非法 rc=2 / 文件不存在 rc=3 / 路径穿越拒交；
- 提出后改动 → STALE_PACKAGE rc=7，不提交；
- 规模超限 → SCALE_REJECTED rc=8，且共享索引复原、不留暂存；
- 别线脏文件不被带入提交，提交后仍留在工作区；
- 两个 work 进程并发不重复提交；committed 幂等；
- retract 状态限制；状态流转字段完整；journal 留痕 EVT=submit_committed；
- v2 SLA：超 SLA 标 urgent、bypass 资格判定（rc=5 NOT_ELIGIBLE）、直通成功留痕、
  work 优先取 urgent 包。

测试全部离线：push_guard 一律 --no-push；gitlock / journal 走临时注入口，
绝不碰生产锁与生产 journal。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUBMIT = PROJECT_ROOT / "ops" / "submit.py"
PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

RC_OK = 0
RC_STRUCT = 2
RC_MISSING = 3
RC_NOT_ELIGIBLE = 5
RC_STALE = 7
RC_SCALE = 8


# ---------------------------------------------------------------- 夹具与助手

def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                          text=True, check=check)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "submit-test")
    (tmp_path / "base.txt").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "base")
    return tmp_path


def _env(repo: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["ASTOCK_GITLOCK_PATH"] = str(repo / ".test_write.lock")
    env["ASTOCK_JOURNAL_PATH"] = str(repo / "journal.jsonl")
    env["ASTOCK_SUBMIT_ROOT"] = str(repo)
    return env


def _run(repo: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(PY), str(SUBMIT), "--root", str(repo), *argv],
                          cwd=str(repo), env=_env(repo), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def _post(repo: Path, files: list[str], message: str = "feat(test): 待提交包",
          by: str = "research:q-t") -> str:
    proc = _run(repo, "post", "--by", by, "--files", ",".join(files), "-m", message)
    assert proc.returncode == RC_OK, proc.stdout + proc.stderr
    m = re.search(r"POSTED (\d{8}_\d{4}_[A-Za-z0-9_-]+)", proc.stdout)
    assert m, proc.stdout
    return m.group(1)


def _latest_pkg(repo: Path) -> dict:
    proc = _run(repo, "list", "--json")
    arr = json.loads(proc.stdout)
    assert arr, "队列为空"
    return arr[-1]


def _load_pkg(repo: Path, pkg: str) -> dict:
    proc = _run(repo, "show", pkg)
    assert proc.returncode == RC_OK, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def _age_pkg(repo: Path, pkg: str, minutes: float) -> None:
    p = repo / "data" / "submit_queue" / f"{pkg}.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["created_at"] = (datetime.now() - timedelta(minutes=minutes)).isoformat(
        timespec="seconds")
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _journal_lines(repo: Path) -> list[str]:
    f = repo / "journal.jsonl"
    if not f.exists():
        return []
    return [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _commit_files(repo: Path, sha: str) -> list[str]:
    out = _git(repo, "show", "--name-only", "--format=", sha).stdout.split()
    return [p for p in out if p]


# ---------------------------------------------------------------- post 校验

def test_post_rejects_empty_files(repo: Path) -> None:
    proc = _run(repo, "post", "--by", "research:q-1", "--files", "", "-m", "x")
    assert proc.returncode == RC_STRUCT


def test_post_rejects_empty_message(repo: Path) -> None:
    (repo / "a.py").write_text("print(1)\n", encoding="utf-8")
    proc = _run(repo, "post", "--by", "research:q-1", "--files", "a.py", "-m", "   ")
    assert proc.returncode == RC_STRUCT


def test_post_rejects_missing_file(repo: Path) -> None:
    proc = _run(repo, "post", "--by", "research:q-1", "--files", "nope.py", "-m", "x")
    assert proc.returncode == RC_MISSING


def test_post_rejects_traversal_path(repo: Path) -> None:
    proc = _run(repo, "post", "--by", "research:q-1", "--files", "../escape.py", "-m", "x")
    assert proc.returncode == RC_STRUCT


def test_post_ok_records_hash_lines_and_pending(repo: Path) -> None:
    (repo / "feat_a.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    pkg = _post(repo, ["feat_a.py"])
    data = _load_pkg(repo, pkg)
    assert data["status"] == "pending"
    assert data["by"] == "research:q-t"
    assert len(data["files"]) == 1
    entry = data["files"][0]
    assert len(entry["sha256"]) == 64
    assert entry["lines"] == 3
    # 包名带时间戳前缀且唯一
    assert pkg[:15].count("_") >= 1


def test_post_two_packages_unique_names(repo: Path) -> None:
    (repo / "a.py").write_text("a\n", encoding="utf-8")
    (repo / "b.py").write_text("b\n", encoding="utf-8")
    p1 = _post(repo, ["a.py"], message="first")
    p2 = _post(repo, ["b.py"], message="second")
    assert p1 != p2
    assert p1[:8].isdigit() and p2[:8].isdigit()


# ---------------------------------------------------------------- stale / scale / 隔离

def test_work_stale_after_modify_rejects_without_commit(repo: Path) -> None:
    (repo / "feat_s.py").write_text("v1\n", encoding="utf-8")
    pkg = _post(repo, ["feat_s.py"])
    # 提出之后别线又改了同一文件
    (repo / "feat_s.py").write_text("v2-changed\n", encoding="utf-8")

    proc = _run(repo, "work", "--no-push")
    assert proc.returncode == RC_STALE
    data = _load_pkg(repo, pkg)
    assert data["status"] == "stale"
    assert "feat_s.py" in data["stale_paths"]
    # 没有产生新提交
    commits = _git(repo, "log", "--format=%H").stdout.split()
    assert len(commits) == 1


def test_work_scale_rejected_restores_index(repo: Path) -> None:
    # business 类目上限 3 文件：造 4 个 .py 必越线（根目录未知后缀一律算 business）
    files = [f"big_{i}.py" for i in range(4)]
    for f in files:
        (repo / f).write_text("x\n", encoding="utf-8")
    pkg = _post(repo, files, message="feat: 越线大包")

    proc = _run(repo, "work", "--no-push")
    assert proc.returncode == RC_SCALE
    data = _load_pkg(repo, pkg)
    assert data["status"] == "rejected"
    assert "scale" in (data["rejected_reason"] or "")
    # 共享索引不得残留本包暂存条目
    staged = _git(repo, "diff-index", "--cached", "--name-only", "HEAD").stdout.split()
    assert staged == []
    # 没有产生新提交
    commits = _git(repo, "log", "--format=%H").stdout.split()
    assert len(commits) == 1


def test_dirty_other_line_file_stays_out_of_commit(repo: Path) -> None:
    # 别线留在工作区的脏改动：一个未跟踪文件 + 一个已跟踪文件的改动
    (repo / "dirty_wip.txt").write_text("other lane wip\n", encoding="utf-8")
    (repo / "base.txt").write_text("base\nbase modified by other lane\n", encoding="utf-8")

    (repo / "feat_d.py").write_text("print('d')\n", encoding="utf-8")
    pkg = _post(repo, ["feat_d.py"])

    proc = _run(repo, "work", "--no-push")
    assert proc.returncode == RC_OK, proc.stdout + proc.stderr
    data = _load_pkg(repo, pkg)
    assert data["status"] == "committed"

    # 脏文件仍在工作区（未跟踪 / 已改动）；新提交只含包内路径
    status = _git(repo, "status", "--porcelain").stdout
    assert "dirty_wip.txt" in status
    assert "base.txt" in status
    assert _commit_files(repo, data["committed_sha"]) == ["feat_d.py"]


# ---------------------------------------------------------------- 并发 / 幂等

def test_concurrent_two_workers_do_not_double_commit(repo: Path) -> None:
    (repo / "worker_c.py").write_text("print('c')\n", encoding="utf-8")
    _post(repo, ["worker_c.py"])

    procs = [subprocess.Popen([str(PY), str(SUBMIT), "--root", str(repo),
                               "work", "--no-push"], env=_env(repo),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace")
             for _ in range(2)]
    results = [p.communicate(timeout=120) for p in procs]
    combined = "\n".join(o + e for o, e in results)

    commits = _git(repo, "log", "--format=%H").stdout.split()
    assert len(commits) == 2, f"并发产生了重复提交：{commits}\n{combined}"  # base + 恰好一条
    assert "COMMITTED" in combined, f"没有任何进程完成提交：{combined}"


def test_committed_package_is_idempotent(repo: Path) -> None:
    (repo / "feat_i.py").write_text("print('i')\n", encoding="utf-8")
    pkg = _post(repo, ["feat_i.py"])

    first = _run(repo, "work", "--no-push")
    assert first.returncode == RC_OK
    second = _run(repo, "work", "--no-push")
    assert second.returncode == RC_OK
    assert "ALREADY_COMMITTED" in second.stdout

    commits = _git(repo, "log", "--format=%H").stdout.split()
    assert len(commits) == 2
    data = _load_pkg(repo, pkg)
    assert data["status"] == "committed"


# ---------------------------------------------------------------- retract 状态限制

def test_retract_pending_ok(repo: Path) -> None:
    (repo / "r.py").write_text("r\n", encoding="utf-8")
    pkg = _post(repo, ["r.py"])
    proc = _run(repo, "retract", pkg, "--reason", "改主意了")
    assert proc.returncode == RC_OK
    data = _load_pkg(repo, pkg)
    assert data["status"] == "rejected"
    assert "retracted" in (data["rejected_reason"] or "")


def test_retract_committed_refused(repo: Path) -> None:
    (repo / "rc.py").write_text("rc\n", encoding="utf-8")
    pkg = _post(repo, ["rc.py"])
    assert _run(repo, "work", "--no-push").returncode == RC_OK
    proc = _run(repo, "retract", pkg, "--reason", "太晚了")
    assert proc.returncode == RC_STRUCT


def test_retract_claimed_refused(repo: Path) -> None:
    (repo / "cl.py").write_text("cl\n", encoding="utf-8")
    pkg = _post(repo, ["cl.py"])
    # 手工改成 claimed 态（模拟另一提交工持有中）
    p = repo / "data" / "submit_queue" / f"{pkg}.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["status"] = "claimed"
    data["claimed_by"] = "ops:99999"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    proc = _run(repo, "retract", pkg, "--reason", "x")
    assert proc.returncode == RC_STRUCT


# ---------------------------------------------------------------- 状态字段 / 留痕

def test_state_transition_fields_complete(repo: Path) -> None:
    (repo / "f.py").write_text("f\n", encoding="utf-8")
    pkg = _post(repo, ["f.py"])
    assert _run(repo, "work", "--no-push").returncode == RC_OK
    data = _load_pkg(repo, pkg)

    assert data["claimed_by"].startswith("ops:")
    assert data["claimed_at"]
    assert data["committed_sha"]
    assert data["committed_via"] == "ops"
    transitions = [(h["from"], h["to"]) for h in data["history"]]
    assert ("", "pending") in transitions
    assert ("pending", "claimed") in transitions
    assert ("claimed", "committed") in transitions


def test_journal_records_submit_committed_event(repo: Path) -> None:
    (repo / "j.py").write_text("j\n", encoding="utf-8")
    pkg = _post(repo, ["j.py"])
    assert _run(repo, "work", "--no-push").returncode == RC_OK

    lines = _journal_lines(repo)
    committed = [ln for ln in lines if "EVT=submit_committed" in ln and pkg in ln]
    assert committed, f"journal 缺少 submit_committed 留痕：{lines}"
    assert "sha=" in committed[0]


def test_show_missing_package_rc3(repo: Path) -> None:
    proc = _run(repo, "show", "no-such-pkg")
    assert proc.returncode == RC_MISSING


# ---------------------------------------------------------------- v2 SLA / bypass

def test_escalate_marks_urgent_after_sla(repo: Path) -> None:
    (repo / "u.py").write_text("u\n", encoding="utf-8")
    pkg = _post(repo, ["u.py"])
    _age_pkg(repo, pkg, 31)  # 超 30 分钟 SLA

    _run(repo, "list")  # 读路径触发升级留痕
    data = _load_pkg(repo, pkg)
    assert data["urgent"] is True
    assert data["urgent_at"]
    lines = _journal_lines(repo)
    assert any("EVT=submit_urgent" in ln and pkg in ln for ln in lines)


def test_bypass_not_eligible_before_urgent_grace(repo: Path) -> None:
    (repo / "g.py").write_text("g\n", encoding="utf-8")
    pkg = _post(repo, ["g.py"])
    _age_pkg(repo, pkg, 35)  # urgent 了，但未满 30+20=50 分钟直通宽限

    proc = _run(repo, "bypass", pkg, "--by", "research:q-t", "--no-push")
    assert proc.returncode == RC_NOT_ELIGIBLE
    data = _load_pkg(repo, pkg)
    assert data["status"] == "pending"


def test_bypass_eligible_commits_and_journals(repo: Path) -> None:
    (repo / "b.py").write_text("b\n", encoding="utf-8")
    pkg = _post(repo, ["b.py"])
    _age_pkg(repo, pkg, 51)  # 超 SLA 30 + urgent 宽限 20

    proc = _run(repo, "bypass", pkg, "--by", "research:q-t", "--no-push")
    assert proc.returncode == RC_OK, proc.stdout + proc.stderr
    data = _load_pkg(repo, pkg)
    assert data["status"] == "committed"
    assert data["committed_via"] == "bypass"
    assert data["bypass_by"] == "research:q-t"

    lines = _journal_lines(repo)
    assert any("EVT=submit_bypass" in ln and pkg in ln for ln in lines)


def test_work_prefers_urgent_package(repo: Path) -> None:
    (repo / "old.py").write_text("old\n", encoding="utf-8")
    (repo / "fresh.py").write_text("fresh\n", encoding="utf-8")
    urgent_pkg = _post(repo, ["old.py"], message="old 积压包")
    fresh_pkg = _post(repo, ["fresh.py"], message="fresh 新包")
    _age_pkg(repo, urgent_pkg, 31)

    # 只取 1 个：必须先办 urgent 的旧包，新包继续排队
    assert _run(repo, "work", "--max", "1", "--no-push").returncode == RC_OK
    old_data = _load_pkg(repo, urgent_pkg)
    fresh_data = _load_pkg(repo, fresh_pkg)
    assert old_data["status"] == "committed"
    assert fresh_data["status"] == "pending"


def test_bypass_review_marks_compliant(repo: Path) -> None:
    (repo / "rv.py").write_text("rv\n", encoding="utf-8")
    pkg = _post(repo, ["rv.py"])
    _age_pkg(repo, pkg, 51)
    assert _run(repo, "bypass", pkg, "--by", "research:q-t", "--no-push").returncode == RC_OK

    # 提交工巡检：核对直通只动了包里列的文件
    _run(repo, "work", "--no-push")
    data = _load_pkg(repo, pkg)
    assert data["bypass_review"] == "compliant"
