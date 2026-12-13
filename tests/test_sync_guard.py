"""tests/test_sync_guard.py — §13 云端同步闸门单测。

每个用例在 tmp_path 里造真 git 仓库（init + bare 远端 + 真提交），**不 mock git**：
C1 三态（达标 / 落后无备份 / 备份分支等效达标）、C2 未跟踪计数、C3 manifest 缺失
UNKNOWN、GitHub push 失败分类与 outbox 落盘、retry 递增 retry_count、超 24h urgent、
Gitee 配额闸门（超大单文件 / 超大 pack）、Gitee 凭据缺失报 GITEE_AUTH、token 打码、
配额类记录 retry 跳过不做无意义重试、推送成功清账。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_sync_guard_under_test", ROOT / "ops" / "sync_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sg = _load()


# ------------------------------------------------------------------ helpers
def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if check:
        assert proc.returncode == 0, f"git {' '.join(args)} 失败：{proc.stderr}"
    return proc


def _repo(tmp_path: Path, name: str = "work") -> Path:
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


def _bare(tmp_path: Path, name: str = "origin.git") -> Path:
    bare = tmp_path / name
    bare.mkdir()
    _git(bare, "init", "-q", "--bare", "-b", "main")
    return bare


def _commit(repo: Path, message: str, files: dict[str, str]) -> str:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _link_origin(repo: Path, bare: Path) -> None:
    _git(repo, "remote", "add", "origin", str(bare))


def _manifest(tmp_path: Path, entries: list | None = None) -> Path:
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps({"entries": entries or []}, ensure_ascii=False),
                  encoding="utf-8")
    return mp


def _seed_outbox(repo: Path, rec: dict) -> Path:
    od = repo / "data" / "outbox" / "push"
    od.mkdir(parents=True, exist_ok=True)
    path = od / "20261207_120000_seed.json"
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ------------------------------------------------------------------ C1 判据
def test_c1_pass_when_in_sync(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    _commit(repo, "first", {"a.txt": "one\n"})
    _git(repo, "push", "-q", "origin", "main")

    report = sg.evaluate(repo, _manifest(tmp_path))
    assert report["verdict"] == sg.VERDICT_SYNC_OK
    assert report["c1"]["status"] == "pass"
    assert report["c1"]["ahead"] == 0
    assert report["c2"]["status"] == "pass"
    assert report["c3"]["status"] == "pass"


def test_c1_behind_without_backup_branch(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    _commit(repo, "first", {"a.txt": "one\n"})
    _git(repo, "push", "-q", "origin", "main")

    # 第二个克隆在远端再加一个提交，本地落后
    other = _repo(tmp_path, "work2")
    _link_origin(other, bare)
    _git(other, "fetch", "-q", "origin")
    _git(other, "reset", "-q", "--hard", "origin/main")
    _commit(other, "second", {"b.txt": "two\n"})
    _git(other, "push", "-q", "origin", "main")

    _git(repo, "fetch", "-q", "origin")
    c1 = sg.check_c1(repo)
    assert c1["status"] == "behind"
    assert c1["behind"] == 1
    assert c1["ahead"] == 0
    report = sg.evaluate(repo, _manifest(tmp_path))
    assert report["verdict"] == sg.VERDICT_BEHIND


def test_c1_backup_branch_equivalent_pass(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    _commit(repo, "first", {"a.txt": "one\n"})
    _git(repo, "push", "-q", "origin", "main")
    head = _commit(repo, "second", {"b.txt": "two\n"})

    # 本地独有提交经 backup/<date> 分支上云，远端 ref == 本地 HEAD 即等效达标
    _git(repo, "push", "-q", "origin", f"HEAD:backup/2026-12-07-1746")
    c1 = sg.check_c1(repo)
    assert c1["status"] == "pass"
    assert c1["via"] == "backup_branch"
    assert c1["ahead"] == 1
    assert head.startswith(_git(repo, "rev-parse", "HEAD").stdout.strip()[:7])


# ------------------------------------------------------------------ C2 / C3
def test_c2_counts_untracked_and_modified(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    _commit(repo, "first", {"a.txt": "one\n"})

    (repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    (repo / "a.txt").write_text("modified\n", encoding="utf-8")
    c2 = sg.check_c2(repo)
    assert c2["status"] == "dirty"
    assert c2["dirty"] == 2
    assert c2["untracked"] == 1
    assert c2["uncommitted"] == 1


def test_c3_missing_manifest_is_unknown_not_pass(tmp_path):
    repo = _repo(tmp_path)
    missing = tmp_path / "nope_manifest.json"
    c3 = sg.check_c3(repo, manifest_path=missing)
    assert c3["status"] == "unknown"
    report = sg.evaluate(repo, manifest_path=missing)
    assert report["verdict"] == sg.VERDICT_UNKNOWN
    assert "UNKNOWN" in c3["reason"] or "不存在" in c3["reason"]


def test_c3_unbacked_when_irreplaceable_has_no_backup_ref(tmp_path):
    repo = _repo(tmp_path)
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps({"entries": [
        {"path": "data/weights.bin", "irreplaceable": True, "backup_ref": ""},
    ]}), encoding="utf-8")
    c3 = sg.check_c3(repo, manifest_path=mp)
    assert c3["status"] == "unbacked"
    assert c3["unaddressed"] == 1
    report = sg.evaluate(repo, manifest_path=mp)
    assert report["verdict"] == sg.VERDICT_UNBACKED


# ------------------------------------------------------------------ push / outbox
def test_push_network_down_records_outbox(tmp_path, monkeypatch):
    for key in ("ASTOCK_GITEE_OWNER", "ASTOCK_GITEE_REPO", "ASTOCK_GITEE_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    repo = _repo(tmp_path)
    # 不可达远端：直连与代理都应快速被拒，归 NETWORK_DOWN 并进 outbox
    _git(repo, "remote", "add", "origin", "https://127.0.0.1:1/nope.git")
    _commit(repo, "first", {"a.txt": "one\n"})

    result = sg.do_push(repo)
    assert result["ok"] is False
    assert result["reason"] == sg.REASON_NETWORK_DOWN
    outbox = Path(result["outbox"])
    assert outbox.exists()

    rec = json.loads(outbox.read_text(encoding="utf-8"))
    assert rec["remote"] == "github"
    assert rec["branch"].startswith("backup/")
    assert rec["sha"]
    assert rec["retry_count"] == 0
    assert rec["last_try"]
    assert rec["reason"] == sg.REASON_NETWORK_DOWN


def test_push_success_clears_outbox(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    head = _commit(repo, "first", {"a.txt": "one\n"})

    _seed_outbox(repo, {
        "remote": "github", "branch": "main", "sha": head,
        "reason": "NETWORK_DOWN", "retry_count": 1, "last_try": sg._now(),
        "created_at": sg._now(), "detail": "旧失败记录", "attempts": [],
    })
    result = sg.do_push(repo)
    assert result["ok"] is True
    assert result["cleared"]
    assert list((repo / "data" / "outbox" / "push").glob("*.json")) == []


def test_retry_increments_retry_count(tmp_path):
    repo = _repo(tmp_path)
    _git(repo, "remote", "add", "origin", "https://127.0.0.1:1/nope.git")
    head = _commit(repo, "first", {"a.txt": "one\n"})
    old_try = (datetime.now() - timedelta(minutes=10)).isoformat(timespec="seconds")
    _seed_outbox(repo, {
        "remote": "github", "branch": "main", "sha": head,
        "reason": "NETWORK_DOWN", "retry_count": 2, "last_try": old_try,
        "created_at": sg._now(), "detail": "旧失败记录", "attempts": [],
    })

    summary = sg.do_retry(repo)
    assert summary["cleared"] == 0
    assert summary["failed"] == 1
    rec_path = list((repo / "data" / "outbox" / "push").glob("*.json"))[0]
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["retry_count"] == 3
    assert rec["last_try"] >= old_try


def test_retry_over_24h_marks_urgent(tmp_path):
    repo = _repo(tmp_path)
    _git(repo, "remote", "add", "origin", "https://127.0.0.1:1/nope.git")
    head = _commit(repo, "first", {"a.txt": "one\n"})
    created = (datetime.now() - timedelta(hours=25)).isoformat(timespec="seconds")
    _seed_outbox(repo, {
        "remote": "github", "branch": "main", "sha": head,
        "reason": "NETWORK_DOWN", "retry_count": 5, "last_try": created,
        "created_at": created, "detail": "挂了一天多", "attempts": [],
    })

    summary = sg.do_retry(repo)
    assert summary["urgent"] is True
    assert summary["urgent_count"] == 1
    rec_path = list((repo / "data" / "outbox" / "push").glob("*.json"))[0]
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["urgent"] is True


# ------------------------------------------------------------------ Gitee 配额闸门
def test_gitee_quota_rejects_oversized_single_file(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    gate = sg.gitee_quota_gate(
        repo, largest=("data/big.bin", 60 * 1024 * 1024),
        pack_bytes=10 * 1024 * 1024)
    assert gate["ok"] is False
    assert any("50 MB" in r for r in gate["reasons"])
    assert gate["guidance"]


def test_gitee_quota_rejects_oversized_pack(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    gate = sg.gitee_quota_gate(
        repo, largest=("a.txt", 1024),
        pack_bytes=450 * 1024 * 1024)
    assert gate["ok"] is False
    assert any("400 MB" in r for r in gate["reasons"])


def test_gitee_quota_gate_passes_clean_repo(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})
    gate = sg.gitee_quota_gate(
        repo, largest=("a.txt", 1024), pack_bytes=20 * 1024 * 1024)
    assert gate["ok"] is True
    assert gate["reasons"] == []


def test_gitee_missing_credentials_reports_auth_not_crash(tmp_path, monkeypatch):
    for key in ("ASTOCK_GITEE_OWNER", "ASTOCK_GITEE_REPO", "ASTOCK_GITEE_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    repo = _repo(tmp_path)
    _commit(repo, "first", {"a.txt": "one\n"})

    result = sg.do_push(repo, remote="gitee")
    assert result["ok"] is False
    assert result["reason"] == sg.REASON_GITEE_AUTH
    rec = json.loads(Path(result["outbox"]).read_text(encoding="utf-8"))
    assert rec["needs_human"] is True
    assert rec["remote"] == "gitee"


def test_token_is_masked_in_log_text():
    token = "abcdef1234567890xyz"
    text = f"remote: 401 invalid token {token} expired"
    masked = sg._mask_text(text, token)
    assert token not in masked
    assert "abcd***" in masked
    # 空令牌不崩
    assert sg._mask_text("no secret", None) == "no secret"


def test_gitee_quota_record_skipped_in_retry(tmp_path):
    repo = _repo(tmp_path)
    head = _commit(repo, "first", {"a.txt": "one\n"})
    _seed_outbox(repo, {
        "remote": "gitee", "branch": "main", "sha": head,
        "reason": "GITEE_QUOTA", "needs_human": True, "retry_count": 1,
        "last_try": sg._now(), "created_at": sg._now(),
        "detail": "pack 超限", "guidance": sg.GITEE_QUOTA_GUIDANCE, "attempts": [],
    })

    summary = sg.do_retry(repo)
    assert summary["skipped"] == 1
    assert summary["failed"] == 0
    rec_path = list((repo / "data" / "outbox" / "push").glob("*.json"))[0]
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["needs_human"] is True
    assert rec["retry_count"] == 1  # 配额问题不递增、不重试
    assert rec["guidance"]


# ------------------------------------------------------------------ 备份分支推送 / 分叉闸门
def test_default_push_goes_to_backup_branch_and_reads_back(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    head = _commit(repo, "first", {"a.txt": "one\n"})

    result = sg.do_push(repo)
    assert result["ok"] is True
    assert result["branch"].startswith("backup/")
    assert result["verified"] is True

    ls = _git(repo, "ls-remote", "--heads", "origin")
    assert any(
        line.split()[0] == head and line.split()[1].endswith(result["branch"])
        for line in ls.stdout.splitlines())

    state = sg._read_state(repo)
    assert state["last_backup"]["sha"] == head
    assert state["last_backup"]["branch"] == result["branch"]


def test_to_main_rejected_when_diverged(tmp_path):
    repo = _repo(tmp_path)
    bare = _bare(tmp_path)
    _link_origin(repo, bare)
    _commit(repo, "first", {"a.txt": "one\n"})
    _git(repo, "push", "-q", "origin", "main")

    other = _repo(tmp_path, "work2")
    _link_origin(other, bare)
    _git(other, "fetch", "-q", "origin")
    _git(other, "reset", "-q", "--hard", "origin/main")
    _commit(other, "second", {"b.txt": "two\n"})
    _git(other, "push", "-q", "origin", "main")
    _git(repo, "fetch", "-q", "origin")

    result = sg.do_push(repo, to_main=True)
    assert result["ok"] is False
    assert result["reason"] == sg.REASON_REJECTED_DIVERGED
    assert result["needs_human"] is True
    assert "分叉期禁推 main" in result["detail"]

    # 远端 main 没有被本次闸门改动
    main_sha = _git(bare, "rev-parse", "main").stdout.strip()
    other_head = _git(other, "rev-parse", "HEAD").stdout.strip()
    assert main_sha == other_head


def test_non_fastforward_is_diverged_and_skipped(tmp_path):
    text = ("! [rejected] main -> main (fetch first); Updates were rejected because "
            "the remote contains work that you do not have locally.")
    assert sg._classify_failure(text) == sg.REASON_REJECTED_DIVERGED

    repo = _repo(tmp_path)
    head = _commit(repo, "first", {"a.txt": "one\n"})
    # 旧粗分类 REJECTED 的分叉记录：retry 时回迁为 REJECTED_DIVERGED 并跳过
    _seed_outbox(repo, {
        "remote": "github", "branch": "main", "sha": head,
        "reason": "REJECTED", "needs_human": False, "retry_count": 1,
        "last_try": sg._now(), "created_at": sg._now(), "detail": text, "attempts": [],
    })

    summary = sg.do_retry(repo)
    assert summary["skipped"] == 1
    assert summary["failed"] == 0
    rec_path = list((repo / "data" / "outbox" / "push").glob("*.json"))[0]
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["reason"] == sg.REASON_REJECTED_DIVERGED
    assert rec["needs_human"] is True
    assert rec["retry_count"] == 1  # 分叉问题不重试、不递增
    assert rec["guidance"]
