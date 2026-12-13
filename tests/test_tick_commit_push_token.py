"""q-280：``tick_commit --push`` 缺 GH_TOKEN 时从 git credential 取 token。

验收口径（来自队列）：
- env 有 GH_TOKEN → 一次 credential 都不调；
- env 没有 → ``git credential fill`` 取到就用，只注入子进程 env，不落盘不打印；
- 取不到 → rc≠0 并报「缺 GH_TOKEN」，提交本身也不做（别白提交一次）；
- dry-run 不取；
- 不改 push_via_api.py 的重放逻辑（本文件只测本地参数与环境，不触网）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ops import tick_commit as tc  # noqa: E402


class FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class Recorder:
    """记录调用参数；可配置返回或抛异常。"""

    def __init__(self, result=None, exc: BaseException | None = None) -> None:
        self.result = result
        self.exc = exc
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((list(cmd), dict(kwargs)))
        if self.exc is not None:
            raise self.exc
        return self.result


CRED_OUT = "protocol=https\nhost=github.com\nusername=l2757429060-hub\npassword=ghp_faketoken123\n"


# ————————————————— 1) token 解析 —————————————————
def test_env_token_short_circuits_credential(tmp_path: Path) -> None:
    runner = Recorder(exc=AssertionError("不该调用 git credential"))
    token, source = tc.resolve_push_token(tmp_path, env={"GH_TOKEN": " ghp_env "}, runner=runner)
    assert (token, source) == ("ghp_env", "env")
    assert runner.calls == []


def test_credential_fill_returns_password(tmp_path: Path) -> None:
    runner = Recorder(result=FakeProc(0, CRED_OUT))
    token, source = tc.resolve_push_token(tmp_path, env={}, runner=runner)
    assert (token, source) == ("ghp_faketoken123", "credential")

    cmd, kwargs = runner.calls[0]
    assert cmd == ["git", "credential", "fill"]
    assert "protocol=https" in kwargs["input"] and "host=github.com" in kwargs["input"]
    assert kwargs["input"].endswith("\n\n")          # credential 协议要求空行收尾
    assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert kwargs["env"]["GCM_INTERACTIVE"] == "never"
    assert kwargs["timeout"] == tc.CRED_TIMEOUT_SEC

    # 传入的 env 不被原地改（不污染调用方进程环境）
    assert "GIT_TERMINAL_PROMPT" not in os.environ


def test_credential_missing_returns_none(tmp_path: Path) -> None:
    runner = Recorder(result=FakeProc(1, "", "fatal: could not read Username"))
    assert tc.resolve_push_token(tmp_path, env={}, runner=runner) == (None, "missing")


def test_credential_empty_password_and_exceptions_are_none(tmp_path: Path) -> None:
    empty = Recorder(result=FakeProc(0, "protocol=https\nhost=github.com\nusername=x\npassword=\n"))
    assert tc.token_from_git_credential(tmp_path, runner=empty) is None

    timeout = Recorder(exc=subprocess.TimeoutExpired("git", 30))
    assert tc.token_from_git_credential(tmp_path, runner=timeout) is None

    nocmd = Recorder(exc=FileNotFoundError("git"))
    assert tc.token_from_git_credential(tmp_path, runner=nocmd) is None


# ————————————————— 2) commit(--push) 接线 —————————————————
def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "tick-test")
    (tmp_path / "a.txt").write_text("v1\n", encoding="utf-8")
    queue = tmp_path / "ops" / "queue.json"
    queue.parent.mkdir(parents=True, exist_ok=True)
    queue.write_text(json.dumps({"items": [{"id": "q-280", "files": ["a.txt"]}]},
                                ensure_ascii=False), encoding="utf-8")
    stub = tmp_path / "ops" / "commit_scale.py"
    stub.write_text("import sys\nprint('scale-stub OK')\nsys.exit(0)\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "base")
    return tmp_path


def _stub_push(repo: Path) -> tuple[Path, Path]:
    """替身推送脚本：只把看到的 GH_TOKEN 记成 JSON（长度），不触网。"""
    out = repo / "push_seen.json"
    script = repo / "push_stub.py"
    script.write_text(
        "import json, os, sys\n"
        f"tok = os.environ.get('GH_TOKEN') or ''\n"
        f"open(r'{out}', 'w', encoding='utf-8').write(json.dumps({{'has': bool(tok), 'len': len(tok)}}))\n"
        "print('stub push ok')\n"
        "sys.exit(0)\n", encoding="utf-8")
    return script, out


def test_commit_push_injects_credential_token_without_leak(repo: Path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    script, seen = _stub_push(repo)
    monkeypatch.setattr(tc, "PUSH_SCRIPT", script)
    runner = Recorder(result=FakeProc(0, CRED_OUT))

    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    code = tc.commit(repo, task_id="q-280", paths=["a.txt"], message="push me",
                     push=True, lock=False, credential_runner=runner)

    assert code == tc.RC_OK
    assert len(runner.calls) == 1                        # 恰好取一次
    assert json.loads(seen.read_text(encoding="utf-8")) == {"has": True, "len": len("ghp_faketoken123")}
    assert _git(repo, "log", "-1", "--format=%s").stdout.strip() == "push me"
    out = capsys.readouterr().out
    assert "ghp_faketoken123" not in out                  # 不打印 token 本体
    assert "git credential" in out


def test_commit_push_missing_token_fails_before_commit(repo: Path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    script, seen = _stub_push(repo)
    monkeypatch.setattr(tc, "PUSH_SCRIPT", script)
    runner = Recorder(result=FakeProc(1, "", "fatal: could not read Password"))
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()

    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    code = tc.commit(repo, task_id="q-280", paths=["a.txt"], message="should not commit",
                     push=True, lock=False, credential_runner=runner)

    assert code == tc.RC_FAIL
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head   # 没白提交
    assert not seen.exists()                                       # 推送脚本没被调用
    assert "缺 GH_TOKEN" in capsys.readouterr().out


def test_dry_run_does_not_fetch_credential(repo: Path, monkeypatch) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    runner = Recorder(exc=AssertionError("dry-run 不该取 token"))
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    code = tc.commit(repo, task_id="q-280", paths=["a.txt"], message="dry",
                     push=True, dry_run=True, lock=False, credential_runner=runner)
    assert code == tc.RC_OK
    assert runner.calls == []
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head
