"""tests/test_proc_spawn.py — ops/proc.py 统一启动助手验收

覆盖口径（对应任务硬要求）：
1. Windows 分支助手产出的 kwargs 含 ``CREATE_NO_WINDOW``；``detach=True`` 再叠加
   ``DETACHED_PROCESS``；``STARTUPINFO`` 双保险置上 ``SW_HIDE``；
2. 真实短进程 ``python -c "print('x')"`` 仍能从 stdout 回读 ``x``（管道没被切断）；
3. 管道 + 隐藏窗口组合下进程正常退出、退出码正确传递（``sys.exit(3)`` → rc=3）；
4. 非 Windows 分支不炸：不注入 ``creationflags`` / ``startupinfo``；
5. 现有行为参数（cwd / env / stdout / stdin / capture_output）原样透传。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("ops_proc", ROOT / "ops" / "proc.py")
proc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proc)


def test_windowless_kwargs_windows_flags(monkeypatch):
    """Windows：NO_WINDOW 必带；非 detach 不带 DETACHED；STARTUPINFO 隐藏置位。"""
    monkeypatch.setattr(proc.os, "name", "nt")
    kw = proc.windowless_kwargs()
    assert kw["creationflags"] & proc.CREATE_NO_WINDOW
    assert not (kw["creationflags"] & proc.DETACHED_PROCESS)
    si = kw["startupinfo"]
    assert si is not None
    assert si.dwFlags & proc.STARTF_USESHOWWINDOW
    assert si.wShowWindow == proc.SW_HIDE

    kw_det = proc.windowless_kwargs(detach=True)
    assert kw_det["creationflags"] & proc.CREATE_NO_WINDOW
    assert kw_det["creationflags"] & proc.DETACHED_PROCESS


def test_windowless_kwargs_posix_empty(monkeypatch):
    """POSIX：不注入任何 Windows 专属参数。"""
    monkeypatch.setattr(proc.os, "name", "posix")
    assert proc.windowless_kwargs() == {}
    assert proc.windowless_kwargs(detach=True) == {}


def test_run_reads_stdout():
    """真实短进程：stdout 管道回读正常。"""
    out = proc.run([sys.executable, "-c", "print('x')"], capture_output=True, text=True)
    assert out.returncode == 0
    assert out.stdout.strip() == "x"


def test_run_rc_propagates():
    """退出码传递：子进程 sys.exit(3) → rc=3。"""
    out = proc.run(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        capture_output=True, text=True,
    )
    assert out.returncode == 3


def test_popen_pipe_file_redirect_and_rc(tmp_path):
    """Popen + 文件重定向（派工器主路径同款）：正常退出、日志落盘可读。"""
    log = tmp_path / "child.log"
    with log.open("w", encoding="utf-8") as fh:
        p = proc.Popen(
            [sys.executable, "-c", "print('hello-from-child')"],
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    rc = p.wait()
    assert rc == 0
    assert "hello-from-child" in log.read_text(encoding="utf-8")


def test_posix_popen_kwargs_no_flags(monkeypatch):
    """POSIX 分支：Popen 收到的 kwargs 里没有 creationflags/startupinfo。"""
    captured: dict = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(proc.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(proc.os, "name", "posix")
    proc.Popen(["true"])
    assert "creationflags" not in captured
    assert "startupinfo" not in captured


def test_windows_popen_kwargs_have_flags(monkeypatch):
    """Windows 分支：Popen 收到 NO_WINDOW 标志与隐藏 STARTUPINFO。"""
    captured: dict = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(proc.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(proc.os, "name", "nt")
    proc.Popen(["cmd"], stdout=subprocess.PIPE)
    assert captured["creationflags"] & proc.CREATE_NO_WINDOW
    assert captured["startupinfo"] is not None
    assert captured["startupinfo"].wShowWindow == proc.SW_HIDE


def test_kwargs_passthrough(monkeypatch, tmp_path):
    """cwd / env / stdin 等现有行为参数原样透传给底层 Popen。"""
    captured: dict = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(proc.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(proc.os, "name", "nt")
    proc.Popen(
        ["x"],
        cwd=str(tmp_path),
        env={"A": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    assert captured["cwd"] == str(tmp_path)
    assert captured["env"] == {"A": "1"}
    assert captured["stdin"] is subprocess.PIPE
    assert captured["stdout"] is subprocess.DEVNULL
