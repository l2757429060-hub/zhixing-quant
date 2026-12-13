"""qwen_tuning/live_monitor.py 单测（二）：Win32 进程探活与命令行主循环。

ctypes 整体替换成假模块，--once / Ctrl+C / interval 下限都不启真实循环。
取数与渲染见 test_live_monitor.py。
"""
from __future__ import annotations

import sys
import types

import pytest

from qwen_tuning import live_monitor as lm


def _fake_ctypes(handle: int, exit_code: int, get_ok: bool = True):
    class Code:
        def __init__(self):
            self.value = 0

    class Kernel32:
        def __init__(self):
            self.closed = []

        def OpenProcess(self, access, inherit, pid):
            return handle

        def GetExitCodeProcess(self, h, ref):
            ref.value = exit_code
            return 1 if get_ok else 0

        def CloseHandle(self, h):
            self.closed.append(h)

    mod = types.ModuleType("ctypes")
    mod.c_ulong = Code
    mod.byref = lambda obj: obj
    mod.windll = types.SimpleNamespace(kernel32=Kernel32())
    return mod, mod.windll.kernel32


@pytest.mark.parametrize("pid", [0, -5])
def test_pid_alive_non_positive_false(pid):
    assert lm.pid_alive(pid) is False


def test_pid_alive_open_failed(monkeypatch):
    mod, _ = _fake_ctypes(handle=0, exit_code=259)
    monkeypatch.setitem(sys.modules, "ctypes", mod)
    assert lm.pid_alive(1234) is False


def test_pid_alive_still_running_true(monkeypatch):
    mod, k32 = _fake_ctypes(handle=7, exit_code=259)
    monkeypatch.setitem(sys.modules, "ctypes", mod)
    assert lm.pid_alive(1234) is True
    assert k32.closed == [7]


def test_pid_alive_exited_false(monkeypatch):
    mod, _ = _fake_ctypes(handle=7, exit_code=0)
    monkeypatch.setitem(sys.modules, "ctypes", mod)
    assert lm.pid_alive(1234) is False


def test_pid_alive_get_exit_code_failed_false(monkeypatch):
    mod, _ = _fake_ctypes(handle=7, exit_code=259, get_ok=False)
    monkeypatch.setitem(sys.modules, "ctypes", mod)
    assert lm.pid_alive(1234) is False


# ---------------------------------------------------------------- main
def test_main_once_prints(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["live_monitor", "--once"])
    monkeypatch.setattr(lm, "render", lambda: "FAKE-DASH")
    assert lm.main() == 0
    assert "FAKE-DASH" in capsys.readouterr().out


def test_main_keyboard_interrupt_returns_zero(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["live_monitor"])
    monkeypatch.setattr(lm, "render", lambda: "FAKE-DASH")

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(lm.time, "sleep", interrupt)
    assert lm.main() == 0
    assert "已退出看板，训练仍在后台继续。" in capsys.readouterr().out


@pytest.mark.parametrize("interval, expected", [(0.5, 1.0), (5.0, 5.0)])
def test_main_interval_floor(monkeypatch, interval, expected):
    monkeypatch.setattr(sys, "argv", ["live_monitor", "--interval", str(interval)])
    monkeypatch.setattr(lm, "render", lambda: "T")
    seen: list[float] = []

    def record(sec):
        seen.append(sec)
        raise KeyboardInterrupt

    monkeypatch.setattr(lm.time, "sleep", record)
    assert lm.main() == 0
    assert seen == [expected]
