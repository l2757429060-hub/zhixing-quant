"""q-542: regression tests for the start_dashboard.ps1 concurrent-launch mutex.

Root cause being locked down: the launcher used to do a bare
``Test-PortListening -> Start-Process``. Two shells started at the same moment both
saw ports 8091/8090 free and each spawned a full stack, so two ``web_dashboard``
processes shared ``logs/app.log`` rotation (repeated WinError 32).

These tests drive the real PowerShell script in ``-DryRun`` mode, where the port
probe and the process table come from a JSON state file instead of the OS, so a
concurrent double-launch can be replayed deterministically:
only one launch may win the critical section, and the late one must conclude
"already listening" instead of starting a second instance.
"""
from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "qwen_tuning" / "start_dashboard.ps1"
MUTEX_NAME = r"Local\AStock-QwenDashboard-Launch"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="start_dashboard.ps1 is a Windows-only launcher"
)

_POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")

BASE_ARGS = [
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    str(SCRIPT),
    "-DryRun",
    "-SkipTunnel",
    "-SimulateBindMs",
    "400",
]


def _launch(state_dir: Path, extra_args: list[str] | None = None) -> subprocess.Popen:
    if not _POWERSHELL:
        pytest.skip("PowerShell executable not found")
    args = [_POWERSHELL, *BASE_ARGS, "-StateDir", str(state_dir)]
    if extra_args:
        args.extend(extra_args)
    return subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def _read_events(state_dir: Path) -> list[dict]:
    path = state_dir / "launcher_events.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lstrip("\ufeff")
        if line:
            events.append(json.loads(line))
    return events


def _read_state(state_dir: Path) -> dict:
    path = state_dir / "launcher_state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _starts(events: list[dict], prefix: str) -> list[dict]:
    return [e for e in events if e["kind"] == "start" and e["detail"].startswith(prefix)]


# --------------------------------------------------------------------------
# 1) structural: the port probe and Start-Process must live inside the critical
#    section, i.e. after the mutex is acquired.
# --------------------------------------------------------------------------
def test_probe_and_start_happen_after_mutex_acquire():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "System.Threading.Mutex" in text
    assert "WaitOne" in text
    assert "ReleaseMutex" in text
    assert MUTEX_NAME in text

    acquire_at = text.index("$mutex.WaitOne(")
    for probe in ("Test-PortListening -Port 8091", "Test-PortListening -Port 8090"):
        assert text.index(probe) > acquire_at, f"{probe} must run inside the mutex"
    for start in (
        "Start-Process -FilePath $Python",
        "Start-Process -FilePath $Cloudflared",
    ):
        assert text.index(start) > acquire_at, f"{start} must run inside the mutex"
    # 旧写法（裸检查后直接起进程）的顶层结构必须消失：检查只能出现在函数/临界区内
    assert text.count("if (-not (Test-PortListening -Port 8091))") == 0


# --------------------------------------------------------------------------
# 2) the q-524 incident: two launchers at the same moment -> exactly one instance
# --------------------------------------------------------------------------
def test_concurrent_double_launch_spawns_exactly_one_instance(tmp_path):
    first = _launch(tmp_path)
    # 贴近「同一时刻按两次」：第二路在第一路还持有锁时起来
    time.sleep(0.05)
    second = _launch(tmp_path)

    out1, err1 = first.communicate(timeout=120)
    out2, err2 = second.communicate(timeout=120)
    assert first.returncode == 0, err1
    assert second.returncode == 0, err2

    events = _read_events(tmp_path)
    assert len(_starts(events, "dashboard")) == 1, events
    assert len(_starts(events, "gateway")) == 1, events
    # 两路都进过临界区（拿到锁不等于要再起一份），但后到的只能跳过
    assert len([e for e in events if e["kind"] == "enter"]) == 2, events
    assert any(
        e["kind"] == "skip_listening" and "8091" in e["detail"] for e in events
    ), events

    state = _read_state(tmp_path)
    assert state["pids"]["dashboard"] == state["ports"]["8091"]["pid"]
    assert state["pids"]["gateway"] == state["ports"]["8090"]["pid"]


# --------------------------------------------------------------------------
# 3) already listening -> nothing started (idempotent re-run on a live stack)
# --------------------------------------------------------------------------
def test_live_ports_skip_every_start(tmp_path):
    (tmp_path / "launcher_state.json").write_text(
        json.dumps(
            {
                "version": 1,
                "ports": {
                    "8091": {"listening": True, "pid": 1234},
                    "8090": {"listening": True, "pid": 1235},
                },
                "pids": {},
            }
        ),
        encoding="utf-8",
    )

    proc = _launch(tmp_path)
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err

    events = _read_events(tmp_path)
    assert _starts(events, "dashboard") == []
    assert _starts(events, "gateway") == []
    assert len([e for e in events if e["kind"] == "skip_listening"]) == 2


# ------------------------------------------------------------------
# 4) launched but not yet bound (lock released between spawn and bind):
#    a live pid must stop the next launcher from spawning a duplicate.
# --------------------------------------------------------------------------
def test_alive_pid_with_unbound_port_skips_restart(tmp_path):
    (tmp_path / "launcher_state.json").write_text(
        json.dumps(
            {"version": 1, "ports": {}, "pids": {"dashboard": 4101, "gateway": 4102}}
        ),
        encoding="utf-8",
    )

    proc = _launch(tmp_path)
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err

    events = _read_events(tmp_path)
    assert _starts(events, "dashboard") == []
    assert _starts(events, "gateway") == []
    assert len([e for e in events if e["kind"] == "skip_pid_alive"]) == 2


# --------------------------------------------------------------------------
# 4b) a stale pidfile (recorded pid no longer alive) must NOT block a restart
# --------------------------------------------------------------------------
def test_stale_pidfile_still_allows_restart(tmp_path):
    (tmp_path / "launcher_state.json").write_text(
        json.dumps({"version": 1, "ports": {}, "pids": {"dashboard": False}}),
        encoding="utf-8",
    )

    proc = _launch(tmp_path)
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err

    events = _read_events(tmp_path)
    assert len(_starts(events, "dashboard")) == 1, events


# --------------------------------------------------------------------------
# 5) a foreign holder of the same named mutex (e.g. another tool / crashed
#    launcher still inside) must turn this run into a no-op, never a second stack
# --------------------------------------------------------------------------
@pytest.mark.serial
def test_foreign_mutex_holder_turns_launch_into_skip(tmp_path):
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CreateMutexW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_wchar_p,
    ]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    handle = kernel32.CreateMutexW(None, 1, MUTEX_NAME)
    assert handle, "CreateMutexW failed: %s" % ctypes.get_last_error()
    try:
        proc = _launch(tmp_path, extra_args=["-MutexTimeoutSec", "1"])
        _, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))

    events = _read_events(tmp_path)
    assert [e["kind"] for e in events] == ["skip_mutex_busy"], events
    assert _starts(events, "dashboard") == []
    assert _starts(events, "gateway") == []
