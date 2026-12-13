"""q-574: pid-reuse guard in qwen_tuning/start_dashboard.ps1.

The launcher used to decide "dashboard already running" with a bare
``Get-Process -Id <ledger pid>`` existence check. Windows reuses pids, so after a
reboot the ledger pid can belong to notepad.exe while 8091 is idle: the port probe
says free, the pid probe says alive, and the launcher skips the start forever
(8091 never comes up). The fix verifies identity before skipping:

* the live process' CreationDate must match the start time recorded at spawn
  (pid reuse always produces a later creation time);
* its command line must contain the service markers
  (``qwen_tuning.web_dashboard`` + ``8091`` for the dashboard,
   ``gateway.py`` + ``8090`` for the gateway);
* if neither is readable it stays conservative and skips (never double-start).

These tests drive the real script in ``-DryRun`` mode, where the process table is
``state.procs`` (pid -> name/cmdline/start_ticks) so a reused pid can be replayed
deterministically. Legacy state files that only store an int pid keep the old
semantics: no row in the table -> existence check only.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "qwen_tuning" / "start_dashboard.ps1"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="start_dashboard.ps1 is a Windows-only launcher"
)

_POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")

DASH_MARKERS = ("qwen_tuning.web_dashboard", "8091")
GATE_MARKERS = ("gateway.py", "8090")
FAKE_TICKS = 638000000000000777


def _run(state_dir: Path) -> list[dict]:
    if not _POWERSHELL:
        pytest.skip("PowerShell executable not found")
    args = [
        _POWERSHELL,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(SCRIPT),
        "-DryRun",
        "-SkipTunnel",
        "-SimulateBindMs",
        "100",
        "-StateDir",
        str(state_dir),
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return _read_events(state_dir)


def _seed(state_dir: Path, state: dict) -> None:
    (state_dir / "launcher_state.json").write_text(
        json.dumps(state, ensure_ascii=False), encoding="utf-8"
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


def _kinds(events: list[dict], prefix: str) -> list[dict]:
    return [e for e in events if e["kind"] == "start" and e["detail"].startswith(prefix)]


def _reused(events: list[dict], service: str) -> list[dict]:
    return [
        e
        for e in events
        if e["kind"] == "ignore_pid_reused" and e["detail"].startswith(service)
    ]


def _skip_alive(events: list[dict], service: str) -> list[dict]:
    return [
        e
        for e in events
        if e["kind"] == "skip_pid_alive" and e["detail"].startswith(service)
    ]


# --------------------------------------------------------------------------
# 1) the incident: ledger pid now belongs to an unrelated process, port free
#    -> must NOT skip, must log the reuse and start a fresh dashboard
# --------------------------------------------------------------------------
def test_foreign_process_on_ledger_pid_starts_dashboard(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9001},
            "procs": {
                "9001": {
                    "name": "notepad.exe",
                    "cmdline": r"C:\Windows\System32\notepad.exe",
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    events = _run(tmp_path)

    reused = _reused(events, "dashboard")
    assert len(reused) == 1, events
    assert "pid=9001" in reused[0]["detail"]
    assert "reused_marker" in reused[0]["detail"]
    assert "notepad.exe" in reused[0]["detail"]
    assert len(_kinds(events, "dashboard")) == 1, events
    assert _skip_alive(events, "dashboard") == []


# --------------------------------------------------------------------------
# 2) a reused pid that IS a python.exe but runs some other module
# --------------------------------------------------------------------------
def test_python_on_other_module_is_reuse_not_dashboard(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9005},
            "procs": {
                "9005": {
                    "name": "python.exe",
                    "cmdline": r'"C:\Python\python.exe" -m http.server 8000',
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    events = _run(tmp_path)

    reused = _reused(events, "dashboard")
    assert len(reused) == 1, events
    assert "reused_marker" in reused[0]["detail"]
    assert len(_kinds(events, "dashboard")) == 1, events


# --------------------------------------------------------------------------
# 3) same command line but a later creation time -> pid was reused after a restart
# --------------------------------------------------------------------------
def test_start_time_mismatch_is_reuse(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9002},
            "proc_idents": {
                "dashboard": {"pid": 9002, "start_ticks": 100, "markers": ""}
            },
            "procs": {
                "9002": {
                    "name": "python.exe",
                    "cmdline": r"python.exe -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8091 --trust-proxy",
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    events = _run(tmp_path)

    reused = _reused(events, "dashboard")
    assert len(reused) == 1, events
    assert "reused_start" in reused[0]["detail"]
    assert len(_kinds(events, "dashboard")) == 1, events


# --------------------------------------------------------------------------
# 4) genuinely our dashboard (markers + recorded start time match) -> still skips
# --------------------------------------------------------------------------
def test_verified_identity_still_skips(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9003},
            "proc_idents": {
                "dashboard": {"pid": 9003, "start_ticks": FAKE_TICKS}
            },
            "procs": {
                "9003": {
                    "name": "python.exe",
                    "cmdline": r'"D:\repo\.venv\Scripts\python.exe" -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8091 --trust-proxy',
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    events = _run(tmp_path)

    assert _reused(events, "dashboard") == []
    assert len(_kinds(events, "dashboard")) == 0, events
    skip = _skip_alive(events, "dashboard")
    assert len(skip) == 1, events
    assert "verified" in skip[0]["detail"]


# --------------------------------------------------------------------------
# 5) legacy state (plain int pid, no identity row) keeps the q-542 behaviour
# --------------------------------------------------------------------------
def test_legacy_int_pid_without_identity_row_still_skips(tmp_path):
    _seed(
        tmp_path,
        {"version": 1, "ports": {}, "pids": {"dashboard": 4101, "gateway": 4102}},
    )

    events = _run(tmp_path)

    assert _reused(events, "dashboard") == []
    assert len(_kinds(events, "dashboard")) == 0, events
    skip = _skip_alive(events, "dashboard")
    assert len(skip) == 1, events
    assert "unverifiable" in skip[0]["detail"]


# --------------------------------------------------------------------------
# 6) reuse is decided per service: dashboard restarts, healthy gateway skips
# --------------------------------------------------------------------------
def test_reuse_only_affects_the_service_whose_pid_is_reused(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9101, "gateway": 9102},
            "proc_idents": {
                "gateway": {"pid": 9102, "start_ticks": FAKE_TICKS}
            },
            "procs": {
                "9101": {
                    "name": "explorer.exe",
                    "cmdline": r"C:\Windows\explorer.exe",
                    "start_ticks": FAKE_TICKS,
                },
                "9102": {
                    "name": "python.exe",
                    "cmdline": r'"D:\repo\.venv\Scripts\python.exe" webui\gateway.py --port 8090',
                    "start_ticks": FAKE_TICKS,
                },
            },
        },
    )

    events = _run(tmp_path)

    assert len(_reused(events, "dashboard")) == 1, events
    assert len(_kinds(events, "dashboard")) == 1, events
    assert _reused(events, "gateway") == []
    assert len(_kinds(events, "gateway")) == 0, events
    skip = _skip_alive(events, "gateway")
    assert len(skip) == 1, events
    assert "verified" in skip[0]["detail"]


# --------------------------------------------------------------------------
# 7) after a guarded restart the ledger records identity again, so the next
#    launcher has facts to verify against (no perpetual restart loop)
# --------------------------------------------------------------------------
def test_restart_records_identity_for_next_launch(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9111},
            "procs": {
                "9111": {
                    "name": "notepad.exe",
                    "cmdline": r"C:\Windows\System32\notepad.exe",
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    _run(tmp_path)
    state = _read_state(tmp_path)
    dashboard = state["pids"]["dashboard"]
    ident = state["proc_idents"]["dashboard"]
    assert ident["pid"] == dashboard
    assert ident["start_ticks"], state
    assert state["procs"][str(dashboard)]["start_ticks"] == ident["start_ticks"]

    first_run_events = len(_read_events(tmp_path))
    # 端口台账清空（模拟「进程在、端口还没绑回来」）→ 只能靠 pid 身份判活
    state["ports"] = {}
    _seed(tmp_path, state)
    events = _run(tmp_path)[first_run_events:]
    assert _reused(events, "dashboard") == [], events
    assert len(_kinds(events, "dashboard")) == 0, events
    skip = _skip_alive(events, "dashboard")
    assert len(skip) == 1 and "verified" in skip[0]["detail"], events


# --------------------------------------------------------------------------
# 8) q-590: a pre-q-574 ledger (pids only, no proc_idents) gets its start_ticks
#    healed from the live process, so identity verification stops depending on
#    an unreadable command line
# --------------------------------------------------------------------------
def test_legacy_state_without_ident_is_healed_to_verified(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9007},
            "procs": {
                "9007": {
                    "name": "python.exe",
                    "cmdline": r'"D:\repo\.venv\Scripts\python.exe" -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8091 --trust-proxy',
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    events = _run(tmp_path)

    heal = [e for e in events if e["kind"] == "heal_pid_ident"]
    assert len(heal) == 1, events
    assert "dashboard" in heal[0]["detail"] and "9007" in heal[0]["detail"]
    skip = _skip_alive(events, "dashboard")
    assert len(skip) == 1 and "verified" in skip[0]["detail"], events
    assert _kinds(events, "dashboard") == [], events

    state = _read_state(tmp_path)
    ident = state["proc_idents"]["dashboard"]
    assert ident["start_ticks"] == FAKE_TICKS, state
    assert ident["pid"] == 9007
    assert ident["source"] == "healed_old_state"
    assert state["pids"]["dashboard"] == 9007


# --------------------------------------------------------------------------
# 9) the healed baseline is real: same pid+cmdline but a later creation time
#    must now be caught as reuse (before q-590 this degraded to marker_only)
# --------------------------------------------------------------------------
def test_healed_baseline_catches_later_pid_reuse(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"dashboard": 9017},
            "procs": {
                "9017": {
                    "name": "python.exe",
                    "cmdline": r'"D:\repo\.venv\Scripts\python.exe" -m qwen_tuning.web_dashboard --port 8091',
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )
    _run(tmp_path)
    state = _read_state(tmp_path)
    state["ports"] = {}
    state["procs"]["9017"]["start_ticks"] = FAKE_TICKS + 10_000_000_000
    _seed(tmp_path, state)

    events = _run(tmp_path)
    reused = _reused(events, "dashboard")
    assert len(reused) == 1, events
    assert "reused_start" in reused[0]["detail"]
    assert len(_kinds(events, "dashboard")) == 1, events


# --------------------------------------------------------------------------
# 10) no process row / process gone -> nothing to heal, legacy semantics kept
# --------------------------------------------------------------------------
def test_heal_does_not_fabricate_without_process_facts(tmp_path):
    _seed(tmp_path, {"version": 1, "ports": {}, "pids": {"gateway": 9222}})

    events = _run(tmp_path)

    assert [e for e in events if e["kind"] == "heal_pid_ident"] == [], events
    state = _read_state(tmp_path)
    # gateway 没有假进程行 → 不能凭空补身份；dashboard 本轮是新建，身份由 spawn 路径写入
    assert "gateway" not in state.get("proc_idents", {}), state
    skip = _skip_alive(events, "gateway")
    assert len(skip) == 1 and "unverifiable" in skip[0]["detail"], events


# --------------------------------------------------------------------------
# 11) heal also covers the gateway key, not just dashboard
# --------------------------------------------------------------------------
def test_gateway_legacy_state_is_healed_too(tmp_path):
    _seed(
        tmp_path,
        {
            "version": 1,
            "ports": {},
            "pids": {"gateway": 9212},
            "procs": {
                "9212": {
                    "name": "python.exe",
                    "cmdline": r'"D:\repo\.venv\Scripts\python.exe" webui\gateway.py --port 8090',
                    "start_ticks": FAKE_TICKS,
                }
            },
        },
    )

    events = _run(tmp_path)

    heal = [e for e in events if e["kind"] == "heal_pid_ident"]
    assert len(heal) == 1 and "gateway" in heal[0]["detail"], events
    skip = _skip_alive(events, "gateway")
    assert len(skip) == 1 and "verified" in skip[0]["detail"], events
    assert _read_state(tmp_path)["proc_idents"]["gateway"]["start_ticks"] == FAKE_TICKS


# --------------------------------------------------------------------------
# 12) structural guard: the bare existence check must be gone
# --------------------------------------------------------------------------
def test_no_bare_pid_existence_check_left():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "Get-CimInstance Win32_Process" in text
    for marker in DASH_MARKERS + GATE_MARKERS:
        assert marker in text
    # 旧写法：只回一个 bool 的 Get-Process 存在性判断
    assert "return [bool](Get-Process -Id" not in text
    assert "ignore_pid_reused" in text
    assert "proc_idents" in text
    # q-590: 旧格式自愈入口必须在
    assert "Repair-PidIdentities" in text
    assert "heal_pid_ident" in text
