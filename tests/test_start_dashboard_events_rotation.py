"""q-560: launcher_events.jsonl rotation in qwen_tuning/start_dashboard.ps1.

The launcher writes one JSON line per event and never trimmed the file, so
``data/logs/launcher_events.jsonl`` grows without bound. Requirement: before an
append, if the file has reached 1MB, rename it to ``launcher_events.jsonl.1``
(overwriting an older .1) and start a fresh file for this run's events.

These tests drive the real script in ``-DryRun`` mode against a temp StateDir and
lower the threshold via ``-EventFileMaxBytes`` so they do not need a real 1MB
fixture (one test does use a 1.1MB file to pin the default-threshold behaviour).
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
MUTEX_NAME = r"Local\AStock-QwenDashboard-Launch"
ONE_MB = 1048576

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="start_dashboard.ps1 is a Windows-only launcher"
)

_POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _run(state_dir: Path, extra_args: list[str] | None = None) -> str:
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
        "200",
        "-StateDir",
        str(state_dir),
    ]
    if extra_args:
        args.extend(extra_args)
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout + proc.stderr


def _write_fake_old(path: Path, pad_bytes: int) -> int:
    """Legacy log: a few marker lines plus pad lines, total size >= pad_bytes."""
    base = "".join(
        json.dumps({"kind": "legacy_marker", "detail": f"old-line-{i}"}) + "\n"
        for i in range(3)
    )
    pad = json.dumps({"kind": "legacy_pad", "detail": "x" * 200}) + "\n"
    base_len = len(base.encode("utf-8"))
    count = max(0, -(-(pad_bytes - base_len) // len(pad.encode("utf-8"))))
    path.write_text(base + pad * count, encoding="utf-8")
    return path.stat().st_size


def _read_events(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lstrip("\ufeff")
        if line:
            events.append(json.loads(line))
    return events


def _kinds(events: list[dict]) -> list[str]:
    return [e["kind"] for e in events]


# --------------------------------------------------------------------------
# 1) structural: rotation runs before the append, archive is ".1", and the
#    q-542 mutex semantics are untouched.
# --------------------------------------------------------------------------
def test_script_rotates_before_append_and_keeps_mutex():
    text = SCRIPT.read_text(encoding="utf-8")

    assert "$EventFileMaxBytes = 1048576" in text
    assert '$EventArchive = "$EventFile.1"' in text
    assert "function Invoke-LauncherEventsRotation" in text
    assert "Move-Item -LiteralPath $EventFile -Destination $EventArchive" in text
    # no .2/.3 chain: one archive slot only
    assert ".jsonl.2" not in text

    rotate_call = text.index("$rotated = Invoke-LauncherEventsRotation")
    append_call = text.index("[System.IO.File]::AppendAllText($EventFile, $line, $enc)")
    assert rotate_call < append_call, "size check must run before append"

    # q-542 contract: the mutex still wraps check-and-start
    assert "System.Threading.Mutex" in text
    assert MUTEX_NAME in text
    assert "WaitOne" in text
    assert "ReleaseMutex" in text
    acquire_at = text.index("$mutex.WaitOne(")
    assert text.index("Start-Process -FilePath $Python") > acquire_at


# --------------------------------------------------------------------------
# 2) a 1.1MB legacy file is rotated; the new file holds only this run's events
# --------------------------------------------------------------------------
def test_1mb_legacy_file_rotates_and_new_file_has_only_this_run(tmp_path):
    events_path = tmp_path / "launcher_events.jsonl"
    old_size = _write_fake_old(events_path, int(1.1 * ONE_MB))
    assert old_size >= ONE_MB

    _run(tmp_path)

    archive = tmp_path / "launcher_events.jsonl.1"
    assert archive.exists(), "1.1MB legacy log must be rotated"
    assert archive.stat().st_size == old_size
    # the archive is the old file, byte for byte
    assert "legacy_marker" in archive.read_text(encoding="utf-8")

    fresh = _read_events(events_path)
    kinds = _kinds(fresh)
    assert kinds[0] == "enter" and kinds[-1] == "exit", kinds
    assert len([k for k in kinds if k == "start"]) == 2, kinds  # dashboard + gateway
    assert "skip_flag" in kinds  # -SkipTunnel
    assert all(e["kind"] != "legacy_marker" for e in fresh)
    assert all(e["kind"] != "legacy_pad" for e in fresh)
    assert events_path.stat().st_size < ONE_MB

    # the event that triggered rotation says which archive it rolled
    assert Path(fresh[0]["rotated"]).name == "launcher_events.jsonl.1"
    assert all(e["rotated"] is None for e in fresh[1:])

    assert not (tmp_path / "launcher_events.jsonl.2").exists()


# --------------------------------------------------------------------------
# 3) an existing .1 is overwritten - archives stay a single slot
# --------------------------------------------------------------------------
def test_rotation_overwrites_existing_archive_and_keeps_no_second_slot(tmp_path):
    archive = tmp_path / "launcher_events.jsonl.1"
    archive.write_text('{"kind": "ancient"}\n', encoding="utf-8")
    old_size = _write_fake_old(tmp_path / "launcher_events.jsonl", int(1.05 * ONE_MB))

    _run(tmp_path)

    assert archive.exists()
    assert archive.stat().st_size == old_size, "old .1 must be replaced by the new archive"
    assert "ancient" not in archive.read_text(encoding="utf-8")
    assert "legacy_marker" in archive.read_text(encoding="utf-8")
    assert not (tmp_path / "launcher_events.jsonl.2").exists()
    assert tmp_path.joinpath("launcher_events.jsonl").stat().st_size < ONE_MB


# --------------------------------------------------------------------------
# 4) below the threshold: nothing is rotated, history is preserved and appended
# --------------------------------------------------------------------------
def test_small_file_is_not_rotated_and_history_survives(tmp_path):
    events_path = tmp_path / "launcher_events.jsonl"
    _write_fake_old(events_path, 3000)
    before = events_path.read_text(encoding="utf-8")
    old_count = len(_read_events_text(before))

    _run(tmp_path)

    assert not (tmp_path / "launcher_events.jsonl.1").exists()
    after = events_path.read_text(encoding="utf-8")
    assert after.startswith(before), "old lines must stay untouched"
    fresh = _read_events(events_path)
    assert fresh[0]["kind"] == "legacy_marker"
    appended = _kinds(fresh[old_count:])
    assert appended == ["enter", "start", "start", "skip_flag", "exit"], appended
    assert all(e["rotated"] is None for e in fresh[old_count:])


def _read_events_text(text: str) -> list[dict]:
    return [json.loads(l) for l in text.splitlines() if l.strip()]


# --------------------------------------------------------------------------
# 5) at most one rotation per run: a tiny threshold must not chop this run's
#    own events into the archive (no .2, .1 keeps the pre-run content only)
# --------------------------------------------------------------------------
def test_rotation_happens_once_per_run_even_if_new_file_grows(tmp_path):
    events_path = tmp_path / "launcher_events.jsonl"
    old_size = _write_fake_old(events_path, 400)

    _run(tmp_path, extra_args=["-EventFileMaxBytes", "300"])

    archive = tmp_path / "launcher_events.jsonl.1"
    assert archive.exists()
    assert archive.stat().st_size == old_size, (
        "second rotation would have overwritten .1 with this run's first events"
    )
    assert not (tmp_path / "launcher_events.jsonl.2").exists()

    fresh = _read_events(events_path)
    kinds = _kinds(fresh)
    assert kinds == ["enter", "start", "start", "skip_flag", "exit"], kinds
    assert fresh[0]["rotated"] is not None
    assert all(e["rotated"] is None for e in fresh[1:])
