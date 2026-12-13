"""tests/test_ledger_backup_callers_audit.py — 调用点审计的口径（q-582）

验收要求 4 例：
    1. 有 --apply 调用点、sidecar 也在 → rc=0（apply_wired）
    2. 只有 dry-run 调用点 → rc=1（dry_run_only）
    3. 完全没有调用点 → rc=1（no_callers），且给最小接线建议
    4. 有 --apply 但 sidecar 仍为 0 → rc=1（apply_but_no_sidecar），且给疑似断点

另加：
    - 计划任务引用链能跟到第二跳，调用点标上任务名
    - --apply 调用点不在任务链上 → 断点提示写「不可达」
    - bat 续行 ``^`` 后的 ``--apply`` 不能漏判成 dry-run
    - 注释 / echo 里的 ledger_backup.py 不算调用点
    - sidecar 数量与最近一次出现时间如实上报
    - 绕过 ledger_backup.py 的 ``.bak-`` 写入点能被列出来（不带 sidecar）

全部用临时目录与注入的假计划任务，不读真台账、不查真计划任务。
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import ledger_backup_callers_audit as A  # noqa: E402


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    # write_bytes 而不是 write_text：Windows 上 write_text 会把 "\r\n" 再翻一次成 "\r\r\n"，
    # 续行测试会因此多出空行、把 --apply 那一行切断。
    p.write_bytes(text.encode("utf-8"))
    return p


def _ledger_dir(tmp_path: Path, sidecars: int = 0) -> Path:
    d = tmp_path / "data" / "reports" / "forward_ledger"
    d.mkdir(parents=True, exist_ok=True)
    (d / "daily_snapshots.json").write_text('{"version": 1, "records": []}', encoding="utf-8")
    for i in range(sidecars):
        side = d / f"daily_snapshots.json.bak-20261207_09{i:02d}00.sha256"
        side.write_text("sha256=" + "a" * 64 + "\nrecords=2\n", encoding="utf-8")
        os.utime(side, (time.time() + i, time.time() + i))
    return d


def _task(root: Path, name: str, script: Path) -> dict:
    return {"Task": name, "State": "Ready", "Execute": "powershell.exe",
            "Arguments": f'-NoProfile -File "{script}"',
            "WorkDir": str(root)}


def _audit(tmp_path: Path, sidecars: int = 0, tasks=None):
    return A.run(root=tmp_path, ledger_dir=_ledger_dir(tmp_path, sidecars),
                 tasks=tasks or [], follow_depth=2)


def test_apply_call_with_sidecar_is_wired(tmp_path):
    _write(tmp_path, "ops/night.py", (
        "import subprocess\n"
        "subprocess.run([sys.executable, 'scripts/ledger_backup.py', '--apply'])\n"
    ))
    result = _audit(tmp_path, sidecars=1)

    assert result["verdict"] == "apply_wired" and result["rc"] == 0
    assert result["counts"]["apply"] == 1
    assert result["sidecar"]["sidecar_count"] == 1


def test_dry_run_only_is_not_wired(tmp_path):
    _write(tmp_path, "scripts/forward_ledger_daily_run.bat", (
        "@echo off\r\n"
        ".venv\\Scripts\\python.exe scripts\\ledger_backup.py\r\n"
    ))
    result = _audit(tmp_path)

    assert result["verdict"] == "dry_run_only" and result["rc"] == 1
    assert result["counts"]["apply"] == 0
    assert any("--apply" in h for h in result["hints"])


def test_no_callers_gives_minimal_wiring_suggestion(tmp_path):
    _write(tmp_path, "daily_pipeline.bat", (
        "@echo off\r\n"
        "rem 这里提过 scripts\\ledger_backup.py --apply，但只是注释\r\n"
        "echo ledger_backup.py --apply\r\n"
        "python daily_pipeline.py\r\n"
    ))
    _write(tmp_path, "ops/note.py", "# ledger_backup.py --apply 只是说明\nX = 1\n")
    result = _audit(tmp_path)

    assert result["verdict"] == "no_callers" and result["rc"] == 1
    assert result["call_sites"] == []
    assert any("接线" in h for h in result["hints"])


def test_apply_but_no_sidecar_points_at_breakpoint(tmp_path):
    _write(tmp_path, "ops/night.py", "subprocess.run(['scripts/ledger_backup.py', '--apply'])\n")
    result = _audit(tmp_path)

    assert result["verdict"] == "apply_but_no_sidecar" and result["rc"] == 1
    assert any("断点" in h for h in result["hints"])


def test_task_chain_reaches_second_hop(tmp_path):
    _write(tmp_path, "night.ps1", "& (Join-Path $PSScriptRoot 'night.bat')\n")
    _write(tmp_path, "night.bat", "python scripts\\ledger_backup.py --apply\r\n")
    result = _audit(tmp_path, tasks=[_task(tmp_path, "AStock-Test", tmp_path / "night.ps1")])

    chain = result["task_chains"][0]
    assert "night.bat" in chain["chain_files"]
    site = next(s for s in result["call_sites"] if s["mode"] == "apply")
    assert site["tasks"] == ["AStock-Test"]
    assert result["verdict"] == "apply_but_no_sidecar"


def test_unreachable_apply_call_is_called_out(tmp_path):
    _write(tmp_path, "ops/manual.py", "run('scripts/ledger_backup.py', '--apply')\n")
    _write(tmp_path, "daily.bat", "python daily_pipeline.py\r\n")
    result = _audit(tmp_path, tasks=[_task(tmp_path, "AStock-Test", tmp_path / "daily.bat")])

    assert result["verdict"] == "apply_but_no_sidecar"
    assert any("不可达" in h for h in result["hints"])


def test_bat_continuation_keeps_apply(tmp_path):
    _write(tmp_path, "run.bat", (
        "@echo off\r\n"
        "python scripts\\ledger_backup.py ^\r\n"
        "  --apply\r\n"
    ))
    result = _audit(tmp_path, sidecars=1)

    assert result["counts"]["apply"] == 1
    assert result["verdict"] == "apply_wired"


def test_sidecar_latest_time_is_reported(tmp_path):
    d = _ledger_dir(tmp_path, sidecars=0)
    first = d / "daily_snapshots.json.bak-20261207_080000.sha256"
    last = d / "daily_snapshots.json.bak-20261207_092152.sha256"
    first.write_text("sha256=" + "a" * 64 + "\nrecords=1\n", encoding="utf-8")
    last.write_text("sha256=" + "b" * 64 + "\nrecords=2\n", encoding="utf-8")
    os.utime(first, (1_700_000_000, 1_700_000_000))
    os.utime(last, (1_700_000_100, 1_700_000_100))

    result = A.run(root=tmp_path, ledger_dir=d, tasks=[])
    assert result["sidecar"]["sidecar_count"] == 2
    assert result["sidecar"]["sidecar_latest"] == last.name
    assert result["sidecar"]["sidecar_latest_mtime"] == datetime.fromtimestamp(
        1_700_000_100).strftime("%Y-%m-%dT%H:%M:%S")

def test_bypass_writer_is_listed_without_sidecar(tmp_path):
    _write(tmp_path, "pipeline/forward_ledger.py", (
        "import shutil\n"
        "def migrate(path):\n"
        "    backup = path.with_name(path.name + f'.bak-{now()}')\n"
        "    shutil.copy2(path, backup)\n"
    ))
    result = _audit(tmp_path)

    assert len(result["backup_writers"]) == 1
    assert result["backup_writers"][0]["file"].endswith("forward_ledger.py")
    assert result["backup_writers"][0]["writes_sidecar"] is False


def test_main_json_and_no_tasks(tmp_path, capsys):
    _write(tmp_path, "ops/night.py", "run('scripts/ledger_backup.py')\n")
    rc = A.main(["--root", str(tmp_path), "--ledger-dir", str(_ledger_dir(tmp_path)),
                 "--format", "json", "--no-tasks"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 1
    assert payload["verdict"] == "dry_run_only"
    assert payload["task_status"]["status"] == "skipped"
