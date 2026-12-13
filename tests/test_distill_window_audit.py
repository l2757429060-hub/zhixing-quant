"""tests/test_distill_window_audit.py — q-674 蒸馏窗口「会不会空转」判据。

守住的边界：

* 满批（done=2000/target=2000）还在原地 → IDLE_RISK（04:10 必 added=0）；
* 未满 → CONTINUE；
* 旧批已归档、新目录未生成 → READY_PENDING_WINDOW；
* 归档后台账里出现 done_before=0 且 added>0 的轮次 → VERIFIED；
* 归档前的旧轮次（哪怕 done_before=0、added>0）不许冒充「归档后」；
* 只读：跑 main 前后夹具目录文件与大小不变（不移动、不删除、不启动老师）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "distill_window_audit_under_test", ROOT / "scripts" / "distill_window_audit.py")
dwa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dwa)

TASK_CMD = ('powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File '
            '"D:\\Projects\\a-share-quant-selector\\scripts\\distill_window.ps1" -Until 06:10 -BudgetSeconds 7200')


def write_batch(dirpath: Path, done: int, target: int = 2000, completed: bool = True,
                finished_at: str = "2026-12-07T19:41:35+08:00") -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "manifest.json").write_text(json.dumps({
        "target": target, "done": done, "completed": completed, "finished_at": finished_at,
        "by_task": {"factor_expr": done},
    }), encoding="utf-8")
    (dirpath / "hashes.jsonl").write_text(
        "".join(json.dumps({"hash": f"h{i}"}) + "\n" for i in range(done)), encoding="utf-8")


def write_ledger(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def fixture(tmp_path: Path, *, batch_done: int | None, archived: bool,
            ledger_rows: list[dict]):
    batch = tmp_path / "distill_batch"
    if batch_done is not None:
        write_batch(batch, batch_done)
    archive = tmp_path / "archive"
    if archived:
        write_batch(archive / "distill_batch_2000_2026-12-07", 2000,
                    finished_at="2026-12-07T19:41:35+08:00")
    ledger = tmp_path / "runs.jsonl"
    write_ledger(ledger, ledger_rows)
    return batch, archive, ledger


def run_audit(batch, archive, ledger, capsys=None):
    return dwa.main(["--batch-dir", str(batch), "--archive-root", str(archive),
                     "--ledger", str(ledger), "--task-command", TASK_CMD, "--json"])


def test_parse_task_command_defaults():
    parsed = dwa.parse_task_command(TASK_CMD)
    assert parsed["script_is_window"] is True
    assert parsed["target"] == 2000
    assert parsed["task"] == dwa.ALL_TASKS
    assert parsed["until"] == "06:10"
    assert parsed["budget_s"] == 7200


def test_parse_task_command_with_overrides():
    parsed = dwa.parse_task_command("powershell -File scripts\\distill_window.ps1"
                                    " -Target 2600 -Task announcement_extract,kb_qa -BudgetSeconds 3600")
    assert parsed["target"] == 2600
    assert parsed["task"] == "announcement_extract,kb_qa"


def test_full_batch_in_place_is_idle_risk(tmp_path):
    batch, archive, ledger = fixture(tmp_path, batch_done=2000, archived=False, ledger_rows=[
        {"ts": "2026-12-07T19:41:36", "exit": 0, "added": 0, "done_before": 2000, "done_after": 2000}])
    result = dwa.assess(dwa.batch_snapshot(batch), dwa.archive_history(archive),
                        dwa.read_jsonl(ledger), dwa.parse_task_command(TASK_CMD))
    assert result["verdict"] == "IDLE_RISK"
    assert result["next_window_expectation"]["added_positive_expected"] is False
    assert run_audit(batch, archive, ledger) == 2


def test_open_batch_continues(tmp_path):
    batch, archive, ledger = fixture(tmp_path, batch_done=1848, archived=False, ledger_rows=[])
    result = dwa.assess(dwa.batch_snapshot(batch), dwa.archive_history(archive),
                        dwa.read_jsonl(ledger), dwa.parse_task_command(TASK_CMD))
    assert result["verdict"] == "CONTINUE"
    assert run_audit(batch, archive, ledger) == 0


def test_archived_batch_is_ready_pending_window(tmp_path):
    batch, archive, ledger = fixture(tmp_path, batch_done=None, archived=True, ledger_rows=[
        {"ts": "2026-12-07T19:41:36", "exit": 0, "added": 0, "done_before": 2000, "done_after": 2000}])
    assert not batch.exists()
    result = dwa.assess(dwa.batch_snapshot(batch), dwa.archive_history(archive),
                        dwa.read_jsonl(ledger), dwa.parse_task_command(TASK_CMD))
    assert result["verdict"] == "READY_PENDING_WINDOW"
    assert result["rotation_boundary"].startswith("2026-12-07T19:41:35")
    assert result["next_window_expectation"]["added_positive_expected"] is True
    assert run_audit(batch, archive, ledger) == 0


def test_new_batch_run_after_rotation_is_verified(tmp_path):
    batch, archive, ledger = fixture(tmp_path, batch_done=None, archived=True, ledger_rows=[
        {"ts": "2026-12-07T19:41:36", "exit": 0, "added": 0, "done_before": 2000, "done_after": 2000},
        {"ts": "2026-12-08T05:02:10", "exit": 1, "added": 37, "done_before": 0, "done_after": 37}])
    result = dwa.assess(dwa.batch_snapshot(batch), dwa.archive_history(archive),
                        dwa.read_jsonl(ledger), dwa.parse_task_command(TASK_CMD))
    assert result["verdict"] == "VERIFIED"
    assert len(result["verified_runs_after_rotation"]) == 1


def test_pre_rotation_history_does_not_verify(tmp_path):
    # 归档前第一炉的整窗轮次也是 done_before=0、added>0，不许拿它冒充新批
    batch, archive, ledger = fixture(tmp_path, batch_done=None, archived=True, ledger_rows=[
        {"ts": "2026-12-07T12:53:20", "exit": 1, "added": 108, "done_before": 0, "done_after": 108}])
    result = dwa.assess(dwa.batch_snapshot(batch), dwa.archive_history(archive),
                        dwa.read_jsonl(ledger), dwa.parse_task_command(TASK_CMD))
    assert result["verdict"] == "READY_PENDING_WINDOW"


def test_fresh_without_archive_is_read_error(tmp_path):
    batch, archive, ledger = fixture(tmp_path, batch_done=None, archived=False, ledger_rows=[])
    assert run_audit(batch, archive, ledger) == 1


def test_main_is_read_only(tmp_path):
    batch, archive, ledger = fixture(tmp_path, batch_done=None, archived=True, ledger_rows=[])
    before = {p.as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
              for p in tmp_path.rglob("*") if p.is_file()}
    run_audit(batch, archive, ledger)
    after = {p.as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
             for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after
    assert not batch.exists()
