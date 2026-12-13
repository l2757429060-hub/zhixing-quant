"""蒸馏窗口到点预检单测（q-545）：四查的判定口径 + 台账 BOM 兼容。

全部用夹具构造 ``Context``，不碰计划任务、不起老师、不 import 真模块；
只断言「状态 → 结论」的映射，防止把「从未运行」「磁盘见底」「无台账」写成假 OK。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.distill_window_preflight import (
    FAIL,
    PASS,
    WARN,
    Context,
    WindowProbe,
    check_disk,
    check_import,
    check_rounds,
    check_window,
    exit_code,
    main,
    read_ledger,
    run_checks,
)

CST = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 8, 4, 5, tzinfo=CST)
MB = 1024 * 1024


def _window(**kw) -> WindowProbe:
    base = dict(
        state="Ready", trigger_start="2026-12-06T04:10:00+08:00", trigger_enabled=True,
        days_interval=1, last_run="2026-12-07T04:10:10+08:00", last_result=0,
        next_run="2026-12-08T04:10:10+08:00", wake_to_run=False, start_when_available=True,
    )
    base.update(kw)
    return WindowProbe(**base)


def _ledger(ts: datetime, exit_code: int = 0, added: int = 24) -> list[dict]:
    return [{"ts": ts.isoformat(timespec="seconds"), "budget_s": 7200, "until": "06:10",
             "exit": exit_code, "done_before": 1000, "done_after": 1000 + added, "added": added,
             "restarts": 0}]


def _ctx(**kw) -> Context:
    base = dict(
        window=_window(),
        ledger_entries=_ledger(NOW - timedelta(hours=2)),
        out_dir="data/reports/qwen_tuning/distill_batch",
        free_bytes=800 * 1024 * MB,          # 800GB
        need_bytes=100 * MB,
        target=2000,
        bytes_per_sample=2477.0,
        import_ok=True, import_error=None, import_seconds=0.2,
        teacher_server=True, teacher_model=True,
        now=NOW,
    )
    base.update(kw)
    return Context(**base)


def test_all_green_is_pass_and_rc0(capsys):
    checks = run_checks(_ctx(rounds_last={"round": 50, "at": NOW.isoformat(), "failed": 0}))
    assert [c.status for c in checks] == [PASS, PASS, PASS, PASS]
    assert exit_code(checks) == 0
    assert main([], ctx=_ctx()) == 0
    assert "可以到点开窗" in capsys.readouterr().out


def test_window_disabled_is_fail():
    ctx = _ctx(window=_window(state="Disabled"))
    assert check_window(ctx).status == FAIL
    checks = run_checks(ctx)
    assert exit_code(checks) == 1
    assert "未启用" in check_window(ctx).detail


def test_window_missing_is_fail():
    ctx = _ctx(window=None, window_error="计划任务 AStock-Distill-Window 不存在")
    check = check_window(ctx)
    assert check.status == FAIL
    assert "不存在" in check.detail


def test_never_run_sentinel_is_warn_not_fail():
    # 真实状态：State=Ready、触发器对，但从未跑过（0x41303 + 1999 哨兵）
    ctx = _ctx(window=_window(last_result=0x00041303, last_run="1999-11-29T16:00:00+00:00"))
    check = check_window(ctx)
    assert check.status == WARN
    assert "从未运行" in check.detail
    assert exit_code(run_checks(ctx)) == 0


def test_disk_insufficient_is_fail():
    ctx = _ctx(free_bytes=10 * MB, need_bytes=100 * MB)
    assert check_disk(ctx).status == FAIL
    assert exit_code(run_checks(ctx)) == 1


def test_disk_between_half_and_need_is_warn():
    ctx = _ctx(free_bytes=70 * MB, need_bytes=100 * MB)
    assert check_disk(ctx).status == WARN
    assert exit_code(run_checks(ctx)) == 0


def test_rounds_missing_is_fail():
    ctx = _ctx(ledger_entries=[] )
    check = check_rounds(ctx)
    assert check.status == FAIL
    assert "没有窗口运行台账" in check.detail
    assert exit_code(run_checks(ctx)) == 1


def test_rounds_stale_is_warn():
    ctx = _ctx(ledger_entries=_ledger(NOW - timedelta(hours=48), exit_code=1))
    check = check_rounds(ctx)
    assert check.status == WARN
    assert "36h" in check.detail


def test_rounds_blocked_exit3_is_warn():
    ctx = _ctx(ledger_entries=_ledger(NOW - timedelta(hours=1), exit_code=3))
    check = check_rounds(ctx)
    assert check.status == WARN
    assert "闸门有效" in check.detail


def test_import_failure_is_fail():
    ctx = _ctx(import_ok=False, import_error="ModuleNotFoundError: No module named 'qwen_tuning'")
    assert check_import(ctx).status == FAIL
    assert exit_code(run_checks(ctx)) == 1


def test_import_ok_but_teacher_files_missing_is_warn():
    ctx = _ctx(teacher_server=False, teacher_model=False)
    check = check_import(ctx)
    assert check.status == WARN
    assert "缺失" in check.detail


def test_target_reached_is_noted():
    # 2026-12-07 实测 manifest 已 2000/2000：按现参数到点只会立刻 exit=0，不该沉默
    check = check_rounds(_ctx(done=2000))
    assert check.status == PASS
    assert "达标" in check.detail


def test_ledger_tolerates_utf8_bom(tmp_path: Path):
    """ps1 的 Add-Content -Encoding UTF8 会给首行加 BOM；BOM 不该被当成坏 JSON。"""
    path = tmp_path / "distill_window_runs.jsonl"
    row = {"ts": "2026-12-07T12:22:49", "exit": 0, "added": 2}
    path.write_text("\ufeff" + json.dumps(row) + "\n", encoding="utf-8")
    entries, error = read_ledger(path)
    assert error is None
    assert entries and entries[0]["exit"] == 0


def test_ledger_broken_line_reported(tmp_path: Path):
    path = tmp_path / "distill_window_runs.jsonl"
    path.write_text('{"ts": "2026-12-07T12:22:49", "exit": 0}\nnot-json\n', encoding="utf-8")
    entries, error = read_ledger(path)
    assert entries and error and "第 2 行" in error


def test_json_output_is_machine_readable(capsys):
    rc = main(["--json"], ctx=_ctx())
    out = capsys.readouterr().out
    payload = json.loads(out.strip().splitlines()[-1])
    assert rc == 0
    assert payload["rc"] == 0
    assert [c["status"] for c in payload["checks"]] == [PASS, PASS, PASS, PASS]
