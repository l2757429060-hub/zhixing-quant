"""tests/test_night_train_job.py — 夜间窗口 Python 化（q-056）

守住三件事：
    1) 窗口边界仍是 02:00-04:00，轮次仍是 8/12（GPU 预算与计划任务都按它对 齐）；
    2) --dry-run 能跑通、不跑子进程、动作清单里闸门在解暂停之前；
    3) ps1 只剩 shim：参数六个都在、BOM 在、训练命令本体不在。
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("night_train_job", ROOT / "ops" / "jobs" / "night_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nt = _load()


def test_window_is_0200_to_0400():
    assert nt.in_window(datetime(2026, 12, 7, 2, 0))
    assert nt.in_window(datetime(2026, 12, 7, 3, 59))
    assert not nt.in_window(datetime(2026, 12, 7, 4, 0))
    assert not nt.in_window(datetime(2026, 12, 7, 1, 59))


def test_monday_replay_others_regression():
    assert nt.decide_mode(datetime(2026, 12, 7, 2, 0), False, False)[:2] == ("replay", 12)
    assert nt.decide_mode(datetime(2026, 12, 8, 2, 0), False, False)[:2] == ("regression", 8)
    assert nt.decide_mode(datetime(2026, 12, 8, 2, 0), True, False)[:2] == ("replay", 12)
    assert nt.decide_mode(datetime(2026, 12, 7, 2, 0), False, True)[:2] == ("regression", 8)


def test_mode_conflict_raises():
    with pytest.raises(ValueError):
        nt.decide_mode(datetime(2026, 12, 8, 2, 0), True, True)


def _no_pause(monkeypatch, tmp_path):
    """人工停线哨兵是运行态文件，测试不能依赖仓库里有没有它。"""
    monkeypatch.setattr(nt, "PAUSED", tmp_path / ".modeltrain_paused_absent")


def test_plan_inside_window_orders_gate_before_unpause(monkeypatch, tmp_path):
    _no_pause(monkeypatch, tmp_path)
    plan = "\n".join(nt.build_plan(datetime(2026, 12, 8, 2, 10), False, False))
    assert "load-gate" in plan and "rounds=8" in plan
    assert plan.index("load-gate") < plan.index("解除暂停")
    assert "self_train_loop" in plan and "--until 04:00" in plan
    assert "paused=True" in plan


def test_plan_outside_window_only_skips(monkeypatch, tmp_path):
    _no_pause(monkeypatch, tmp_path)
    plan = nt.build_plan(datetime(2026, 12, 8, 15, 0), False, False)
    assert len(plan) == 1 and plan[0].startswith("skip:")


def test_dry_run_module_cli_prints_without_running(tmp_path):
    env = dict(os.environ, NIGHT_TRAIN_PAUSED_PATH=str(tmp_path / ".modeltrain_paused_absent"))
    proc = subprocess.run(
        [sys.executable, "-m", "ops.jobs.night_train", "--dry-run", "--now", "2026-12-07T02:10"],
        cwd=str(ROOT), text=True, capture_output=True, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "mode=replay" in proc.stdout
    assert "self_train_loop" in proc.stdout


def test_conflicting_flags_dry_run_exits_one(tmp_path):
    env = dict(os.environ, NIGHT_TRAIN_PAUSED_PATH=str(tmp_path / ".modeltrain_paused_absent"))
    proc = subprocess.run(
        [sys.executable, "-m", "ops.jobs.night_train", "--dry-run", "--now", "2026-12-08T02:10",
         "--replay-set", "--regression-only"],
        cwd=str(ROOT), text=True, capture_output=True, env=env,
    )
    assert proc.returncode == 1 and "参数冲突" in proc.stderr


def test_shim_keeps_six_switches_and_delegates():
    raw = (ROOT / "scripts" / "night_train.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "5.1 中文解析要求 UTF-8 BOM"
    text = raw.decode("utf-8-sig")
    assert "ops.jobs.night_train" in text
    assert "self_train_loop" not in text, "训练命令本体不许留回 shim"
    assert "exit $LASTEXITCODE" in text
    for flag in ("ReplaySet", "RegressionOnly", "IfDue", "PreflightOnly", "Validate", "DryRun"):
        assert f"[switch]${flag}" in text


def test_dry_run_flag_keeps_old_validate_semantics():
    """-DryRun 在旧脚本里等于 -Validate；shim 必须仍映射到 --validate，不能变成预览。"""
    text = (ROOT / "scripts" / "night_train.ps1").read_text(encoding="utf-8-sig")
    assert "if ($Validate -or $DryRun) { $cli += \"--validate\" }" in text
