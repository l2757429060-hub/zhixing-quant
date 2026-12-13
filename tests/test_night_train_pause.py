"""tests/test_night_train_pause.py — 夜训窗口读人工停线哨兵（q-351）。

要守的一件事：`ops/.modeltrain_paused` 在的时候，计划任务 `AStock-Qwen-NightTrain`
02:00 自己起也要被拦住——以前只拦了 `queue.py due` 的提示，没拦 GPU 本体
（2026-12-07 日报实测两条调度任务都是 Ready）。

四例：哨兵在 dry-run 只打印 paused 拦截、不起训练；哨兵在真跑 exit 3 且
不写 control、不建训练日志；哨兵不在 dry-run 出完整动作清单；哨兵不在且不在
窗口时安静跳过。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "night_train_under_test", ROOT / "ops" / "jobs" / "night_train.py")
nt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nt)

IN_WINDOW = "2026-12-07T02:10"
OUT_WINDOW = "2026-12-07T12:10"
PAUSE_TEXT = "2026-12-07T00:52+08:00 人工停线\n依据：用户原话\n"


def _root(tmp_path: Path, *, paused: bool) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    if paused:
        (tmp_path / "ops" / ".modeltrain_paused").write_text(PAUSE_TEXT, encoding="utf-8")
    return tmp_path


def _run(tmp_path: Path, *argv: str) -> tuple[int, str]:
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = nt.main(["--root", str(tmp_path), *argv])
    return rc, buf.getvalue()


def test_paused_dry_run_prints_intercept_and_no_train(tmp_path: Path):
    root = _root(tmp_path, paused=True)
    rc, out = _run(root, "--dry-run", "--now", IN_WINDOW)
    assert rc == 0
    assert "paused 拦截" in out and ".modeltrain_paused" in out
    assert "人工停线" in out                      # 首行原因要带出来
    assert "train:" not in out and "self_train_loop" not in out
    assert "control: 解除暂停" not in out
    # dry-run 不该写日志
    assert not (root / "data" / "logs" / "night_window.log").exists()


def test_paused_real_run_exits_3_without_touching_gpu_or_control(tmp_path: Path):
    root = _root(tmp_path, paused=True)
    rc, out = _run(root, "--if-due", "--now", IN_WINDOW)
    assert rc == nt.PAUSE_RC == 3
    assert "paused 拦截" in out
    log = (root / "data" / "logs" / "night_window.log").read_text(encoding="utf-8")
    assert "paused 拦截" in log
    assert "window start" not in log
    assert not (root / "data" / "logs" / "night_train.log").exists()


def test_unpaused_dry_run_keeps_full_plan(tmp_path: Path):
    root = _root(tmp_path, paused=False)
    rc, out = _run(root, "--dry-run", "--now", IN_WINDOW)
    assert rc == 0
    assert "paused 拦截" not in out
    assert "train:" in out and "load-gate:" in out


def test_unpaused_outside_window_skips_quietly(tmp_path: Path):
    root = _root(tmp_path, paused=False)
    rc, out = _run(root, "--now", OUT_WINDOW)
    assert rc == 0
    assert "paused 拦截" not in out
    log = (root / "data" / "logs" / "night_window.log").read_text(encoding="utf-8")
    assert "不在 02:00-03:59 窗口" in log
    assert not (root / "data" / "logs" / "night_train.log").exists()
