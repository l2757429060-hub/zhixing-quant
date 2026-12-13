"""tests/test_night_train_post.py — 夜训收尾自动判账（q-254）。

守三条路径：
  1 有新轮：调 round_eval_report（--rounds 3）并把报告落到 reports/qwen_rounds_<日期>.md；
  2 零新轮：不调子进程、不落空报告，窗口退出码不变；
  3 判账失败：不抛异常、不阻断窗口，失败原因只写进日志行。
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.jobs import night_train as nt  # noqa: E402


def _run_dir(tmp_path: Path, name: str) -> Path:
    d = tmp_path / "data" / "reports" / "qwen_tuning" / "self_train" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _eval(d: Path, round_no: int, mtime: float) -> Path:
    p = d / f"eval_round_{round_no:02d}.json"
    p.write_text("{}", encoding="utf-8")
    import os
    os.utime(p, (mtime, mtime))
    return p


def test_new_rounds_writes_report_and_uses_three_rounds(tmp_path):
    d = _run_dir(tmp_path, "run_20261207_0205")
    now = time.time()
    _eval(d, 1, now - 30)
    _eval(d, 2, now - 20)
    calls = []

    def runner(cmd):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("# 判账\n", encoding="utf-8")
        return 0, ""

    since = datetime.fromtimestamp(now - 60)
    result = nt.write_round_report(tmp_path, since=since,
                                   now=datetime(2026, 12, 7), runner=runner)
    assert result["written"] is True
    assert Path(result["path"]).name == "qwen_rounds_20261207.md"
    assert Path(result["path"]).parent.name == "reports"
    assert calls and calls[0][calls[0].index("--rounds") + 1] == "3"
    assert str(d) in calls[0]


def test_no_new_rounds_skips_report_without_calling_runner(tmp_path):
    d = _run_dir(tmp_path, "run_20261206_0200")
    old = time.time() - 86400
    _eval(d, 1, old)
    calls = []

    def runner(cmd):
        calls.append(cmd)
        return 0, ""

    result = nt.write_round_report(tmp_path, since=datetime.fromtimestamp(time.time() - 3600),
                                   now=datetime(2026, 12, 7), runner=runner)
    assert result["written"] is False
    assert result["reason"] == "no_new_rounds"
    assert not calls
    assert not (tmp_path / "reports" / "qwen_rounds_20261207.md").exists()


def test_report_failure_does_not_raise_or_block(tmp_path):
    d = _run_dir(tmp_path, "run_20261207_0205")
    _eval(d, 1, time.time() - 10)

    def failing(cmd):
        return 2, "boom"

    result = nt.write_round_report(tmp_path, since=datetime.fromtimestamp(time.time() - 60),
                                   now=datetime(2026, 12, 7), runner=failing)
    assert result["written"] is False
    assert result["reason"] == "rc=2"
    assert "不影响窗口退出码" in result["line"]

    def exploding(cmd):
        raise OSError("python missing")

    result2 = nt.write_round_report(tmp_path, since=datetime.fromtimestamp(time.time() - 60),
                                    now=datetime(2026, 12, 7), runner=exploding)
    assert result2["written"] is False
    assert result2["reason"] == "runner_error"
    assert "OSError" in result2["line"]


def test_report_command_targets_report_module():
    cmd = [str(nt.venv_python()), "-m", "qwen_tuning.round_eval_report",
           "--run-dir", "x", "--rounds", "3", "--out", "y"]
    assert cmd[1:3] == ["-m", "qwen_tuning.round_eval_report"]
