"""qwen_tuning/live_monitor.py 单测（一）：取数、解析与看板渲染。

全部走 tmp_path + monkeypatch：不启服务、不调 nvidia-smi、不真连 8081/8082。
进程探活与主循环见 test_live_monitor_loop.py。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qwen_tuning import live_monitor as lm

CST = timezone(timedelta(hours=8))
FIXED = datetime(2026, 12, 6, 13, 0, 0, tzinfo=CST)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- read_json
def test_read_json_missing_and_bad(tmp_path):
    assert lm.read_json(tmp_path / "nope.json") is None
    assert lm.read_json(_write(tmp_path / "bad.json", "{not json")) is None


def test_read_json_ok_and_array_passthrough(tmp_path):
    assert lm.read_json(_write(tmp_path / "ok.json", '{"a": 1}')) == {"a": 1}
    # 现状：注解是 dict，但数组也原样返回，不校验类型
    assert lm.read_json(_write(tmp_path / "arr.json", "[1, 2]")) == [1, 2]


# ---------------------------------------------------------------- latest_run
def test_latest_run_no_root(monkeypatch, tmp_path):
    monkeypatch.setattr(lm, "RUN_ROOT", tmp_path / "missing")
    assert lm.latest_run() is None


def test_latest_run_empty_root(monkeypatch, tmp_path):
    monkeypatch.setattr(lm, "RUN_ROOT", tmp_path)
    assert lm.latest_run() is None


def test_latest_run_picks_newest_dir_and_ignores_files(monkeypatch, tmp_path):
    monkeypatch.setattr(lm, "RUN_ROOT", tmp_path)
    old = tmp_path / "run_01"
    new = tmp_path / "run_02"
    old.mkdir()
    new.mkdir()
    _write(tmp_path / "run_99", "not a dir")
    import os
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))
    assert lm.latest_run() == new


# ---------------------------------------------------------------- read_rounds
def test_read_rounds_none_and_missing(tmp_path):
    assert lm.read_rounds(None) == []
    assert lm.read_rounds(tmp_path) == []


def test_read_rounds_skips_blank_and_bad_lines(tmp_path):
    d = tmp_path / "run_01"
    _write(d / "rounds.jsonl", '{"round": 1}\n\n{bad\n{"round": 2}\n')
    assert lm.read_rounds(d) == [{"round": 1}, {"round": 2}]


def test_read_rounds_limit_keeps_tail(tmp_path):
    d = tmp_path / "run_01"
    _write(d / "rounds.jsonl", "".join(json.dumps({"round": i}) + "\n" for i in range(10)))
    rows = lm.read_rounds(d, limit=3)
    assert [r["round"] for r in rows] == [7, 8, 9]


# ---------------------------------------------------------------- gpu
def test_gpu_parses_nvidia_smi(monkeypatch):
    monkeypatch.setattr(lm.subprocess, "check_output", lambda *a, **k: " 1024, 8192, 37 \n")
    assert lm.gpu() == "1024/8192 MiB · 37%"


@pytest.mark.parametrize("boom", [RuntimeError("no nvidia-smi"), ValueError("bad")])
def test_gpu_failure_returns_unavailable(monkeypatch, boom):
    def raiser(*a, **k):
        raise boom
    monkeypatch.setattr(lm.subprocess, "check_output", raiser)
    assert lm.gpu() == "不可用"


# ---------------------------------------------------------------- port_up
class _Resp:
    def __init__(self, status: int):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_port_up_200_true(monkeypatch):
    monkeypatch.setattr(lm, "urlopen", lambda *a, **k: _Resp(200))
    assert lm.port_up(8081) is True


@pytest.mark.parametrize("status", [404, 500])
def test_port_up_non_200_false(monkeypatch, status):
    monkeypatch.setattr(lm, "urlopen", lambda *a, **k: _Resp(status))
    assert lm.port_up(8082) is False


def test_port_up_connect_error_false(monkeypatch):
    def raiser(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(lm, "urlopen", raiser)
    assert lm.port_up(8081) is False


# ---------------------------------------------------------------- tail
def test_tail_missing(tmp_path):
    assert lm.tail(tmp_path / "nope.log") == []


def test_tail_strips_blanks_and_limits(tmp_path):
    p = _write(tmp_path / "a.log", "  one  \n\n two \n three \n four \n")
    assert lm.tail(p, 2) == ["three", "four"]


# ---------------------------------------------------------------- age_text
def test_age_text_missing_and_bad(monkeypatch):
    monkeypatch.setattr(lm, "now", lambda: FIXED)
    assert lm.age_text(None) == "未知"
    assert lm.age_text("") == "未知"
    assert lm.age_text("not-a-time") == "未知"


def test_age_text_future_clamped_zero(monkeypatch):
    monkeypatch.setattr(lm, "now", lambda: FIXED)
    assert lm.age_text((FIXED + timedelta(seconds=30)).isoformat()) == "0s"


@pytest.mark.parametrize(
    "seconds, expected",
    [(45, "45s"), (119, "119s"), (120, "2.0min"), (300, "5.0min")],
)
def test_age_text_units(monkeypatch, seconds, expected):
    monkeypatch.setattr(lm, "now", lambda: FIXED)
    stamp = (FIXED - timedelta(seconds=seconds)).isoformat()
    assert lm.age_text(stamp) == expected


# ---------------------------------------------------------------- render
def _patch_env(monkeypatch, tmp_path, run_dir=None, beat=None, watch=None, pid_info=None):
    watch_path = tmp_path / "watch.json"
    pid_path = tmp_path / "loop.pid"
    monkeypatch.setattr(lm, "WATCH_STATUS", watch_path)
    monkeypatch.setattr(lm, "PID_FILE", pid_path)
    monkeypatch.setattr(lm, "OUT_LOG", tmp_path / "out.log")
    monkeypatch.setattr(lm, "ERR_LOG", tmp_path / "err.log")
    monkeypatch.setattr(lm, "now", lambda: FIXED)
    monkeypatch.setattr(lm, "latest_run", lambda: run_dir)
    beat_path = run_dir / "heartbeat.json" if run_dir else None

    def fake_read_json(path):
        return {watch_path: watch, pid_path: pid_info, beat_path: beat}.get(path)

    monkeypatch.setattr(lm, "read_json", fake_read_json)


def test_render_empty_state(monkeypatch, tmp_path):
    _patch_env(monkeypatch, tmp_path)
    monkeypatch.setattr(lm, "gpu", lambda: "不可用")
    monkeypatch.setattr(lm, "port_up", lambda p: False)
    monkeypatch.setattr(lm, "pid_alive", lambda p: False)
    out = lm.render()
    assert "运行目录  未找到，可能还没启动" in out
    assert "PID — · 不在" in out
    assert "看门狗  未知" in out
    assert "教师8081 DOWN" in out and "学生8082 DOWN" in out
    assert "还没有完成的轮次" in out
    assert out.endswith("Ctrl+C 退出。只读看板，不会影响训练。")


def test_render_full_state(monkeypatch, tmp_path):
    d = tmp_path / "run_07"
    beat = {
        "round": 3, "stage": "train", "pid": 1234,
        "updated_at": (FIXED - timedelta(seconds=45)).isoformat(),
        "deadline": "2026-12-06 14:00:00",
    }
    _patch_env(monkeypatch, tmp_path, run_dir=d, beat=beat, watch={"state": "running"}, pid_info={"pid": 1234})
    _write(d / "rounds.jsonl", "\n".join([
        json.dumps({"round": 1, "teacher_samples": 40, "eval": {"factor_schema_rate": 0.5},
                    "promoted": True, "elapsed_s": 12.3}),
        json.dumps({"round": 2, "eval": {"factor_schema_rate": "0.5"},
                    "promoted": False, "elapsed_s": 20, "error": "boom"}),
    ]))
    _write(tmp_path / "out.log", "\n".join(["line1", "line2", "x" * 200, "line4"]))
    _write(tmp_path / "err.log", "E" * 200)
    monkeypatch.setattr(lm, "gpu", lambda: "1024/8192 MiB · 37%")
    monkeypatch.setattr(lm, "port_up", lambda p: p == 8081)
    monkeypatch.setattr(lm, "pid_alive", lambda p: True)
    out = lm.render()
    assert "运行目录  run_07" in out
    assert "进程      PID 1234 · 存活   看门狗  running" in out
    assert "当前      第 3 轮 · 阶段 train · 心跳 45s前" in out
    assert "截止      2026-12-06 14:00:00" in out
    assert "教师8081 UP" in out and "学生8082 DOWN" in out
    assert "0.50" in out and "—" in out
    assert "✓" in out and "✗" in out and "boom" in out
    assert "x" * 150 in out and "x" * 151 not in out
    assert "运行日志：" + "E" * 150 in out


def test_render_heartbeat_without_pid_raises(monkeypatch, tmp_path):
    """现状钉住：heartbeat 存在但没有 pid 时 int(None) 抛 TypeError。"""
    d = tmp_path / "run_07"
    _patch_env(monkeypatch, tmp_path, run_dir=d, beat={"round": 1}, pid_info={"pid": 9})
    with pytest.raises(TypeError):
        lm.render()
