"""watchdog 暂停门控与默认参数测试。

隔离原则：
- 所有路径落在 ``tmp_path`` 下，不读写真实运行目录；
- 子进程是一个只写标记文件、sleep 0.2s 后退出的 stub 脚本，
  严禁拉起真实 ``self_train_loop``，严禁加载模型 / 占 GPU；
- PowerShell 进程发现、端口清理、GPU 显存查询全部在测试内打桩。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qwen_tuning import watchdog
from qwen_tuning.watchdog import Watchdog, build_arg_parser

#: stub 子进程：不 import torch/transformers，只在脚本旁写一个 marker 后短暂休眠退出。
STUB_SCRIPT = """
import pathlib
import time

marker = pathlib.Path(__file__).with_name("stub_started.marker")
marker.write_text("started\\n", encoding="utf-8")
time.sleep(0.2)
"""


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        interval=0,
        stall_timeout=900,
        cooldown=0,
        max_restarts=8,
        until="07:00",
        hours=8.0,
        samples=12,
        max_rounds=20,
        baseline=True,
        no_restart=False,
        once=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_dog(tmp_path: Path, child_script: Path | None = None,
              **overrides) -> Watchdog:
    run_root = tmp_path / "self_train"
    return Watchdog(
        _make_args(**overrides),
        run_root=run_root,
        watch_root=run_root / "watchdog",
        pid_file=run_root / "loop.pid",
        out_log=tmp_path / "out.log",
        err_log=tmp_path / "err.log",
        main_py=sys.executable,
        child_script=child_script,
    )


def _write_control(run_dir: Path, paused: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "control.json").write_text(
        json.dumps({"paused": paused}, ensure_ascii=False), encoding="utf-8"
    )


def _isolate_system_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    # 不跑 CIM 进程扫描、不查 nvidia-smi、不 taskkill、不清端口
    monkeypatch.setattr(watchdog, "discover_loop_pid", lambda: 0)
    monkeypatch.setattr(watchdog, "gpu_used_mib", lambda: None)
    monkeypatch.setattr(watchdog, "kill_tree", lambda pid: None)
    monkeypatch.setattr(watchdog, "stop_port", lambda port: None)


def _read_events(dog: Watchdog) -> list[dict]:
    if not dog.events_file.exists():
        return []
    return [
        json.loads(ln)
        for ln in dog.events_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def test_paused_blocks_restart_for_three_cycles(tmp_path, monkeypatch):
    """(a) paused=true 时连续 3 个巡检周期都不得拉起子进程。"""
    _isolate_system_calls(monkeypatch)

    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy_popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        launched.append(list(cmd))
        return real_popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)

    run = tmp_path / "self_train" / "run_20260101_0000"
    _write_control(run, paused=True)

    dog = _make_dog(tmp_path)

    for cycle in range(3):
        st = dog.inspect()
        # 无 pid、无心跳、无 rounds -> 进程已死，理应走 dead 重启分支
        assert dog.verdict(st) == "dead", f"cycle {cycle} verdict={st}"
        dog.restart(f"dead pid={st['pid']} stage={st['stage']} age={st['heartbeat_age_s']}")

    # 一个子进程都没拉起
    assert launched == []
    assert dog.restarts == 0

    events = _read_events(dog)
    assert len(events) == 3
    assert all(e["action"] == "skip_paused" and e.get("paused") is True for e in events)


def test_resume_allows_restart_with_stub(tmp_path, monkeypatch):
    """(b) resume（paused=false）后，watchdog 正常拉起 stub 子进程。"""
    _isolate_system_calls(monkeypatch)

    run = tmp_path / "self_train" / "run_20260101_0000"
    _write_control(run, paused=False)

    stub = tmp_path / "stub_loop.py"
    stub.write_text(STUB_SCRIPT, encoding="utf-8")
    marker = stub.with_name("stub_started.marker")
    assert not marker.exists()

    dog = _make_dog(tmp_path, child_script=stub)

    st = dog.inspect()
    assert dog.verdict(st) == "dead"
    dog.restart(f"dead pid={st['pid']} stage={st['stage']} age={st['heartbeat_age_s']}")

    # 等待 stub 子进程写出 marker（最多 5 秒）
    deadline = time.time() + 5
    while time.time() < deadline and not marker.exists():
        time.sleep(0.05)
    assert marker.exists(), "resume 后 stub 子进程没有被拉起"

    assert dog.restarts == 1
    events = _read_events(dog)
    actions = [e["action"] for e in events]
    assert "restart_requested" in actions
    assert "restarted" in actions
    restarted = next(e for e in events if e["action"] == "restarted")
    # 拉起命令走 stub 脚本入口，不带真实 self_train_loop 模块
    assert str(stub) in restarted["cmd"]
    assert "qwen_tuning.self_train_loop" not in restarted["cmd"]


def test_pause_then_resume_transition(tmp_path, monkeypatch):
    """完整链路：先暂停杀循环 -> 3 个周期不补跑 -> resume -> 才拉起。"""
    _isolate_system_calls(monkeypatch)

    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy_popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        launched.append(list(cmd))
        return real_popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)

    run = tmp_path / "self_train" / "run_20260101_0000"
    _write_control(run, paused=True)

    stub = tmp_path / "stub_loop.py"
    stub.write_text(STUB_SCRIPT, encoding="utf-8")
    marker = stub.with_name("stub_started.marker")

    dog = _make_dog(tmp_path, child_script=stub)

    for _ in range(3):
        st = dog.inspect()
        assert dog.verdict(st) == "dead"
        dog.restart("dead pid=0 stage=None age=None")
    assert launched == []
    assert dog.restarts == 0

    # 人工 resume：改写控制面，下一个巡检周期应能拉起
    _write_control(run, paused=False)
    st = dog.inspect()
    assert dog.verdict(st) == "dead"
    dog.restart("dead pid=0 stage=None age=None")

    deadline = time.time() + 5
    while time.time() < deadline and not marker.exists():
        time.sleep(0.05)
    assert marker.exists()
    assert dog.restarts == 1
    assert len(launched) == 1


def test_default_command_bounds_rounds_and_keeps_until(tmp_path):
    """(c) 默认 --max-rounds=20，--until 仍保留默认 07:00。"""
    args = build_arg_parser().parse_args([])
    assert args.max_rounds == 20
    assert args.until == "07:00"

    dog = Watchdog(
        args,
        run_root=tmp_path / "self_train",
        watch_root=tmp_path / "watchdog",
        pid_file=tmp_path / "loop.pid",
        out_log=tmp_path / "out.log",
        err_log=tmp_path / "err.log",
    )
    cmd = dog.build_command()

    assert "--max-rounds" in cmd
    assert cmd[cmd.index("--max-rounds") + 1] == "20"
    assert "--until" in cmd
    assert cmd[cmd.index("--until") + 1] == "07:00"
    # 默认入口仍是真实训练循环模块
    assert "-m" in cmd
    assert "qwen_tuning.self_train_loop" in cmd


def test_restart_count_cap_gives_up(tmp_path, monkeypatch):
    """(d) 重启次数达到 --max-restarts 后不再拉起，记 give_up，也不占子进程槽位。"""
    _isolate_system_calls(monkeypatch)

    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy_popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        launched.append(list(cmd))
        return real_popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)

    run = tmp_path / "self_train" / "run_20260101_0000"
    _write_control(run, paused=False)

    stub = tmp_path / "stub_loop.py"
    stub.write_text(STUB_SCRIPT, encoding="utf-8")

    dog = _make_dog(tmp_path, child_script=stub, max_restarts=2)

    # 前两次在限额内，正常拉起
    for _ in range(2):
        st = dog.inspect()
        assert dog.verdict(st) == "dead"
        dog.restart("dead pid=0 stage=None age=None")

    assert dog.restarts == 2
    assert len(launched) == 2

    # 第三次已到上限：只记 give_up，不再 Popen
    st = dog.inspect()
    dog.restart("dead pid=0 stage=None age=None")

    assert dog.restarts == 2
    assert len(launched) == 2
    events = _read_events(dog)
    give_up = [e for e in events if e["action"] == "give_up"]
    assert len(give_up) == 1
    assert give_up[0]["restarts"] == 2


def test_missing_control_file_does_not_block_restart(tmp_path, monkeypatch):
    """control.json 缺失时走 train_control 兜底默认（paused=False），不拦重启。"""
    _isolate_system_calls(monkeypatch)

    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy_popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        launched.append(list(cmd))
        return real_popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)

    # 只有 run 目录，没有 control.json
    run = tmp_path / "self_train" / "run_20260101_0000"
    run.mkdir(parents=True, exist_ok=True)

    stub = tmp_path / "stub_loop.py"
    stub.write_text(STUB_SCRIPT, encoding="utf-8")

    dog = _make_dog(tmp_path, child_script=stub)
    st = dog.inspect()
    assert dog.verdict(st) == "dead"
    dog.restart("dead pid=0 stage=None age=None")

    assert len(launched) == 1
    assert dog.restarts == 1
