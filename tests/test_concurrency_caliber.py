"""q-787 并发上限口径对账脚本的单测（纯标准库 + pytest，全部用临时仓库）。

覆盖验收要求的四类以上：
1. 自洽时 rc=0，且三套数字都能点名到「文件:键」
2. Y 来源唯一性（board.py 里 LIVE_CAPACITY 必须恰好一处赋值）
3. Y 与 queue 槽位上限不一致 → rc=1 并点名两边
4. X 高于队列实际在跑（槽位/黑板多出来的）→ rc=1 并点名多出的任务
5. 配置越过 dispatcher 硬上限 → rc=1
6. env 覆盖层（AQS_MAX_PARALLEL）优先于 state，且会触发 Y 漂移
7. 缺 state 时回落到兜底 8，来源写「兜底常量」
8. 输入缺 board.py → rc=2
9. 与生产 ops/queue.py:max_parallel() 的解析口径对齐（防本脚本抄错优先级）
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "concurrency_caliber.py"


def _load():
    spec = importlib.util.spec_from_file_location("concurrency_caliber", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["concurrency_caliber"] = mod
    spec.loader.exec_module(mod)
    return mod


cal = _load()


def make_repo(tmp_path, *, hard_cap=8, board_capacity=8, max_parallel=4,
              queue_tasks=("q-1", "q-2"), slot_tasks=("q-1", "q-2"),
              lane_tasks=("q-1", "q-2"), board_extra="", state=True,
              queue_py=True):
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "dispatcher.py").write_text(f"MAX_PARALLEL = {hard_cap}  # 硬上限\n", encoding="utf-8")
    (ops / "board.py").write_text(f"LIVE_CAPACITY = {board_capacity}\n{board_extra}", encoding="utf-8")
    if queue_py:
        (ops / "queue.py").write_text(
            "def max_parallel():\n    return max(1, 8)\n", encoding="utf-8")
    (ops / "queue.json").write_text(json.dumps({"items": [
        {"id": t, "status": "in_progress"} for t in queue_tasks]}), encoding="utf-8")
    (ops / ".dispatcher_slots.json").write_text(json.dumps(
        [{"task": t, "pid": 100} for t in slot_tasks]), encoding="utf-8")
    (ops / ".collab_state.json").write_text(json.dumps(
        {"lanes": {t: {"owner": "tick", "since": ""} for t in lane_tasks}}), encoding="utf-8")
    if state:
        (ops / ".dispatcher_state.json").write_text(json.dumps(
            {"max_parallel": max_parallel} if max_parallel is not None else {}), encoding="utf-8")
    return tmp_path


def run(tmp_path, monkeypatch, env_cap=None):
    if env_cap is None:
        monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    else:
        monkeypatch.setenv("AQS_MAX_PARALLEL", str(env_cap))
    return cal.main(["--root", str(tmp_path)])


def test_clean_repo_rc0_and_names_every_source(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, board_capacity=4, max_parallel=4)
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 0
    assert "dispatcher.py" in out and "MAX_PARALLEL" in out
    assert "ops/.dispatcher_state.json:max_parallel" in out
    assert "ops/queue.py:max_parallel()" in out
    assert "ops/board.py" in out and "LIVE_CAPACITY" in out
    assert "VERDICT rc=0" in out


def test_capacity_drift_names_both(tmp_path, monkeypatch, capsys):
    """board 仍按硬上限 8 报，queue 按配置 4 拒——就是 04:38 线上「在跑 4/8」的真实冲突。"""
    make_repo(tmp_path, board_capacity=8, max_parallel=4)
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 1
    assert "CAPACITY_DRIFT" in out
    assert "Y=8" in out and "ops/board.py:" in out  # 行号指向常量所在文件即可
    assert "queue limit         = 4" in out


def test_x_overcount_names_extra_task(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, board_capacity=4, max_parallel=4,
              queue_tasks=("q-1", "q-2"), slot_tasks=("q-1", "q-2", "q-999"),
              lane_tasks=("q-1", "q-2"))
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 1
    assert "RUNNING_OVERCOUNT" in out
    assert "q-999" in out
    assert "X = 3" in out and "实际在跑" in out and "= 2" in out


def test_board_capacity_defined_twice_is_not_unique(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, board_capacity=4, max_parallel=4,
              board_extra="LIVE_CAPACITY = 9\n")
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 1
    assert "Y_SOURCE_NOT_UNIQUE" in out
    assert "2 处模块级赋值" in out


def test_config_over_hard_cap_flagged(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, hard_cap=8, board_capacity=12, max_parallel=12)
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 1
    assert "CONFIG_OVER_HARD_CAP" in out
    assert "state.max_parallel=12" in out and "硬上限 8" in out


def test_env_override_beats_state_and_triggers_drift(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, board_capacity=8, max_parallel=4)
    rc = run(tmp_path, monkeypatch, env_cap=3)
    out = capsys.readouterr().out
    assert rc == 1
    assert "AQS_MAX_PARALLEL" in out
    assert "queue limit         = 3" in out
    assert "CAPACITY_DRIFT" in out


def test_missing_state_falls_back_to_default_8(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, board_capacity=8, max_parallel=None, state=False,
              queue_tasks=("q-1",), slot_tasks=("q-1",), lane_tasks=("q-1",))
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 0
    assert "兜底常量 8" in out
    assert "VERDICT rc=0" in out


def test_missing_board_py_is_input_error(tmp_path, monkeypatch, capsys):
    make_repo(tmp_path, board_capacity=4, max_parallel=4)
    (tmp_path / "ops" / "board.py").unlink()
    rc = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 2
    assert "INPUT_ERROR" in out


def test_queue_limit_mirrors_production_queue_module(monkeypatch):
    """本脚本自己解 queue 上限（不 import queue.py）；口径必须与生产函数一致。"""
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    spec = importlib.util.spec_from_file_location("ops_queue_probe", ROOT / "ops" / "queue.py")
    qmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qmod)
    view = cal.collect(ROOT)
    assert view["queue"]["limit"] == qmod.max_parallel()


def test_production_repo_collect_is_readonly_and_wired(tmp_path, capsys):
    """真实仓库能采到三套数字；board 运行数等于 queue in_progress（不许瞎补）。

    q-802 起 board live 分母改读 live_capacity()（与 queue.max_parallel() 同源），
    所以这里是 Y == queue limit，而不是恒等于常量 8。
    """
    view = cal.collect(ROOT)
    assert view["dispatcher"]["hard_cap"] == 8
    assert view["board"]["capacity"] == view["queue"]["limit"]
    assert "live_capacity()" in view["board"]["capacity_source"]
    assert view["board"]["running"] == view["board"]["refs"]["queue_in_progress"] or \
        view["board"]["outside_queue"], "并集高于队列时必须点名多出的任务，否则口径不一致"
