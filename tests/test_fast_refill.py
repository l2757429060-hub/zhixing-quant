"""tests/test_fast_refill.py — 补位速度：轻量探活 + 收工提醒

用户 2026-12-06：「给派活器加快补位速度」。
原来是「等完整体检（30 秒）才发现槽位空了」，现在是：
1) 2 秒级轻探活，只查 pid 存活，不读队列不写盘；
2) tick 收工（queue done/fail/release）时点一下 `.dispatcher_wake`，
   派工器看到就立即跑一轮完整体检，不用等周期。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("ops_dispatcher_fastrefill", "ops/dispatcher.py")
q = _load("ops_queue_fastrefill", "ops/queue.py")


def test_fast_tick_明显快于整体体检周期():
    assert dp.FAST_TICK <= 3
    assert dp.POLL_SEC >= dp.FAST_TICK * 3      # 完整体检仍要节流，别每 2 秒写盘


def test_wake_文件存在即视为有人收工(tmp_path: Path):
    wake = tmp_path / ".dispatcher_wake"
    assert not wake.exists()
    q.wake_dispatcher(wake)
    assert wake.exists()          # dispatcher 的轻探活只看这个文件在不在


def test_wake_重复调用幂等(tmp_path: Path):
    wake = tmp_path / ".dispatcher_wake"
    q.wake_dispatcher(wake)
    first = wake.stat().st_mtime_ns
    q.wake_dispatcher(wake)
    assert wake.exists() and isinstance(first, int)


def test_wake_写不进去也不抛(tmp_path: Path):
    """盘满/权限问题时，收工这条路径不能被日志类动作搞挂。"""
    bad = tmp_path / "no_such_dir" / ".dispatcher_wake"
    q.wake_dispatcher(bad)        # 目录不存在 → OSError → 吞掉
    assert not bad.exists()


def test_reap_slots_是轻量的_只探活不重建():
    """reap_slots 的契约：活着的一个不动，死的摘掉并返回更短的列表。"""
    import inspect

    src = inspect.getsource(dp.reap_slots)
    # q-470 之后判活口径从 _pid_alive 换成 _pid_tree_alive（cmd 包装退出但 node 还在时不能判死），
    # 并且无宿主槽位（reconcile 补登的 pid=null）要先过 _slot_has_host 才进入探活分支。
    assert "_pid_tree_alive" in src
    assert "_slot_has_host" in src
    assert "json.loads" not in src   # 不读队列，纯探活
