"""q-802：board live 分母改读 queue.max_parallel()（修 q-787 CAPACITY_DRIFT）。

钉住的四件事：
1. state 里写 max_parallel=4 时，live SUMMARY 分母就是 4（不再恒 8），并打印来源与队列值；
2. 缺 state → 回落兜底 8，且来源明确标注「state 缺省」；
3. env AQS_MAX_PARALLEL 与 state 不一致（queue≠state）→ 打 CAPACITY_DRIFT，不允许两边各说各话；
4. 真仓库根上 ``live_capacity()`` 必须等于 ``ops/queue.py:max_parallel()``（同源，不是抄常量）。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "ops" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _root(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "logs").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _queue(root: Path, items: list[dict]) -> None:
    (root / "ops" / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def _lanes(root: Path, lanes: list[dict]) -> None:
    (root / "ops" / ".collab_state.json").write_text(
        json.dumps({"lanes": lanes}, ensure_ascii=False), encoding="utf-8")


def _dispatcher_state(root: Path, payload: dict) -> None:
    (root / "ops" / ".dispatcher_state.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _one_running(root: Path) -> None:
    _queue(root, [{"id": "q-910", "status": "in_progress",
                   "claimed_by": "tick:q-910", "claimed_at": "2026-12-08T04:00:00"}])
    _lanes(root, [])
    (root / "data" / "logs" / "journal.jsonl").write_text(
        "EVT=claim by=tick:q-910 id=q-910 rc=0 at=2026-12-08T04:00:00\n", encoding="utf-8")


def test_state_capacity_becomes_denominator(tmp_path, monkeypatch):
    """state.max_parallel=4 → 分母 4（q-787 线上就是 4/8 假空位），来源点名 state 与队列值。"""
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    board = _load("board_q802_state", "board.py")
    root = _root(tmp_path)
    _one_running(root)
    _dispatcher_state(root, {"max_parallel": 4})

    view = board.live_view(root)
    summary = view["summary"]
    assert summary["running"] == 1
    assert summary["capacity"] == 4
    assert summary["queue_capacity"] == 4
    assert "state:ops/.dispatcher_state.json:max_parallel" in summary["capacity_source"]
    assert summary["capacity_drift"] is False

    text = board.render_live(view)
    assert "SUMMARY 在跑 1/4" in text
    assert "queue 口径镜像=4" in text


def test_missing_state_falls_back_to_8_and_says_so(tmp_path, monkeypatch):
    """state 缺省 → 回落兜底 8，来源必须写「state 缺省 / 兜底」，不许冒充某条配置。"""
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    board = _load("board_q802_fallback", "board.py")
    root = _root(tmp_path)
    _one_running(root)

    view = board.live_view(root)
    summary = view["summary"]
    assert summary["capacity"] == 8
    assert "state 缺省" in summary["capacity_source"]
    assert "兜底" in summary["capacity_source"]
    assert "SUMMARY 在跑 1/8" in board.render_live(view)


def test_queue_state_mismatch_marks_drift(tmp_path, monkeypatch):
    """env 覆盖 3 而 state 写 4 → queue≠state，既要按 queue 值当分母，也要打 CAPACITY_DRIFT。"""
    monkeypatch.setenv("AQS_MAX_PARALLEL", "3")
    board = _load("board_q802_drift", "board.py")
    root = _root(tmp_path)
    _one_running(root)
    _dispatcher_state(root, {"max_parallel": 4})

    view = board.live_view(root)
    summary = view["summary"]
    assert summary["capacity"] == 3
    assert summary["state_capacity"] == 4
    assert summary["capacity_drift"] is True
    assert summary["capacity_drift_detail"] == "queue=3≠state=4"

    text = board.render_live(view)
    assert "SUMMARY 在跑 1/3" in text
    assert "CAPACITY_DRIFT" in text
    assert "queue=3≠state=4" in text


def test_invalid_state_value_ignored(tmp_path, monkeypatch):
    """state 里 max_parallel 是垃圾值（0 / 非数字）→ 按缺省回落 8，不许崩也不算 0 路。"""
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    board = _load("board_q802_invalid", "board.py")
    root = _root(tmp_path)
    _one_running(root)
    _dispatcher_state(root, {"max_parallel": "abc"})

    summary = board.live_view(root)["summary"]
    assert summary["capacity"] == 8
    assert "state 缺省" in summary["capacity_source"]


def test_production_capacity_equals_queue_max_parallel(monkeypatch):
    """真仓库根：live_capacity() 直接用 queue.max_parallel()，两边数字不许各算一份。"""
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    board = _load("board_q802_prod", "board.py")
    qmod = _load("queue_q802_prod", "queue.py")

    cap = board.live_capacity(ROOT)
    assert cap["queue_live"] is True
    assert cap["value"] == qmod.max_parallel()
    assert cap["queue_value"] == qmod.max_parallel()


def test_production_with_env_override_flags_drift(monkeypatch):
    """真仓库根 + env 临时覆盖 → 分母跟 queue 走，并与 state 值对比出 drift。"""
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    board = _load("board_q802_prod_env", "board.py")
    state = json.loads((ROOT / "ops" / ".dispatcher_state.json").read_text(encoding="utf-8"))
    state_cap = int(state.get("max_parallel") or 0)
    if not state_cap:
        return  # 本机没有 state 就不测这层，避免把「缺省」当成覆盖
    monkeypatch.setenv("AQS_MAX_PARALLEL", str(state_cap + 1))
    cap = board.live_capacity(ROOT)
    assert cap["value"] == state_cap + 1
    assert cap["drift"] is True
