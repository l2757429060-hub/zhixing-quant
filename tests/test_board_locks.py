"""tests/test_board_locks.py — 看板锁状态与 gitlock 语义对齐（q-503）

起因：看板把 git 写锁按固定列号解析（owner_col=2、ts_col=1），而真实记录是
``<pid> <epoch> <iso> [owner]`` —— 于是「持有时间」读到 epoch 数字、「owner」读到时间戳；
更糟的是它把「pid 已退出」判成「疑似死锁」，与 gitlock 的跨命令持有语义直接冲突
（acquire 子进程写完即退出，pid 缺失本来就是常态）。本测试锁住三件事：
    1. 记录解析能兼容「有 epoch」与「epoch 未知省略」两种格式；
    2. 跨命令持有时 pid 缺失只提示不判死，判死只认时间线（>600s）；
    3. owner/时间不再串列。
"""

from __future__ import annotations

import importlib.util
import os
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_board():
    spec = importlib.util.spec_from_file_location("ops_board_under_test", ROOT / "ops" / "board.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


board = _load_board()


def _iso(age_seconds: float) -> str:
    return (datetime.now() - timedelta(seconds=age_seconds)).isoformat(timespec="seconds")


def test_parse_record_with_epoch():
    """四字段：pid / epoch / iso / owner —— 时间戳不能被读成 owner。"""
    rec = f"4242 1790000000.123 {_iso(5)} q-503"
    pid, ts, owner = board.parse_lock_record(rec)
    assert pid == 4242
    assert ts.startswith(_iso(5)[:10]) and "T" in ts, f"时间戳没取到：{ts}"
    assert owner == "q-503", f"owner 取串了：{owner}"


def test_parse_record_without_epoch():
    """三字段（epoch 探测不到时省略）：pid / iso / owner 仍然各归各位。"""
    rec = f"4242 {_iso(5)} q-503"
    pid, ts, owner = board.parse_lock_record(rec)
    assert pid == 4242 and "T" in ts and owner == "q-503"


def test_lock_snapshot_cross_command_holder_is_not_deadlock(tmp_path, monkeypatch):
    """holder 进程已退出但持锁 120s：跨命令持有属正常，不许报价「疑似死锁」。"""
    (tmp_path / "ops").mkdir()
    lock = tmp_path / "ops" / ".git_write.lock"
    lock.write_text(f"999999 {_iso(120)} q-503", encoding="utf-8")
    monkeypatch.setattr(board, "_pid_state", lambda pid: False)

    snap = board.lock_snapshot(tmp_path)
    g = next(x for x in snap if x["name"] == ".git_write.lock")
    assert g["owner"] == "q-503" and g["since"] and 115 <= g["age_seconds"] <= 125
    assert not g["verdict"].startswith("疑似死锁"), g["verdict"]
    assert "跨命令持有" in g["verdict"]
    assert any("holder 已退出" in f for f in g["flags"]), g["flags"]


def test_lock_snapshot_stale_is_reclaimable_by_time(tmp_path, monkeypatch):
    """>600s 才判可回收，理由必须是时间线，不是 pid 缺失。"""
    (tmp_path / "ops").mkdir()
    lock = tmp_path / "ops" / ".git_write.lock"
    lock.write_text(f"999999 {_iso(700)} q-503", encoding="utf-8")
    monkeypatch.setattr(board, "_pid_state", lambda pid: False)

    g = next(x for x in board.lock_snapshot(tmp_path) if x["name"] == ".git_write.lock")
    assert "可回收" in g["verdict"] and "600" in g["verdict"]
    assert "超 STALE" in g["flags"]
    assert g["age_seconds"] > 600


def test_lock_snapshot_fresh_live_holder(tmp_path, monkeypatch):
    """活着的持有者、刚拿锁：正常持有，需要放锁但不算死锁。"""
    (tmp_path / "ops").mkdir()
    lock = tmp_path / "ops" / ".git_write.lock"
    lock.write_text(f"{os.getpid()} {board.now()} q-503", encoding="utf-8")
    monkeypatch.setattr(board, "_pid_state", lambda pid: True)

    g = next(x for x in board.lock_snapshot(tmp_path) if x["name"] == ".git_write.lock")
    assert g["verdict"] == "持有中"
    assert g["owner"] == "q-503"
    assert g["needs_release"] is True
