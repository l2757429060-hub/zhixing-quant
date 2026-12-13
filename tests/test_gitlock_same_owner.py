"""tests/test_gitlock_same_owner.py — q-825 同号锁「持有者已死即回收」的单测

背景：q-599 只对「同号双跑」报警不抢，于是 owner 相同且持锁 pid 已死时，
下一句 acquire 只能陪它等满 STALE 600s（一轮 tick 40 分钟，600s 是 25% 预算）。
本组用例锁住新口径：
1. 同号 + pid **确定**已死 → acquire 首次碰撞即回收，打印 RECLAIMED(same_owner_pid_gone)，journal 可查；
2. 同号 + pid 仍活 → 行为不变（WARN 同号双跑，照旧等到 --wait 超时返回 False）；
3. 探活返回 None（未知/非 Windows）→ 不抢（与 pid_missing 只报不抢同口径）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("gitlock_under_test", ROOT / "ops" / "gitlock.py")
gl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gl)


def _write_lock(path: Path, pid: int, *, at: str, owner: str) -> None:
    # 旧格式 `<pid> <iso> [owner]`：parse 时 epoch 列解析失败会回落，at/owner 正好对上
    path.write_text(f"{pid} {at} {owner}", encoding="utf-8")


def _journal_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_same_owner_dead_pid_reclaims_immediately(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "git_write.lock"
    journal = tmp_path / "journal.jsonl"
    monkeypatch.setattr(gl, "LOCK", lock)
    monkeypatch.setattr(gl, "_pid_probe", lambda pid: (False, None))   # 确定不在进程表
    monkeypatch.setenv(gl.JOURNAL_ENV, str(journal))
    _write_lock(lock, 424242, at="2026-12-08T05:00:00", owner="q-825")

    assert gl.acquire(wait=5, by="q-825") is True                    # 不该等满 5s
    out = capsys.readouterr().out
    assert "RECLAIMED(same_owner_pid_gone)" in out
    assert "同号双跑" not in out                                     # 回收优先于告警，别误导
    assert lock.exists()                                            # 新锁已重新写入

    j = _journal_text(journal)
    assert "gitlock_reclaim" in j and "same_owner_pid_gone" in j
    assert "tick:q-825" in j                                        # 归属必须可查


def test_same_owner_alive_pid_still_waits(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "git_write.lock"
    journal = tmp_path / "journal.jsonl"
    monkeypatch.setattr(gl, "LOCK", lock)
    monkeypatch.setattr(gl, "_pid_probe", lambda pid: (True, 12345.0))  # 持有者还活着
    monkeypatch.setenv(gl.JOURNAL_ENV, str(journal))
    _write_lock(lock, 424243, at=gl.now_iso(), owner="q-825")

    assert gl.acquire(wait=0, by="q-825") is False                   # 照旧超时返回
    out = capsys.readouterr().out
    assert "WARN 同号双跑" in out and "TIMEOUT" in out
    assert "RECLAIMED(same_owner_pid_gone)" not in out
    assert lock.exists()                                             # 活锁一根毫毛都不动
    assert "gitlock_reclaim" not in _journal_text(journal)


def test_same_owner_unknown_probe_does_not_reclaim(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "git_write.lock"
    monkeypatch.setattr(gl, "LOCK", lock)
    monkeypatch.setattr(gl, "_pid_probe", lambda pid: (None, None))   # 探测不可用 = 没有死亡证据
    monkeypatch.setenv(gl.JOURNAL_ENV, "off")
    _write_lock(lock, 424244, at=gl.now_iso(), owner="q-825")

    assert gl.acquire(wait=0, by="q-825") is False
    out = capsys.readouterr().out
    assert "RECLAIMED(same_owner_pid_gone)" not in out
    assert lock.exists()


def test_same_owner_dead_predicate():
    rec = {"pid": 123, "at": gl.now_iso(), "owner": "q-825"}

    gone = gl._same_owner_dead(rec, "q-825")
    assert gone and gone["pid"] == 123

    # 不是同号 → 不认；同号但 owner 空 → 不认
    assert gl._same_owner_dead({**rec, "owner": "q-826"}, "q-825") is None
    assert gl._same_owner_dead({**rec, "owner": ""}, "q-825") is None

    # 同号 + 活/未知 → 都不给回收证据（只认 False）
    orig = gl._pid_probe
    try:
        gl._pid_probe = lambda pid: (True, 1.0)
        assert gl._same_owner_dead(rec, "q-825") is None
        gl._pid_probe = lambda pid: (None, None)
        assert gl._same_owner_dead(rec, "q-825") is None
        gl._pid_probe = lambda pid: (False, None)
        assert gl._same_owner_dead(rec, "q-825")["pid"] == 123
    finally:
        gl._pid_probe = orig
