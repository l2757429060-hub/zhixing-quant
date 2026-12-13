"""ops/queue.py `due --key` 单测：按 key 精确判定，不靠中文描述子串匹配。

背景：scripts/night_train.ps1 -IfDue 要用它决定今晚开不开训练。如果判定靠描述文字
子串（"modeltrain" 出现在描述里），描述改一个字门控就会静默失效——要么白跑一整晚，
要么该训不训。这里把 14 天间隔边界钉死。
"""
from __future__ import annotations

import json
from datetime import date, datetime

import pytest

from ops import queue


class _FakeDate(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 7)  # 周一


class _FakeDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 7, 8, 30)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "MODELTRAIN_PAUSE", tmp_path / ".modeltrain_paused")
    monkeypatch.setattr(queue, "date", _FakeDate)
    monkeypatch.setattr(queue, "datetime", _FakeDatetime)

    def write(meta: dict) -> None:
        p.write_text(
            json.dumps({"version": 1, "seq": 0, "items": [], "meta": meta}, ensure_ascii=False),
            encoding="utf-8",
        )

    return write


@pytest.fixture()
def pause(tmp_path):
    """暂停哨兵：文件在 = modeltrain 线被人工停了。"""
    return tmp_path / ".modeltrain_paused"


def _args(key):
    return queue.argparse.Namespace(key=key)


def test_modeltrain_due_when_never_run(store):
    store({})
    assert queue.cmd_due(_args("modeltrain")) == 0


def test_modeltrain_not_due_within_14_days(store):
    store({"modeltrain": "2026-12-01"})
    assert queue.cmd_due(_args("modeltrain")) == 1


def test_modeltrain_due_on_day_14(store):
    store({"modeltrain": "2026-11-23"})  # 恰好 14 天
    assert queue.cmd_due(_args("modeltrain")) == 0


def test_unknown_key_is_not_due(store):
    store({})
    assert queue.cmd_due(_args("no-such-duty")) == 1


def test_pause_flag_suppresses_modeltrain(store, pause):
    """用户停了蒸馏/训练线：哨兵在，就不许 due 再报「该训了」。"""
    store({})  # 从没跑过，按间隔本该 due
    pause.write_text("2026-12-07 用户停线\n", encoding="utf-8")
    assert queue.cmd_due(_args("modeltrain")) == 1


def test_pause_flag_suppresses_plain_due(store, pause, capsys):
    store({})
    pause.write_text("停\n", encoding="utf-8")
    assert queue.cmd_due(queue.argparse.Namespace(key=None)) == 0
    out = capsys.readouterr().out
    assert "modeltrain" not in out
    assert "weekly" in out


def test_pause_flag_removed_resumes_due(store, pause):
    store({})
    pause.write_text("停\n", encoding="utf-8")
    assert queue.cmd_due(_args("modeltrain")) == 1
    pause.unlink()
    assert queue.cmd_due(_args("modeltrain")) == 0


def test_plain_due_still_lists_all(store, capsys):
    store({})
    assert queue.cmd_due(queue.argparse.Namespace(key=None)) == 0
    out = capsys.readouterr().out
    assert "modeltrain" in out
    assert "weekly" in out  # 周一 + 未 stamp
