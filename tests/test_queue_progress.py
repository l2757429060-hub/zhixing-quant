"""ops/queue.py progress / defer_until 单测。

背景：q-019「真跑 2000 条蒸馏」是跨多个夜晚的累积作业，一个 tick 内做不完。
如果直接 claim 而不关闭，排他锁会占满 90 分钟，整个 tick 发不出别的任务；
如果不 claim，`next` 每个 tick 都把同一件事顶到最前面，后面的活永远排不上。
progress + defer_until 解决这两头：记进展、不占锁、到点前不发放。
"""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from ops import queue


class _FakeDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 6, 5, 30)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "datetime", _FakeDatetime)

    def write(items):
        p.write_text(
            json.dumps({"version": 1, "seq": len(items), "items": items, "meta": {}}, ensure_ascii=False),
            encoding="utf-8",
        )
        return p

    return write


def _item(iid: str, *, priority=2, status="pending", defer_until=None) -> dict:
    item = {
        "id": iid,
        "title": f"标题{iid}",
        "priority": priority,
        "files": [f"{iid}.txt"],
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-06T04:00:00",
        "claimed_by": None,
        "claimed_at": None,
        "note": "",
    }
    if defer_until:
        item["defer_until"] = defer_until
    return item


def test_pick_skips_deferred(store):
    store([_item("q-019", defer_until="2099-01-01T00:00"), _item("q-023", priority=3)])
    got = queue.pick(queue.load())
    assert got is not None and got["id"] == "q-023"


def test_pick_returns_none_when_all_deferred(store):
    store([_item("q-019", defer_until="2099-01-01T00:00")])
    assert queue.pick(queue.load()) is None


def test_pick_ignores_past_defer(store):
    store([_item("q-019", defer_until="2020-01-01T00:00")])
    got = queue.pick(queue.load())
    assert got is not None and got["id"] == "q-019"


def test_progress_records_without_closing(store):
    p = store([_item("q-019")])
    code = queue.cmd_progress(
        queue.argparse.Namespace(id="q-019", note="跑到 201/2000", defer_until="2026-12-07T04:00")
    )
    assert code == 0
    data = json.loads(p.read_text(encoding="utf-8"))
    item = data["items"][0]
    assert item["status"] == "pending"  # 没关
    assert item["defer_until"] == "2026-12-07T04:00"
    assert item["progress"][-1]["note"] == "跑到 201/2000"
    assert queue.pick(queue.load()) is None  # 到点前不发放


def test_progress_rejects_closed_item(store):
    store([_item("q-019", status="done")])
    code = queue.cmd_progress(queue.argparse.Namespace(id="q-019", note="x", defer_until=None))
    assert code == 5
