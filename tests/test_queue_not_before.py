"""`queue.py next` 不该发放「执行时点还没到」的任务（2026-12-07 / q-208）。

背景：q-196 的验收写着「22:20 前跑前瞻预检」，但排期只活在文字里——队列条目上没有
机器可读的 `not_before`，`pick()` 也只看 `defer_until`，于是 02:45 的一路 tick 把它
当普通待办发了出去，提前 19 小时跑预检（因子池还没刷新，跑了也只能 FAIL）。

本文件守五件事：
1. `not_before` 未到点 → `pick` 跳过；
2. `defer_until` 未到点 → 仍然跳过（旧语义不能因为这个改动漏掉）；
3. 两个字段都缺 → 视为可发（老任务不会被这次改动卡住）；
4. 只写日期（``2026-12-08``）按当天 00:00 起算，不当成「比任何时刻都小」；
5. 挡在前面的任务不能让队列卡死：P1 未到点时 `next` 要落到后面的 P2。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import queue

# 日期炸弹（q-794）：原 fixture 写死 2026-12-07T22:20 当「未来的排期」，过了 22:20 就变成
# 「已经到点」，not_yet 返回 None，单测从测闸门退化成测运行日期。时点一律相对基准造，
# 基准可注入（假日期探针）。
HORIZONS = ("2026-12-07T12:40:00", "2026-12-08T12:40:00", "2027-01-01T12:40:00")


def _rel(base: str, **kw) -> str:
    return (datetime.fromisoformat(base) + timedelta(**kw)).isoformat(timespec="seconds")


def _store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "board_leave", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: None)

    def write(items):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    return write


def _item(iid: str, *, priority: int = 5, not_before=None, defer_until=None,
          status: str = "pending") -> dict:
    item = {
        "id": iid,
        "title": f"标题{iid}",
        "priority": priority,
        "files": [f"x/{iid}.py"],
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-07T00:00:00",
        "claimed_by": None,
        "claimed_at": None,
        "note": "",
    }
    if not_before:
        item["not_before"] = not_before
    if defer_until:
        item["defer_until"] = defer_until
    return item


def test_pick_skips_future_not_before(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-196", not_before="2999-12-31T22:20:00")])
    data = queue.load()
    assert queue.pick(data) is None


def test_pick_releases_once_not_before_is_past(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-196", not_before="2000-01-01T00:00:00")])
    data = queue.load()
    assert queue.pick(data)["id"] == "q-196"


def test_pick_skips_future_defer_until(tmp_path, monkeypatch):
    """旧字段不能因为加了 not_before 就失效。"""
    store = _store(tmp_path, monkeypatch)
    store([_item("q-203", defer_until="2999-12-31T22:20:00")])
    data = queue.load()
    assert queue.pick(data) is None


def test_missing_both_fields_means_available(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-001")])
    data = queue.load()
    assert queue.pick(data)["id"] == "q-001"


def test_date_only_not_before_reads_as_midnight(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-196", not_before="2999-12-08")])
    data = queue.load()
    assert queue.not_yet(data["items"][0]) == "not_before"
    # 今天以前的日期要放行
    store([_item("q-196", not_before="2000-12-08")])
    assert queue.not_yet(queue.load()["items"][0]) is None


def test_next_falls_through_to_the_next_task(tmp_path, monkeypatch, capsys):
    """P1 还在等排期时，next 不能返回 EMPTY 把后面的活一起堵死。"""
    store = _store(tmp_path, monkeypatch)
    store([_item("q-196", priority=1, not_before="2999-12-31T22:20:00"),
           _item("q-208", priority=2)])
    rc = queue.cmd_next(queue.argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == 0 and "q-208" in out and "q-196" not in out.splitlines()[0]


def test_next_reports_what_is_waiting(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-196", not_before="2999-12-31T22:20:00")])
    rc = queue.cmd_next(queue.argparse.Namespace())
    cap = capsys.readouterr()
    assert rc == 0
    assert cap.out.strip() == "EMPTY"              # 第一行契约不变（stdout 只有 EMPTY）
    assert "未到点 1 条" in cap.err and "q-196" in cap.err   # 提示走 stderr，不污染契约


def test_add_persists_not_before(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch)
    store([])
    # 排期取「此刻 +12h」而不是写死 2026-12-07T22:20——写死的时点过点后 not_yet 返回 None，
    # 这条就从「入口必须把 not_before 落进机器可读字段且闸门认它」退化成只验字符串搬运。
    nb = _rel(queue.now(), hours=12)
    ns = queue.argparse.Namespace(title="今晚才跑", priority=5, files="", accept=["x"],
                                  not_before=nb)
    queue.cmd_add(ns)
    capsys.readouterr()
    item = queue.load()["items"][0]
    assert item["not_before"] == nb
    assert queue.not_yet(item) == "not_before"


@pytest.mark.parametrize("horizon", HORIZONS)
def test_date_bomb_probe_not_yet_holds_on_fake_clock(tmp_path, monkeypatch, horizon):
    """假日期探针：锚定 horizon，未来排期挡、已过点放行的判据在任何日期都不变。

    ``at`` 显式喂进去（not_yet 支持 at），所以这条永不依赖运行当天——它守的是
    「闸门按传入基准比大小，而不是按真实时钟」。
    """
    store = _store(tmp_path, monkeypatch)
    store([_item("q-future", not_before=_rel(horizon, hours=10)),
           _item("q-past", not_before=_rel(horizon, hours=-10)),
           _item("q-defer", defer_until=_rel(horizon, hours=10))])
    data = queue.load()
    by_id = {i["id"]: i for i in data["items"]}
    assert queue.not_yet(by_id["q-future"], at=horizon) == "not_before", horizon
    assert queue.not_yet(by_id["q-defer"], at=horizon) == "defer_until", horizon
    assert queue.not_yet(by_id["q-past"], at=horizon) is None, horizon
    assert len(data["items"]) == 3, "探针只读，不许把条目挪走"
