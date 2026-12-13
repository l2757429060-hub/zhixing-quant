"""`queue.py claim` 也要过执行时点闸门（2026-12-07 / q-241）。

q-208 只给 `pick()` 与 `cmd_next` 装了 `not_yet`，`cmd_claim` 没装。于是派工器
在 defer 之前读好 id 的那一路，仍能拿着号把已延后的任务认领走：

- 06:36:59 派工器起 q-019 路（当时无 defer）；
- 06:37:16 m-main 把 q-019/q-099 延到 07:55，因为 06:34:46 起了一个真在跑的
  蒸馏窗口会话（distill_window.ps1 -Until 07:50 → llama-server + distill_batch）；
- 06:38:22 q-099 照样被 `tick:q-099` 认领，直接去抢 GPU——排期只防"机器发号"，
  不防"人拿着号来"。

本文件守五件事：
1. `defer_until` 未到点 → claim 返回 6（NOT_YET），状态仍是 pending、不写 claimed_by；
2. `not_before` 未到点 → 同上；
3. 两个字段都到点/缺省 → 照旧 CLAIMED（老任务不会被卡住）；
4. `--force` 是显式例外：能认领成功，invariant 只有「状态变了、留痕带 force」；
5. 同一租约对 in_progress 的幂等重复 claim 不受闸门影响（仍是 ALREADY 0）。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta

from ops import queue


def _store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "board_leave", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "resolve_holder_pid", lambda *a, **k: None)
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: None)

    def write(items):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    return write


def _item(iid: str, *, not_before=None, defer_until=None, status: str = "pending",
          claimed_by=None, claimed_at=None) -> dict:
    item = {
        "id": iid,
        "title": f"标题{iid}",
        "priority": 2,
        "files": [f"x/{iid}.py"],
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-07T00:00:00",
        "claimed_by": claimed_by,
        "claimed_at": claimed_at,
        "note": "",
    }
    if not_before:
        item["not_before"] = not_before
    if defer_until:
        item["defer_until"] = defer_until
    return item


def _args(iid: str, by: str = "tick:q-241", force: bool = False) -> argparse.Namespace:
    return argparse.Namespace(id=iid, by=by, files="", force=force)


def _reload():
    return json.loads(queue.STORE.read_text(encoding="utf-8"))


def test_claim_refuses_future_defer(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-099", defer_until="2999-12-31T07:55:00")])
    rc = queue.cmd_claim(_args("q-099"))
    out = capsys.readouterr().out
    assert rc == 6
    assert "NOT_CLAIMABLE:not_yet" in out and "defer_until=2999-12-31T07:55:00" in out
    item = _reload()["items"][0]
    assert item["status"] == "pending" and item["claimed_by"] is None


def test_claim_refuses_future_not_before(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-196", not_before="2999-12-31T22:20:00")])
    rc = queue.cmd_claim(_args("q-196"))
    assert rc == 6
    assert "not_before=2999-12-31T22:20:00" in capsys.readouterr().out
    assert _reload()["items"][0]["status"] == "pending"


def test_claim_goes_through_when_schedule_passed(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-past", defer_until="2000-01-01T00:00:00")])
    assert queue.cmd_claim(_args("q-past")) == 0
    item = _reload()["items"][0]
    assert item["status"] == "in_progress" and item["claimed_by"] == "tick:q-241"


def test_claim_with_no_schedule_is_unblocked(tmp_path, monkeypatch):
    """缺字段视为可发——不能因为加了闸把老条目全卡死。"""
    store = _store(tmp_path, monkeypatch)
    store([_item("q-plain")])
    assert queue.cmd_claim(_args("q-plain")) == 0


def test_claim_force_overrides_defer(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch)
    store([_item("q-019", defer_until="2999-12-31T07:55:00")])
    rc = queue.cmd_claim(_args("q-019", force=True))
    assert rc == 0
    assert "CLAIMED q-019" in capsys.readouterr().out
    assert _reload()["items"][0]["status"] == "in_progress"


def test_claim_force_is_journaled(tmp_path, monkeypatch):
    """--force 必须留痕：事后要能查到是谁以什么理由提前干的。"""
    store = _store(tmp_path, monkeypatch)
    store([_item("q-019", defer_until="2999-12-31T07:55:00")])
    calls: list[tuple] = []
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: calls.append((a, k)))
    assert queue.cmd_claim(_args("q-019", force=True)) == 0
    assert calls and "--force" in str(calls[0][0])


def test_same_lease_reclaim_ignores_gate(tmp_path, monkeypatch):
    """in_progress + 同租约的幂等 claim 不能被 defer 闸门改成 NOT_YET。

    claimed_at 必须相对「现在」取：写死 06:40:52 时，跑到 08:40 之后这条无 holder_pid
    的租约会被 120 分钟硬线回收成 pending，幂等 claim 就变成 NOT_YET（时间炸弹单测，
    2026-12-07 09:1x 实测必红）。
    """
    store = _store(tmp_path, monkeypatch)
    claimed_at = (datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds")
    store([_item("q-241", status="in_progress", claimed_by="tick:q-241",
                 claimed_at=claimed_at, defer_until="2999-12-31T07:55:00")])
    rc = queue.cmd_claim(_args("q-241"))
    assert rc == 0
    item = _reload()["items"][0]
    assert item["claimed_at"] == claimed_at  # 租约未被重写
