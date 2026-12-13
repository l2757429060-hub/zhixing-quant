"""q-709：在跑租约的归属校验（release / relinquish 不许跨路静默代交）。

事故（2026-12-08 01:35 实测，reports/collab_orchestrate_round004_handoff.md §7）：
派工器在旧 tick 还没退出时又为 q-709 唤起一条新 tick；新 tick 01:35:11 认领成功，
旧 tick 01:35:45 收工 `release --id q-709 --by q-709` ——当时 `_yield_lease` 只检查
`status == in_progress`，不看是谁持有的，于是一条「别人的 release」把新 tick 34 秒前
的租约静默清成 pending，新路只能从头再 claim 一次，账面（collab status）与真实执行者脱节。

本文件守四件事：
1. `claimed_by` 与调用者**归一化后不一致**（tick:q-709 / q-709 视为同一路）→ REFUSE rc=8，
   条目原样不动（状态、claimed_by、holder_pid、claimed_at 都不许改）；
2. 归一化后一致（含 `tick:` 前缀差异）→ 正常归还 rc=0；
3. 非持有者确要代交必须 `--force`，且 journal 落一条 warn（谁替谁交的）；
4. 没有 `claimed_by` 的旧在跑记录、以及不带 `--by` 的调用，不回退成「静默成功」。

测试不碰真实 ops/queue.json：store / 锁 / 时钟 / 日志 / 黑板 / 派工器唤醒全部换临时物。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import queue


class _Clock(datetime):
    NOW = datetime(2026, 12, 8, 1, 40)

    @classmethod
    def now(cls, tz=None):
        return cls.NOW


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "datetime", _Clock)
    events: list[tuple] = []
    monkeypatch.setattr(
        queue, "jlog",
        lambda action, detail, target="", by="": events.append(("jlog", action, detail, target, by)),
    )
    monkeypatch.setattr(
        queue, "evt_log",
        lambda evt, by, task, rc, reason="", action="", detail="":
            events.append(("evt", evt, by, task, rc, detail)),
    )
    monkeypatch.setattr(queue, "board_leave", lambda *a, **k: None)
    monkeypatch.setattr(queue, "wake_dispatcher", lambda *a, **k: None)

    def write(items):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    write.events = events
    return write


def _item(iid: str = "q-709", *, status: str = "in_progress",
          claimed_by: str | None = "tick:q-709", holder_pid: int | None = 8868) -> dict:
    return {
        "id": iid,
        "title": "统筹车道接力",
        "priority": 0,
        "files": ["ops/queue.py"],
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-08T01:00:00",
        "claimed_by": claimed_by,
        "claimed_at": (_Clock.NOW - timedelta(seconds=34)).isoformat(timespec="seconds"),
        "holder_pid": holder_pid,
        "note": "",
    }


def _ns(iid: str = "q-709", *, by: str = "", actor: str = "", reason: str = "",
        force: bool = False):
    return queue.argparse.Namespace(
        id=iid, by=by, actor=actor, reason=reason, note="", force=force,
    )


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))["items"][0]


# ── 1. 跨路代交：拒绝，且条目一个字节都不动 ──────────────────────────────

def test_release_by_other_actor_refused(store, capsys):
    p = store([_item()])
    before = p.read_text(encoding="utf-8")
    assert queue.cmd_release(_ns(by="tick:q-712")) == queue.RC_NOT_OWNER
    assert p.read_text(encoding="utf-8") == before, "拒绝必须是只读的：不能先写再拒"
    item = _read(p)
    assert item["status"] == "in_progress"
    assert item["claimed_by"] == "tick:q-709" and item["holder_pid"] == 8868
    out = capsys.readouterr().out
    assert "REFUSE" in out and "tick:q-709" in out
    assert store.events == [], "被拒的 release 不该留下成功事件"


def test_relinquish_uses_same_guard(store):
    store([_item()])
    assert queue.cmd_relinquish(_ns(by="q-712")) == queue.RC_NOT_OWNER
    assert _read(store([_item()]))["status"] == "in_progress"


# ── 2. 持有者自己交还：tick: 前缀算同一个人 ──────────────────────────────

def test_release_by_holder_alias_accepted(store):
    p = store([_item()])
    assert queue.cmd_release(_ns(by="q-709", reason="本轮未 done")) == queue.RC_OK
    item = _read(p)
    assert item["status"] == "pending"
    assert item["claimed_by"] is None and item["holder_pid"] is None
    assert "持有人 tick:q-709" in item["note"] and "holder_pid=8868" in item["note"]
    evt = [e for e in store.events if e[0] == "evt"][0]
    assert evt[1] == "release" and "原 claimed_by=tick:q-709" in evt[5]
    assert "FORCED" not in evt[5]


# ── 3. 代交必须 --force，并留 warn ──────────────────────────────────────

def test_release_force_by_other_actor_leaves_warning(store):
    p = store([_item()])
    assert queue.cmd_release(_ns(by="tick:q-712", force=True, reason="人工清理")) == queue.RC_OK
    assert _read(p)["status"] == "pending"
    warns = [e for e in store.events if e[0] == "jlog" and e[1] == "warn"]
    assert warns and "代交" in warns[0][2] and "tick:q-709" in warns[0][2]
    evt = [e for e in store.events if e[0] == "evt"][0]
    assert "FORCED 代交" in evt[5]


# ── 4. 空署名与旧记录：不许静默成功、也不许误伤 ─────────────────────────

def test_release_without_by_refused_on_running(store):
    store([_item()])
    assert queue.cmd_release(_ns(by="")) == queue.RC_NOT_OWNER


def test_release_legacy_in_progress_without_claimed_by_still_works(store):
    """旧记录（claimed_by 为空）没有归属可比，按原口径放行，免得卡死队列。"""
    p = store([_item(claimed_by=None, holder_pid=None)])
    assert queue.cmd_release(_ns(by="tick:q-712")) == queue.RC_OK
    assert _read(p)["status"] == "pending"


def test_actor_key_normalization():
    assert queue._actor_key("tick:q-709") == queue._actor_key("q-709") == "q-709"
    assert queue._actor_key("TICK-Q-709") == "q-709"
    assert queue._actor_key("tick:q-712") != queue._actor_key("q-709")
