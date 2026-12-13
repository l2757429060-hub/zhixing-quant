"""协作认领协议 v2 单测（2026-12-07 事故复盘）。

守五条对外契约（与 `ops/queue.py` 冻结口径一一对应，别线看板/冒烟脚本按此消费）：

1. claim 不存在的 id → rc=4 NOT_FOUND，**没有任何回落动作、队列无写入**；
2. claim 被他人持有 → rc=5 TAKEN_BY:<holder>，带持有者名；
3. 只有显式 `--fallback` 才允许回落：打印 `FALLBACK_CLAIMED: <id>`，journal 留 fallback 行；
4. `next --by/--actor` 正常接收；`next --dry-run` 前后队列 mtime/内容不变；
5. 探针产物只落 `data/probe/`，绝不写 `data/logs/`（probe_write/probe_edit 事故）。

测试不碰真实 `ops/queue.json`：队列/锁/槽位/黑板/日志全部走临时物。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from ops import queue


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    slots = tmp_path / "slots.json"
    slots.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "SLOTS", slots)
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "board_leave", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "board_conflicts", lambda *a, **k: [])
    monkeypatch.setattr(queue, "PROBE_DIR", tmp_path / "probe")
    calls: list[tuple] = []
    monkeypatch.setattr(
        queue, "jlog",
        lambda action, detail, target="", by="": calls.append((action, detail, target, by)),
    )

    def write(items):
        p.write_text(
            json.dumps({"version": 1, "seq": len(items), "items": items, "meta": {}},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        return p

    write.calls = calls
    return write


def _item(iid: str, *, status: str = "pending", files=None, claimed_by=None) -> dict:
    return {
        "id": iid,
        "title": f"标题{iid}",
        "priority": 2,
        "files": files if files is not None else ["x.txt"],
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-07T00:00:00",
        "claimed_by": claimed_by,
        "claimed_at": datetime.now().isoformat(timespec="seconds") if status == "in_progress" else None,
        "note": "",
    }


def _claim(iid: str, *, by: str = "", actor: str = "", files: str = "",
           fallback: bool = False, dry_run: bool = False, force: bool = False,
           pid: str = ""):
    return queue.argparse.Namespace(
        id=iid, by=by, actor=actor, files=files, force=force,
        no_check_board=False, fallback=fallback, dry_run=dry_run, pid=pid,
    )


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


# ── ① claim 不存在 id：rc=4，无回落、无队列写入 ──────────────────────────────

def test_claim_missing_id_no_fallback_no_write(store, capsys):
    p = store([_item("q-465")])
    before = _read(p)
    rc = queue.cmd_claim(_claim("q-selftest2", by="smoke"))
    out = capsys.readouterr().out

    assert rc == 4
    assert "NOT_FOUND q-selftest2" in out
    after = _read(p)
    # 没有偷偷拿走别的活：在跑集合不变，q-465 仍是 pending
    assert [i["id"] for i in after["items"] if i["status"] == "in_progress"] == []
    assert after["items"] == before["items"]

    refused = [c for c in store.calls if c[0] == "claim_refused"]
    assert len(refused) == 1
    action, detail, target, by = refused[0]
    assert target == "q-selftest2" and by == "smoke"
    assert "EVT=claim_fail" in detail and "rc=4" in detail and "NOT_FOUND" in detail
    # 绝无 fallback 留痕
    assert not any(c[0] == "fallback" for c in store.calls)


# ── ② 被他人持有：rc=5，带 holder 名 ─────────────────────────────────────────

def test_claim_taken_by_other_holder(store, capsys):
    p = store([_item("q-179", status="in_progress", claimed_by="tick:q-179")])
    rc = queue.cmd_claim(_claim("q-179", by="tick:q-999"))
    out = capsys.readouterr().out

    assert rc == 5
    assert "TAKEN_BY:tick:q-179" in out
    after = _read(p)["items"][0]
    assert after["status"] == "in_progress" and after["claimed_by"] == "tick:q-179"

    refused = [c for c in store.calls if c[0] == "claim_refused"]
    assert len(refused) == 1
    assert refused[0][3] == "tick:q-999"
    assert "rc=5" in refused[0][1] and "already_in_progress" in refused[0][1]


# ── ③ 显式 --fallback：打印 FALLBACK_CLAIMED，journal 留 fallback 行 ──────────

def test_claim_fallback_claims_another_and_journals(store, capsys):
    p = store([_item("q-465", files=["y.py"])])
    rc = queue.cmd_claim(_claim("q-selftest2", by="smoke", fallback=True))
    out = capsys.readouterr().out

    assert rc == 0
    assert "FALLBACK_CLAIMED: q-465" in out
    after = _read(p)["items"][0]
    assert after["status"] == "in_progress" and after["claimed_by"] == "smoke"

    fb = [c for c in store.calls if c[0] == "fallback"]
    assert len(fb) == 1
    _, detail, target, by = fb[0]
    assert target == "q-465" and by == "smoke"
    assert "EVT=fallback" in detail and "primary=q-selftest2" in detail and "rc=4" in detail


def test_claim_without_fallback_does_not_take_other(store):
    """与 ① 互证：不加 --fallback 时，失败路径一条别的活都不许碰。"""
    p = store([_item("q-465")])
    rc = queue.cmd_claim(_claim("q-selftest2", by="smoke", fallback=False))
    assert rc == 4
    assert _read(p)["items"][0]["status"] == "pending"


# ── ④ next --by/--actor；next --dry-run 队列不变 ─────────────────────────────

def test_actor_resolution_by_wins_over_actor():
    ns = queue.argparse.Namespace(by="a", actor="b")
    assert queue._actor(ns) == "a"          # 同时给以 --by 为准
    ns2 = queue.argparse.Namespace(by="", actor="b")
    assert queue._actor(ns2) == "b"        # --actor 别名兜底


def test_next_dry_run_echoes_actor(store, capsys):
    store([_item("q-465")])
    rc = queue.cmd_next(queue.argparse.Namespace(by="", actor="smoke-alt", dry_run=True))
    out = capsys.readouterr().out
    assert rc == 0 and "q-465" in out and "by=smoke-alt" in out


def test_next_dry_run_does_not_mutate_queue(store):
    p = store([_item("q-465")])
    before_bytes = p.read_bytes()
    before_mtime = p.stat().st_mtime_ns
    rc = queue.cmd_next(queue.argparse.Namespace(by="smoke", actor="", dry_run=True))
    after_bytes = p.read_bytes()
    after_mtime = p.stat().st_mtime_ns
    assert rc == 0
    assert before_bytes == after_bytes, "dry-run 不许写队列内容"
    assert before_mtime == after_mtime, "dry-run 不许改队列 mtime"


def test_claim_dry_run_echoes_without_write(store, capsys):
    store([_item("q-465")])
    rc = queue.cmd_claim(_claim("q-465", by="smoke", dry_run=True))
    out = capsys.readouterr().out
    assert rc == 0
    assert "WOULD_CLAIM q-465" in out
    # 探针不落任何认领
    assert not any(c[0] == "claim" for c in store.calls)


# ── ⑥ 身份闸：已结束任务身份不许认领新活（q-631/q-632 事故）──────────────────

def test_claim_rejects_finished_identity_rc8(store, capsys):
    """q-624 已 done，派生进程拿 `--by q-624` 领 q-465 → rc=8 NOT_OWNER，台账无变化。"""
    p = store([
        _item("q-624", status="done", claimed_by=None),
        _item("q-465", files=["new.txt"]),
    ])
    rc = queue.cmd_claim(_claim("q-465", by="q-624"))
    out = capsys.readouterr().out

    assert rc == 8
    assert "NOT_OWNER:" in out and "status=done" in out
    after = _read(p)["items"]
    # 没有偷活：在跑集合为空，候选仍是 pending，归属/租约字段未被写
    assert [i["id"] for i in after if i["status"] == "in_progress"] == []
    mine = next(i for i in after if i["id"] == "q-465")
    assert mine["status"] == "pending"
    assert not mine.get("claimed_by") and not mine.get("claimed_at") and not mine.get("holder_pid")

    refused = [c for c in store.calls if c[0] == "claim_refused"]
    assert len(refused) == 1
    _, detail, target, by = refused[0]
    assert target == "q-465" and by == "q-624"
    assert "EVT=claim_fail" in detail and "rc=8" in detail and "not_owner" in detail


def test_claim_allows_live_in_progress_identity(store, capsys):
    """in_progress 身份（链到在跑执行者）认领新活 → 放行 rc=0。"""
    p = store([
        _item("q-600", status="in_progress", claimed_by="tick:q-600", files=["keep.txt"]),
        _item("q-465", files=["new.txt"]),
    ])
    rc = queue.cmd_claim(_claim("q-465", by="q-600"))
    assert rc == 0
    after = _read(p)["items"]
    mine = next(i for i in after if i["id"] == "q-465")
    assert mine["status"] == "in_progress" and mine["claimed_by"] == "q-600"


def test_claim_whitelist_tick_and_system_actor(store):
    """白名单：`tick:<号>` 派工器 tick、operator/guard 等系统身份直接放行。"""
    p = store([_item("q-465", files=["a.txt"]), _item("q-466", files=["b.txt"])])
    assert queue.cmd_claim(_claim("q-465", by="tick:q-700")) == 0
    assert queue.cmd_claim(_claim("q-466", by="operator")) == 0
    after = {i["id"]: i for i in _read(p)["items"]}
    assert after["q-465"]["status"] == "in_progress"
    assert after["q-466"]["status"] == "in_progress"


def test_claim_binds_explicit_pid_and_null_default(store):
    """传 --pid 落 claimed_pid；不传记 null，不允许凭空编造。"""
    p = store([_item("q-465", files=["a.txt"]), _item("q-466", files=["b.txt"])])
    queue.cmd_claim(_claim("q-465", by="operator", pid="12345"))
    queue.cmd_claim(_claim("q-466", by="operator"))
    items = {i["id"]: i for i in _read(p)["items"]}
    assert items["q-465"]["claimed_pid"] == 12345
    assert items["q-466"]["claimed_pid"] is None


# ── ⑤ 探针产物只落 data/probe/，不污染 data/logs/ ───────────────────────────

def test_probe_write_lands_in_probe_not_logs(store, tmp_path):
    logs_dir = tmp_path / "data" / "logs"
    logs_dir.mkdir(parents=True)
    probe = queue.write_probe("probe_write.txt", "probe body")

    assert probe.parent.name == "probe"
    assert probe.read_text(encoding="utf-8") == "probe body"
    # logs 目录下不许出现任何 probe_* 产物
    assert not list(logs_dir.glob("probe_*"))
    assert not list(logs_dir.glob("*.txt"))
