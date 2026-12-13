"""ops/queue.py 认领租约单测（q-165 / backlog b-0xx）。

背景：回收只看 `claimed_at` 超过 90 分钟，不看人还在不在。一个跑 100 分钟的
研究脚本，会在第 90 分钟被自己的下一条 `next` 判成超时：任务打回 pending、
`stale+1`、黑洞里的另一路可能立刻再认领一遍，同一批文件就有两个 owner。

本文件守五件事（与 accept 一一对应）：

1. `claim` 记 `holder_pid`（从派工器槽位表按 `--by tick:q-162` 取宿主 pid）与 `claimed_at`；
2. 90 分钟线上 holder_pid **活着** → 不回收，延到 120 分钟并记 `lease_renewed`；
3. holder_pid **已退出** → 90 分钟照旧回收；
4. 没有 holder_pid 的旧记录（以及无法探活的）→ 120 分钟硬线回收；
5. `reclaim --dry-run` 只列不写；`claim` 的文件冲突仍然 BUSY（并行放宽不能被绕过）；
6. q-333：holder_pid **已确认退出**不必等 90 分钟线——认领满 3 分钟后 pid 仍死就提前
   回收（q-019 蒸馏宿主 08:07 exit，条目却占槽到 90 分钟；文件跟着锁死谁都碰不了）。

测试不碰真实 `ops/queue.json`：store / 锁 / 槽位表 / 时钟 / pid 探活全部走临时物。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import queue

REAL_QUEUE = Path(queue.__file__).resolve().parent / "queue.json"


class _Clock(datetime):
    NOW = datetime(2026, 12, 7, 1, 0)

    @classmethod
    def now(cls, tz=None):
        return cls.NOW


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    slots = tmp_path / "slots.json"
    slots.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "SLOTS", slots)
    monkeypatch.setattr(queue, "datetime", _Clock)
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "board_conflicts", lambda *a, **k: [])
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: None)

    def write(items):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    write.slots = slots
    return write


def _iso(minutes_ago: int) -> str:
    return (_Clock.NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")


def _item(iid: str, *, status: str = "pending", minutes_ago: int = 0, files=None,
          holder_pid=None, claimed_by="q-001") -> dict:
    item = {
        "id": iid,
        "title": f"标题{iid}",
        "priority": 3,
        "files": ["x.txt"] if files is None else files,
        "accept": ["x"],
        "status": status,
        "created_at": _iso(600),
        "claimed_by": claimed_by if status == "in_progress" else None,
        "claimed_at": _iso(minutes_ago) if status == "in_progress" else None,
        "note": "",
    }
    if holder_pid is not None:
        item["holder_pid"] = holder_pid
    return item


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _ns(iid: str, *, by="tick:q-165", files="") -> "queue.argparse.Namespace":
    return queue.argparse.Namespace(id=iid, by=by, files=files)


def _reclaim(p: Path, **kw) -> list[str]:
    """按真实调用路径跑一次回收：load → reclaim_stale → save（函数本身不改盘）。"""
    data = queue.load()
    notes = queue.reclaim_stale(data, **kw)
    queue.save(data)
    assert p.exists()
    return notes


# ── 1. claim 记 holder_pid ─────────────────────────────────────────────────

def test_claim_records_holder_pid_from_dispatcher_slot(store, monkeypatch, capsys):
    store.slots.write_text(json.dumps([{"task": "q-165", "pid": 4242}]), encoding="utf-8")
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 4242)
    item = _item("q-165", files=["ops/queue.py"])
    p = store([item])

    assert queue.cmd_claim(_ns("q-165", by="tick:q-165")) == 0
    out = capsys.readouterr().out
    saved = {i["id"]: i for i in _read(p)["items"]}["q-165"]
    assert saved["status"] == "in_progress"
    assert saved["holder_pid"] == 4242
    assert saved["claimed_at"] == _Clock.NOW.isoformat(timespec="seconds")
    assert "holder_pid=4242" in out


def test_claim_without_slot_records_zero_and_still_works(store, capsys):
    """手工认领（没有派工器槽位）照常放行，holder_pid 记 0，走 120 分钟硬线。"""
    p = store([_item("q-165")])
    assert queue.cmd_claim(_ns("q-165", by="manual")) == 0
    saved = {i["id"]: i for i in _read(p)["items"]}["q-165"]
    assert saved["status"] == "in_progress"
    assert not saved.get("holder_pid")
    assert "holder_pid=0" in capsys.readouterr().out


def test_resolve_holder_pid_prefers_env_and_ignores_dead_slot(store, monkeypatch):
    store.slots.write_text(json.dumps([{"task": "q-999", "pid": 31337}]), encoding="utf-8")
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)
    monkeypatch.setenv("ASTOCK_HOLDER_PID", "777")
    assert queue.resolve_holder_pid("tick:q-999") == 777
    monkeypatch.delenv("ASTOCK_HOLDER_PID")
    assert queue.resolve_holder_pid("tick:q-999") == 0   # 槽位里的 pid 已死，不能当租约


# ── q-375：跨任务号认领（by=q-319，实际认领 q-332）也要探到宿主 ──────────────

def _slots(store, *rows):
    store.slots.write_text(json.dumps([{"task": t, "pid": p} for t, p in rows]), encoding="utf-8")


def test_cross_task_claim_records_by_task_slot_pid(store, monkeypatch, capsys):
    """槽位登记的是派出去的 q-319（pid 35104 还活着），它去认领 q-332：租约记 35104。"""
    _slots(store, ("q-319", 35104))
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 35104)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    p = store([_item("q-332")])

    assert queue.cmd_claim(_ns("q-332", by="tick:q-319")) == 0
    saved = {i["id"]: i for i in _read(p)["items"]}["q-332"]
    assert saved["holder_pid"] == 35104
    assert "holder_pid=35104" in capsys.readouterr().out


def test_cross_task_claim_falls_back_to_claimed_task_slot(store, monkeypatch):
    """槽位里没有 by 那条（例如已退出被回收），但有实际认领的 q-332 行：照样记 35104。"""
    _slots(store, ("q-332", 35104))
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 35104)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    assert queue.resolve_holder_pid("tick:q-319", "q-332") == 35104


def test_cross_task_claim_falls_back_to_own_env_task(store, monkeypatch):
    """本进程自己声明在干的那条（ASTOCK_TASK）也是候选：4712。"""
    _slots(store, ("q-350", 4712))
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 4712)
    monkeypatch.setenv("ASTOCK_TASK", "q-350")
    assert queue.resolve_holder_pid("tick:q-319", "q-332") == 4712


def test_dead_by_slot_does_not_shadow_live_own_slot(store, monkeypatch):
    """by 那条的 pid 已死，别急着返 0：后面还有活着的 q-332 宿主 35104。"""
    _slots(store, ("q-319", 9999), ("q-332", 35104))
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 35104)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    assert queue.resolve_holder_pid("tick:q-319", "q-332") == 35104


def test_no_slot_anywhere_still_records_zero(store, monkeypatch):
    """三条候选全落空 → 0，维持 120 分钟硬线，不提前误杀。"""
    _slots(store)
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    assert queue.resolve_holder_pid("tick:q-319", "q-332") == 0


def test_cross_task_dead_holder_reclaimed_at_20min(store, monkeypatch):
    """跨任务号记下的宿主死后，20 分钟就被提前回收（不必等 90/120 分钟线）。"""
    p = store([_item("q-332", status="in_progress", minutes_ago=20, holder_pid=35104)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    notes = _reclaim(p)
    saved = {i["id"]: i for i in _read(p)["items"]}["q-332"]
    assert saved["status"] == "pending"
    assert saved["holder_pid"] is None
    assert any("q-332" in n for n in notes)


# ── 2/3. 90 分钟线：活的不动，死的回收 ──────────────────────────────────────

def test_live_holder_is_renewed_not_reclaimed_at_95min(store, monkeypatch):
    p = store([_item("q-160", status="in_progress", minutes_ago=95, holder_pid=4242)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 4242)

    assert _reclaim(p) == []
    saved = {i["id"]: i for i in _read(p)["items"]}["q-160"]
    assert saved["status"] == "in_progress"
    assert saved["lease_renewed"] == 1
    assert saved["lease_renewed_at"] == _Clock.NOW.isoformat(timespec="seconds")


def test_dead_holder_is_reclaimed_at_95min(store, monkeypatch):
    p = store([_item("q-160", status="in_progress", minutes_ago=95, holder_pid=4242)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    assert _reclaim(p) == ["q-160"]
    saved = {i["id"]: i for i in _read(p)["items"]}["q-160"]
    assert saved["status"] == "pending"
    assert saved["stale"] == 1
    assert saved["claimed_by"] is None
    assert saved.get("holder_pid") is None
    assert "超时回收" in saved["note"] and "已退出" in saved["note"]


def test_next_does_not_kick_live_holder_and_picks_other_work(store, monkeypatch, capsys):
    """真实症状：下一条 next 会先跑回收——活着的长作业不能被它顶掉。"""
    p = store([_item("q-160", status="in_progress", minutes_ago=95, holder_pid=4242,
                     files=["research/a.py"]),
               _item("q-166", status="pending", files=["research/b.py"])])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 4242)

    assert queue.cmd_next(queue.argparse.Namespace()) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "q-166"
    items = {i["id"]: i for i in _read(p)["items"]}
    assert items["q-160"]["status"] == "in_progress"
    assert items["q-166"]["status"] == "pending"


# ── 4. 无 pid 旧记录 / 120 分钟硬线 ─────────────────────────────────────────

def test_legacy_record_without_pid_waits_until_120min(store, monkeypatch):
    p = store([_item("q-160", status="in_progress", minutes_ago=95)])
    assert _reclaim(p, alive=lambda pid: True) == []
    items = {i["id"]: i for i in _read(p)["items"]}
    assert items["q-160"]["status"] == "in_progress"

    p = store([_item("q-160", status="in_progress", minutes_ago=121)])
    assert _reclaim(p, alive=lambda pid: True) == ["q-160"]
    items = {i["id"]: i for i in _read(p)["items"]}
    assert items["q-160"]["status"] == "pending"
    assert "硬线" in items["q-160"]["note"]


def test_hard_line_reclaims_even_if_holder_still_alive(store, monkeypatch):
    """120 分钟是硬线：活着也回收，防一个僵尸认领永久占位。"""
    p = store([_item("q-160", status="in_progress", minutes_ago=125, holder_pid=4242)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    assert _reclaim(p) == ["q-160"]
    assert {i["id"]: i for i in _read(p)["items"]}["q-160"]["status"] == "pending"


# ── 5. reclaim --dry-run 只读；claim 冲突仍 BUSY ───────────────────────────

def test_reclaim_dry_run_prints_pid_age_alive_and_writes_nothing(store, monkeypatch, capsys):
    p = store([_item("q-160", status="in_progress", minutes_ago=95, holder_pid=4242),
               _item("q-161", status="in_progress", minutes_ago=70, holder_pid=5555)])
    before = p.read_bytes()
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 5555)

    args = queue.argparse.Namespace(dry_run=True, apply=False, by="")
    assert queue.cmd_reclaim(args) == 0
    out = capsys.readouterr().out
    assert "reclaim q-160" in out
    assert "holder_pid=4242" in out and "存活=False" in out
    assert "95.0" in out
    assert p.read_bytes() == before          # 体检不写盘


def test_reclaim_apply_reclaims_dead_but_renews_live(store, monkeypatch):
    p = store([_item("q-160", status="in_progress", minutes_ago=95, holder_pid=4242),
               _item("q-161", status="in_progress", minutes_ago=95, holder_pid=5555)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 5555)

    assert queue.cmd_reclaim(queue.argparse.Namespace(apply=True, dry_run=False, by="")) == 0
    items = {i["id"]: i for i in _read(p)["items"]}
    assert items["q-160"]["status"] == "pending"
    assert items["q-161"]["status"] == "in_progress"
    assert items["q-161"]["lease_renewed"] == 1


def test_claim_conflict_still_busy_with_live_lease(store, monkeypatch, capsys):
    store([_item("q-160", status="in_progress", minutes_ago=95, holder_pid=4242,
                 files=["ops/queue.py"]),
           _item("q-165", files=["ops/queue.py"])])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    assert queue.cmd_claim(_ns("q-165")) == 6
    out = capsys.readouterr().out
    assert "NOT_CLAIMABLE:file_conflict" in out and "BUSY q-160" in out


def test_real_queue_untouched(store):
    before = REAL_QUEUE.stat().st_mtime
    store([_item("q-165")])
    queue.cmd_claim(_ns("q-165"))
    assert REAL_QUEUE.stat().st_mtime == before


# ── 6. 同一 --by 的重复认领必须幂等，不许顶掉别人的租约（q-179） ────────────

def test_same_by_second_claim_is_already_and_keeps_lease(store, monkeypatch, capsys):
    store.slots.write_text(json.dumps([{"task": "q-179", "pid": 4242}]), encoding="utf-8")
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid == 4242)
    p = store([_item("q-179", files=["ops/queue.py"])])

    assert queue.cmd_claim(_ns("q-179", by="tick:q-179")) == 0
    first = {i["id"]: i for i in _read(p)["items"]}["q-179"]
    capsys.readouterr()

    _Clock.NOW = datetime(2026, 12, 7, 1, 40)          # 40 分钟后同一个 --by 再认领一次
    try:
        assert queue.cmd_claim(_ns("q-179", by="tick:q-179")) == 0
    finally:
        _Clock.NOW = datetime(2026, 12, 7, 1, 0)
    out = capsys.readouterr().out
    again = {i["id"]: i for i in _read(p)["items"]}["q-179"]

    assert "ALREADY q-179" in out and "未重写" in out
    assert again["status"] == "in_progress"
    assert again["claimed_at"] == first["claimed_at"]           # 计时起点没被重置
    assert again["holder_pid"] == first["holder_pid"] == 4242


def test_other_by_claim_on_same_task_still_busy(store, monkeypatch, capsys):
    store([_item("q-179", status="in_progress", minutes_ago=10, files=["ops/queue.py"])])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    assert queue.cmd_claim(_ns("q-179", by="tick:q-999")) == 5
    out = capsys.readouterr().out
    assert "TAKEN_BY:q-001" in out and "ALREADY" not in out


def test_concurrent_claims_only_one_wins(store, monkeypatch):
    """两路同时 claim 同一条：锁串行化之后只能有一路 CLAIMED，另一路拿不到租约。"""
    import threading

    p = store([_item("q-179", files=["ops/queue.py"])])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    results: list[int] = []

    def claim(by: str) -> None:
        results.append(queue.cmd_claim(_ns("q-179", by=by)))

    threads = [threading.Thread(target=claim, args=(f"tick:q-{i}",)) for i in (901, 902)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(results) == [0, 5]                    # 一路 CLAIMED、一路 TAKEN_BY
    saved = {i["id"]: i for i in _read(p)["items"]}["q-179"]
    assert saved["status"] == "in_progress"
    assert saved["claimed_by"] in ("tick:q-901", "tick:q-902")


# ── 7. q-333：holder_pid 已死不必等 90 分钟 ────────────────────────────────

def test_dead_holder_is_reclaimed_before_90min(store, monkeypatch):
    """真症状：q-019 蒸馏宿主 08:07 就 exit，条目却占着槽到 90 分钟线。"""
    p = store([_item("q-019", status="in_progress", minutes_ago=20, holder_pid=4242)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    assert _reclaim(p) == ["q-019"]
    saved = {i["id"]: i for i in _read(p)["items"]}["q-019"]
    assert saved["status"] == "pending"
    assert saved["stale"] == 1
    assert saved["claimed_by"] is None and saved.get("holder_pid") is None
    assert "提前回收" in saved["note"]
    assert "已退出" in saved["note"] and "4242" in saved["note"]


def test_dead_holder_inside_grace_window_is_held(store, monkeypatch):
    """刚认领就探到 pid 已死：先留观察窗，不给下一条 tick 抢同一批文件。"""
    p = store([_item("q-019", status="in_progress", minutes_ago=1, holder_pid=4242)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    assert _reclaim(p) == []
    saved = {i["id"]: i for i in _read(p)["items"]}["q-019"]
    assert saved["status"] == "in_progress"
    assert saved["claimed_at"] == _iso(1)


def test_dead_holder_frees_files_so_next_can_pick(store, monkeypatch, capsys):
    """接手的活要真能拿到：僵尸占槽被清掉后，next 才敢发同文件的下一条。"""
    p = store([_item("q-019", status="in_progress", minutes_ago=20, holder_pid=4242,
                     files=["research/distill.py"]),
               _item("q-334", status="pending", files=["research/distill.py"])])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    data = queue.load()
    assert queue.pick(data) is None          # 僵尸占着 research/distill.py，下一条发不出去
    assert queue.cmd_next(queue.argparse.Namespace()) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] in ("q-019", "q-334")   # 回收后同文件不再互斥
    items = {i["id"]: i for i in _read(p)["items"]}
    assert items["q-019"]["status"] == "pending"
    assert items["q-334"]["status"] == "pending"


def test_live_young_holder_is_not_renewed_on_every_stats(store, monkeypatch):
    """90 分钟线之前，活着的认领不该每次 stats 都刷一遍 lease_renewed。"""
    p = store([_item("q-160", status="in_progress", minutes_ago=10, holder_pid=4242)])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)

    assert _reclaim(p) == []
    assert "lease_renewed" not in {i["id"]: i for i in _read(p)["items"]}["q-160"]


def test_dead_pid_dry_run_lists_early_reclaim_without_writing(store, monkeypatch, capsys):
    p = store([_item("q-019", status="in_progress", minutes_ago=20, holder_pid=4242)])
    before = p.read_bytes()
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    assert queue.cmd_reclaim(queue.argparse.Namespace(dry_run=True, apply=False, by="")) == 0
    out = capsys.readouterr().out
    assert "reclaim q-019" in out and "holder_pid=4242" in out and "存活=False" in out
    assert "20.0" in out
    assert p.read_bytes() == before



# --- q-379：幽灵常客（stale>=2 仍 pending）------------------------------------

def test_stats_lists_ghost_regulars_only_at_stale_2(store, monkeypatch, capsys):
    a = _item("q-201"); a["stale"] = 1          # 正常抖动一次，不点名
    b = _item("q-202"); b["stale"] = 2          # 两次：幽灵常客
    c = _item("q-203"); c["stale"] = 3          # 三次：更靠前
    d = _item("q-204", status="done"); d["stale"] = 9   # 已收工，不再影响发放
    e = _item("q-205", status="in_progress", minutes_ago=5, holder_pid=4321); e["stale"] = 4
    store([a, b, c, d, e])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)

    assert queue.cmd_stats(None) == 0
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if l.startswith("幽灵常客"))
    assert "q-203(stale=3 " in line and "q-202(stale=2 " in line
    assert "无记录" in line            # 老条目没有 stale_log，不猜 pid
    assert "q-201" not in line and "q-204" not in line and "q-205" not in line


def test_stats_prints_no_ghost_line_for_single_reclaim(store, capsys):
    a = _item("q-301"); a["stale"] = 1
    b = _item("q-302")                        # 没被回收过（stale 缺省 0）
    store([a, b])

    assert queue.cmd_stats(None) == 0
    out = capsys.readouterr().out
    assert "幽灵常客" not in out
    assert "已完成" in out


# --- q-385：回收证据 stale_log（只加证据，不改回收判定）-----------------------

def _rewrite(p: Path, data: dict) -> None:
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _reclaim_again(p: Path, pid: int, minutes_ago: int) -> None:
    """把条目重新打回 in_progress 再回收一次，模拟「又被同一路认领又提前退出」。"""
    data = _read(p)
    item = data["items"][0]
    item["status"] = "in_progress"
    item["claimed_at"] = _iso(minutes_ago)
    item["holder_pid"] = pid
    item["claimed_by"] = f"tick:{item['id']}"
    _rewrite(p, data)


def test_reclaim_records_stale_log_twice_and_stats_shows_latest(store, monkeypatch, capsys):
    item = _item("q-401", status="in_progress", minutes_ago=95, holder_pid=4242)
    p = store([item])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    assert _reclaim(p) == ["q-401"]
    entry = _read(p)["items"][0]
    assert entry["status"] == "pending" and entry["stale"] == 1
    assert len(entry["stale_log"]) == 1
    assert entry["stale_log"][0]["holder_pid"] == 4242
    assert entry["stale_log"][0]["alive"] is False
    assert entry["stale_log"][0]["reason"] == "timeout"
    assert entry["stale_log"][0]["ts"] == "2026-12-07T01:00:00"

    _reclaim_again(p, 4243, 95)
    assert _reclaim(p) == ["q-401"]
    entry = _read(p)["items"][0]
    assert entry["stale"] == 2 and len(entry["stale_log"]) == 2
    assert entry["stale_log"][-1]["holder_pid"] == 4243

    assert queue.cmd_stats(None) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("幽灵常客"))
    assert "q-401(stale=2 最近 01:00 pid=4243 已死)" in line


def test_stale_log_keeps_only_three_entries(store, monkeypatch):
    item = _item("q-402", status="in_progress", minutes_ago=95, holder_pid=4300)
    p = store([item])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    # 首次 4300 + 再占四次（4301..4304）= 五次回收，只该留下最后三条证据
    for i in range(5):
        assert _reclaim(p) == ["q-402"]
        if i < 4:
            _reclaim_again(p, 4300 + i + 1, 95)
    log = _read(p)["items"][0]["stale_log"]
    assert len(log) == queue.MAX_STALE_LOG
    assert [e["holder_pid"] for e in log] == [4302, 4303, 4304]   # 只留最近三条


def test_stale_log_marks_live_pid_on_hard_line(store, monkeypatch, capsys):
    item = _item("q-403", status="in_progress", minutes_ago=125, holder_pid=5555)
    item["stale"] = 1          # 第二次被回收才会出现在「幽灵常客」行
    p = store([item])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: True)

    assert _reclaim(p) == ["q-403"]
    entry = _read(p)["items"][0]
    assert entry["stale_log"][0]["alive"] is True
    assert entry["stale_log"][0]["reason"] == "reclaim"   # 120 分钟硬线，活着也放

    _reclaim_again(p, 5556, 125)                          # 第二次仍活着的宿主占位
    assert _reclaim(p) == ["q-403"]
    assert queue.cmd_stats(None) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("幽灵常客"))
    assert "最近 01:00 pid=5556 存活" in line


def test_stale_log_without_pid_says_so(store, capsys):
    item = _item("q-404", status="in_progress", minutes_ago=125)   # 无 holder_pid
    item["stale"] = 1
    p = store([item])
    assert _reclaim(p) == ["q-404"]
    entry = _read(p)["items"][0]
    assert entry["stale_log"][0]["holder_pid"] == 0
    assert entry["stale_log"][0]["reason"] == "reclaim"

    _reclaim_again(p, 0, 125)                    # 再占一次又撞硬线，依旧没有可探的宿主
    assert _reclaim(p) == ["q-404"]
    assert queue.cmd_stats(None) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("幽灵常客"))
    assert "最近 01:00 无 pid" in line


def test_stale_log_early_dead_reason_before_90min(store, monkeypatch):
    item = _item("q-405", status="in_progress", minutes_ago=30, holder_pid=6666)
    p = store([item])
    monkeypatch.setattr(queue, "pid_alive", lambda pid: False)

    assert _reclaim(p) == ["q-405"]
    entry = _read(p)["items"][0]
    assert entry["stale_log"][0]["reason"] == "early_dead"
    assert entry["status"] == "pending" and entry["claimed_by"] is None
