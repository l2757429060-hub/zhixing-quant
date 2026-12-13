"""tests/test_plan.py — 待办池供给侧（ops/plan.py）

只测纯逻辑与状态机，不碰真实 ops/queue.json：
`plan_supply / mark_queued / sync` 都是"给一个 dict、返回一个结果"的形状，
用临时 backlog 文件 + 假队列模块就能覆盖，测试间零共享状态。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# 日期炸弹（q-794）：2026-12-07 那批断言把「今晚 22:35 才该发」写成字面日期，
# 过了 22:35 就变成「已经到点」，三条单测从测口径退化成测运行日期。
# 下面统一用「基准时刻 + 偏移」造时点，基准可以注入（假日期探针），不再吃真实时钟。
HORIZONS = ("2026-12-07T12:40:00", "2026-12-08T12:40:00", "2027-01-01T12:40:00")


def _rel(base: str, **kw) -> str:
    """base 加上 timedelta(**kw)，落成 plan/queue 同一套 ``isoformat(timespec='seconds')``。"""
    return (datetime.fromisoformat(base) + timedelta(**kw)).isoformat(timespec="seconds")


def _load_plan():
    spec = importlib.util.spec_from_file_location("ops_plan_under_test", ROOT / "ops" / "plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plan = _load_plan()


def _item(item_id: str, **kw):
    base = {
        "id": item_id,
        "title": f"任务{item_id}",
        "goal": "t2_alpha",
        "priority": 5,
        "files": [],
        "accept": ["能验证"],
        "status": "open",
        "not_before": None,
        "fails": 0,
        "created_at": "2026-12-06T10:00:00",
    }
    base.update(kw)
    return base


@pytest.fixture()
def backlog(tmp_path, monkeypatch):
    """把 plan.BACKLOG 指到临时文件，返回写盘函数。"""

    path = tmp_path / "backlog.json"

    def write(items):
        path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(plan, "BACKLOG", path)
        return path

    write([])
    return write


class _FakeLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeQueue:
    """最小可用的 queue 替身：只实现 fill() 会调到的五个方法。"""

    def __init__(self, items=None):
        self.data = {"version": 1, "seq": 0, "items": list(items or [])}
        self.saves = 0

    def lock(self):
        return _FakeLock()

    def load(self):
        return json.loads(json.dumps(self.data))

    def save(self, data):
        self.data = data
        self.saves += 1

    def running_files(self, data):
        return {f for i in data["items"] if i.get("status") == "in_progress" for f in (i.get("files") or [])}

    def not_yet(self, item, at):
        for field in ("not_before", "defer_until"):
            value = item.get(field)
            if value and str(value) > at:
                return field
        return None

    def jlog(self, action, detail, target="", by=""):
        self.journal = getattr(self, "journal", [])
        self.journal.append((action, detail, target, by))

    def apply_candidates(self, data, cands, max_add=3, cooldown_days=7):
        added = 0
        for cand in cands:
            if added >= max_add:
                break
            data["items"].append(
                {
                    "id": f"q-{len(data['items']) + 1:03d}",
                    "title": cand["title"],
                    "refill_key": cand["key"],
                    "priority": cand.get("priority", 5),
                    "files": list(cand.get("files") or []),
                    "status": "pending",
                }
            )
            added += 1
        return added


# ---------------------------------------------------------------- backlog_candidates

def test_candidates_order_by_goal_tier_then_priority(backlog):
    backlog([
        _item("b-001", goal="t4_infra", priority=1),
        _item("b-002", goal="t1_evidence", priority=5),
        _item("b-003", goal="t2_alpha", priority=2),
    ])
    got = [c["key"] for c in plan.backlog_candidates(limit=3)]
    assert got == ["backlog:b-002", "backlog:b-003", "backlog:b-001"]


def test_candidates_skip_non_open_status(backlog):
    backlog([_item("b-001", status="queued"), _item("b-002", status="blocked")])
    assert plan.backlog_candidates() == []


def test_candidates_skip_file_conflict(backlog):
    backlog([_item("b-001", files=["scripts/x.py"]), _item("b-002", files=["scripts/y.py"])])
    got = [c["key"] for c in plan.backlog_candidates(limit=3, busy_files={"scripts/x.py"})]
    assert got == ["backlog:b-002"]


def test_candidates_respect_limit(backlog):
    backlog([_item(f"b-00{i}") for i in range(1, 6)])
    assert len(plan.backlog_candidates(limit=2)) == 2


def test_candidates_require_accept(backlog):
    backlog([_item("b-001", accept=[]), _item("b-002", accept=["有口径"])])
    got = [c["key"] for c in plan.backlog_candidates(limit=3)]
    assert got == ["backlog:b-002"]


def test_candidates_honour_not_before(backlog):
    backlog([_item("b-001", not_before="2099-01-01T00:00:00"), _item("b-002")])
    got = [c["key"] for c in plan.backlog_candidates(limit=3)]
    assert got == ["backlog:b-002"]


def test_candidates_passes_priority_and_accept_through(backlog):
    backlog([_item("b-001", priority=1, files=["a.py"], accept=["A", "B"])])
    cand = plan.backlog_candidates(limit=1)[0]
    assert cand["priority"] == 1
    assert cand["files"] == ["a.py"]
    assert cand["accept"] == ["A", "B"]


# ---------------------------------------------------------------- plan_supply

def test_supply_empty_queue_fills_to_floor(backlog):
    backlog([_item(f"b-00{i}") for i in range(1, 5)])
    got = plan.plan_supply({"items": []}, floor=3)
    assert len(got) == 3


def test_supply_stops_when_floor_met(backlog):
    backlog([_item("b-001")])
    # 不同 id 的三条：同 id 多条在 queue/health 里本来就只算一条（dispatcher 同口径，
    # q-474 起 refill 也按同一判据算名额），拿同一个 id 复制三份是异常数据不是满编。
    items = [{"id": f"q-{n}", "status": "pending", "files": []} for n in range(1, 4)]
    assert plan.plan_supply({"items": items}, floor=3) == []


def test_supply_tops_up_partial_queue(backlog):
    backlog([_item("b-001"), _item("b-002")])
    items = [{"id": "q-1", "status": "pending", "files": []}]
    assert len(plan.plan_supply({"items": items}, floor=3)) == 2


def test_supply_ignores_deferred_pending_for_floor(backlog):
    backlog([_item("b-001")])
    items = [{"id": f"q-{n}", "status": "pending", "files": [],
              "defer_until": "2099-01-01T00:00:00"} for n in range(1, 6)]
    assert len(plan.plan_supply({"items": items}, floor=2)) == 1


def test_supply_skips_files_busy_with_pending(backlog):
    backlog([_item("b-001", files=["scripts/a.py"]), _item("b-002", files=["scripts/b.py"])])
    items = [{"id": "q-1", "status": "pending", "files": ["scripts/a.py"]}]
    got = [c["key"] for c in plan.plan_supply({"items": items}, floor=2)]
    assert got == ["backlog:b-002"]


def test_supply_never_returns_more_than_max_add(backlog):
    backlog([_item(f"b-00{i}") for i in range(1, 6)])
    assert len(plan.plan_supply({"items": []}, floor=10, max_add=3)) == 3


def test_candidates_skip_title_already_in_queue(backlog):
    """队列里已有同题任务（哪怕已关闭）就不再当候选：先把重复剔掉再截 limit。"""
    backlog([_item("b-001"), _item("b-002")])
    known = plan.queue_title_index([{"id": "q-070", "title": " 任务b-001 ", "status": "done"}])
    got = [c["key"] for c in plan.backlog_candidates(limit=1, existing_titles=known)]
    assert got == ["backlog:b-002"]


def test_supply_skips_backlog_title_duplicated_by_adhoc_task(backlog):
    """b-032→q-077 与 q-071 那类重复：同题任务已 done、backlog 还 open。"""
    backlog([_item("b-001")])
    items = [{"id": "q-071", "title": "任务b-001", "status": "done", "files": []}]
    assert plan.plan_supply({"items": items}, floor=1) == []


def test_close_duplicated_backlog_closes_only_matching_titles(backlog):
    backlog([_item("b-001"), _item("b-002")])
    queue_data = {"items": [{"id": "q-071", "title": "任务b-001", "status": "done"}]}
    assert plan.close_duplicated_backlog(queue_data) == 1
    items = {i["id"]: i for i in plan.load_backlog()["items"]}
    assert items["b-001"]["status"] == "done"
    assert "q-071" in items["b-001"]["note"]
    assert items["b-002"]["status"] == "open"


def test_close_duplicated_backlog_skips_bound_live_queue(backlog):
    """q-675：已绑到活队列的 open 台账是同一件事的两份账，不许当成重复记 done。

    b-001 按 queued_as 绑定、b-002 按 refill_key 绑定，都还在 pending；
    b-003 没有绑定关系，才真的是「同题重复」，照旧收口。
    """
    backlog([
        _item("b-001", queued_as="q-046"),
        _item("b-002", queued_as="q-046"),
        _item("b-003"),
    ])
    queue_data = {"items": [
        {"id": "q-046", "title": "任务b-001", "status": "pending"},
        {"id": "q-047", "title": "任务b-002", "status": "pending", "refill_key": "backlog:b-002"},
        {"id": "q-048", "title": "任务b-003", "status": "pending"},
    ]}
    assert plan.close_duplicated_backlog(queue_data) == 1
    items = {i["id"]: i for i in plan.load_backlog()["items"]}
    assert items["b-001"]["status"] == "open", "queued_as 绑定的活任务被收口 = 问题静默消失"
    assert items["b-002"]["status"] == "open", "refill_key 绑定的活任务同样不许收口"
    assert items["b-003"]["status"] == "done"


def test_fill_closes_duplicate_without_queueing_it(backlog, monkeypatch):
    """重复补给收口：不新增队列条目，backlog 记明被哪条顶掉。"""
    backlog([_item("b-001")])
    fake = FakeQueue([{"id": "q-071", "title": "任务b-001", "status": "done", "files": []}])
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)
    assert plan.fill(floor=3, dry_run=False) == 0
    assert len(fake.data["items"]) == 1
    item = plan.load_backlog()["items"][0]
    assert item["status"] == "done"
    assert "重复登记" in item["note"]


# ---------------------------------------------------------------- mark_queued / sync

def test_mark_queued_flips_open_to_queued(backlog):
    backlog([_item("b-001")])
    queue_data = {"items": [{"id": "q-046", "refill_key": "backlog:b-001", "status": "pending"}]}
    assert plan.mark_queued(queue_data) == 1
    item = plan.load_backlog()["items"][0]
    assert item["status"] == "queued"
    assert item["queued_as"] == "q-046"


def test_mark_queued_ignores_closed_queue_item(backlog):
    backlog([_item("b-001")])
    queue_data = {"items": [{"id": "q-046", "refill_key": "backlog:b-001", "status": "done"}]}
    assert plan.mark_queued(queue_data) == 0
    assert plan.load_backlog()["items"][0]["status"] == "open"


def test_sync_done_closes_backlog(backlog):
    backlog([_item("b-001", status="queued", queued_as="q-046")])
    queue_data = {"items": [{"id": "q-046", "status": "done", "closed_at": "2026-12-06T18:00:00", "note": "改完"}]}
    assert plan.sync(queue_data) == 1
    item = plan.load_backlog()["items"][0]
    assert item["status"] == "done"
    assert item["closed_at"] == "2026-12-06T18:00:00"


def test_sync_failed_reopens_and_counts(backlog):
    backlog([_item("b-001", status="queued", queued_as="q-046")])
    queue_data = {"items": [{"id": "q-046", "status": "failed"}]}
    plan.sync(queue_data)
    item = plan.load_backlog()["items"][0]
    assert item["status"] == "open"
    assert item["fails"] == 1
    assert "queued_as" not in item


def test_sync_third_failure_blocks(backlog):
    backlog([_item("b-001", status="queued", queued_as="q-046", fails=2)])
    plan.sync({"items": [{"id": "q-046", "status": "failed"}]})
    assert plan.load_backlog()["items"][0]["status"] == "blocked"


def test_sync_missing_queue_item_reopens(backlog):
    backlog([_item("b-001", status="queued", queued_as="q-046")])
    assert plan.sync({"items": []}) == 1
    item = plan.load_backlog()["items"][0]
    assert item["status"] == "open"
    assert "queued_as" not in item


def test_sync_dropped_queue_item_reopens_backlog(backlog):
    """q-461：drop 改软删除后条目还在 items 里，sync 不能把它当成「仍排队」。

    否则 backlog 会永远停在 queued：既不灌队列，也不进缓冲，静默饿死一条供给。
    """
    backlog([_item("b-001", status="queued", queued_as="q-046")])
    queue_data = {"items": [{"id": "q-046", "status": "dropped",
                             "closed_at": "2026-12-07T12:10:00",
                             "closed_reason": "同一批 tmp 探针四连"}]}
    assert plan.sync(queue_data) == 1
    item = plan.load_backlog()["items"][0]
    assert item["status"] == "open"
    assert "queued_as" not in item
    assert "剔除" in item["note"] and "四连" in item["note"]


# ---------------------------------------------------------------- fill 集成

def test_fill_adds_up_to_floor_and_marks_queued(backlog, monkeypatch):
    backlog([_item(f"b-00{i}") for i in range(1, 5)])
    fake = FakeQueue()
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)
    assert plan.fill(floor=3) == 3
    assert len(fake.data["items"]) == 3
    assert all(i["status"] == "queued" for i in plan.load_backlog()["items"][:3])


def test_fill_is_noop_when_floor_already_met(backlog, monkeypatch):
    backlog([_item("b-001")])
    fake = FakeQueue([{"id": f"q-{n}", "status": "pending", "files": []} for n in range(1, 4)])
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)
    assert plan.fill(floor=3) == 0
    assert plan.load_backlog()["items"][0]["status"] == "open"


def test_fill_dry_run_does_not_write(backlog, monkeypatch):
    backlog([_item("b-001")])
    fake = FakeQueue()
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)
    assert plan.fill(floor=3, dry_run=True) == 1
    assert fake.saves == 0
    assert plan.load_backlog()["items"][0]["status"] == "open"


# ---------------------------------------------------------------- 缓冲体检

def test_health_ok_when_ready_meets_floor(backlog, monkeypatch):
    # 队列必须是替身：真实 queue.json 里 backlog:b-001 这类键当天已经收口过，
    # 冷却口径会把它从 ready 里摘掉（2026-12-07），测试跟着真实数据漂就看不出口径对不对。
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))
    backlog([_item(f"b-00{i}") for i in range(1, 4)])
    h = plan.pool_health(floor=3, at="2026-12-06T20:00:00")
    assert h["ok"] is True
    assert (h["ready"], h["open"]) == (3, 3)


def test_health_low_when_pool_drained_or_deferred(backlog, monkeypatch):
    backlog([
        _item("b-001"),
        _item("b-002", not_before="2099-01-01T00:00:00"),
        _item("b-003", status="queued"),
    ])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))
    h = plan.pool_health(floor=3, at="2026-12-06T20:00:00")
    assert h["ready"] == 1 and h["open"] == 2
    assert h["ok"] is False


def test_health_cli_reports_low_and_returns_1(backlog, monkeypatch, capsys):
    backlog([])
    # 必须隔离真实 queue.json：真空池也可能碰上队列里有到点的 pending，
    # 那就不是「0/3」了，断言会跟着现场数据漂。
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue())
    rc = plan.cmd_health(plan.argparse.Namespace(floor=3))
    out = capsys.readouterr().out
    assert rc == 1
    # 空队列空池 = FAMINE（比 LOW 更准）；关键是把 0/3 和断供原因说清楚
    assert ("FAMINE" in out or "LOW" in out) and "0/3" in out


# ------------------------------------------- 已进队列未开工也算缓冲（q-097）

def test_health_counts_queued_pending_as_buffer(backlog, monkeypatch):
    """refill 一灌 8 条，open 立刻清零，旧口径每个 tick 都被催着再补 → 重复供给。"""
    backlog([
        _item("b-001"),
        _item("b-002", status="queued", queued_as="q-2"),
        _item("b-003", status="queued", queued_as="q-3"),
        _item("b-004", status="queued", queued_as="q-4"),
    ])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-2", "status": "pending"},
        {"id": "q-3", "status": "pending"},
        {"id": "q-4", "status": "in_progress"},
    ]))
    h = plan.pool_health(floor=3, at="2026-12-06T20:00:00")
    assert h["ready_open"] == 1 and h["ready_queued"] == 2
    assert h["ready"] == 3 and h["ok"] is True, "队列里还有待开工的活就不算断档"
    assert h["open"] == 1 and h["queued"] == 3


def test_health_counts_manual_queue_tasks(backlog, monkeypatch):
    """手工 queue add 的任务没有 backlog queued_as 映射，也要算能发放（q-371）。

    2026-12-07 实测：refill 把 open 清零后，手工 add q-368/q-369 仍报 6/8 LOW，
    下一路又去补池 → 重复供给。只认 backlog 已有 queued 条目的场景。
    """
    backlog([
        _item("b-001"),
        _item("b-002", status="queued", queued_as="q-2"),
    ])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-2", "status": "pending"},
        {"id": "q-368", "status": "pending"},
        {"id": "q-369", "status": "pending", "defer_until": "2026-12-08T00:00:00"},
    ]))
    h = plan.pool_health(floor=3, at="2026-12-07T08:45:00")
    assert h["ready_open"] == 1 and h["ready_queued"] == 1
    assert h["ready_manual"] == 1, "q-368 是手工任务，没挂 queued_as；defer 的 q-369 不算"
    assert h["ready"] == 3 and h["ok"] is True


def test_health_manual_queue_counts_after_rule_change(backlog, monkeypatch):
    """口径已改：手工 queue add 的 pending 任务也算可立即发放（与派工器同源）。

    旧断言要求「backlog 没接 refill 时手工队列不算缓冲」，那是两条尺子——
    派工器明明能认领 q-368，health 却说不算，池子永远报 LOW。
    """
    backlog([_item("b-001")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-368", "status": "pending"},
    ]))
    h = plan.pool_health(floor=3, at="2026-12-07T08:45:00")
    assert h["ready_manual"] == 1 and h["ready"] == 2 and h["ok"] is False


def test_health_does_not_count_queued_in_progress(backlog, monkeypatch):
    backlog([_item("b-001", status="queued", queued_as="q-1")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([{"id": "q-1", "status": "in_progress"}]))
    h = plan.pool_health(floor=3, at="2026-12-06T20:00:00")
    assert h["ready"] == 0 and h["ok"] is False, "在跑的不算缓冲"


def test_health_ignores_queued_without_live_queue_task(backlog, monkeypatch):
    backlog([_item("b-001", status="queued", queued_as="q-9")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))
    h = plan.pool_health(floor=1, at="2026-12-06T20:00:00")
    assert h["ready"] == 0, "队列里找不到对应任务（已关闭/丢失）就不算能发放"


# ------------------------------------------- 队列 defer 未到点不算缓冲（q-171）

AT = "2026-12-07T01:58:00"


def test_health_excludes_queue_item_deferred(backlog, monkeypatch):
    """01:58 的真实形状：9 条 pending 全是 defer 到 17:40/22:35 之后，next 返回 EMPTY。

    旧口径会把这 6 条算成「可立即发放 6/3 OK」，派工器却是没活可干——假 OK 掩盖断供。
    """
    backlog([
        _item("b-001", status="queued", queued_as="q-1"),
        _item("b-002", status="queued", queued_as="q-2"),
        _item("b-003", status="queued", queued_as="q-3"),
    ])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "pending", "defer_until": "2026-12-07T17:40:00"},
        {"id": "q-2", "status": "pending", "defer_until": "2026-12-07T22:35:00"},
        {"id": "q-3", "status": "pending", "defer_until": "2026-12-08T09:40:00"},
    ]))
    h = plan.pool_health(floor=3, at=AT)
    assert h["ready_queued"] == 0 and h["deferred_queued"] == 3
    assert h["ready"] == 0 and h["ok"] is False, "defer 未到点就不该算能发放"


def test_health_counts_pending_without_defer(backlog, monkeypatch):
    backlog([_item("b-001", status="queued", queued_as="q-1")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([{"id": "q-1", "status": "pending"}]))
    h = plan.pool_health(floor=1, at=AT)
    assert h["ready_queued"] == 1 and h["deferred_queued"] == 0 and h["ok"] is True


def test_health_counts_pending_after_defer_passed(backlog, monkeypatch):
    backlog([_item("b-001", status="queued", queued_as="q-1")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "pending", "defer_until": "2026-12-07T01:00:00"}]))
    h = plan.pool_health(floor=1, at=AT)
    assert h["ready_queued"] == 1 and h["ok"] is True, "defer 已过点就该算能发放"


def test_health_floor_boundary_counts_only_deferrable(backlog, monkeypatch):
    """floor=3：1 条可发 + 2 条 defer 未到点 → 不算够，必须 LOW。"""
    backlog([
        _item("b-001", status="queued", queued_as="q-1"),
        _item("b-002", status="queued", queued_as="q-2"),
        _item("b-003", status="queued", queued_as="q-3"),
        _item("b-004", status="queued", queued_as="q-4"),
    ])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "pending"},
        {"id": "q-2", "status": "pending", "defer_until": "2026-12-08T00:00:00"},
        {"id": "q-3", "status": "pending", "defer_until": "2026-12-09T00:00:00"},
        {"id": "q-4", "status": "in_progress"},
    ]))
    h = plan.pool_health(floor=3, at=AT)
    assert (h["ready"], h["deferred_queued"]) == (1, 2) and h["ok"] is False
    h2 = plan.pool_health(floor=1, at=AT)
    assert h2["ok"] is True


def test_health_cli_prints_deferred_count(backlog, monkeypatch, capsys):
    backlog([_item("b-001", status="queued", queued_as="q-1")])
    # defer_until 相对此刻 +6h（原来是写死的 2026-12-07T22:35）。cmd_health 没有 at 参数，
    # 只能吃真实时钟，所以时点必须跟着 now 走：写死的日子一过点，deferred_queued 归零，
    # 这条就从「defer 未到点 1 不计」变成 Low/FAMINE 都沾不上的空断言。
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "pending", "defer_until": _rel(plan.now(), hours=6)}]))
    rc = plan.cmd_health(plan.argparse.Namespace(floor=1))
    out = capsys.readouterr().out
    assert rc == 1 and "defer 未到点 1 不计" in out


# ---------------------------------------------------------------- 真实数据完整性

def test_shipped_backlog_is_well_formed():
    """仓库里那份 backlog.json 必须每条都有可验证的验收口径和合法 tier。"""
    raw = json.loads((ROOT / "ops" / "backlog.json").read_text(encoding="utf-8"))
    items = raw["items"]
    assert items, "待办池不能是空的"
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), f"id 重复：{ids}"
    for item in items:
        assert item.get("goal") in plan.TIER_RANK, f"{item['id']} goal 非法"
        assert item.get("accept"), f"{item['id']} 缺验收口径"
        assert item.get("status") in {"open", "queued", "done", "blocked"}, f"{item['id']} 状态非法"

def test_default_floor_follows_dispatcher_slots(tmp_path):
    """q-204：补货线 = max(3, 槽位数)，槽位 4→4、12→12、读不到→8。"""
    four = tmp_path / "slots4.json"
    four.write_text(json.dumps([{}] * 4), encoding="utf-8")
    # 2026-12-07 改口径：floor 至少等于派工器并发上限（默认 8），槽位少报不再拖小补货目标
    assert plan.default_floor(four) == 8

    twelve = tmp_path / "slots12.json"
    twelve.write_text(json.dumps([{}] * 12), encoding="utf-8")
    assert plan.default_floor(twelve) == 12

    assert plan.default_floor(tmp_path / "missing.json") == 8


def test_default_floor_never_below_three(tmp_path):
    one = tmp_path / "slots1.json"
    one.write_text(json.dumps([{}]), encoding="utf-8")
    assert plan.default_floor(one) == 8


def test_plan_supply_and_health_share_default_floor(tmp_path, monkeypatch, backlog):
    backlog([])
    slots = tmp_path / "slots.json"
    slots.write_text(json.dumps([{}] * 4), encoding="utf-8")
    monkeypatch.setattr(plan, "SLOTS_FILE", slots)
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))

    h = plan.pool_health(at="2026-12-07T04:00:00")
    assert h["floor"] == 8 and h["ok"] is False


# ------------------------------------------- 新增入口的时点闸（q-294）
# q-275：accept 写「12-07 17:30 链跑完后…」却没 not_before，07:17 被派、07:21 才发现
# 前置未到点，白烧一次唤起。backlog 是上游，闸门必须装在 add 上，否则灌进队列才拦。

def _add_ns(**kw):
    base = dict(title="普通任务", goal="t2_alpha", priority=5, files="", accept=["能验证"],
                not_before=None, allow_early=False)
    base.update(kw)
    return plan.argparse.Namespace(**base)


def test_cmd_add_rejects_time_hint_without_not_before(backlog, capsys):
    backlog([])
    # 写成 2099 的钟点：q-467 起「已过点」会放行，用真日期的用例会随跑测试的时刻漂移。
    rc = plan.cmd_add(_add_ns(title="2099-12-31 17:30 链跑完后三处对账"))
    out = capsys.readouterr().out
    assert rc == 2 and "时点闸" in out and "not-before" in out
    assert plan.load_backlog()["items"] == [], "拒写不许落库"


def test_cmd_add_rejects_time_hint_hidden_in_accept(backlog):
    """时点词只出现在验收口径里也要拦——q-275 的排期就只写在 accept 里。"""
    backlog([])
    assert plan.cmd_add(_add_ns(accept=["2099-12-31 22:30 次日开盘核对 30/30 名单"])) == 2
    assert plan.load_backlog()["items"] == []


def test_cmd_add_allows_time_hint_with_not_before(backlog, monkeypatch):
    backlog([_item("b-001")])
    # 分配 id 还要看队列里的 refill_key（防 backlog id 复用撞车），测试要隔离真实 queue.json
    monkeypatch.setattr(plan, "_queue_backlog_seq", lambda: 0)
    rc = plan.cmd_add(_add_ns(title="等 22:30 快照落盘", not_before="2026-12-07 22:40"))
    item = plan.load_backlog()["items"][-1]
    assert rc == 0 and item["id"] == "b-002"
    assert item["not_before"] == "2026-12-07T22:40:00", "入口必须归一化，plan/health 按字符串比大小"


def test_cmd_add_plain_task_not_affected(backlog, monkeypatch):
    backlog([])
    monkeypatch.setattr(plan, "_queue_backlog_seq", lambda: 0)
    rc = plan.cmd_add(_add_ns(title="补单测：queue 时点闸"))
    item = plan.load_backlog()["items"][0]
    assert rc == 0 and item["id"] == "b-001" and item["not_before"] is None


def test_cmd_add_skips_id_taken_by_queue_refill_key(backlog, monkeypatch):
    """backlog id 复用会撞上队列里的旧 refill_key：b-117 曾被删掉后重建，
    队列里 q-161 还挂着 backlog:b-117（done）——新条目沿用 b-117 就被 7 天冷却当成
    「已跑完」静默吞掉（2026-12-07 实测 b-117/118/119 三件新活灌不进队列）。
    分配新 id 时必须把队列里出现过的 backlog 序号算上。"""
    backlog([_item("b-116")])
    monkeypatch.setattr(plan, "_queue_backlog_seq", lambda: 117)
    rc = plan.cmd_add(_add_ns(title="全新一件活"))
    item = plan.load_backlog()["items"][-1]
    assert rc == 0 and item["id"] == "b-118", "不许落回 b-117 撞旧 key"


def test_cmd_add_allow_early_is_recorded(backlog, capsys):
    backlog([])
    rc = plan.cmd_add(_add_ns(title="盘后对账口径文档", allow_early=True))
    item = plan.load_backlog()["items"][0]
    assert rc == 0 and "allow_early" in item["note"] and "盘后" in item["note"]
    assert item["allow_early"] is True, "旁路要落成机器可读字段，否则 refill 读不到又扣在闸上"
    assert "WARN" in capsys.readouterr().out


# ------------------------------------------- refill 自动灌入的时点闸（q-320）
# q-294 只在手工新增入口上装了闸，`plan_supply → queue.py refill` 这条自动灌入路径
# 完全绕过去：同一批 backlog 条目人工 add 会被拦，refill 灌进队列却畅通，22:30 前照样白派。
# 一个闸只拦一半入口等于没拦，所以闸门放在 backlog_candidates（plan_supply 的唯一出口）。

def _empty_queue(items=None):
    return {"version": 1, "seq": 0, "items": list(items or [])}


def test_supply_refuses_time_hint_candidate_without_not_before(backlog, monkeypatch):
    """标题里写死还没到的钟点、又没 not_before → plan_supply 不产出，fill 落库也不出现。"""
    backlog([_item("b-001", title="2099-12-31 22:30 快照落盘后核对三处账")])
    fake = FakeQueue()
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)

    assert plan.plan_supply(_empty_queue(), floor=3) == [], "被闸住的条目不许进候选"
    plan.fill(floor=3)
    assert fake.data["items"] == [], "fill 之后队列里也不许出现"

    h = plan.pool_health(floor=3)
    assert h["ready"] == 0, "灌不进去的条目不能算可发放缓冲"
    assert h["gated"] == 1, "要单列成「时点闸未发放」，否则 health 报假 OK"


def test_supply_allows_time_hint_candidate_with_not_before(backlog, monkeypatch):
    """写了时点词同时给了 not_before → 放行，且排期必须跟着候选进队列。"""
    backlog([_item("b-001", title="2099-12-31 22:30 快照落盘后核对三处账",
                   not_before="2000-01-01T00:00:00")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue())

    cands = plan.plan_supply(_empty_queue(), floor=3)
    assert len(cands) == 1 and cands[0]["not_before"] == "2000-01-01T00:00:00"
    h = plan.pool_health(floor=3)
    assert h["ready"] == 1 and h["gated"] == 0


def test_fill_allow_early_bypasses_time_gate(backlog, monkeypatch):
    """--allow-early 是知情旁路：默认拦住，显式放行才灌得进去。"""
    backlog([_item("b-001", title="2099-12-31 22:30 收盘后对账口径文档")])
    fake = FakeQueue()
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)

    assert plan.fill(floor=3) == 0
    assert plan.fill(floor=3, allow_early=True) == 1
    assert fake.data["items"][0]["title"] == "2099-12-31 22:30 收盘后对账口径文档"


def test_fill_passes_past_clock_hint_with_note(backlog, monkeypatch):
    """q-467：写着过去钟点的条目被旧闸永久扣着（refill 只打印「时点闸未发放」）。

    已过点 → 正常进候选、排期落成 not_before、note 写「时点已过，按已到点处理」；
    未过点（明天 22:30）→ 仍挡住。两条用例把两侧都钉住。
    """
    backlog([
        _item("b-001", title="12-06 09:40 开盘滑点对账（事后复盘）"),
        _item("b-002", title="2099-12-31 22:30 次日快照核对"),
    ])
    fake = FakeQueue()
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)

    cands = plan.plan_supply(_empty_queue(), floor=3)
    assert [c["key"] for c in cands] == ["backlog:b-001"], "过去的钟点放行，未来的仍挡"
    assert cands[0]["note"].startswith(plan.PAST_HINT_NOTE)
    assert cands[0]["not_before"] == "2026-12-06T09:40:00", "已过点要落成机器可读排期"

    h = plan.pool_health(floor=3)
    assert h["gated"] == 1 and h["hint_passed"] == 1
    assert h["gated_items"][0]["id"] == "b-002"

    assert plan.fill(floor=3) == 1
    assert fake.data["items"][0]["title"].startswith("12-06 09:40")


def test_fill_passes_unparsed_hint_without_blocking(backlog, monkeypatch):
    """「落盘后」这类没有钟点的时点词解析不出 → 放行不阻断，但仍写 note 留痕（q-467）。"""
    backlog([_item("b-001", title="落盘后对账口径文档")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue())

    cands = plan.plan_supply(_empty_queue(), floor=3)
    assert len(cands) == 1 and cands[0]["note"].startswith(plan.UNPARSED_HINT_NOTE)
    h = plan.pool_health(floor=3)
    assert h["gated"] == 0 and h["hint_passed"] == 1


def test_refill_keeps_candidate_note(tmp_path):
    """候选自带的 note 必须落进队列条目：否则「已过点放行」查不出原因（q-467）。"""
    spec = importlib.util.spec_from_file_location("ops_refill_for_plan", ROOT / "ops" / "refill.py")
    rf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rf)
    data = {"version": 1, "seq": 0, "items": []}
    rf.apply_candidates(data, [{"title": "事后复盘", "key": "backlog:b-001",
                                "note": plan.PAST_HINT_NOTE}])
    assert data["items"][0]["note"] == plan.PAST_HINT_NOTE
    rf.apply_candidates({"version": 1, "seq": 9, "items": []}, [{"title": "普通活", "key": "k"}])
    assert data["items"][0]["note"] == plan.PAST_HINT_NOTE, "缺 note 的候选照旧写默认值"


# ------------------------------------------- 时点闸未发放要逐条可见（q-346）

AT2 = "2026-12-07T09:00:00"


def test_health_lists_gated_items_with_reason(backlog, monkeypatch, capsys):
    """计数不够：LOW 时要能一眼看出卡在哪条、卡在哪个词，否则补池只能猜。"""
    backlog([
        _item("b-001", title="2099-12-31 22:30 快照落盘后核对三处账"),
        _item("b-002", title="2099-12-31 17:30 收盘后对账口径文档"),
        _item("b-003"),
    ])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))

    h = plan.pool_health(floor=3, at=AT2)
    assert h["ready"] == 1 and h["gated"] == 2
    assert [g["id"] for g in h["gated_items"]] == ["b-001", "b-002"]
    assert h["gated_items"][0]["reason"] == "22:30"
    assert h["gated_items"][1]["reason"] == "17:30"

    rc = plan.cmd_health(plan.argparse.Namespace(floor=2))
    out = capsys.readouterr().out
    assert rc == 1, "只有 1 条真可发，floor=2 必须 LOW"
    assert "时点闸未发放：b-001(22:30)、b-002(17:30)" in out


def test_health_gated_item_gets_ready_once_not_before_passed(backlog, monkeypatch):
    """补了 not_before 且已到点 → 不再算时点闸未发放，回到 ready。"""
    backlog([_item("b-001", title="22:30 快照落盘后核对三处账",
                   not_before="2026-12-07T08:00:00")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))

    h = plan.pool_health(floor=1, at=AT2)
    assert h["ready"] == 1 and h["ready_open"] == 1
    assert h["gated"] == 0 and h["gated_items"] == []


def test_health_gated_item_does_not_count_toward_floor(backlog, monkeypatch):
    """1 条真可发 + 1 条时点闸未发放，floor=2 → LOW，不许把闸上那条算成缓冲。"""
    backlog([_item("b-001"), _item("b-002", title="22:30 落盘后再跑一遍")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))

    h = plan.pool_health(floor=2, at=AT2)
    assert h["ready"] == 1 and h["ok"] is False
    assert h["gated"] == 1 and h["gated_items"][0]["id"] == "b-002"


# ------------------------------------------- LOW 但 fill 一条都灌不进要逐条说原因（q-384）
# 2026-12-07 实测：health 报「LOW 还差 N 条」，同一条链上的 refill 是 +0。计数只说缺货、
# 不说卡在哪，收尾补池的人只能再拆新条目——重复供给又被推高一层。

def test_blocked_open_details_matches_candidate_filters(backlog):
    """逐条原因与 backlog_candidates 的判据必须同源：能灌的只剩 b-006，其余五类各有理由。"""
    backlog([
        _item("b-001", accept=[]),
        _item("b-002", title="22:30 快照落盘后核对三处账"),
        _item("b-003", not_before="2099-01-01T00:00:00"),
        _item("b-004"),
        _item("b-005", files=["scripts/z.py"]),
        _item("b-006"),
    ])
    queue_items = [
        {"id": "q-9", "title": "任务b-004", "status": "done", "files": []},
        {"id": "q-8", "status": "in_progress", "files": ["scripts/z.py"]},
    ]
    details = plan.blocked_open_details(plan.load_backlog()["items"], queue_items, at=AT2)
    reasons = {d["id"]: d["reason"] for d in details}
    assert [d["id"] for d in details] == ["b-001", "b-002", "b-003", "b-004", "b-005"]
    assert reasons["b-001"].startswith("缺 accept")
    assert "22:30" in reasons["b-002"]
    assert reasons["b-003"].startswith("not_before")
    assert "q-9" in reasons["b-004"]
    assert "scripts/z.py" in reasons["b-005"]

    known = plan.queue_title_index(queue_items)
    assert [c["key"] for c in plan.backlog_candidates(
        limit=9, busy_files={"scripts/z.py"}, existing_titles=known)] == ["backlog:b-006"], \
        "候选只剩 b-006；被挡的 5 条与逐条原因一一对应"


@pytest.mark.parametrize("kwargs, queue_items, expect", [
    (dict(files=["scripts/x.py"]),
     [{"id": "q-1", "status": "in_progress", "files": ["scripts/x.py"]}],
     "b-001 files 与在跑/在排任务相交（scripts/x.py）"),
    (dict(not_before="2099-01-01T00:00:00"), [],
     "b-001 not_before 2099-01-01T00:00:00 未到"),
    (dict(accept=[]), [],
     "b-001 缺 accept"),
])
def test_health_cli_lists_block_reasons_when_nothing_injectable(backlog, monkeypatch, capsys,
                                                                kwargs, queue_items, expect):
    """LOW 且 open 全被挡：逐条打印「b-XXX 原因」，三类阻塞各一例。"""
    backlog([_item("b-001", **kwargs)])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue(queue_items))
    rc = plan.cmd_health(plan.argparse.Namespace(floor=2))
    out = capsys.readouterr().out
    assert rc == 1 and "fill 可灌 0 条" in out
    assert f"  {expect}" in out


def test_health_cli_quiet_when_something_is_injectable(backlog, monkeypatch, capsys):
    """有 1 条能灌就只报计数：逐条清单只给「一条都灌不进」的场景，别刷屏。"""
    backlog([_item("b-001"), _item("b-002", files=["scripts/y.py"])])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "in_progress", "files": ["scripts/y.py"]}]))
    h = plan.pool_health(floor=3, at=AT2)
    assert h["injectable"] == 1 and h["ok"] is False
    rc = plan.cmd_health(plan.argparse.Namespace(floor=3))
    out = capsys.readouterr().out
    assert rc == 1 and "逐条原因" not in out and "b-002" not in out


# ------------------------------------------- 冷却期内跑完的 backlog 不算货（2026-12-07）
# 现场：backlog 8 条 open 全是当天 01:29–01:43 已收口的同题任务（q-147/152/153/154/156/157/159/160），
# plan_supply 照样算「可灌 8 条」，apply_candidates 按 7 天冷却全跳过 → refill +0 →
# 8 路槽位干等 40 分钟，health 还报 OK。补货侧与发放入口必须是同一把尺。

def _closed_q(qid="q-9", key="backlog:b-001", status="done", title="任务b-001"):
    return {"id": qid, "title": title, "status": status,
            "refill_key": key, "closed_at": plan.now(), "files": []}


def test_plan_supply_skips_backlog_closed_recently(backlog, monkeypatch):
    """7 天内跑完的条目不再产出候选；没了它就是真空供给，不能报「可灌 N 条」。"""
    backlog([_item("b-001")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([_closed_q()]))

    # 冷却判据读的是传进来的 queue_data（真实调用里就是 queue.json 全量），不是替身对象
    assert plan.plan_supply(_empty_queue([_closed_q()]), floor=8) == [], "冷却期内的条目不许当货"

    backlog([_item("b-001")])
    old = _closed_q()
    old["closed_at"] = "2020-01-01T00:00:00"
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([old]))
    # 冷却期外（7 天前收口）→ 冷却判据不该再挡它。
    # 注意不能直接断言 plan_supply 产出：队列里同题旧条目会被 queue_title_index 按
    # 「队列已有同题」挡掉（另一道闸，语义正确），这里只验冷却那一把尺。
    assert plan._closed_recently(_empty_queue([old]), "b-001", title="任务b-001") is False, \
        "冷却期外（7 天前收口）的条目应当重新可灌"


def test_plan_supply_ignores_key_collision_with_different_title(backlog, monkeypatch):
    """同一个 refill_key 但标题不是同一件事：不算这条的冷却（backlog id 复用场景）。

    只认 key 时，b-117 复建成新活会被 q-161 的旧 key 判成「已跑完」，供给静默归零。
    """
    backlog([_item("b-117", title="因子 IC 衰减半衰期")])
    stale = _closed_q(qid="q-161", key="backlog:b-117", title="forward 验收链接入端到端审计")
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([stale]))
    keys = [c["key"] for c in plan.plan_supply(_empty_queue([stale]), floor=8)]
    assert keys == ["backlog:b-117"], "key 撞车但标题不同，必须仍然可灌"


def test_pool_health_counts_cooled_item_as_blocked(backlog, monkeypatch):
    """体检也必须摘掉它：否则 ready 虚高，人以为还有库存。"""
    backlog([_item("b-001"), _item("b-002")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([_closed_q()]))

    h = plan.pool_health(floor=8, at=AT2)
    assert h["ready_open"] == 1, "只剩 b-002 是真货"
    assert h["blocked_items"] and h["blocked_items"][0]["id"] == "b-001"
    # 同题收口时「队列已有同题」会先命中，「冷却」是它没被 dedupe 命中时的兜底理由。
    # 两种都说明这条不该算库存；关键是别静默算成 ready。
    assert ("冷却" in h["blocked_items"][0]["reason"]
            or "同题" in h["blocked_items"][0]["reason"])


# ------------------------------------------- supply_view 单一事实源（b-120）

def test_supply_view_invariant_and_famine_verdict(backlog, monkeypatch):
    backlog([])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=8)
    assert v["claimable"] == 0 and v["refillable"] == 0
    assert v["ready"] == v["claimable"] + v["refillable"] == 0
    assert v["verdict"] == "FAMINE" and v["ok"] is False


def test_supply_view_ready_equals_claimable_plus_refillable(backlog, monkeypatch):
    backlog([_item("b-001")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "pending", "title": "另一条手工活"},
    ]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=3)
    assert v["ready"] == v["claimable"] + v["refillable"]
    assert v["claimable"] == 1 and v["refillable"] == 1


def test_supply_view_claimable_checks_queue_not_before(backlog, monkeypatch):
    """2026-12-07 10:08 假 OK 复现：defer_until 为空但 not_before 未到点，不许算 claimable。"""
    backlog([])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-196", "status": "pending", "not_before": "2026-12-07T22:20:00"},
        {"id": "q-286", "status": "pending", "not_before": "2026-12-07T17:35:00"},
        {"id": "q-395", "status": "pending", "not_before": "2026-12-07T16:05:00"},
        {"id": "q-404", "status": "pending", "defer_until": "2026-12-07T10:10:00"},
    ]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=8)
    assert v["claimable"] == 0, "三条 not_before 未到 + q-404 defer 未到，此刻都不能认领"
    reasons = {r["id"]: r for r in v["reasons"] if r["source"] == "queue"}
    assert set(reasons) == {"q-196", "q-286", "q-395", "q-404"}


def test_supply_view_refillable_excludes_cooled(backlog, monkeypatch):
    backlog([_item("b-001"), _item("b-002")])
    # 7 天内收口过同题（同标题、同 refill_key）：冷却/同题任一判据都不许再算货。
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-1", "status": "done", "refill_key": "backlog:b-001",
         "title": "任务b-001", "closed_at": "2026-12-07T01:40:45"},
    ]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=3)
    assert v["refillable"] == 1
    r001 = next(r for r in v["reasons"] if r["id"] == "b-001")
    assert "冷却" in r001["reason"] or "同题" in r001["reason"]


def test_supply_view_blocks_files_conflict_with_in_progress(backlog, monkeypatch):
    """在跑任务持 a.py，候选也持 a.py → 不算 claimable，单列 blocked_by_files。

    2026-12-07 11:54 现场：health 报可干 8，派工器全被文件冲突挡住；旧口径
    把这类算进 claimable，等于供给撒谎。冲突只以队列 in_progress 的 files 为准。
    """
    backlog([])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-10", "status": "in_progress", "files": ["ops/a.py"]},
        {"id": "q-11", "status": "pending", "files": ["ops/a.py"]},
    ]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=8)
    assert v["claimable"] == 0
    assert v["blocked_by_files"] == 1
    row = next(r for r in v["reasons"] if r["id"] == "q-11")
    assert "ops/a.py" in row["reason"] and row["source"] == "queue"
    assert row["conflict"] == ["q-10"]


def test_supply_view_passes_disjoint_files(backlog, monkeypatch):
    """文件不相交（含 files 为空的手工任务）→ 正常进 claimable，不计 blocked。"""
    backlog([])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-10", "status": "in_progress", "files": ["ops/a.py"]},
        {"id": "q-11", "status": "pending", "files": ["ops/b.py"]},
        {"id": "q-12", "status": "pending", "files": []},
    ]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=8)
    assert v["claimable"] == 2
    assert v["blocked_by_files"] == 0


def test_supply_view_invariant_three_buckets(backlog, monkeypatch):
    """不变量：ready == claimable + refillable + blocked_by_files（三分桶之和）。"""
    backlog([_item("b-001")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([
        {"id": "q-10", "status": "in_progress", "files": ["ops/a.py"]},
        {"id": "q-11", "status": "pending", "files": ["ops/a.py"]},
        {"id": "q-12", "status": "pending", "files": ["ops/b.py"]},
    ]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=8)
    assert v["ready"] == v["claimable"] + v["refillable"] + v["blocked_by_files"]
    assert v["claimable"] == 1 and v["refillable"] == 1 and v["blocked_by_files"] == 1


def test_famine_alert_writes_decisions_once_per_hour(backlog, monkeypatch, tmp_path):
    backlog([])
    q = FakeQueue([])
    monkeypatch.setattr(plan, "_QUEUE_MOD", q)
    log = tmp_path / "decisions_log.md"
    monkeypatch.setattr(plan, "DECISIONS_LOG", log)

    res1 = plan.famine_alert(warn=True)
    assert res1["famine"] is True and res1["logged"] is True
    assert any("饥荒告警" in line for line in log.read_text(encoding="utf-8").splitlines())

    res2 = plan.famine_alert(warn=True)
    assert res2["logged"] is False, "同小时重复触发不许再写台账"
    assert q.journal and q.journal[0][0] == "famine"


def test_famine_state_triggers_when_claimable_zero_and_below_floor(backlog, monkeypatch):
    # 合同判据：claimable=0 且 ready<floor 即触发告警；refillable 还有货时 verdict 仍为 LOW。
    backlog([_item("b-001")])
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue([]))
    v = plan.supply_view(at="2026-12-07T10:08:00", floor=3)
    assert v["claimable"] == 0 and v["ready"] == 1 < 3
    assert plan.famine_state(v) is True
    assert v["verdict"] == "LOW"


# ------------------------------- health 与 refill 共用 ready（q-474）

def test_refill_wants_more_when_pending_blocked_by_files(backlog, monkeypatch):
    """现场复现：floor 8、8 条 pending 里有 2 条 files 被在跑任务挡住。

    health 按 claimable=6 + refillable=1 报 LOW（7/8），旧 plan_supply 按「pending 未排期=8」
    算出 want=0 → refill +0 静默。新口径必须 want=2、真把 backlog 那 1 条灌进来。
    """
    backlog([_item("b-001", files=["scripts/new.py"])])
    items = [{"id": "q-10", "status": "in_progress", "files": ["ops/a.py"]}]
    items += [{"id": f"q-{n}", "status": "pending", "files": ["ops/b.py"]} for n in range(11, 17)]
    items += [{"id": "q-18", "status": "pending", "files": ["ops/a.py"]},
              {"id": "q-19", "status": "pending", "files": ["ops/a.py"]}]
    fake = FakeQueue(items)
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)

    h = plan.pool_health(floor=8, at="2026-12-07T12:40:00")
    assert (h["claimable"], h["refillable"], h["ready"], h["blocked_by_files"]) == (6, 1, 7, 2)
    assert h["verdict"] == "LOW"

    rp = plan.refill_plan({"items": items}, floor=8)
    assert rp["ready"] == 6 and rp["gap"] == 2 and rp["want"] == 2
    assert [c["key"] for c in rp["cands"]] == ["backlog:b-001"], "LOW 的同一刻必须能补上货"


def test_refill_ready_matches_health_claimable_for_deferred_pending(backlog, monkeypatch):
    """pending 里混着 defer 未到点的：refill 的 ready 与 health 的 claimable 同一集合。"""
    backlog([_item("b-001"), _item("b-002")])
    # 时点同样相对基准造：health 显式喂 at，refill 只吃真实 now，两边必须看到「同一条还在等」。
    # 原来写死 12-07T12:40 对 22:40：过了 12-07 22:40，refill 眼里那条已到点 → ready 3 ≠ 2。
    at = plan.now()
    items = [{"id": f"q-{n}", "status": "pending", "files": []} for n in range(1, 3)]
    items.append({"id": "q-3", "status": "pending", "files": [],
                  "defer_until": _rel(at, hours=10)})
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue(items))

    h = plan.pool_health(floor=4, at=at)
    rp = plan.refill_plan({"items": items}, floor=4)
    assert h["claimable"] == rp["ready"] == 2, "defer 未到点的那条两边都不许算"
    assert h["ready"] == h["claimable"] + h["refillable"]
    assert rp["want"] == 2 and len(rp["cands"]) == 2


@pytest.mark.parametrize("horizon", HORIZONS)
def test_date_bomb_probe_deferred_count_holds_on_fake_clock(backlog, monkeypatch, capsys, horizon):
    """假日期探针：把 plan.now 钉到 horizon，三条原断言在新旧日期上都得成立。

    horizon 覆盖 12-07（原 fixture 的当天）/ 12-08 / 2027-01-01（远未来）。
    只钉 now 不改判据——若哪天有人在口径里偷偷塞真实时钟，这里会先炸。
    """
    monkeypatch.setattr(plan, "now", lambda: horizon)
    backlog([_item("b-001", status="queued", queued_as="q-1"), _item("b-002"), _item("b-003")])
    items = [{"id": "q-1", "status": "pending", "files": [],
              "defer_until": _rel(horizon, hours=10)},
             {"id": "q-2", "status": "pending", "files": []}]
    monkeypatch.setattr(plan, "_QUEUE_MOD", FakeQueue(items))

    h = plan.pool_health(floor=2)
    rp = plan.refill_plan({"items": items}, floor=2)
    assert h["deferred_queued"] == 1, f"{horizon}: 未到点那条必须被计入 deferred"
    assert h["claimable"] == rp["ready"] == 1, f"{horizon}: 未到点那条两边都不许算"
    assert rp["at"] == horizon, "refill 与 health 的基准必须同一时刻"

    rc = plan.cmd_health(plan.argparse.Namespace(floor=2))
    out = capsys.readouterr().out
    assert "defer 未到点 1 不计" in out, f"{horizon}: CLI 必须把 defer 条数打出来"


def test_refill_plan_reports_structural_shortage(backlog):
    """候选全被 files 相交挡住：want>0 但 cands=[]，blocked 必须逐条说清原因。"""
    backlog([
        _item("b-001", files=["ops/a.py"]),
        _item("b-002", files=["ops/b.py"]),
    ])
    q = {"items": [{"id": "q-10", "status": "in_progress", "files": ["ops/a.py", "ops/b.py"]}]}
    rp = plan.refill_plan(q, floor=3)
    assert rp["ready"] == 0 and rp["gap"] == 3 and rp["want"] == 3
    assert rp["cands"] == []
    reasons = {b["id"]: b["reason"] for b in rp["blocked"]}
    assert set(reasons) == {"b-001", "b-002"}
    assert all("files 与在跑" in r for r in reasons.values())


def test_cli_fill_prints_structural_shortage_instead_of_silent_zero(backlog, monkeypatch, capsys):
    """+0 不许静默：health 报 LOW 时必须打印「结构性无货」及逐条原因。"""
    backlog([_item("b-001", files=["ops/a.py"])])
    fake = FakeQueue([{"id": "q-10", "status": "in_progress", "files": ["ops/a.py"]}])
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)
    rc = plan.cmd_fill(plan.argparse.Namespace(floor=3, max=plan.DEFAULT_MAX_ADD,
                                               dry_run=False, allow_early=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert "PLAN +0" in out and "结构性无货" in out, out
    assert "b-001" in out and "files 与在跑" in out, out


def test_cli_fill_zero_when_floor_already_met_is_not_shortage(backlog, monkeypatch, capsys):
    """队列真够 floor 时 +0 不是缺货，别误报结构性无货。"""
    backlog([_item("b-001")])
    fake = FakeQueue([{"id": f"q-{n}", "status": "pending", "files": []} for n in range(1, 4)])
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)
    rc = plan.cmd_fill(plan.argparse.Namespace(floor=3, max=plan.DEFAULT_MAX_ADD,
                                               dry_run=False, allow_early=False))
    out = capsys.readouterr().out
    assert rc == 0 and "结构性无货" not in out and "够 floor" in out, out


# ------------------------------------------- F-12：队列损坏不得静默当空

class _BrokenQueue(FakeQueue):
    """load 直接抛 JSON 损坏，模拟 queue.json 被注入截断/坏 JSON。"""

    def load(self):
        raise json.JSONDecodeError("Expecting value", doc="<truncated>", pos=0)


def test_f12_broken_queue_is_error_not_famine(backlog, monkeypatch, capsys):
    """损坏被伪装成正常饥荒是最坏兜底：必须显式 WARN、非零退出，禁止输出 FAMINE/空队列口径。"""
    backlog([])
    monkeypatch.setattr(plan, "_QUEUE_MOD", _BrokenQueue([]))

    view = plan.supply_view()
    assert view["queue_error"], "view 必须带损坏标记"
    assert view["verdict"] == "ERROR", "损坏状态 verdict 不得是 FAMINE/LOW/OK"
    assert plan.famine_state(view) is False, "损坏不是饥荒，不得触发 FAMINE 告警"

    ns = plan.argparse.Namespace(floor=1)
    rc = plan.cmd_health(ns)
    out = capsys.readouterr().out
    assert rc == 2, "health 损坏必须非零退出"
    assert "WARN" in out and "队列读取失败" in out
    assert "FAMINE" not in out, "损坏状态禁止输出 FAMINE 口径"

    rc = plan.cmd_consistency(ns)
    out = capsys.readouterr().out
    assert rc == 2, "consistency 损坏必须非零退出"
    assert "WARN" in out and "CONSISTENT" not in out

    rc = plan.cmd_famine(plan.argparse.Namespace(warn=False))
    out = capsys.readouterr().out
    assert rc == 2, "famine 损坏必须非零退出"
    assert "FAMINE" not in out


# ------------------------------------------- F-03：幻影候选不计入 claimable

def test_f03_stale_phantom_not_counted_as_claimable(backlog, monkeypatch):
    """被标 stale 且登记文件仍全缺的死条目，不得计入 claimable（否则必 rc=3 STALE_OBJECT）。"""
    backlog([])
    items = [
        {"id": "q-901", "status": "pending", "files": ["gone/a.py"]},
        {"id": "q-902", "status": "pending", "files": ["live/b.py"]},
    ]
    fake = FakeQueue(items)
    fake.object_still_gone = lambda item: item["id"] == "q-901"
    monkeypatch.setattr(plan, "_QUEUE_MOD", fake)

    view = plan.supply_view()
    claim_ids = [i["id"] for i in view["_claimable_items"]]
    assert "q-902" in claim_ids and "q-901" not in claim_ids
    assert any(r["id"] == "q-901" and "对象已不存在" in r["reason"]
               for r in view["reasons"])

