"""tests/test_dispatcher_reap.py — q-470：reap↔reconcile 死循环

事故形状（2026-12-07 实测）：``reconcile_slots`` 按队列 in_progress 补登的槽位是
``pid=null, source=queue``，``reap_slots`` 拿它进 ``_pid_tree_alive(0)`` 得 False，
于是每 2~5 秒回收一次 → journal 写一条 reap + handoff 写一条假 finish → reconcile
再把同一条补登 → 无限循环。1.5 小时刷了 2434 条 reap，journal 到 3.4MB；
顺带把槽位里的真 pid 抹掉，队列认领时拿不到宿主，租约 holder_pid=0 只能按 120 分钟
硬线占着并发闸，后面来认领的 rc=7。

验收口径（本文件逐条钉死）：
1. 无宿主槽位（pid=null 且无句柄）reap 一轮不动、不写 finish、不记 reap；
2. reconcile → reap 连跑 3 轮，槽位条数稳定、journal 一条都不长；
3. 真有句柄的死槽位照旧回收（不许把修复写成「什么都不收」）；
4. 同一任务在 60 秒内被重复回收，journal 只留一条（带合并次数）。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _claimed_ago(minutes: float = 10) -> str:
    """认领时间跟着真实时钟走（q-601）。

    夹具里写死 ``"claimed_at": "2026-12-07T11:00:00"`` 曾是默认做法，但
    ``queue.lease_death`` 的 ``hard_line`` 是拿 ``datetime.now()`` 比的：那串时间跑过
    ``LEASE_MAX_MIN``（120 分钟）之后，同一批用例就被自己的时间戳判成「超时租约」，
    十几条断言一起变红，看起来像代码回归，实际是测试时钟炸弹（12:43 写、15:44 红）。
    """
    return (datetime.now() - timedelta(minutes=minutes)).isoformat(timespec="seconds")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dispatcher_reap_under_test", "ops/dispatcher.py")


class _Handoff:
    def __init__(self):
        self.records = []

    def record(self, entry):
        self.records.append(entry)
        return entry

    def git_commits(self, *a, **kw):
        return []


class _Journal:
    def __init__(self):
        self.rows = []

    def log(self, action, detail, target="", **kw):
        self.rows.append({"action": action, "detail": detail, "target": target, **kw})
        return {}


def _fake_siblings(monkeypatch):
    handoff, journal = _Handoff(), _Journal()
    monkeypatch.setattr(
        dp, "_sibling",
        lambda name: {"handoff": handoff, "journal": journal}[name],
    )
    return handoff, journal


class _Proc:
    def __init__(self, rc):
        self._rc = rc
        self.pid = 9001

    def poll(self):
        return self._rc


def _queue_items(n: int = 8) -> list[dict]:
    return [{"id": f"q-{444 + i}", "status": "in_progress",
             "claimed_by": f"tick:q-{444 + i}"} for i in range(n)]


def test_无宿主槽位不被回收(monkeypatch, tmp_path):
    """pid=null 且无句柄：没有进程可探，判不了死活，reap 必须原样留着。"""
    handoff, journal = _fake_siblings(monkeypatch)
    seen = []
    slots = [{"task": "q-444", "pid": None, "source": "queue",
              "claimed_by": "q-444", "ts_start": None}]

    alive = dp.reap_slots(slots, root=tmp_path, confirm_dead=0,
                          on_finish=lambda s, rc: seen.append((s.get("task"), rc)))

    assert alive == slots, "无宿主槽位被当成死槽回收 = 死循环的起点"
    assert handoff.records == [], "没有真正结束的进程，不许写 finish"
    assert journal.rows == [], "没有真正结束的进程，不许记 reap"
    assert seen == [], "假 finish 还会误算额度"


def test_reconcile与reap连跑三轮不刷journal(monkeypatch, tmp_path):
    """复现原循环：每轮 reconcile 补登 → reap 回收 → 下一轮再补登。修好后必须静默。"""
    handoff, journal = _fake_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_REAP_LOG_STATE", {})
    items = _queue_items(8)
    slots: list[dict] = []

    for _ in range(3):
        slots, notes = dp.reconcile_slots(slots, items)
        slots = dp.reap_slots(slots, root=tmp_path, confirm_dead=0)

    assert len(slots) == 8, "槽位账目必须稳定在 8 条（队列 8 条 in_progress）"
    assert all(not s.get("pending_claim") for s in slots)
    assert handoff.records == [], f"不允许假 finish：{handoff.records}"
    assert journal.rows == [], f"不允许 reap 刷盘：{journal.rows}"
    # 首轮补登各留一条 warn 是应该的（账目从无到有），第二轮起不该再有
    assert len(notes) <= 8


def test_有句柄的死槽位照旧回收(monkeypatch, tmp_path):
    """修复不许退化成「什么都不收」：poll 已返回、进程树也死的槽位必须收掉。"""
    handoff, journal = _fake_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_REAP_LOG_STATE", {})
    monkeypatch.setattr(dp, "_pid_tree_alive", lambda pid, not_before=None: False)
    seen = []
    slots = [{"task": "q-079", "pid": 4242, "log": "x.log",
              "ts_start": "2026-12-07T09:19:11", "_proc": _Proc(1)}]

    alive = dp.reap_slots(slots, root=tmp_path, confirm_dead=0,
                          on_finish=lambda s, rc: seen.append((s.get("task"), rc)))

    assert alive == []
    assert seen == [("q-079", 1)]
    assert len(handoff.records) == 1
    assert [r["action"] for r in journal.rows] == ["reap"]


def test_同一任务60秒内重复回收只记一条(monkeypatch, tmp_path):
    """即便真有连环崩溃，journal 也只留一条/分钟；被压掉的次数在下次落笔时合并。"""
    handoff, journal = _fake_siblings(monkeypatch)
    monkeypatch.setattr(dp, "_REAP_LOG_STATE", {})
    monkeypatch.setattr(dp, "_pid_tree_alive", lambda pid, not_before=None: False)

    for _ in range(4):
        dp.reap_slots([{"task": "q-470", "pid": 4242, "_proc": _Proc(0)}],
                      root=tmp_path, confirm_dead=0)

    reaps = [r for r in journal.rows if r["action"] == "reap"]
    assert len(reaps) == 1, f"60 秒窗口内应合并成一条：{len(reaps)}"

    # 窗口过去后再回收一次：把期间压掉的次数合并进新的一行，而不是丢掉证据
    dp._REAP_LOG_STATE["q-470"]["at"] -= dp.REAP_LOG_THROTTLE_SEC + 1
    dp.reap_slots([{"task": "q-470", "pid": 4242, "_proc": _Proc(0)}],
                  root=tmp_path, confirm_dead=0)
    reaps = [r for r in journal.rows if r["action"] == "reap"]
    assert len(reaps) == 2
    assert "期间又回收 3 次" in reaps[1]["detail"], reaps[1]["detail"]


# ── 死租约还回队列（q-470 ③）：reap 判死的 in_progress 不许把并发闸占满 ─────────────

def _queue_with(tmp_path, items):
    """临时队列库 + 只读桩：绝不碰生产 ops/queue.json，也不写黑板/journal。"""
    q = _load("queue_under_test", "ops/queue.py")
    store = tmp_path / "queue.json"
    store.write_text(json.dumps({"version": 1, "seq": 0, "items": items, "meta": {}},
                                ensure_ascii=False), encoding="utf-8")
    q.STORE, q.LOCK = store, tmp_path / ".queue.lock"
    q.board_leave = lambda task: None
    q.wake_dispatcher = lambda *a, **kw: None
    q.jlog = lambda *a, **kw: None
    return q, store


def _items_for_dead_lease():
    """8 条 in_progress：3 条活着（真持有进程），5 条僵尸（5 个可探的死 pid）。

    q-504 之后「没有 holder_pid」不再算死亡证据，所以这里的无宿主情形要单独测
    （见 test_无宿主槽位不许把在跑租约判死_q504），fixture 里僵尸全带可探死 pid。

    认领时间一律 `_claimed_ago()` 相对当前时钟（q-601）：全部落在硬线（120 分钟）以内，
    这样「活着的不动 / 死 pid 的放行」才是这批用例想测的判定，不会被时间线兜底抢答。
    """
    live = [5151, 5152, 5153]
    items = []
    for i, pid in enumerate(live):
        items.append({"id": f"q-905{i}", "status": "in_progress", "files": [],
                      "claimed_by": f"tick:q-905{i}", "holder_pid": pid,
                      "claimed_at": _claimed_ago(8)})
    items.append({"id": "q-900", "status": "in_progress", "files": [],
                  "claimed_by": "tick:q-900", "holder_pid": 4242,
                  "claimed_at": _claimed_ago(12)})
    items.append({"id": "q-901", "status": "in_progress", "files": [],
                  "claimed_by": "tick:q-901", "holder_pid": 4243,
                  "claimed_at": _claimed_ago(12)})
    for tid, pid in (("q-902", 4244), ("q-903", 4245), ("q-904", 4246)):
        items.append({"id": tid, "status": "in_progress", "files": [],
                      "claimed_by": f"tick:{tid}", "holder_pid": pid,
                      "claimed_at": _claimed_ago(12)})
    return items, live


def test_reap死租约还回队列_8条中5条僵尸后容量够(monkeypatch, tmp_path):
    """8 条 in_progress 里 5 条僵尸：还锁后 busy=3，可用容量 5（验收要求 ≥3）。"""
    handoff, journal = _fake_siblings(monkeypatch)
    items, live = _items_for_dead_lease()
    q, store = _queue_with(tmp_path, items)
    monkeypatch.setattr(q, "pid_alive", lambda pid: pid in set(live))
    monkeypatch.setattr(
        dp, "_sibling",
        lambda name: {"queue": q, "journal": journal, "handoff": handoff}[name],
    )
    dead_slots = [
        {"task": "q-900", "pid": 4242, "source": "handle"},
        {"task": "q-901", "pid": 4243, "source": "handle"},
        {"task": "q-902", "pid": None, "source": "queue", "stale": True},
        {"task": "q-903", "pid": None, "source": "queue"},
        {"task": "q-904", "pid": None, "source": "queue", "stale": True},
    ]
    released = dp.release_dead_leases(dead_slots)
    assert sorted(released) == ["q-900", "q-901", "q-902", "q-903", "q-904"]

    after = json.loads(store.read_text(encoding="utf-8"))["items"]
    by_id = {i["id"]: i for i in after}
    assert [i["id"] for i in after if i["status"] == "in_progress"] == \
        ["q-9050", "q-9051", "q-9052"]
    for tid in released:
        it = by_id[tid]
        assert it["status"] == "pending" and it["claimed_by"] is None
        assert it["holder_pid"] is None and it["stale"] == 1
        assert it["stale_log"][-1]["reason"].startswith("reap 二次确认")
    busy = dp.busy_count(after, [])
    assert busy == 3, f"僵尸租约没还干净：还剩 {busy} 条在跑"
    assert 8 - busy >= 3, "可用容量必须 ≥3（验收口径）"


def test_活着的持有进程不被还锁(monkeypatch, tmp_path):
    """判死是还锁的唯一理由：队列写着 holder 还活着（例如抢单方在干）就不许动。"""
    handoff, journal = _fake_siblings(monkeypatch)
    items, live = _items_for_dead_lease()
    q, store = _queue_with(tmp_path, items)
    monkeypatch.setattr(q, "pid_alive", lambda pid: pid in set(live))
    monkeypatch.setattr(
        dp, "_sibling",
        lambda name: {"queue": q, "journal": journal, "handoff": handoff}[name],
    )
    # 无宿主槽位指向的 q-9050 实际 by 5151 活着：不能替别人放锁
    released = dp.release_dead_leases([{"task": "q-9050", "pid": None, "source": "queue"}])
    assert released == []
    assert json.loads(store.read_text(encoding="utf-8"))["items"][0]["status"] == "in_progress"


def test_无宿主槽位不许把在跑租约判死_q504(monkeypatch, tmp_path):
    """pid=null 的补登槽 + holder_pid=None：只说明「无从判活」，绝不是死亡证据。

    2026-12-07 12:43 的真事故：q-477 正在做，reconcile 补登了一个 pid=null 的占位槽，
    ``release_dead_leases`` 把它当死租约，``release_dead_lease`` 里「claimed_by 自报本任务」
    那条直接放行——条目被清成 pending、槽位被抢，认领者收工时只能对 pending 写 done。
    现在事件线只认「120 分钟硬线」或「有 pid 且探死」，无宿主一律不动。

    q-601：认领时间改成「4 分钟前」相对当前时钟（原来是写死的 12:40）。写死的话，
    用例跑过 120 分钟硬线后自己就会走到 hard_line 分支放行，红得像是代码回归。
    """
    handoff, journal = _fake_siblings(monkeypatch)
    claimed_at = _claimed_ago(4)
    items = [{"id": "q-477", "status": "in_progress", "files": [],
              "claimed_by": "tick:q-477", "holder_pid": None,
              "claimed_at": claimed_at}]
    q, store = _queue_with(tmp_path, items)
    monkeypatch.setattr(q, "pid_alive", lambda pid: True)
    monkeypatch.setattr(
        dp, "_sibling",
        lambda name: {"queue": q, "journal": journal, "handoff": handoff}[name],
    )
    released = dp.release_dead_leases([{"task": "q-477", "pid": None, "source": "queue"},
                                       {"task": "q-477", "pid": 0, "source": "queue"}])
    assert released == []
    after = json.loads(store.read_text(encoding="utf-8"))["items"][0]
    assert after["status"] == "in_progress"
    assert after["claimed_by"] == "tick:q-477" and after["claimed_at"] == claimed_at
    assert "stale" not in after and "stale_log" not in after


def test_无宿主但过了硬线照放_q601(monkeypatch, tmp_path):
    """边界收紧（q-601）：无宿主不是死亡证据，但 120 分钟硬线仍是放行线。

    「无宿主一律不动」只对**硬线以内**成立。过了硬线就是防僵尸占位的兜底：否则一条
    认领时就探不到宿主的租约可以永久占满并发闸（q-470 的 8/8 rc=7 就是这么来的）。
    这条用例把边界钉死，免得以后有人为了修 q-504 把它读成「无宿主永远不动」。
    """
    handoff, journal = _fake_siblings(monkeypatch)
    items = [{"id": "q-906", "status": "in_progress", "files": [],
              "claimed_by": "tick:q-906", "holder_pid": None,
              "claimed_at": _claimed_ago(130)}]
    q, store = _queue_with(tmp_path, items)
    monkeypatch.setattr(q, "pid_alive", lambda pid: True)  # 探不到宿主，探活函数无关
    monkeypatch.setattr(
        dp, "_sibling",
        lambda name: {"queue": q, "journal": journal, "handoff": handoff}[name],
    )
    released = dp.release_dead_leases([{"task": "q-906", "pid": None, "source": "queue"}])
    assert released == ["q-906"], "过了 120 分钟硬线必须放回 pending"
    after = json.loads(store.read_text(encoding="utf-8"))["items"][0]
    assert after["status"] == "pending"
    assert after["claimed_by"] is None and after["holder_pid"] is None
    assert after["stale_log"][-1]["death"] == "hard_line", after["stale_log"][-1]

