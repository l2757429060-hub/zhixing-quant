"""ops/orchestrator.py 的单测：只算不做，所以能纯函数断言。"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("orchestrator_under_test", ROOT / "ops" / "orchestrator.py")
orch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(orch)

NOW = datetime(2026, 12, 6, 20, 0, 0)


def item(tid, status="pending", priority=3, files=(), defer_until=None, title=""):
    return {
        "id": tid,
        "title": title or tid,
        "status": status,
        "priority": priority,
        "files": list(files),
        "defer_until": defer_until,
        "created_at": "2026-12-06T10:00:00",
    }


def plan(items, **kw):
    """串行口径（CLAIM_SERIAL=True）：验证「同轮最多派 1 条」时的行为。

    这个 helper 故意强制 True，与模块当前常量解耦——`CLAIM_SERIAL` 是可回切的运维开关，
    线上翻 False 不该让这组历史用例红。默认值本身由 test_default_is_parallel_now 守。
    """
    base = dict(running_count=0, now=NOW, last_launch=NOW - timedelta(seconds=3600), launches_today=3)
    base.update(kw)
    old = orch.CLAIM_SERIAL
    orch.CLAIM_SERIAL = True
    try:
        return orch.plan(items, **base)
    finally:
        orch.CLAIM_SERIAL = old


def plan_without_serial(items, **kw):
    """关掉 CLAIM_SERIAL：用来验证「文件冲突 / 多槽选择」本身。"""
    old = orch.CLAIM_SERIAL
    orch.CLAIM_SERIAL = False
    try:
        return orch.plan(
            items,
            **dict(dict(running_count=0, now=NOW, last_launch=NOW - timedelta(seconds=3600),
                        launches_today=3), **kw),
        )
    finally:
        orch.CLAIM_SERIAL = old


def test_default_is_parallel_now():
    """2026-12-06 晚起线上默认改成并行：queue.claim 按 files 判冲突 + gitlock 兜底。"""
    assert orch.CLAIM_SERIAL is False
    out = orch.plan([item("a", files=["ops/a.py"]), item("b", files=["ops/b.py"]), item("c")],
                    running_count=0, now=NOW, last_launch=NOW - timedelta(seconds=3600),
                    launches_today=3, max_parallel=2)
    assert [j["id"] for j in out["launch"]] == ["a", "b"], "默认口径下两个槽都该填满"
    assert out["slots_free"] == 2


def test_undeclared_candidates_capped_by_parallel_limit():
    """未声明 files 任务不再全仓独占，但受无声明并发上限兜底：同轮最多派上限条。

    旧口径把一条空声明在跑/候选当成「碰全仓」，后续候选一律判冲突、全队串行
    （2026-12-07 q-478 空 files 饿死 7 槽）。新口径缺声明不独占，仅保留小并发上限
    防两条未声明任务互踩。
    """
    out = plan_without_serial([item("a"), item("b"), item("c")], max_parallel=3)
    assert [j["id"] for j in out["launch"]] == ["a", "b"]
    assert {"id": "c", "reason": "无 files 声明：未声明任务并发已达 2 路上限，排队等槽"} in out["hold"]


def test_empty_slots_launches_up_to_parallel():
    # CLAIM_SERIAL 生效：即使 2 个槽位空着、3 条待办，同轮也只派 1 条
    out = plan([item("a"), item("b"), item("c")])
    assert out["verdict"] == "launch"
    assert [j["id"] for j in out["launch"]] == ["a"]
    assert out["slots_free"] == 1
    assert any(h["id"] == "b" and "单认领" in h["reason"] for h in out["hold"])


def test_serial_flag_off_restores_multi_slot():
    items = [item("a", files=["ops/a.py"]), item("b", files=["ops/b.py"]), item("c")]
    out = plan_without_serial(items, max_parallel=2)
    assert [j["id"] for j in out["launch"]] == ["a", "b"]
    assert out["slots_free"] == 2


def test_priority_then_created_at_order():
    items = [item("late", priority=2, files=["ops/late.py"]),
             item("early", priority=1, files=["ops/early.py"]),
             item("same", priority=2, files=["ops/same.py"])]
    items[2]["created_at"] = "2026-12-06T09:00:00"
    out = plan_without_serial(items, max_parallel=3)
    assert [j["id"] for j in out["launch"]] == ["early", "same", "late"]


def test_file_conflict_moves_to_hold():
    """a 抢 queue.py 先选中，b 与它撞同一文件 → hold；c 未声明不再被独占挡下。

    新口径：已声明之间按真实路径重叠判冲突；未声明候选不被「全仓独占」连坐，
    只要无声明并发上限未满就可并行派出。
    """
    items = [item("a", files=["ops/queue.py"]), item("b", files=["ops/queue.py"]), item("c")]
    out = plan_without_serial(items)
    assert [j["id"] for j in out["launch"]] == ["a", "c"]
    assert {"id": "b", "reason": "文件与在跑/已选任务冲突：重叠 ['ops/queue.py']"} in out["hold"]


def test_conflict_with_running_task():
    items = [item("a", files=["strategy/x.py"]), item("run", status="in_progress", files=["strategy/x.py"])]
    out = plan(items)
    # 单认领约束先于文件冲突生效：有一条在跑，第二路根本 claim 不到
    assert out["verdict"] == "wait"
    assert "串行" in out["reason"]
    assert out["launch"] == []


def test_serial_claim_blocks_second_slot_even_with_free_files():
    """实测事故：两槽同时起，q-061 认领成功后第二路 claim 直接 BUSY 退出。"""
    items = [item("q-061", status="in_progress", files=["scripts/a.py"]), item("q-062", files=["requirements.txt"])]
    out = plan(items, running_count=2)
    assert out["verdict"] == "wait"
    assert out["launch"] == []
    assert out["slots_free"] == 0
    assert "CLAIM_SERIAL" in out["reason"]


def test_serial_claim_blocks_while_slot_is_booting():
    """worker 已起但还没 claim 的窗口里也不能再派：那一路同样会撞 BUSY。"""
    out = plan([item("a"), item("b")], running_count=1)
    assert out["verdict"] == "wait"
    assert out["launch"] == []


def test_slots_full_waits():
    out = plan([item("a")], running_count=2)
    assert out["verdict"] == "wait"
    assert out["launch"] == []


def test_有活就不等冷却():
    """2026-12-07 08:02：8 路同时自然收工后 600 秒冷却让 7 条可干干等。
    冷却只该在「队列没活」时防空转，有 pending 必须立刻补位。"""
    out = plan([item("a")], last_launch=NOW - timedelta(seconds=60))
    assert out["verdict"] == "launch"


def test_空闲槽位不受冷却约束_停了就接():
    """用户 2026-12-06 的原话：一个 agent 停了没有后续接着。

    只要还有别的 worker 在跑（running_count>0），空出来的槽就是「有人收工」，
    必须立刻补位，不能等 600 秒冷却；冷却只在 0 在跑时防空转。
    """
    out = plan_without_serial(
        [item("a", files=["ops/a.py"]), item("b", files=["ops/b.py"])],
        running_count=1,
        max_parallel=8,
        last_launch=NOW - timedelta(seconds=10),
        launches_today=5,
    )
    assert out["verdict"] == "launch"
    assert len(out["launch"]) == 2           # 两条文件不重叠，空槽一次补满
    assert out["slots_free"] == 7


def test_全空但有活立刻补位():
    """2026-12-07 08:02 实测：8 路同时自然收工 → 600 秒冷却 → 可干 7 条干等 10 分钟。
    冷却的本意是「没活时别狂开空 run」，队列里有 pending 就该立刻补。"""
    out = plan_without_serial(
        [item("a")], running_count=0, max_parallel=8,
        last_launch=NOW - timedelta(seconds=5), launches_today=1,
    )
    assert out["verdict"] == "launch"


def test_daily_cap_holds():
    out = plan([item("a")], launches_today=24, max_per_day=24)
    assert out["verdict"] == "hold"
    assert "上限" in out["reason"]


def test_deferred_items_are_not_launched():
    out = plan([item("later", defer_until="2026-12-07T08:00:00"), item("now")])
    assert [j["id"] for j in out["launch"]] == ["now"]
    assert out["hold"] == [{"id": "later", "reason": "defer 未到"}]


def test_all_deferred_is_idle():
    out = plan([item("later", defer_until="2026-12-07T08:00:00")])
    assert out["verdict"] == "idle"
    assert "defer" in out["reason"]


def test_empty_queue_is_idle():
    out = plan([])
    assert out["verdict"] == "idle"
    assert out["reason"] == "队列无待办"


def test_parallel_one_falls_back_to_single_slot():
    out = plan([item("a"), item("b")], max_parallel=1)
    assert out["slots_free"] == 1
    assert [j["id"] for j in out["launch"]] == ["a"]


def test_同一任务不派两路():
    """2026-12-07 实测：q-098、q-100 各被两路同时唤起（槽位里同名两条）。

    两路都从 pending 起步，一路 claim 成功、另一路 BUSY 白烧一次预算。
    修法：plan 拿到 slot_tasks 后，同 id 的待办不再进候选，只进 hold。
    """
    items = [item("q-081", files=["reports/a.md"]), item("q-082", files=["reports/b.md"])]
    out = plan_without_serial(items, max_parallel=8, slot_tasks=["q-081"])
    assert [j["id"] for j in out["launch"]] == ["q-082"]
    assert any(h["id"] == "q-081" and "同一" in h["reason"] for h in out["hold"])


def test_任务少于槽位时其余槽不派():
    """槽位 8 个、可干 2 条：只派 2 路，不许凑数。"""
    items = [item("a", files=["reports/a.md"]), item("b", files=["reports/b.md"])]
    out = plan_without_serial(items, max_parallel=8)
    assert [j["id"] for j in out["launch"]] == ["a", "b"]
    assert out["slots_free"] == 8
    assert out["verdict"] == "launch"


def test_槽位占用全部候选时只等待():
    items = [item("q-081", files=["reports/a.md"])]
    out = plan_without_serial(items, max_parallel=8, slot_tasks=["q-081"])
    assert out["launch"] == []
    assert out["verdict"] == "idle"
    assert any(h["id"] == "q-081" and "同一" in h["reason"] for h in out["hold"])


def test_daily_budget_scales_with_backlog():
    assert orch.daily_budget(NOW, 0) == 48
    assert orch.daily_budget(NOW, 3) == 68
    assert orch.daily_budget(NOW, 6) == 88
    assert orch.daily_budget(NOW, 99) == 128


def test_plan_auto_budget_uses_backlog():
    items = [item(f"q{i}", priority=1) for i in range(6)]
    out = plan(items, launches_today=30)
    assert out["budget"] == 88
    assert out["verdict"] == "launch"


def test_plan_auto_budget_holds_when_backlog_small():
    out = plan([item("a")], launches_today=60)
    assert out["budget"] == 55
    assert out["verdict"] == "hold"
    assert "55" in out["reason"]


def test_fixed_budget_still_wins_when_explicit():
    out = plan([item("a"), item("b")], launches_today=5, max_per_day=6)
    assert out["budget"] == 6
    assert out["verdict"] == "launch"


def test_刚派过的任务在租约内不再派第二路():
    """q-102 三路重派的真因：第一路 claim BUSY 秒退，槽位回收，下一轮体检又派。

    槽位（slot_tasks）只覆盖「进程活着」，覆盖不了「派出去就崩退」。
    """
    out = plan_without_serial(
        [item("q-102", priority=2)],
        running_count=0,
        max_parallel=8,
        assigned_at={"q-102": (NOW - timedelta(seconds=30)).isoformat(timespec="seconds")},
    )
    assert out["launch"] == []
    assert out["verdict"] == "idle"
    assert any(h["id"] == "q-102" and "租约" in h["reason"] for h in out["hold"])


def test_租约过期后照常发放():
    out = plan_without_serial(
        [item("q-102", priority=2)],
        running_count=0,
        max_parallel=8,
        last_launch=NOW - timedelta(seconds=3600),
        assigned_at={"q-102": (NOW - timedelta(seconds=900)).isoformat(timespec="seconds")},
    )
    assert [j["id"] for j in out["launch"]] == ["q-102"]


def test_派工秒退无槽位_120秒后允许重试_不让限流锁死统筹():
    """q-882 实测：07:16 派工即撞 710022004，没有 slot/in_progress。

    600 秒租约会让真统筹一直派不出去；无槽位且已过 120 秒应视为空派，允许重试。
    """
    out = plan_without_serial(
        [item("q-882", priority=1)],
        running_count=0,
        max_parallel=8,
        last_launch=NOW - timedelta(seconds=3600),
        assigned_at={"q-882": (NOW - timedelta(seconds=180)).isoformat(timespec="seconds")},
    )
    assert [j["id"] for j in out["launch"]] == ["q-882"]


def test_派工后30秒无槽位仍按租约挡住_防同轮双开():
    out = plan_without_serial(
        [item("q-102", priority=2)],
        running_count=0,
        max_parallel=8,
        last_launch=NOW - timedelta(seconds=3600),
        assigned_at={"q-102": (NOW - timedelta(seconds=30)).isoformat(timespec="seconds")},
    )
    assert out["launch"] == []
    assert any(h["id"] == "q-102" and "租约" in h["reason"] for h in out["hold"])


def test_没被派过的任务不受租约影响():
    out = plan_without_serial(
        [item("a", files=["ops/a.py"]), item("b", files=["ops/b.py"])],
        running_count=0,
        max_parallel=8,
        assigned_at={"b": (NOW - timedelta(seconds=20)).isoformat(timespec="seconds")},
    )
    assert [j["id"] for j in out["launch"]] == ["a"]


def test_undeclared_candidate_launches_alongside_declared_running():
    """q-478 事故回归快照：q-086 已声明 files 在跑，q-102 的 files 为空。

    新口径：缺声明 ≠ 全仓独占，在跑任务没主张 q-102 要动的任何路径，q-102 不该被
    永久阻塞；plan 应把它放出，而不是整条队饿死在「独占」误判上。
    """
    items = [
        item("q-086", status="in_progress", files=["reports/quarterly_alpha_permutation_2026.md"]),
        item("q-102", priority=2),
    ]
    out = plan_without_serial(items, running_count=1, max_parallel=8)
    assert [j["id"] for j in out["launch"]] == ["q-102"]


def test_同轮重复候选只派一路():
    """队列里同一个 task id 出现两条（重复登记/回填/审计重入）时，不能各占一个槽。

    旧逻辑把两条都当候选，同一轮给同一个 id 起两路 tick：一路 claim 成功，
    另一路 claim 必然 BUSY 秒退——这就是 2026-12-07 q-131（pid 17212/10588）、
    q-141（12856/28064）双开的形状。
    """
    items = [
        item("q-dupe", priority=2, files=["ops/a.py"]),
        item("q-dupe", priority=2, files=["ops/a.py"]),
        item("q-other", priority=2, files=["ops/b.py"]),
    ]
    out = plan_without_serial(items, max_parallel=8)
    assert [j["id"] for j in out["launch"]] == ["q-dupe", "q-other"]
    assert [h["id"] for h in out["hold"] if "多条" in h["reason"]] == ["q-dupe"]


def test_同轮重复候选在单认领下也只派一条():
    """CLAIM_SERIAL=True 时同 id 重复同样只算一条，不能被重复条目顶掉别的任务。"""
    items = [
        item("q-dupe", priority=2, files=["ops/a.py"]),
        item("q-dupe", priority=2, files=["ops/a.py"]),
        item("q-b", priority=3, files=["ops/b.py"]),
    ]
    out = plan(items, max_parallel=8)
    assert [j["id"] for j in out["launch"]] == ["q-dupe"]
    assert any(h["id"] == "q-b" and "单认领" in h["reason"] for h in out["hold"])


def test_队列在跑的同一id不再当候选():
    """同 id 既 in_progress 又留下一条 pending 残条：残条不许再派一路。"""
    items = [
        item("q-run", status="in_progress", files=["ops/run.py"]),
        item("q-run", files=["ops/run.py"]),
        item("q-next", files=["ops/next.py"]),
    ]
    out = plan_without_serial(items, running_count=1, max_parallel=8)
    assert [j["id"] for j in out["launch"]] == ["q-next"]
    assert any(h["id"] == "q-run" and "同一" in h["reason"] for h in out["hold"])


def test_p5_limited_to_one_slot_in_daytime():
    """2026-12-07 复盘：白天 P5 只留 1 路补位，其余攒到夜里。

    今日 46% 的产出是 P4/P5 边角料——那是系统为了把 8 个槽填满而刷出来的。
    """
    items = [item("q-a", priority=2, files=("a.py",))]
    for k in range(1, 4):
        items.append(item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)))
    rep = plan_without_serial(items, running_count=0, max_parallel=8)
    ids = [i["id"] for i in rep["launch"]]
    assert "q-a" in ids
    assert len([i for i in ids if i.startswith("q-p5")]) == 1
    held = {h["id"] for h in rep["hold"] if "P5" in h["reason"]}
    assert held == {"q-p5-2", "q-p5-3"}


def test_p5_two_slots_when_nothing_but_p5_and_slots_empty():
    """q-292 空槽例外：可干全是 P5、槽位明显空着（running ≤ max-2）时放 2 条。"""
    items = [item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)) for k in range(1, 5)]
    rep = plan_without_serial(items, running_count=0, max_parallel=8)
    ids = [i["id"] for i in rep["launch"]]
    assert ids == ["q-p5-1", "q-p5-2"]
    held = {h["id"] for h in rep["hold"] if "P5" in h["reason"]}
    assert held == {"q-p5-3", "q-p5-4"}
    assert any("最多 2 路" in h["reason"] for h in rep["hold"])


def test_p5_two_slots_counts_running_p5_not_just_running_count():
    """已经 1 条 P5 在跑时，例外只让总 P5 到 2：再放 1 条，不是 2 条。"""
    items = [item("q-p5-run", status="in_progress", priority=5, files=("run.py",))]
    items += [item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)) for k in range(1, 4)]
    rep = plan_without_serial(items, running_count=1, max_parallel=8)
    ids = [i["id"] for i in rep["launch"]]
    assert ids == ["q-p5-1"]
    assert {h["id"] for h in rep["hold"] if "P5" in h["reason"]} == {"q-p5-2", "q-p5-3"}


def test_p5_two_slots_even_if_running_is_other_priority():
    """在跑的是普通任务（running_low=0）时，2 条 P5 都算补位，仍受总数 2 的约束。"""
    items = [item("q-run", status="in_progress", priority=2, files=("run.py",))]
    items += [item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)) for k in range(1, 4)]
    rep = plan_without_serial(items, running_count=1, max_parallel=8)
    assert [i["id"] for i in rep["launch"]] == ["q-p5-1", "q-p5-2"]
    assert {h["id"] for h in rep["hold"] if "P5" in h["reason"]} == {"q-p5-3"}


def test_p5_single_slot_when_only_one_slot_left():
    """只剩 1 个空槽（running=7/8）时不留例外：仍只放 1 条 P5。"""
    items = [item(f"q-run-{k}", status="in_progress", priority=2, files=(f"r{k}.py",))
             for k in range(7)]
    items += [item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)) for k in range(1, 4)]
    rep = plan_without_serial(items, running_count=7, max_parallel=8)
    assert [i["id"] for i in rep["launch"]] == ["q-p5-1"]
    assert {h["id"] for h in rep["hold"] if "P5" in h["reason"]} == {"q-p5-2", "q-p5-3"}


def test_p5_exception_needs_all_p5_no_high_candidate():
    """还有高优先级活时不留例外：先派高危/正常活，P5 仍只 1 条。"""
    items = [item("q-hi", priority=2, files=("hi.py",))]
    items += [item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)) for k in range(1, 4)]
    rep = plan_without_serial(items, running_count=0, max_parallel=8)
    ids = [i["id"] for i in rep["launch"]]
    assert "q-hi" in ids
    assert len([i for i in ids if i.startswith("q-p5")]) == 1


def test_p5_not_limited_at_night():
    """00:00-07:00 是批跑窗口，P5 全开——它们本来就是夜里的活。"""
    night = datetime(2026, 12, 7, 3, 0, 0)
    items = [item(f"q-p5-{k}", priority=5, files=(f"p{k}.py",)) for k in range(1, 5)]
    rep = plan_without_serial(items, running_count=0, max_parallel=8, now=night)
    assert len(rep["launch"]) == 4
