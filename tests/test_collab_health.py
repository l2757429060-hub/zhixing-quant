"""ops/collab_health.py 单测（q-393）。

协作六指标是「唯一验收口径」，口径算错比不报更贵：报个漂亮数字会让人以为协作修好了。
所以这里重点盖两类最容易被糊弄的地方——**槽位准确率**（slots 空 vs slots 缺失必须区分）
与**供断时长**（稀疏采样下封顶、夜间不计、最后一条不计）；其余指标盖「缺数据给 unknown」。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import collab_health as ch


def _items(*statuses: tuple[str, str]) -> list[dict]:
    return [{"id": i, "status": s, "title": f"标题 {i}"} for i, s in statuses]


# ---------------------------------------------------------------- 1 槽位准确率


def test_slot_accuracy_full_match():
    slots = [{"task": "q-1", "pid": 1}, {"task": "q-2", "pid": 2}]
    items = _items(("q-1", "in_progress"), ("q-2", "in_progress"))
    m = ch.slot_accuracy(slots, items)
    assert m["status"] == "ok"
    assert m["value"] == 100.0
    assert m["raw"]["matched"] == 2


def test_slot_accuracy_empty_slots_is_measured_zero_not_unknown():
    """q-392 形态：slots 写成 []、队列有 4 条在跑 —— 这是 0% 坏账，不是「没数据」。"""
    items = _items(("q-1", "in_progress"), ("q-2", "in_progress"),
                   ("q-3", "in_progress"), ("q-4", "in_progress"))
    m = ch.slot_accuracy([], items)
    assert m["value"] == 0.0
    assert m["status"] == "bad"
    assert "记账丢失" in m["evidence"]


def test_slot_accuracy_missing_file_is_unknown():
    m = ch.slot_accuracy(None, _items(("q-1", "in_progress")))
    assert m["value"] is None
    assert m["status"] == ch.UNKNOWN
    assert "无法判定" in m["evidence"]


def test_slot_accuracy_partial_counts_denominator_by_queue():
    """分母认队列：槽位里多记了别的任务也不该把分子抬过 100%。"""
    slots = [{"task": "q-1"}, {"task": "q-9"}]      # q-9 不在队列在跑
    items = _items(("q-1", "in_progress"), ("q-2", "in_progress"))
    m = ch.slot_accuracy(slots, items)
    assert m["value"] == 50.0
    assert m["status"] == "bad"
    assert "多出队列没有的任务" in m["evidence"]


def test_slot_accuracy_both_empty_is_consistent():
    m = ch.slot_accuracy([], _items(("q-1", "done")))
    assert m["value"] == 100.0
    assert m["status"] == "ok"


def test_load_slots_missing_and_broken(tmp_path: Path):
    assert ch.load_slots(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert ch.load_slots(bad) is None
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    assert ch.load_slots(empty) == []          # 空列表是有效读数，不是 unknown


# ---------------------------------------------------------------- 2 有效工时率


def test_effective_rate_counts_only_claimed_minutes():
    sessions = [
        {"task": "q-1", "minutes": 20, "claimed": True},
        {"task": "q-2", "minutes": 20, "claimed": False},
    ]
    m = ch.effective_rate(sessions)
    assert m["value"] == 50.0
    assert m["status"] == "bad"
    assert "q-2" in m["evidence"]


def test_effective_rate_unknown_without_sessions():
    m = ch.effective_rate([])
    assert m["value"] is None
    assert m["status"] == ch.UNKNOWN


def test_tick_sessions_pair_by_task_not_pid():
    rows = [
        {"ts": "2026-12-07T09:26:45", "actor": "dispatcher:15088", "task": "q-393",
         "action": "launch", "detail": "→ pid 32124"},
        {"ts": "2026-12-07T09:27:23", "actor": "tick:q-393", "task": "q-393",
         "action": "claim", "pid": 12348},
        {"ts": "2026-12-07T09:40:00", "actor": "tick:q-393", "task": "q-393",
         "action": "done", "pid": 12348},
    ]
    s = ch.tick_sessions(rows, now=datetime(2026, 12, 7, 10, 0))
    assert len(s) == 1
    assert s[0]["claimed"] is True
    assert s[0]["closed_by"] == "closing"
    assert s[0]["minutes"] == pytest.approx(13.25, abs=0.5)


def test_tick_sessions_cap_runaway_lease():
    rows = [{"ts": "2026-12-07T00:00:00", "actor": "dispatcher:1", "task": "q-x",
             "action": "launch"}, ]
    s = ch.tick_sessions(rows, now=datetime(2026, 12, 7, 12, 0))
    assert s[0]["minutes"] == ch.SESSION_CAP_MIN
    assert s[0]["closed_by"] == "cap"
    assert s[0]["claimed"] is False


# ---------------------------------------------------------------- 3 供断时长


def _t(hour: int, minute: int) -> datetime:
    return datetime(2026, 12, 7, hour, minute)


def test_idle_minutes_counts_gap_between_samples():
    samples = [
        (_t(9, 0), 0, 3),
        (_t(9, 10), 0, 3),
        (_t(9, 20), 5, 3),      # 有活可干 → 不算
        (_t(9, 30), 0, 8),      # 槽位打满 → 不算
    ]
    m = ch.idle_minutes(samples, limit=8)
    assert m["value"] == 20.0        # 9:00→9:10 与 9:10→9:20 两段，各 10 分钟
    assert m["raw"]["idle_samples"] == 2


def test_idle_minutes_caps_single_gap():
    samples = [(_t(9, 0), 0, 2), (_t(12, 0), 0, 2)]   # 间隔 180 分钟
    m = ch.idle_minutes(samples, limit=8, max_gap_min=30)
    assert m["value"] == 30.0
    assert m["status"] == "ok"


def test_idle_minutes_ignores_night_batch_window():
    samples = [(_t(2, 0), 0, 1), (_t(2, 30), 0, 1), (_t(3, 0), 0, 1),
               (_t(5, 0), 0, 1)]
    m = ch.idle_minutes(samples, limit=8)
    assert m["value"] == 0.0        # 夜间两段跳过，02:30→03:00 也跳过
    assert m["raw"]["idle_samples"] == 0


def test_idle_minutes_unknown_when_sampling_too_sparse():
    m = ch.idle_minutes([(_t(9, 0), 0, 1)], limit=8)
    assert m["value"] is None
    assert m["status"] == ch.UNKNOWN


def test_idle_minutes_low_coverage_reports_floor_not_ok():
    """心跳只记状态变化：覆盖不到一半时 0 分钟只能当下限，不许报达标。"""
    samples = [(_t(9, 0), 0, 2), (_t(9, 10), 0, 2)]
    m = ch.idle_minutes(samples, limit=8, window_minutes=570)
    assert m["value"] == 10.0
    assert m["status"] == "warn"
    assert m["display"].startswith("≥")
    assert m["raw"]["coverage"] < 0.5


def test_build_idle_samples_skips_rows_without_claimable():
    rows = [
        {"ts": "2026-12-07T09:00:00", "action": "wait", "claimable": 0},
        {"ts": "2026-12-07T09:10:00", "action": "hold"},              # 缺 claimable → 跳过
        {"ts": "2026-12-07T09:20:00", "action": "launch", "claimable": 4},
    ]
    sessions = [{"start": "2026-12-07T09:05:00", "end": "2026-12-07T09:25:00"}]
    samples = ch.build_idle_samples(rows, sessions, limit=8)
    assert len(samples) == 2
    assert samples[0][2] == 0        # 09:00 会话还没起
    assert samples[1][2] == 1        # 09:20 会话仍在窗内


# ---------------------------------------------------------------- 4 白干


def test_wasted_work_does_not_self_count_task_title():
    """「白干」两个字出现在任务标题的 add/claim 行里，不能被算成一次白干。"""
    rows = [
        {"ts": "2026-12-07T09:26:30", "action": "add", "detail": "协作指标……冲突白干"},
        {"ts": "2026-12-07T09:27:23", "action": "claim", "detail": "…冲突白干（by tick）"},
        {"ts": "2026-12-07T09:26:55", "action": "warn", "detail": "slot_task_mismatch｜派出 q-393，实际认领 无"},
        {"ts": "2026-12-07T07:25:14", "action": "warn", "detail": "先改后认领撞车：q-281 被 q-280 认领"},
    ]
    m = ch.wasted_work(rows)
    assert m["value"] == 2
    assert m["raw"] == {"mismatch": 1, "conflict": 1, "claim_refused": 0, "test_noise": 0}
    assert m["status"] == "bad"


def test_wasted_work_counts_claim_refused_separately():
    """claim_refused 进白干率分子，且 raw 里单列；标题里带这三个字的 add/claim 行不算。"""
    rows = [
        {"ts": "2026-12-07T12:37:00", "action": "claim_refused",
         "detail": "并发已满 8/8｜caller=tick:q-475", "target": "q-475"},
        {"ts": "2026-12-07T12:38:00", "action": "claim_refused",
         "detail": "文件冲突 BUSY q-160｜caller=tick:q-476", "target": "q-476"},
        {"ts": "2026-12-07T09:26:55", "action": "warn", "detail": "slot_task_mismatch｜派出 q-393"},
        {"ts": "2026-12-07T09:26:30", "action": "add", "detail": "补 claim_refused 事件并计入白干率"},
        {"ts": "2026-12-07T09:27:23", "action": "claim", "detail": "补 claim_refused…（by tick）"},
    ]
    m = ch.wasted_work(rows)
    assert m["value"] == 3
    assert m["raw"] == {"mismatch": 1, "conflict": 0, "claim_refused": 2, "test_noise": 0}
    assert m["status"] == "bad"
    assert "claim 被拒 2 次" in m["evidence"]
    assert "12:38" in m["evidence"]          # 最近被拒那条带进证据，方便追溯


def test_wasted_work_refused_only_is_bad():
    """只有被拒、没有 mismatch：也必须判不达标——被唤起却拿不到活就是白干。"""
    rows = [{"ts": "2026-12-07T12:39:00", "action": "claim_refused",
             "detail": "黑板撞车 q-777｜caller=tick:q-475", "target": "q-475"}]
    m = ch.wasted_work(rows)
    assert m["value"] == 1 and m["status"] == "bad"


def test_wasted_work_unknown_on_empty_journal():
    assert ch.wasted_work([])["status"] == ch.UNKNOWN


def test_wasted_work_excludes_test_gitlock_events():
    """测试直跑 gitlock 落进生产 journal 的假事件（q-488）不进白干率分子，但要在 raw 里报数。"""
    rows = [
        # 测试构造僵尸锁后 acquire 触发回收：actor=manual、reason=acquire（真 tick 一律 --by 署名）
        {"ts": "2026-12-07T12:24:39", "action": "gitlock_reclaim", "actor": "manual",
         "detail": "强制回收写锁（pid 999999，持锁 218809480s 超过强制回收线 600s，触发场景 acquire）"},
        # 测试把 reason 直接传成 test：最硬标记
        {"ts": "2026-12-07T12:53:31", "action": "gitlock_reclaim", "actor": "manual",
         "detail": "强制回收写锁（pid 999999，…，触发场景 test）"},
        {"ts": "2026-12-07T12:50:00", "action": "gitlock", "actor": "manual",
         "detail": "拿到写锁（holder pid 38568）"},
        # 真 tick 的 gitlock 事件不能误伤
        {"ts": "2026-12-07T12:49:58", "action": "gitlock", "actor": "tick:q-461",
         "detail": "拿到写锁（holder pid 38568）"},
        {"ts": "2026-12-07T12:40:00", "action": "gitlock_reclaim", "actor": "tick:q-470",
         "detail": "强制回收写锁（pid 23456，…，触发场景 acquire）"},
        # 测试制造的假事件本身不带 warn，但混进来一条带「撞车」字样的 warn 也必须剔除
        {"ts": "2026-12-07T12:41:00", "action": "gitlock_warn", "actor": "manual",
         "detail": "持有者已退出，撞车 3 次，触发场景 test"},
        # 真白干照算
        {"ts": "2026-12-07T12:37:00", "action": "claim_refused",
         "detail": "并发已满 8/8｜caller=tick:q-475", "target": "q-475"},
    ]
    m = ch.wasted_work(rows)
    assert m["value"] == 1, "只剩真 claim_refused 一条；测试假事件全剔除"
    assert m["raw"] == {"mismatch": 0, "conflict": 0, "claim_refused": 1, "test_noise": 3}
    assert "已剔除测试假事件 3 条" in m["evidence"]


def test_is_test_gitlock_event_matrix():
    """判定矩阵：只认 gitlock 家族动作，且必须带 test/acquire-without-by 标记。"""
    assert ch.is_test_gitlock_event({"action": "gitlock_reclaim", "actor": "manual",
                                     "detail": "…触发场景 test）"}) is True
    assert ch.is_test_gitlock_event({"action": "gitlock", "actor": "manual",
                                     "detail": "拿到写锁（holder pid 38568）"}) is False
    assert ch.is_test_gitlock_event({"action": "gitlock_reclaim", "actor": "tick:q-470",
                                     "detail": "…触发场景 acquire…"}) is False, "tick 署名的回收是真事件"
    assert ch.is_test_gitlock_event({"action": "warn", "actor": "manual",
                                     "detail": "…触发场景 test…"}) is False, "非 gitlock 家族动作不在此过滤范围"


# ---------------------------------------------------------------- 5 吞吐


def test_throughput_counts_done_rows_by_day():
    rows = [
        {"ts": "2026-12-07T08:00:00", "action": "done"},
        {"ts": "2026-12-07T09:00:00", "action": "done"},
        {"ts": "2026-12-06T23:00:00", "action": "done"},
    ]
    m = ch.throughput(rows, "2026-12-07", "2026-12-06")
    assert m["value"] == 2
    assert m["raw"]["prev"] == 1
    assert m["status"] == "bad"


def test_throughput_unknown_on_empty_journal():
    assert ch.throughput([], "2026-12-07")["status"] == ch.UNKNOWN


# ---------------------------------------------------------------- 6 复燃


def test_reopen_count_flags_later_near_duplicate():
    items = [
        {"id": "q-332", "status": "done", "title": "可干口径只认 defer_until（q-332）",
         "created_at": "2026-12-07T07:00:00", "finished_at": "2026-12-07T08:00:00"},
        {"id": "q-393", "status": "pending", "title": "可干口径只认 defer_until（补 not_before）（q-393）",
         "created_at": "2026-12-07T09:00:00"},
        {"id": "q-500", "status": "pending", "title": "写一份 A 股行业轮动月报",
         "created_at": "2026-12-07T09:30:00"},
    ]
    m = ch.reopen_count(items)
    assert m["value"] == 1
    assert m["raw"]["pairs"][0][0] == "q-393"
    assert "启发式" in m["evidence"]


def test_reopen_count_ignores_task_created_before_close():
    items = [
        {"id": "q-1", "status": "done", "title": "槽位账目丢失（q-1）",
         "created_at": "2026-12-07T07:00:00", "finished_at": "2026-12-07T08:00:00"},
        {"id": "q-2", "status": "pending", "title": "槽位账目丢失（q-2）",
         "created_at": "2026-12-07T06:00:00"},      # 早于关闭 → 不是复燃
    ]
    m = ch.reopen_count(items)
    assert m["value"] == 0


def test_reopen_count_unknown_without_closed_items():
    m = ch.reopen_count([{"id": "q-1", "status": "pending", "title": "x"}])
    assert m["status"] == ch.UNKNOWN


# q-494：q-461 把 queue.py drop 改成软删除，条目留在 items 里写 status=dropped。
# 只看 done/failed 时这些条目对指标完全不可见 → 同批探针反复补货，复燃率恒 0。


def test_reopen_count_counts_dropped_as_closed():
    """被剔除（dropped）的活也算已关闭：之后同题重开必须能被数出来（不再恒 0）。"""
    items = [
        {"id": "q-459", "status": "dropped", "title": "核查工作区临时脚本归属并提出处置建议（q-459）",
         "created_at": "2026-12-07T09:00:00", "closed_at": "2026-12-07T12:12:05"},
        {"id": "q-463", "status": "dropped", "title": "核查工作区临时脚本归属并提出处置建议（q-463）",
         "created_at": "2026-12-07T11:50:00", "closed_at": "2026-12-07T12:12:05"},
        {"id": "q-500", "status": "pending", "title": "核查工作区临时脚本归属并提出处置建议（q-500）",
         "created_at": "2026-12-07T13:00:00"},
    ]
    m = ch.reopen_count(items)
    assert m["value"] == 1, "dropped 之后同题重开必须计 1，而不是 0"
    assert m["raw"]["dropped"] == 2
    assert "含 dropped 2 条" in m["evidence"]
    assert "q-500" in m["evidence"]


def test_reopen_count_dropped_after_open_is_not_reopen():
    """剔除晚于新建：先有活、后被剔除，不算复燃（方向只认「关闭之后又新建」）。"""
    items = [
        {"id": "q-1", "status": "dropped", "title": "槽位账目丢失（q-1）",
         "created_at": "2026-12-07T07:00:00", "closed_at": "2026-12-07T12:00:00"},
        {"id": "q-2", "status": "pending", "title": "槽位账目丢失（q-2）",
         "created_at": "2026-12-07T11:00:00"},
    ]
    assert ch.reopen_count(items)["value"] == 0


def test_reopen_count_prefers_closed_at_over_claimed_at():
    """关闭时刻取 closed_at：认领后、关闭前新建的同题任务不算复燃（旧代码退到 claimed_at 会误判）。"""
    items = [
        {"id": "q-1", "status": "done", "title": "成本口径统一（q-1）",
         "created_at": "2026-12-07T06:00:00", "claimed_at": "2026-12-07T07:00:00",
         "closed_at": "2026-12-07T12:00:00"},
        {"id": "q-2", "status": "pending", "title": "成本口径统一（q-2）",
         "created_at": "2026-12-07T10:00:00"},      # 关闭前新建 → 不是复燃
    ]
    m = ch.reopen_count(items)
    assert m["value"] == 0
    assert m["raw"]["closed"] == 1 and m["raw"]["opened"] == 1


def test_reopen_count_raw_and_unknown_evidence_mention_dropped():
    """unknown 分支也要把 closed/dropped 计数带出来，否则「没数据」和「全是剔除」分不开。"""
    m = ch.reopen_count([{"id": "q-1", "status": "dropped", "title": "x",
                          "closed_at": "2026-12-07T12:00:00"}])
    assert m["status"] == ch.UNKNOWN
    assert m["raw"] == {"closed": 1, "opened": 0, "dropped": 1, "pairs": []}
    assert "dropped 1 条" in m["evidence"]


# ---------------------------------------------------------------- 端到端


@pytest.fixture()
def fixture_paths(tmp_path: Path) -> dict[str, Path]:
    journal = tmp_path / "journal.jsonl"
    rows = [
        {"ts": "2026-12-07T09:26:45", "actor": "dispatcher:15088", "task": "q-393", "action": "launch"},
        {"ts": "2026-12-07T09:26:55", "actor": "dispatcher:15088", "action": "warn",
         "detail": "slot_task_mismatch｜派出 q-394，实际认领 无"},
        {"ts": "2026-12-07T09:27:23", "actor": "tick:q-393", "task": "q-393", "action": "claim"},
        {"ts": "2026-12-07T09:30:00", "actor": "tick:q-393", "task": "q-393", "action": "done"},
    ]
    journal.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    dispatcher = tmp_path / "dispatcher.jsonl"
    drows = [
        {"ts": "2026-12-07T09:20:00", "action": "wait", "claimable": 0},
        {"ts": "2026-12-07T09:30:00", "action": "wait", "claimable": 2},
    ]
    dispatcher.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in drows) + "\n", encoding="utf-8")
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"version": 1, "items": _items(("q-393", "done"))}), encoding="utf-8")
    slots = tmp_path / "slots.json"
    slots.write_text("[]", encoding="utf-8")
    return {"journal": journal, "dispatcher": dispatcher, "queue": queue, "slots": slots}


def test_build_end_to_end_and_markdown(fixture_paths):
    payload = ch.build(day="2026-12-07", journal_path=fixture_paths["journal"],
                       dispatcher_path=fixture_paths["dispatcher"],
                       queue_path=fixture_paths["queue"], slots_path=fixture_paths["slots"],
                       now=datetime(2026, 12, 7, 10, 0))
    assert set(payload["metrics"]) == {"slot_accuracy", "effective_rate", "idle_minutes",
                                       "wasted_work", "throughput", "reopen"}
    # 队列无在跑、slots 为空 → 两侧一致 100%
    assert payload["metrics"]["slot_accuracy"]["value"] == 100.0
    assert payload["metrics"]["idle_minutes"]["value"] == 10.0
    text = ch.render_markdown(payload)
    assert "协作健康 · 2026-12-07" in text
    for label in ("1. 槽位准确率", "2. 有效工时率", "3. 日供断时长",
                  "4. 冲突白干", "5. 日吞吐", "6. 复燃率"):
        assert label in text
    assert "unknown" in text


def test_main_json_and_report_file(tmp_path: Path, fixture_paths):
    out = tmp_path / "collab_health.md"
    code = ch.main(["--json", "--day", "2026-12-07", "--out", str(out),
                    "--journal", str(fixture_paths["journal"]),
                    "--dispatcher-log", str(fixture_paths["dispatcher"]),
                    "--queue", str(fixture_paths["queue"]),
                    "--slots", str(fixture_paths["slots"])])
    assert code == 0
    code2 = ch.main(["--day", "2026-12-07", "--out", str(out),
                     "--journal", str(fixture_paths["journal"]),
                     "--dispatcher-log", str(fixture_paths["dispatcher"]),
                     "--queue", str(fixture_paths["queue"]),
                     "--slots", str(fixture_paths["slots"])])
    assert code2 == 0
    assert out.exists()
    assert "协作健康" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------- 事实源收敛


def test_state_lanes_reads_collab_state(tmp_path: Path):
    state = tmp_path / "ops" / ".collab_state.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"lanes": {
        "q-1": {"task": "q-1", "owner": "tick:q-1", "files": ["a.py"]},
    }}), encoding="utf-8")
    lanes = ch.state_lanes(tmp_path)
    assert [l["task"] for l in lanes] == ["q-1"]
    assert ch.state_lanes(tmp_path / "missing") == []
