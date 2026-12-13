"""tests/test_dead_tick_lock_audit.py — tick 被终止后写锁悬空审计（q-550）用例。

钉住三件事（对应任务验收的三个场景）：
1. 死 tick 后锁被下一路 STALE 收：判死时刻持锁 → 悬空秒从 reap 起算，等待路·秒可复算；
2. 正常 release 不误报：同任务 reap 在 release 之后，不算「死时持锁」，退出码 0；
3. reap 记录缺失：任务已收口、进程随后没了，锁被 reclaim 收 —— 单列「无 reap 证据」，
   不许静默当 0 也不许冒充「被杀 tick」；
另加：坏行跳过、CLI 退出码（0 干净 / 1 有悬空 / 2 journal 不在）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import dead_tick_lock_audit as dla  # noqa: E402

TH = {"WARN_AT": 300, "STALE": 600, "YIELD_AT": 120, "POLL": 1.0}


def ev(ts: str, action: str, actor: str = "", task: str = "", detail: str = "") -> dict:
    return {"ts": f"2026-12-07T{ts}", "action": action, "actor": actor,
            "task": task, "detail": detail, "pid": 0, "host": "test"}


def audit(rows: list[dict], end: str = "11:00:00") -> dict:
    return dla.audit(rows, TH, dla.datetime.fromisoformat(f"2026-12-07T{end}"))


# ---------------------------------------------------------------- 1. 死 tick 持锁 → STALE 收

def test_dead_tick_lock_reclaimed_by_stale():
    rows = [
        ev("10:00:00", "gitlock", "tick:q-1", "q-1", "拿到写锁（holder pid 111）"),
        ev("10:00:05", "reap", "dispatcher:1", "q-1",
           "槽位回收 task=q-1 pid=222 rc=3221225786（cmd 包装与后代均无存活，二次确认 2s）"),
        ev("10:00:30", "gitlock_wait", "tick:q-2", "q-2",
           "等锁 121s 建议让位（持有者 pid 111 已持有 30s，撞锁 120 次）"),
        ev("10:00:40", "gitlock_wait", "tick:q-3", "q-3",
           "等锁 601s 后按 --wait 600 让位（持有者 pid 111，撞锁 593 次）"),
        ev("10:10:05", "gitlock_reclaim", "manual", "",
           "强制回收写锁（pid 111，持锁 600s 超过强制回收线 600s，触发场景 acquire）"),
    ]
    s = audit(rows)
    tot = s["totals"]
    assert tot["killed_ticks"] == 1
    assert tot["killed_holding_lock"] == 1
    case = s["killed_with_lock"][0]
    assert case["task"] == "q-1" and case["holder_pid"] == 111
    assert case["orphan_bound"] == "exact"
    assert case["orphan_seconds"] == pytest.approx(600.0)     # 10:00:05 → 10:10:05
    assert case["hold_seconds"] == pytest.approx(605.0)
    assert case["wait"]["lane_seconds"] == 722                  # 121 + 601
    assert case["wait"]["waiters"] == ["q-2", "q-3"]
    assert case["wait"]["timeouts"] == 1 and case["wait"]["yields"] == 1
    assert tot["orphan_seconds_upper"] == pytest.approx(600.0)


# ---------------------------------------------------------------- 2. 正常 release 不误报

def test_normal_release_not_flagged():
    rows = [
        ev("10:00:00", "gitlock", "tick:q-1", "q-1", "拿到写锁（holder pid 111）"),
        ev("10:00:30", "gitunlock", "tick:q-1", "q-1",
           "释放写锁（代放者 pid 111 → 222，owner q-1）"),
        ev("10:01:00", "reap", "dispatcher:1", "q-1",
           "槽位回收 task=q-1 pid=222 rc=3221225786（cmd 包装与后代均无存活，二次确认 2s）"),
    ]
    s = audit(rows)
    assert s["totals"]["killed_ticks"] == 1                  # 被杀本身记一笔
    assert s["totals"]["killed_holding_lock"] == 0           # 但死时手上没有锁
    assert s["totals"]["orphan_lock_cases"] == 0
    assert s["killed_with_lock"] == [] and s["reclaimed_without_reap"] == []


# ---------------------------------------------------------------- 3. reap 记录缺失

def test_missing_reap_record_still_reported():
    """q-515 型：任务 done 后进程没了，派工器早摘槽位没有 reap；锁只能等 reclaim 收。"""
    rows = [
        ev("13:53:03", "gitlock", "tick:q-515", "q-515", "拿到写锁（holder pid 28144）"),
        ev("13:54:24", "gitlock_wait", "tick", "",
           "等锁 121s 建议让位（持有者 pid 28144 已持有 82s，撞锁 120 次）"),
        ev("14:02:24", "gitlock_wait", "tick", "",
           "等锁 601s 后按 --wait 600 让位（持有者 pid 28144，撞锁 593 次）"),
        ev("14:03:03", "gitlock_reclaim", "manual", "",
           "强制回收写锁（pid 28144，持锁 600s 超过强制回收线 600s，触发场景 acquire）"),
    ]
    s = audit(rows, end="14:30:00")
    tot = s["totals"]
    assert tot["killed_ticks"] == 0                           # 没有 reap，不许冒充被杀
    assert s["reclaimed_without_reap"][0]["task"] == "q-515"
    case = s["reclaimed_without_reap"][0]
    assert case["orphan_bound"] == "upper"                    # 死亡时刻无记录，按上限报
    assert case["orphan_seconds"] == pytest.approx(600.0)
    assert case["wait"]["lane_seconds"] == 722
    assert tot["repeat_death_tasks"] == {}                    # 只死一次，不算「重复死」
    assert len(s["reclaimed_without_reap"]) == 1


def test_repeat_death_same_actor():
    """同一任务三次持锁都没 release：重复死次数要数出来（q-515 12-07 实测是 3）。"""
    rows = [
        ev("13:35:20", "gitlock", "tick:q-515", "q-515", "拿到写锁（holder pid 17448）"),
        ev("13:40:19", "gitlock_reclaim", "tick:q-509", "q-509",
           "手动强制回收写锁（pid 17448 @ 2026-12-07T13:35:20，判定 人工确认异常，代放者 34572）"),
        ev("13:46:16", "gitlock", "tick:q-515", "q-515", "拿到写锁（holder pid 11100）"),
        ev("13:51:14", "gitlock_reclaim", "tick:q-519", "q-519",
           "手动强制回收写锁（pid 11100 @ 2026-12-07T13:46:16，判定 人工确认异常，代放者 10376）"),
    ]
    s = audit(rows, end="14:00:00")
    assert s["totals"]["repeat_death_tasks"] == {"q-515": 2}
    assert len(s["reclaimed_without_reap"]) == 2


def test_reclaim_without_death_word_goes_to_gap_bucket():
    """回收措辞不承认旧持有者不在（如手工场景）→ 只进证据缺口，不进结论。"""
    rows = [
        ev("10:00:00", "gitlock", "tick:q-9", "q-9", "拿到写锁（holder pid 555）"),
        ev("10:00:10", "gitlock_reclaim", "manual", "",
           "强制回收写锁（pid 555，触发场景 manual）"),
    ]
    s = audit(rows)
    assert s["totals"]["orphan_lock_cases"] == 0
    assert len(s["reclaim_without_death_word"]) == 1


# ---------------------------------------------------------------- 4. 坏行 / CLI

def test_cli_skips_bad_lines_and_rc(tmp_path: Path):
    journal = tmp_path / "journal.jsonl"
    good = [
        ev("10:00:00", "gitlock", "tick:q-1", "q-1", "拿到写锁（holder pid 111）"),
        ev("10:00:30", "gitunlock", "tick:q-1", "q-1",
           "释放写锁（代放者 pid 111 → 222，owner q-1）"),
    ]
    journal.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in good) + "\n{半行坏\n",
                        encoding="utf-8")
    out = tmp_path / "audit.md"
    rc = dla.main(["--journal", str(journal), "--date", "2026-12-07", "--out", str(out), "--json"])
    assert rc == 0                                            # 干净 → 0
    assert out.exists()

    journal2 = tmp_path / "j2.jsonl"
    journal2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        good[0],                                              # acquire，不 release
        ev("10:05:00", "gitlock_reclaim", "manual", "",
           "强制回收写锁（pid 111，持锁 300s 超过强制回收线 600s，触发场景 acquire）"),
    ]), encoding="utf-8")
    before = journal2.read_bytes()
    assert dla.main(["--journal", str(journal2), "--date", "2026-12-07", "--json"]) == 1
    assert journal2.read_bytes() == before                   # 只读：审计不改输入
    assert dla.main(["--journal", str(tmp_path / "nope.jsonl")]) == 2
