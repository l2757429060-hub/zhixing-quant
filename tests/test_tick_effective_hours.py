"""tests/test_tick_effective_hours.py — 每路有效工时台账的口径（q-492）

全部用手造 journal 行断言口径，不依赖真实 data/logs：
- 窗口 = claim→done；等锁 = gitlock_wait 的秒数累加；有效 = 窗口 − 等锁；
- 未收口整段作废（0），末条是 reap 才叫「被打断」；
- reap 洪泛（同一任务反复回收但仍在干活）记 misreaped，不扣工时——这是本文件最容易写错的地方；
- 两个分母：有效占比（单位损耗）与 40 分钟预算占比（预算使用），前者才用来排序「最差 2 路」。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import tick_effective_hours as teh  # noqa: E402

import pytest  # noqa: E402

T0 = "2026-12-07T10:00:00"


def row(ts: str, action: str, actor: str = "tick:q-1", task: str = "q-1",
        detail: str = "") -> dict:
    return {"ts": ts, "actor": actor, "task": task, "action": action,
            "target": task, "detail": detail, "pid": 1, "host": "h"}


def build(rows, hours: float = 3.0, end: str = "2026-12-07T13:00:00"):
    lo = teh.parse_ts(end) - teh.timedelta(hours=hours)
    hi = teh.parse_ts(end)
    sessions, meta = teh.build_sessions(rows, lo, hi)
    scored = [teh.score_session(s) for s in sessions]
    return scored, meta


def test_done_window_and_claim_lag():
    rows = [
        row("2026-12-07T09:59:30", "launch", "dispatcher:1"),
        row(T0, "claim"),
        row("2026-12-07T10:02:00", "done"),
    ]
    scored, _ = build(rows)
    assert len(scored) == 1
    s = scored[0]
    assert s["closed"] is True
    assert s["window_s"] == 120.0
    assert s["claim_lag_s"] == 30.0
    assert s["lock_wait"] == 0.0
    assert s["effective_s"] == 120.0
    assert s["efficiency"] == 1.0
    assert s["budget_ratio"] == pytest.approx(0.05)


def test_lock_wait_accumulates_and_is_subtracted():
    rows = [
        row(T0, "claim"),
        row("2026-12-07T10:00:10", "gitlock_wait", detail="等锁 40s 建议让位（持有者 pid 7）"),
        row("2026-12-07T10:01:00", "gitlock_wait", detail="等锁 121s 后按 --wait 120 让位"),
        row("2026-12-07T10:05:00", "done"),
    ]
    scored, _ = build(rows)
    s = scored[0]
    assert s["lock_wait"] == 161.0
    assert s["wait_rows"] == 2
    assert s["effective_s"] == 300.0 - 161.0
    assert s["efficiency"] == pytest.approx(139.0 / 300.0, abs=1e-4)


def test_lock_wait_without_task_is_unattributed():
    rows = [
        row(T0, "claim"),
        row("2026-12-07T10:01:00", "gitlock_wait", actor="manual", task="",
            detail="等锁 55s 建议让位"),
        row("2026-12-07T10:03:00", "done"),
    ]
    scored, meta = build(rows)
    assert scored[0]["lock_wait"] == 0.0          # 没任务号就不许猜归属
    assert meta["unattributed_wait_s"] == 55.0
    assert meta["unattributed_wait_rows"] == 1


def test_no_followup_is_unknown_not_zero():
    scored, _ = build([row(T0, "claim")])
    s = scored[0]
    assert s["closed"] is False
    assert s["closed_by"] == "truncated"
    assert s["window_s"] == 0.0
    assert s["efficiency"] is None     # 算不出来给 unknown，不补 0
    assert s["effective_s"] == 0.0


def test_last_event_reap_counts_as_interrupted():
    rows = [
        row(T0, "claim"),
        row("2026-12-07T10:01:00", "reap", "dispatcher:1"),
        row("2026-12-07T10:01:05", "reap", "dispatcher:1"),
    ]
    scored, _ = build(rows)
    s = scored[0]
    assert s["closed"] is False
    assert s["closed_by"] == "reap"
    assert s["window_s"] == 65.0
    assert s["break_s"] == 65.0
    assert s["effective_s"] == 0.0      # 未收口整段作废
    assert s["reap_events"] == 1


def test_reap_flood_before_done_is_misreap_not_break():
    """q-449 实测：reap 每秒一行贯穿全程，任务最后正常 done。不许把活干成 5 秒。"""
    rows = [row(T0, "claim")]
    for i in range(5, 25, 5):
        rows.append(row(f"2026-12-07T10:00:{i:02d}", "reap", "dispatcher:1"))
    rows.append(row("2026-12-07T10:05:00", "done"))
    scored, _ = build(rows)
    s = scored[0]
    assert s["closed"] is True
    assert s["misreaped"] is True
    assert s["break_s"] == 0.0
    assert s["effective_s"] == 300.0
    assert s["reap_rows"] == 4
    assert s["reap_events"] == 1        # 120s 内的连续 reap 折叠成一个事件
    assert any("回收后仍活着" in r for r in s["reasons"])


def test_second_claim_closes_previous_as_reclaim():
    rows = [
        row(T0, "claim"),
        row("2026-12-07T10:10:00", "claim"),
        row("2026-12-07T10:12:00", "done"),
    ]
    scored, _ = build(rows)
    assert len(scored) == 2
    first, second = scored
    assert first["closed_by"] == "reclaim"
    assert first["window_s"] == 600.0
    assert first["effective_s"] == 0.0
    assert any("二次认领" in r for r in first["reasons"])
    assert second["closed"] is True and second["window_s"] == 120.0


def test_actor_without_task_number_is_normalized():
    assert teh.task_of({"actor": "tick", "task": "q-7"}) == "q-7"
    assert teh.task_of({"actor": "tick:q-8", "task": ""}) == "q-8"
    assert teh.task_of({"actor": "manual", "task": "q-492"}) == "q-492"
    assert teh.task_of({"actor": "tick:q437", "task": "q437"}) == "q-437"   # 老代码没横线
    assert teh.task_of({"actor": "dispatcher:1", "task": ""}) == ""


def test_worst_two_uses_efficiency_and_skips_unknown():
    rows = [
        # A：100s 窗口里等锁 80s → 有效占比 20%
        row("2026-12-07T10:00:00", "claim", task="q-1", actor="tick:q-1"),
        row("2026-12-07T10:00:05", "gitlock_wait", task="q-1", actor="tick:q-1",
            detail="等锁 80s 建议让位"),
        row("2026-12-07T10:01:40", "done", task="q-1", actor="tick:q-1"),
        # B：未收口但窗口 100s → 有效占比 0%
        row("2026-12-07T10:10:00", "claim", task="q-2", actor="tick:q-2"),
        row("2026-12-07T10:11:40", "progress", task="q-2", actor="tick:q-2"),
        # C：领活后无记录 → unknown，不许混进最差榜
        row("2026-12-07T10:20:00", "claim", task="q-3", actor="tick:q-3"),
    ]
    scored, _ = build(rows)
    summary = teh.summarize(scored)
    assert summary["unknown_lanes"] == 1
    assert [w["task"] for w in summary["worst"]] == ["q-2", "q-1"]
    assert summary["worst"][0]["efficiency"] == 0.0
    assert summary["worst"][1]["efficiency"] == pytest.approx(20.0 / 100.0, abs=1e-4)


def test_bad_lines_are_counted_not_fatal(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text(
        '{"ts": "2026-12-07T10:00:00", "actor": "tick:q-1", "task": "q-1", "action": "claim"}\n'
        "{not json\n"
        "\n"
        '{"ts": "2026-12-07T10:01:00", "actor": "tick:q-1", "task": "q-1", "action": "done"}\n',
        encoding="utf-8",
    )
    rows, bad = teh.read_journal(p)
    assert len(rows) == 2 and bad == 1
    rc, result = teh.run(p, 3.0, teh.parse_ts("2026-12-07T13:00:00"), 40.0, True)
    assert rc == 0
    assert result["summary"]["bad_lines"] == 1


def test_empty_journal_returns_rc2(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    rc, result = teh.run(p, 3.0, teh.parse_ts("2026-12-07T13:00:00"), 40.0, False)
    assert rc == 2
    assert result["summary"]["lanes"] == 0
