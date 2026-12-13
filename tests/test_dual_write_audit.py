"""tests/test_dual_write_audit.py — 双写/双派归因审计（q-563）守门测试。

只跑合成样本（tmp 下写 jsonl），不读生产 journal、不改队列、不碰 git。
覆盖：正常的单路认领不报双写；race/concurrent/takeover/after_close/deferred 五类
怎么判；窗外换班不算；actor 拼法漂移不会被数成两个 actor；认领方身份缺失单列；
坏行不中断；queue.json 收口后 claimed_by 清空的可证性；派工器双起只认「有存活证据」。
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from scripts.dual_write_audit import (
    audit, dispatch_dupes, lane_of, load_jsonl, main, norm_task, queue_crosscheck,
)


def _r(ts, action, actor, task="", target="", detail="", pid=0):
    return {"ts": ts, "action": action, "actor": actor, "task": task, "target": target,
            "detail": detail, "pid": pid, "host": "tmp"}


def _journal(path: Path, rows, *, extra_bad: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if extra_bad:
        text += 't": "DESKTOP-XXXXXXX"}\n'
        text += "not-json-at-all\n"
    path.write_text(text, encoding="utf-8")
    return path


def _handoff(path: Path, runs) -> Path:
    """runs: [(hint, pid, start, end)]"""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for hint, pid, start, end in runs:
        rows.append({"event": "start", "pid": pid, "hint": hint, "ts_start": start, "ts": start})
        rows.append({"event": "finish", "pid": pid, "ts_start": start, "ts_end": end, "ts": end,
                     "rc": 0, "commits": []})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_norm_task_normalizes_separators_and_zero_padding():
    assert norm_task("tick:q-437") == "q-437"
    assert norm_task("tick-q437") == "q-437"
    assert norm_task("q437") == "q-437"
    assert norm_task("tick:q-0437") == "q-437"
    assert norm_task("tick") == ""
    assert norm_task("manual") == ""


def test_single_claim_is_not_dual_write():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:20:00", "done", "tick:q-100", task="q-100", target="q-100"),
    ]
    res = audit(rows)
    assert res["pairs"] == []
    assert res["waste"]["lost_min"] == 0


def test_race_both_worked_and_closed_counts_one_duplicate():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:00:06", "claim", "tick:q-101", target="q-100"),
        _r("2026-12-07T10:05:00", "decision", "tick:q-100", task="q-100", target="q-100"),
        _r("2026-12-07T10:04:00", "done", "tick:q-100", task="q-100", target="q-100"),
        _r("2026-12-07T10:06:00", "done", "tick:q-101", task="q-101", target="q-100"),
    ]
    res = audit(rows)
    assert len(res["pairs"]) == 1
    p = res["pairs"][0]
    assert p["kind"] == "race"
    assert p["overlap_min"] > 0            # 前一路在第二条 claim 之后还在干
    # 双做且双收口：重复副本取较短那路（下界），不是把两路相加
    assert res["waste"]["lost_min"] == min(p["from"]["work_min"], p["to"]["work_min"])


def test_takeover_without_work_is_zero_loss():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:00:10", "progress", "tick:q-100", task="q-100", target="q-100",
           detail="误认领退回"),
        _r("2026-12-07T10:04:00", "claim", "tick:q-101", target="q-100"),
        _r("2026-12-07T10:20:00", "done", "tick:q-101", task="q-101", target="q-100"),
    ]
    res = audit(rows)
    p = res["pairs"][0]
    assert p["kind"] == "takeover"
    assert p["from"]["work_min"] == round(10 / 60, 1)
    assert res["waste"]["lost_min"] == p["from"]["work_min"]


def test_deferred_reclaim_is_not_waste():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:02:00", "defer", "tick:q-100", task="q-100", target="q-100",
           detail="defer_until 10:30"),
        _r("2026-12-07T10:30:00", "claim", "tick:q-101", target="q-100"),
    ]
    res = audit(rows)
    p = res["pairs"][0]
    assert p["kind"] == "deferred_reclaim"
    assert res["waste"]["lost_min"] == 0


def test_claim_after_close_is_rework_of_closed_task():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:10:00", "done", "tick:q-100", task="q-100", target="q-100"),
        _r("2026-12-07T10:25:00", "claim", "tick:q-101", target="q-100"),
        _r("2026-12-07T10:35:00", "progress", "tick:q-101", task="q-101", target="q-100"),
    ]
    res = audit(rows)
    p = res["pairs"][0]
    # claim→claim 隔 25min ≤ 窗；且前一路已收口 → after_close
    assert p["kind"] == "after_close"
    assert p["gap_since_close_min"] == 15.0
    assert res["waste"]["lost_min"] == 10.0


def test_long_gap_is_shift_change_not_dual_write():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T12:00:00", "claim", "tick:q-101", target="q-100"),
    ]
    res = audit(rows, window_min=30)
    assert res["pairs"] == []
    assert len(res["out_of_window"]) == 1


def test_actor_spelling_drift_is_one_lane():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick-q437", target="q-437"),
        _r("2026-12-07T10:02:00", "claim", "tick:q437", target="q-437"),
    ]
    res = audit(rows)
    assert res["pairs"] == []
    # 但漂移要被看见：同一条号两种拼法
    assert res["actor_drift"]["tasks_with_multiple_spellings"] == 1


def test_unknown_actor_claim_is_counted_separately():
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:00:30", "progress", "tick:q-100", task="q-100", target="q-100"),
        _r("2026-12-07T10:04:00", "claim", "tick", target="q-100"),
    ]
    res = audit(rows)
    p = res["pairs"][0]
    assert p["kind"] == "unknown_actor"
    assert res["waste"]["unknown_duration"] == 1


def test_bad_lines_do_not_break_audit(tmp_path):
    rows = [_r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100")]
    path = _journal(tmp_path / "journal.jsonl", rows, extra_bad=True)
    got, bad = load_jsonl(path)
    assert bad >= 2 and len(got) == 1


def test_empty_journal_returns_rc3(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    assert main(["--journal", str(path), "--no-git"]) == 3


def test_rc2_when_dual_write_found(tmp_path):
    rows = [
        _r("2026-12-07T10:00:00", "claim", "tick:q-100", target="q-100"),
        _r("2026-12-07T10:00:05", "claim", "tick:q-101", target="q-100"),
    ]
    path = _journal(tmp_path / "j.jsonl", rows)
    ho = _handoff(tmp_path / "h.jsonl", [])
    assert main(["--journal", str(path), "--handoff", str(ho),
                 "--queue", str(tmp_path / "none.json"), "--no-git"]) == 2


def test_queue_ledger_forgets_first_claimer(tmp_path):
    q = tmp_path / "queue.json"
    q.write_text(json.dumps({"items": [
        {"id": "q-100", "status": "done", "claimed_by": None,
         "claimed_at": "2026-12-07T10:00:05", "closed_at": "2026-12-07T10:20:00"},
    ]}), encoding="utf-8")
    res = queue_crosscheck(q, [{"task": "q-100"}])
    assert res["checked"] is True
    assert res["claimed_by_missing"] == 1
    assert res["tasks"][0]["claimed_at"] == "2026-12-07T10:00:05"


def test_dispatch_dupes_need_liveness_or_dual_claim():
    rows = [
        _r("2026-12-07T10:00:00", "launch", "dispatcher:1", target="q-100", detail="→ pid 111"),
        _r("2026-12-07T10:00:30", "launch", "dispatcher:1", target="q-100", detail="→ pid 222"),
    ]
    # 无存活证据、无双认领 → 只是普通重试
    assert dispatch_dupes(rows) == []
    got = dispatch_dupes(rows, dual_tasks={"q-100"})
    assert len(got) == 1 and got[0]["evidence"] == "同任务存在双认领"
