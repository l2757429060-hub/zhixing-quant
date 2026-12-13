"""派工效率审计的纯函数单测（q-273）。

只测口径，不测真实日志：三条归路腿各一条、窗口边界、空转归类、"仍然在跑"不进空转分母。
真实数字的可复现性由 `research/dispatch_efficiency.py --date ...` 保证。
"""
from __future__ import annotations

from research.dispatch_efficiency import (
    attach_deliveries,
    classify_empty,
    pair_ticks,
    summarize,
)

D = "2026-12-07"


def _start(pid, task, ts):
    return {"event": "start", "pid": pid, "ts_start": ts, "ts": ts, "hint": task}


def _finish(pid, task, ts_start, ts_end, rc=0, log="log.txt"):
    return {"event": "finish", "pid": pid, "ts_start": ts_start, "ts": ts_end,
            "ts_end": ts_end, "rc": rc, "log": log}


def _ev(action, ts, actor, target):
    return {"action": action, "ts": ts, "actor": actor, "target": target}


def test_pair_ticks_keeps_running_without_finish():
    rows = [
        _start(1, "q-001", "2026-12-07T00:00:00"),
        _finish(1, "q-001", "2026-12-07T00:00:00", "2026-12-07T00:10:00", rc=0),
        _start(2, "q-002", "2026-12-07T03:00:00"),
    ]
    ticks = pair_ticks(rows, D)
    assert [t["task"] for t in ticks] == ["q-001", "q-002"]
    assert ticks[0]["end"] == "2026-12-07T00:10:00"
    assert ticks[1]["end"] is None


def test_attach_deliveries_self_signature_and_window():
    ticks = [{"task": "q-001", "pid": 1, "start": "2026-12-07T00:00:00",
              "end": "2026-12-07T00:10:00", "rc": 0, "log": "", "n_done": 0, "n_fail": 0}]
    journal = [
        _ev("done", "2026-12-07T00:05:00", "tick:q-001", "q-009"),
        _ev("done", "2026-12-07T00:20:00", "tick:q-001", "q-010"),   # 窗口外，不算
        _ev("failed", "2026-12-07T00:06:00", "tick:q-001", "q-011"),
    ]
    ticks, rest = attach_deliveries(ticks, journal, D)
    assert ticks[0]["n_done"] == 1
    assert ticks[0]["n_fail"] == 1
    assert rest["leftover"] == 1


def test_attach_deliveries_manual_target_leg():
    """tick 忘了 --by（actor=manual）时，靠 target 相等也能归路——否则 q-088 会被误判空转。"""
    ticks = [{"task": "q-088", "pid": 7, "start": "2026-12-07T00:03:37",
              "end": "2026-12-07T00:19:05", "rc": 0, "log": "", "n_done": 0, "n_fail": 0}]
    journal = [_ev("done", "2026-12-07T00:17:14", "manual", "q-088")]
    ticks, rest = attach_deliveries(ticks, journal, D)
    assert ticks[0]["n_done"] == 1
    assert rest["leftover"] == 0


def test_attach_deliveries_claimed_other_task_leg():
    """派给自己 q-070、被抢后改领 q-071：认领过 q-071，窗口内 q-071 的 done 应算这一路。"""
    ticks = [{"task": "q-070", "pid": 9, "start": "2026-12-07T01:00:00",
              "end": "2026-12-07T01:20:00", "rc": 0, "log": "", "n_done": 0, "n_fail": 0}]
    journal = [
        _ev("claim", "2026-12-07T01:00:30", "tick:q-070", "q-071"),
        _ev("done", "2026-12-07T01:18:00", "tick:q-070", "q-071"),
    ]
    ticks, _ = attach_deliveries(ticks, journal, D)
    assert ticks[0]["n_done"] == 1


def test_done_not_double_counted():
    """同一个 done 落在两路窗口里（同号多派）时只记一次。"""
    ticks = [
        {"task": "q-148", "pid": 1, "start": "2026-12-07T01:21:00",
         "end": "2026-12-07T01:40:00", "rc": 0, "log": "", "n_done": 0, "n_fail": 0},
        {"task": "q-148", "pid": 2, "start": "2026-12-07T01:21:40",
         "end": "2026-12-07T01:34:00", "rc": 0, "log": "", "n_done": 0, "n_fail": 0},
    ]
    journal = [_ev("done", "2026-12-07T01:30:00", "tick:q-148", "q-099")]
    ticks, _ = attach_deliveries(ticks, journal, D)
    assert sum(t["n_done"] for t in ticks) == 1


def test_classify_deferred_and_claim_rejected():
    tick = {"task": "q-001", "start": "2026-12-07T00:00:00", "end": "2026-12-07T00:10:00", "rc": 0}
    items = {"q-001": {"status": "pending", "defer_until": "2026-12-07T22:40:00"}}
    assert classify_empty(tick, "", items, {}) == "deferred"
    assert classify_empty(tick, "BUSY q-002 别家", {}, {}) == "claim_rejected"


def test_classify_self_deferred_beats_deferred_code():
    tick = {"task": "q-001", "start": "2026-12-07T00:00:00", "end": "2026-12-07T00:10:00", "rc": 0}
    items = {"q-001": {"status": "pending", "defer_until": "2026-12-07T22:40:00"}}
    self_defers = {"q-001": ["2026-12-07T00:08:00"]}
    assert classify_empty(tick, "", items, {}, self_defers) == "self_deferred"


def test_classify_reassigned_and_no_task():
    tick = {"task": "q-186", "start": "2026-12-07T02:26:00", "end": "2026-12-07T02:26:00", "rc": 0}
    assert classify_empty(tick, "我改做队列里别的任务，避免重复", {}, {}) == "reassigned_unsigned"
    assert classify_empty(tick, "没带任何任务内容，没有可以自己动手的活儿", {}, {}) == "no_task_in_prompt"


def test_summarize_on_synthetic_root(tmp_path):
    """端到端：两个文件 + 队列 + state，跑通 summarize 的口径与分母。"""
    logs = tmp_path / "data" / "logs"
    logs.mkdir(parents=True)
    (logs / "handoff.jsonl").write_text(
        "\n".join([
            '{"event":"start","pid":1,"ts_start":"2026-12-07T00:00:00","ts":"2026-12-07T00:00:00","hint":"q-001"}',
            '{"event":"finish","pid":1,"ts_start":"2026-12-07T00:00:00","ts":"2026-12-07T00:10:00",'
            '"ts_end":"2026-12-07T00:10:00","rc":0,"log":"%s"}' % str(tmp_path / "a.log").replace("\\", "\\\\"),
            '{"event":"start","pid":2,"ts_start":"2026-12-07T01:00:00","ts":"2026-12-07T01:00:00","hint":"q-002"}',
        ]), encoding="utf-8")
    (logs / "journal.jsonl").write_text(
        '{"action":"done","ts":"2026-12-07T00:05:00","actor":"tick:q-001","target":"q-001"}\n', encoding="utf-8")
    (tmp_path / "a.log").write_text('{"type":"session"}\ndone\n', encoding="utf-8")
    (tmp_path / "ops").mkdir()
    (tmp_path / "ops" / "queue.json").write_text(
        '{"items":[{"id":"q-001","status":"done","closed_at":"2026-12-07T00:05:00"}]}', encoding="utf-8")
    (tmp_path / "ops" / ".dispatcher_state.json").write_text(
        '{"budget_today":128,"launches":{"2026-12-07":2}}', encoding="utf-8")

    s = summarize(D, root=tmp_path)
    assert s["launches"] == 2 and s["finished"] == 1 and s["running_at_snapshot"] == 1
    assert s["zero"] == 0                      # 在跑的那路不进空转分母
    assert s["mean_done_per_tick"] == 1.0
    assert s["budget_pct"] == 1.6
