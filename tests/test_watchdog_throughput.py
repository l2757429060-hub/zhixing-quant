"""tests/test_watchdog_throughput.py — 产能塌陷（熄火）判据单测。

只测 ops/watchdog.py 里的 evaluate_throughput / throughput_collapse_safe 与主循环接线：
不起真子进程、不读真实 queue.json；供给/在跑/派工器状态全部注入。

样本口径（2026-12-07 真实现场）：
- 正样本（全熄火）：16:04:31→16:14:26 在跑 1/8、claimable 8→9、refillable 4，持续 10 分钟；
- 正样本（半熄火）：在跑卡在 2/8 不往上爬，可干+可补 ≥4；
- 负样本（正常换手）：7/8→5/8→8/8，在跑数高，不命中；
- 负样本（深夜无活）：claimable=0、refillable=0，归 supply_famine，不是熄火。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_throughput_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()

AT = datetime(2026, 12, 7, 16, 14, 26)
ALIVE = {"status": "alive", "age_s": 5, "pid": 1}


def _supply(claimable: int, refillable: int, verdict: str = "OK") -> dict:
    return {"claimable": claimable, "refillable": refillable,
            "dispatchable": claimable + refillable, "verdict": verdict}


def _prev(minutes: float, running: int, status: str = "collapse") -> dict:
    return {"status": status, "first_hit_at": (AT - timedelta(minutes=minutes)).isoformat(),
            "streak": int(minutes), "samples": [running] * 6,
            "logged_ledger": False, "logged_push": False}


# ── 正样本 ──────────────────────────────────────────────────────────────────


def test_full_collapse_positive_warns_after_5min():
    """1/8 持续 10 分钟、可干 9+可补 4 → collapse 且 warn。"""
    block = wd.evaluate_throughput(
        prev=_prev(10, 1), at=AT, supply=_supply(9, 4), disp=ALIVE, running=1)
    assert block["status"] == "collapse"
    assert block["warn"] is True
    assert block["kind"] == "full"
    assert block["running"] == 1 and block["claimable"] == 9 and block["refillable"] == 4
    assert block["verdict"] == "OK"
    assert block["since_min"] >= 5
    assert block["samples"][-1] == 1


def test_full_collapse_short_duration_not_yet_warn():
    """刚卡住 2 分钟：状态记 collapse 但不到 5 分钟阈值，不报警（防单次抖动误报）。"""
    block = wd.evaluate_throughput(
        prev=_prev(2, 1), at=AT, supply=_supply(9, 4), disp=ALIVE, running=1)
    assert block["status"] == "collapse"
    assert block["warn"] is False
    assert block["since_min"] < 5


def test_half_collapse_warns_when_stuck_at_3():
    """半熄火：在跑卡 3/8、可干 4，序列峰值 ≤3 且持续超线 → half_collapse 报警。"""
    block = wd.evaluate_throughput(
        prev=_prev(6, 3, status="half_collapse"), at=AT,
        supply=_supply(4, 0), disp=ALIVE, running=3)
    assert block["status"] == "half_collapse"
    assert block["warn"] is True
    assert block["kind"] == "half"
    assert block["running"] == 3 and block["dispatchable"] == 4


def test_two_running_is_full_not_half():
    """在跑 2/8 归全熄火（更严重一档），不标半熄火。"""
    block = wd.evaluate_throughput(
        prev=_prev(6, 2), at=AT, supply=_supply(4, 0), disp=ALIVE, running=2)
    assert block["status"] == "collapse"
    assert block["kind"] == "full"


# ── 负样本 ──────────────────────────────────────────────────────────────────


def test_normal_turnover_no_alert():
    """正常换手 7→5→8：在跑 8，不命中低在跑判据。"""
    prev = {"status": "ok", "samples": [7, 5, 8], "logged_ledger": False, "logged_push": False}
    block = wd.evaluate_throughput(
        prev=prev, at=AT, supply=_supply(3, 1), disp=ALIVE, running=8)
    assert block["status"] == "ok"
    assert block["warn"] is False


def test_half_not_fired_after_turnover_dip():
    """中途从 7 掉到 3 不算卡住：样本峰值留着 7，半熄火不命中。"""
    prev = {"status": "ok", "samples": [7, 3], "logged_ledger": False, "logged_push": False}
    block = wd.evaluate_throughput(
        prev=prev, at=AT, supply=_supply(4, 0), disp=ALIVE, running=3)
    assert block["status"] == "ok"
    assert block["warn"] is False


def test_night_famine_is_supply_not_collapse():
    """深夜无活：claimable=0、refillable=0 → supply_famine，不报熄火。"""
    block = wd.evaluate_throughput(
        prev={}, at=AT, supply=_supply(0, 0, verdict="FAMINE"), disp=ALIVE, running=0)
    assert block["status"] == "supply_famine"
    assert block["warn"] is False


def test_dispatcher_down_skips_collapse_check():
    """派工器死了/被停：归 dispatcher_down，不走产能塌陷判据。"""
    block = wd.evaluate_throughput(
        prev={}, at=AT, supply=_supply(9, 4), disp={"status": "dead"}, running=1)
    assert block["status"] == "dispatcher_down"
    assert block["warn"] is False


def test_unknown_when_supply_unreadable(monkeypatch):
    """供给口径读不出 → unknown，不冒充健康也不误报。"""
    monkeypatch.setattr(wd, "_supply_snapshot", lambda: None)
    block = wd.evaluate_throughput(prev={}, at=AT, disp=ALIVE, running=1)
    assert block["status"] == "unknown"
    assert block["warn"] is False


# ── 主循环接线 ──────────────────────────────────────────────────────────────


def _main_stubs(monkeypatch, tp_block: dict, rt_block: dict | None = None):
    monkeypatch.setattr(wd, "port_open", lambda *a, **k: True)
    monkeypatch.setattr(wd, "restart_dashboard", lambda: (True, "noop"))
    monkeypatch.setattr(wd, "run_refill", lambda: "REFILL +0")
    monkeypatch.setattr(wd, "queue_state", lambda: {
        "done": 582, "pending": 21, "failed": 3, "running": "q-478", "running_since": None})
    monkeypatch.setattr(wd, "distill_state", lambda: {
        "done": 0, "target": 100, "stale_h": None, "last_ts": None, "teacher": True})
    monkeypatch.setattr(wd, "ledger_state_safe", lambda: {
        "status": "ok", "red": False, "latest_trade_date": "2026-12-07", "days_since": 0,
        "backfill": 0, "valid_candidates": 0, "picks": 0})
    monkeypatch.setattr(wd, "dispatcher_state_safe", lambda: dict(ALIVE))
    monkeypatch.setattr(wd, "gateway_auth_state", lambda: {
        "status": "ok", "why": "", "url": "http://127.0.0.1:8090/internal/health",
        "no_header": 401, "with_header": 200, "expect": dict(wd.GATEWAY_EXPECT)})
    monkeypatch.setattr(wd, "push_state_safe", lambda prev=None, at=None: {
        "state": "same", "warn": False, "cached": False, "checked_at": AT.isoformat(),
        "rc": 0, "local_head": "a1", "local_tree": "b1", "remote_head": "a1",
        "remote_tree": "b1", "ahead": 0, "behind": 0, "forked": False, "why": ""})
    monkeypatch.setattr(wd, "push_audit_safe", lambda prev=None, at=None: {
        "state": "ok", "warn": False, "cached": False, "checked_at": AT.isoformat(), "rc": 0})
    monkeypatch.setattr(wd, "forward_continuity_safe", lambda prev=None, at=None: {
        "state": "OK", "warn": False, "cached": False, "checked_at": AT.isoformat(), "rc": 0,
        "counts": {"valid": 1, "missing": 0, "empty": 0, "backfill": 0}, "longest_run": 1})
    monkeypatch.setattr(wd, "forward_late_retry_safe", lambda: {"status": "skip"})
    monkeypatch.setattr(wd, "queue_lease_safe", lambda: {
        "state": "ok", "warn": False, "reclaimable": 0, "renewed": 0, "keep": 0, "total": 0})
    monkeypatch.setattr(wd, "postclose_safe", lambda prev=None, at=None: {
        "state": "ok", "warn": False, "gate_lines": 1, "archive_count": 1,
        "selection_dirs": 1, "checked_at": AT.isoformat(), "rc": 0})
    monkeypatch.setattr(wd, "night_train_safe", lambda at=None: {
        "state": "ok", "warn": False, "today_runs": 1, "last_run": "2026-12-07 02:00:00"})
    monkeypatch.setattr(wd, "throughput_collapse_safe", lambda prev=None, at=None, disp=None: tp_block)
    monkeypatch.setattr(wd, "refill_tally_safe", lambda prev=None, at=None: (
        rt_block if rt_block is not None else {
            "since": (AT - timedelta(hours=24)).isoformat(timespec="seconds"),
            "until": AT.isoformat(timespec="seconds"), "hours": 24.0, "rc": 0,
            "status": "ok", "time_gate": 1, "cooldown": 1, "unknown": 0,
            "events": 7, "zero_events": 5, "added_total": 4,
            "checked_at": AT.isoformat(timespec="seconds")}))


def test_main_writes_throughput_alert_and_ledger(tmp_path, monkeypatch):
    """主循环：塌陷超线 → 快照带 throughput 段、日志含 THROUGHPUT_COLLAPSE、台账/推送各落一次。"""
    tp_block = {
        "status": "collapse", "warn": True, "kind": "full", "running": 1,
        "running_ids": ["q-478"], "claimable": 9, "refillable": 4,
        "blocked_by_files": 0, "dispatchable": 13, "verdict": "OK", "dispatcher": "alive", "since_min": 10.1, "threshold_min": 5.0,
        "first_hit_at": (AT - timedelta(minutes=10.1)).isoformat(), "streak": 12,
        "samples": [1] * 12, "logged_ledger": False, "logged_push": False,
        "checked_at": AT.isoformat(timespec="seconds"),
        "decision": {"action": "idle", "reason": "候选 files 与在跑零重叠",
                     "checked_at": AT.isoformat(timespec="seconds"),
                     "raw": "idle｜候选 files 与在跑零重叠"},
    }
    _main_stubs(monkeypatch, tp_block)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    ledger_calls: list[dict] = []
    push_calls: list[dict] = []
    monkeypatch.setattr(wd, "_tp_ledger", lambda tp: (ledger_calls.append(tp) or "d-999"))
    monkeypatch.setattr(wd, "_tp_push", lambda tp: (push_calls.append(tp) or True))
    monkeypatch.setattr(wd, "_tp_journal", lambda tp: None)

    assert wd.main() == 0

    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    tp = payload["throughput"]
    assert tp["warn"] is True and tp["status"] == "collapse"
    assert tp["logged_ledger"] is True and tp["logged_push"] is True
    assert len(ledger_calls) == 1 and len(push_calls) == 1
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8")
    assert "THROUGHPUT_COLLAPSE" in log
    assert "可干 9｜可补 4｜文件冲突挡 0｜在跑 1" in log
    # 台账证据带持续时长与供给 verdict
    assert ledger_calls[0]["since_min"] == 10.1 and ledger_calls[0]["verdict"] == "OK"


def test_main_negative_no_throughput_alert(tmp_path, monkeypatch):
    """正常现场：throughput=ok，日志不出现塌陷关键字。"""
    tp_block = {"status": "ok", "warn": False, "running": 8, "claimable": 3,
                "refillable": 1, "dispatchable": 4, "verdict": "OK", "samples": [7, 5, 8],
                "checked_at": AT.isoformat(timespec="seconds"), "decision": {"raw": ""}}
    _main_stubs(monkeypatch, tp_block)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    monkeypatch.setattr(wd, "_tp_ledger", lambda tp: None)
    monkeypatch.setattr(wd, "_tp_push", lambda tp: False)
    monkeypatch.setattr(wd, "_tp_journal", lambda tp: None)

    assert wd.main() == 0
    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    assert payload["throughput"]["status"] == "ok"
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8")
    assert "THROUGHPUT_COLLAPSE" not in log


# ── refill 供给三数（q-815） ─────────────────────────────────────────────────
# 现场样本取自 2026-12-08 真实 watchdog.log：时点闸行带 not_before 未到、冷却行走
# 「候选 N 条未落库（同题/冷却/文件冲突）」三合一、+2 行已补货。
AT_T = datetime(2026, 12, 8, 5, 30, 0)
_GATE = ("[2026-12-08 05:09:02] 8091=up queue=p19 refill=REFILL +0（探测器干净）｜"
         "结构性无货：可派 7/8、缺 1 条（b-121 not_before 2026-12-25T22:45:00 未到）")
_COOL = ("[2026-12-08 05:14:03] 8091=up queue=p20 refill=REFILL +0（探测器干净）｜"
         "候选 1 条未落库（同题/冷却/文件冲突）")
_ADD = "[2026-12-08 05:19:03] 8091=up queue=p20 refill=REFILL +2（候选 3：a, b）"


def _log(tmp_path, lines):
    p = tmp_path / "watchdog.log"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_refill_tally_buckets_same_source_as_tool(tmp_path):
    """三桶数直接来自 scripts.refill_reason_tally.tally，rc=0 全归因。"""
    log = _log(tmp_path, [_GATE, _COOL, _ADD])
    out = tmp_path / "refill_tally.json"
    block = wd.refill_tally_state(at=AT_T, log_paths=[str(log)], out_file=out)
    assert block["status"] == "ok" and block["rc"] == 0
    assert (block["time_gate"], block["cooldown"], block["unknown"]) == (1, 1, 0)
    assert block["events"] == 3 and block["zero_events"] == 2 and block["added_total"] == 2
    for key in ("since", "until", "time_gate", "cooldown", "unknown", "rc"):
        assert block.get(key) is not None
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["counts"]["time_gate"] == 1 and summary["rc"] == 0
    assert block["summary_written_at"] == summary["written_at"]
    assert block["summary_due"] is False


def test_refill_tally_summary_at_most_every_6h(tmp_path):
    """6h 内再跑只更新快照，不重写摘要文件（留趋势，不刷盘）。"""
    log = _log(tmp_path, [_GATE, _COOL, _ADD])
    out = tmp_path / "refill_tally.json"
    first = wd.refill_tally_state(at=AT_T, log_paths=[str(log)], out_file=out)
    second = wd.refill_tally_state(at=AT_T + timedelta(hours=1),
                                   log_paths=[str(log)], out_file=out)
    assert second["summary_written_at"] == first["summary_written_at"]
    assert second["summary_due"] is False


def test_refill_tally_zero_events_keeps_good_summary(tmp_path):
    """窗口内 0 事件 → rc=2/no_events，不覆盖上一份好摘要（不能写成「供给零事件」）。"""
    out = tmp_path / "refill_tally.json"
    good_at = (AT_T - timedelta(minutes=30)).isoformat(timespec="seconds")
    out.write_text(json.dumps({"written_at": good_at,
                               "counts": {"time_gate": 3, "cooldown": 0, "unknown": 0},
                               "rc": 0}), encoding="utf-8")
    log = _log(tmp_path, ["[2026-12-08 05:20:00] 8091=up queue=p3 refill 未发生，只有心跳"])
    block = wd.refill_tally_state(at=AT_T, log_paths=[str(log)], out_file=out)
    assert block["rc"] == 2 and block["status"] == "no_events"
    assert (block["time_gate"], block["cooldown"], block["unknown"]) == (0, 0, 0)
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["counts"]["time_gate"] == 3 and summary["written_at"] == good_at
    assert block["summary_written_at"] == good_at


def test_refill_tally_unreadable_log_rc2(tmp_path):
    """日志读不出也是 rc=2，但六键齐全，快照照实标 unreadable。"""
    block = wd.refill_tally_state(at=AT_T, log_paths=[str(tmp_path / "nope.log")],
                                  out_file=tmp_path / "tally.json")
    assert block["rc"] == 2 and block["status"] == "unreadable"
    assert block["sources"] == []
    for key in ("since", "until", "time_gate", "cooldown", "unknown"):
        assert block.get(key) is not None


def test_main_snapshot_carries_refill_tally_and_famine_buckets(tmp_path, monkeypatch):
    """主循环：快照落 refill_tally 六键；supply_famine 时塌陷段挂三桶证据，不再只看 ping。"""
    tp_block = {"status": "supply_famine", "warn": False, "running": 0,
                "claimable": 0, "refillable": 0, "dispatchable": 0, "verdict": "FAMINE",
                "samples": [0], "checked_at": AT.isoformat(timespec="seconds"),
                "decision": {"raw": "idle｜供给断供"}}
    rt_block = {"since": "2026-12-07T05:30:00", "until": "2026-12-08T05:30:00", "rc": 0,
                "status": "ok", "time_gate": 4, "cooldown": 1, "unknown": 0,
                "events": 9, "zero_events": 6, "added_total": 5, "hours": 24.0}
    _main_stubs(monkeypatch, tp_block, rt_block)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    monkeypatch.setattr(wd, "_tp_ledger", lambda tp: None)
    monkeypatch.setattr(wd, "_tp_push", lambda tp: False)
    monkeypatch.setattr(wd, "_tp_journal", lambda tp: None)
    assert wd.main() == 0
    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    rt = payload["refill_tally"]
    for key in ("since", "until", "time_gate", "cooldown", "unknown", "rc"):
        assert key in rt
    assert rt["time_gate"] == 4 and rt["unknown"] == 0
    assert payload["throughput"]["supply_buckets"] == {
        "time_gate": 4, "cooldown": 1, "unknown": 0}


def test_main_snapshot_survives_rc2_tally(tmp_path, monkeypatch):
    """供给台账 rc=2（零事件）时快照仍可解析、六键齐全，不因空窗口写坏 JSON。"""
    tp_block = {"status": "ok", "warn": False, "running": 2, "claimable": 2,
                "refillable": 1, "dispatchable": 3, "verdict": "OK", "samples": [2],
                "checked_at": AT.isoformat(timespec="seconds"), "decision": {"raw": ""}}
    rt_block = {"since": "2026-12-07T05:30:00", "until": "2026-12-08T05:30:00", "rc": 2,
                "status": "no_events", "time_gate": 0, "cooldown": 0, "unknown": 0,
                "events": 0, "zero_events": 0, "added_total": 0, "hours": 24.0}
    _main_stubs(monkeypatch, tp_block, rt_block)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    monkeypatch.setattr(wd, "_tp_ledger", lambda tp: None)
    monkeypatch.setattr(wd, "_tp_push", lambda tp: False)
    monkeypatch.setattr(wd, "_tp_journal", lambda tp: None)
    assert wd.main() == 0
    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    rt = payload["refill_tally"]
    assert rt["rc"] == 2 and rt["status"] == "no_events"
    for key in ("since", "until", "time_gate", "cooldown", "unknown", "rc"):
        assert key in rt
