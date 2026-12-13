"""tests/test_watchdog_lease.py — q-185：watchdog 每次巡检体检队列租约（只读）。

只测 ops/watchdog.py 里的 queue_lease_safe / run_lease_dry_run / parse_lease_report，
不起真子进程、不读真实 queue.json：子进程整体打桩，喂 `queue.py reclaim --dry-run` 的原文形状。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_lease_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()

# 与 ops/queue.py cmd_reclaim 的真实排版一致（action 左对齐 7 位、全角分隔符）
MIXED_OUT = "\n".join([
    "renew   q-174 by=tick:q-174 claimed_at=2026-12-07T02:02:20 已持 95.5 分钟 "
    "holder_pid=23824 存活=True｜holder_pid 23824 仍存活，延租到 120 分钟",
    "reclaim q-101 by=tick:q-101 claimed_at=2026-12-07T00:40:00 已持 135.0 分钟 "
    "holder_pid=99999 存活=False｜holder_pid 99999 已退出",
    "hold    q-102 by=? claimed_at=2026-12-07T00:30:00 已持 100.2 分钟 "
    "holder_pid=— 存活=False｜无 holder_pid，等 120 分钟硬线",
    "（只读；要真回收加 --apply）",
])
NONE_OUT = "RECLAIM none：没有超过 90 分钟的认领"


def _stub(monkeypatch, rc: int, out: str, calls: list | None = None):
    def fake(timeout=wd.LEASE_CHECK_TIMEOUT):
        if calls is not None:
            calls.append(timeout)
        return rc, out

    monkeypatch.setattr(wd, "run_lease_dry_run", fake)


def test_parse_counts_three_actions():
    """reclaim/renew/hold 分别归到可回收/续租/等硬线，三个计数各自为 1。"""
    got = wd.parse_lease_report(MIXED_OUT)
    assert got["reclaimable"] == 1
    assert got["renewed"] == 1
    assert got["keep"] == 1
    assert got["total"] == 3
    ids = {r["id"]: r for r in got["rows"]}
    assert ids["q-101"]["alive"] is False and ids["q-101"]["holder_pid"] == 99999
    assert ids["q-174"]["alive"] is True and ids["q-174"]["age_min"] == 95.5
    assert ids["q-102"]["holder_pid"] is None, "— 也要解析成 None，不能当 0"


def test_parse_none_is_all_zero():
    got = wd.parse_lease_report(NONE_OUT)
    assert got == {"reclaimable": 0, "renewed": 0, "keep": 0, "total": 0, "rows": []}


def test_parse_ignores_summary_and_garbage():
    """`RECLAIMED n：...` 是真回收的汇总行，体检解析不能把它算成一条可回收。"""
    text = "RECLAIMED 2：q-201, q-202\nnot a row\n"
    got = wd.parse_lease_report(text)
    assert got["total"] == 0 and got["reclaimable"] == 0
    assert wd.parse_lease_report("")["total"] == 0


def test_ok_none_block(monkeypatch):
    calls: list[int] = []
    _stub(monkeypatch, 0, NONE_OUT, calls)
    block = wd.queue_lease_safe(at=datetime(2026, 12, 7, 2, 20))
    assert block["state"] == "ok" and block["warn"] is False
    assert block["reclaimable"] == block["renewed"] == block["keep"] == 0
    assert block["checked_at"] == "2026-12-07T02:20:00"
    assert calls == [wd.LEASE_CHECK_TIMEOUT] == [10], "10 秒超时是验收口径"


def test_reclaimable_marks_warn_and_lists_ids(monkeypatch):
    """只有「真会被回收」才 warn；续租/等硬线不算异常。"""
    _stub(monkeypatch, 0, MIXED_OUT)
    block = wd.queue_lease_safe(at=datetime(2026, 12, 7, 2, 20))
    assert block["state"] == "ok" and block["warn"] is True
    assert block["reclaimable"] == 1 and block["renewed"] == 1 and block["keep"] == 1


def test_renew_only_does_not_warn(monkeypatch):
    _stub(monkeypatch, 0, MIXED_OUT.splitlines()[0])
    block = wd.queue_lease_safe(at=datetime(2026, 12, 7, 2, 20))
    assert block["warn"] is False and block["renewed"] == 1


def test_spawn_failure_is_unknown_not_crash(monkeypatch):
    """起不来/超时（rc=-1）归 unknown，带一行原因；巡检本身不许抛。"""
    _stub(monkeypatch, -1, "TimeoutExpired: 10s")
    block = wd.queue_lease_safe(at=datetime(2026, 12, 7, 2, 20))
    assert block["state"] == "unknown" and block["warn"] is False
    assert "Timeout" in block["why"]


def test_empty_output_is_unknown(monkeypatch):
    """rc=0 但既没有行也没有 RECLAIM none（queue.json 坏了/输出被吞）→ 不冒充健康。"""
    _stub(monkeypatch, 0, "Traceback (most recent call last): ValueError")
    block = wd.queue_lease_safe(at=datetime(2026, 12, 7, 2, 20))
    assert block["state"] == "unknown" and "Traceback" in block["why"]


def test_main_writes_queue_lease_block_and_log(tmp_path, monkeypatch):
    """快照必须带 queue_lease 段，日志行里能直接 grep 到 r/w/k 三个数。"""
    monkeypatch.setattr(wd, "LOGS", tmp_path)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    monkeypatch.setattr(wd, "port_open", lambda *a, **k: True)
    monkeypatch.setattr(wd, "restart_dashboard", lambda: (True, "noop"))
    monkeypatch.setattr(wd, "run_refill", lambda: "REFILL +0")
    monkeypatch.setattr(wd, "queue_state", lambda: {
        "done": 0, "pending": 3, "failed": 0, "running": None, "running_since": None})
    monkeypatch.setattr(wd, "distill_state", lambda: {
        "done": 0, "target": 100, "stale_h": 1.0, "last_ts": None, "teacher": True})
    monkeypatch.setattr(wd, "ledger_state_safe", lambda: {
        "status": "ok", "red": False, "latest_trade_date": "2026-12-04", "days_since": 0,
        "backfill": 0, "valid_candidates": 0, "picks": 0})
    monkeypatch.setattr(wd, "dispatcher_state_safe", lambda: {"status": "alive", "age_s": 5, "pid": 1})
    monkeypatch.setattr(wd, "gateway_auth_state", lambda: {
        "status": "ok", "why": "", "url": "http://127.0.0.1:8090/internal/health",
        "no_header": 401, "with_header": 200, "expect": dict(wd.GATEWAY_EXPECT)})
    monkeypatch.setattr(wd, "push_state_safe", lambda prev=None, at=None: {
        "state": "same", "warn": False, "cached": False,
        "checked_at": "2026-12-07T02:20:00", "rc": 0,
        "local_head": "aaaaaaa1", "local_tree": "bbbbbbb2",
        "remote_head": "aaaaaaa1", "remote_tree": "bbbbbbb2",
        "ahead": 0, "behind": 0, "forked": False, "why": ""})
    monkeypatch.setattr(wd, "forward_continuity_safe", lambda prev=None, at=None: {
        "state": "OK", "warn": False, "cached": False,
        "checked_at": "2026-12-07T02:20:00", "rc": 0,
        "counts": {"valid": 1, "missing": 0, "empty": 0, "backfill": 0}, "longest_run": 1})
    _stub(monkeypatch, 0, MIXED_OUT)

    assert wd.main() == 0

    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    lease = payload["queue_lease"]
    assert lease["state"] == "ok" and lease["warn"] is True
    assert (lease["reclaimable"], lease["renewed"], lease["keep"]) == (1, 1, 1)
    assert lease["checked_at"] and lease["total"] == 3
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8")
    assert "lease=r1/w1/k1" in log
    assert "WARNING queue_lease reclaimable=1" in log
    assert "q-101" in log


def test_main_survives_lease_failure(tmp_path, monkeypatch):
    """体检失败只降级成 unknown：快照照写、退出码仍 0。"""
    monkeypatch.setattr(wd, "LOGS", tmp_path)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    monkeypatch.setattr(wd, "port_open", lambda *a, **k: True)
    monkeypatch.setattr(wd, "restart_dashboard", lambda: (True, "noop"))
    monkeypatch.setattr(wd, "run_refill", lambda: "REFILL +0")
    monkeypatch.setattr(wd, "queue_state", lambda: {
        "done": 0, "pending": 0, "failed": 0, "running": None, "running_since": None})
    monkeypatch.setattr(wd, "distill_state", lambda: {
        "done": 0, "target": 100, "stale_h": None, "last_ts": None, "teacher": False})
    monkeypatch.setattr(wd, "ledger_state_safe", lambda: {
        "status": "ok", "red": False, "latest_trade_date": None, "days_since": None,
        "backfill": 0, "valid_candidates": 0, "picks": 0})
    monkeypatch.setattr(wd, "dispatcher_state_safe", lambda: {"status": "alive", "age_s": 5, "pid": 1})
    monkeypatch.setattr(wd, "gateway_auth_state", lambda: {
        "status": "skipped", "why": "token 未配置", "url": None,
        "no_header": None, "with_header": None, "expect": dict(wd.GATEWAY_EXPECT)})
    monkeypatch.setattr(wd, "push_state_safe", lambda prev=None, at=None: {
        "state": "unknown", "warn": False, "cached": False,
        "checked_at": "2026-12-07T02:20:00", "rc": 2, "why": "boom"})
    monkeypatch.setattr(wd, "forward_continuity_safe", lambda prev=None, at=None: {
        "state": "unknown", "warn": False, "cached": False,
        "checked_at": "2026-12-07T02:20:00", "rc": 2, "why": "boom"})
    _stub(monkeypatch, -1, "subprocess.TimeoutExpired: 10s")

    assert wd.main() == 0
    lease = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))["queue_lease"]
    assert lease["state"] == "unknown" and lease["warn"] is False
