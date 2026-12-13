"""tests/test_watchdog_push.py — q-129：watchdog 每小时做一次推送分叉自检。

只测 ops/watchdog.py 里的 push_state_safe / run_push_status，不起子进程、不打 GitHub API：
`run_push_status` 整个被打桩，输出按 push_guard --status 的原文格式构造。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_push_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()

SAME_OUT = (
    "local  HEAD d95e888f tree f2f259d5\n"
    "remote main 5ae825e0 tree f2f259d5\n"
    "OK 本地与远端 tree 一致（commit sha 不同只是 API 重建提交，不算分叉）"
)
DIVERGE_OUT = (
    "local  HEAD d95e888f tree f2f259d5\n"
    "remote main 17a2b3c4 tree 0a1b2c3d\n"
    "WARN 本地 HEAD 的 tree 与远端 main 不一致：有未推送提交，或本地落后"
)
UNKNOWN_OUT = (
    "local  HEAD d95e888f tree f2f259d5\n"
    "远端取不到：URLError: <urlopen error timed out>；判不了是否分叉（rc=2）"
)


FORK_OUT = (
    "local  HEAD d95e888f tree f2f259d5\n"
    "fork ahead=126 behind=127\n"
    "remote main 17a2b3c4 tree f2f259d5\n"
    "ALERT 双向分叉 ahead=126 behind=127：本地有远端没有的提交、远端也有本地没有的提交"
    "——plain push 必被拒，先 rebase 摘掉重复提交再推\n"
    "OK 本地与远端 tree 一致（commit sha 不同只是 API 重建提交，不算分叉）"
)


def _stub(monkeypatch, rc: int, out: str, calls: list | None = None):
    def fake(timeout=wd.PUSH_CHECK_TIMEOUT):
        if calls is not None:
            calls.append(timeout)
        return rc, out

    monkeypatch.setattr(wd, "run_push_status", fake)


def test_same_tree_is_clean(monkeypatch):
    """rc=0 / tree 一致 → state=same、warn=false，local/remote tree 各取前 8 位。"""
    _stub(monkeypatch, 0, SAME_OUT)
    block = wd.push_state_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "same"
    assert block["warn"] is False
    assert block["local_tree"] == "f2f259d5"
    assert block["remote_tree"] == "f2f259d5"
    assert block["cached"] is False
    assert block["checked_at"].startswith("2026-12-07T01:05")


def test_diverge_sets_warn_without_acting(monkeypatch):
    """rc=1 / tree 不一致 → state=diverge、warn=true；只写字段，不 push、不 revert。"""
    _stub(monkeypatch, 1, DIVERGE_OUT)
    block = wd.push_state_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "diverge"
    assert block["warn"] is True
    assert block["local_tree"] == "f2f259d5"
    assert block["remote_tree"] == "0a1b2c3d"
    assert block["local_head"] == "d95e888f"
    assert block["remote_head"] == "17a2b3c4"
    # 段里只有判定，没有任何"去执行"的字段——自动 push / revert 不该由巡检器做
    assert set(block) == {
        "state", "warn", "cached", "checked_at", "rc",
        "local_head", "local_tree", "remote_head", "remote_tree",
        "ahead", "behind", "forked", "why",
    }
    assert (block["ahead"], block["behind"], block["forked"]) == (None, None, False)


def test_two_way_fork_warns_even_when_tree_matches(monkeypatch):
    """q-136：tree 一致但 ahead/behind 同时非零 = 历史分叉，plain push 仍会被拒 → warn。"""
    _stub(monkeypatch, 1, FORK_OUT)
    block = wd.push_state_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "diverge"
    assert block["warn"] is True
    assert (block["ahead"], block["behind"], block["forked"]) == (126, 127, True)
    assert block["local_tree"] == block["remote_tree"] == "f2f259d5"


def test_ahead_only_fork_false_and_not_warn(monkeypatch):
    """只有领先（behind=0）是正常待推状态：forked 必须 false。"""
    ahead_only = FORK_OUT.replace("fork ahead=126 behind=127", "fork ahead=3 behind=0")
    _stub(monkeypatch, 0, ahead_only)
    block = wd.push_state_safe(at=datetime(2026, 12, 7, 1, 5))
    assert (block["ahead"], block["behind"], block["forked"]) == (3, 0, False)
    assert block["warn"] is False


def test_unknown_is_not_warn(monkeypatch):
    """rc=2（取不到远端）→ unknown，不算分叉，why 留原文供人判断。"""
    _stub(monkeypatch, 2, UNKNOWN_OUT)
    block = wd.push_state_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "unknown"
    assert block["warn"] is False
    assert block["rc"] == 2
    assert block["remote_tree"] == ""
    assert "远端取不到" in block["why"]


def test_spawn_failure_is_unknown(monkeypatch):
    """起不来/超时（rc=-1）也归 unknown，不把巡检器故障误报成"分叉"。"""
    _stub(monkeypatch, -1, "TimeoutExpired: 60")
    block = wd.push_state_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "unknown"
    assert block["warn"] is False
    assert block["rc"] == -1


def test_same_hour_does_not_call_again(monkeypatch):
    """同一小时内复用上一份快照的 push 块（cached=true），checked_at 不被刷成"刚查过"。"""
    calls: list[int] = []
    _stub(monkeypatch, 1, DIVERGE_OUT, calls)
    plan = datetime(2026, 12, 7, 9, 0, 30)
    first = wd.push_state_safe(at=plan)
    assert len(calls) == 1

    second = wd.push_state_safe(prev={"push": first}, at=datetime(2026, 12, 7, 9, 55, 0))
    assert calls == [wd.PUSH_CHECK_TIMEOUT], "同一小时内又跑了一次 --status"
    assert second["cached"] is True
    assert second["state"] == "diverge"
    assert second["checked_at"] == first["checked_at"]

    # 下一小时才再跑一次
    third = wd.push_state_safe(prev={"push": second}, at=datetime(2026, 12, 7, 10, 2, 0))
    assert len(calls) == 2
    assert third["cached"] is False
    assert third["checked_at"] != first["checked_at"]


def test_cached_block_does_not_survive_next_day(monkeypatch):
    """跨天同小时（前一天 09:xx）也不能复用：只认同一日期同一小时。"""
    calls: list[int] = []
    _stub(monkeypatch, 0, SAME_OUT, calls)
    old = wd.push_state_safe(at=datetime(2026, 12, 6, 9, 5))
    new = wd.push_state_safe(prev={"push": old}, at=datetime(2026, 12, 7, 9, 5))
    assert len(calls) == 2
    assert new["cached"] is False
    assert new["checked_at"] == "2026-12-07T09:05:00"


def test_main_writes_push_block_and_log(tmp_path, monkeypatch):
    """快照必须带 push 段；state 进日志行，diverge 时 warn=true。"""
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
        "state": "diverge", "warn": True, "cached": False,
        "checked_at": "2026-12-07T01:05:00", "rc": 1,
        "local_head": "d95e888f", "local_tree": "f2f259d5",
        "remote_head": "17a2b3c4", "remote_tree": "0a1b2c3d",
        "ahead": 126, "behind": 127, "forked": True, "why": ""})

    assert wd.main() == 0

    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    assert payload["push"]["state"] == "diverge"
    assert payload["push"]["warn"] is True
    assert payload["push"]["local_tree"] == "f2f259d5"
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8")
    assert "push=diverge(f2f259d5/0a1b2c3d)" in log
    assert "fork=126/127" in log, "双向分叉要在日志行里直接可 grep，不然得去翻快照 json"
