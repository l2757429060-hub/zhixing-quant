"""作业看板数据层测试：只测纯函数与临时文件，不碰真实进程/队列。"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from qwen_tuning import ops_panel


def _write_queue(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    return path


# ---------- wmic 解析 ----------


def test_parse_wmic_datetime_applies_offset():
    got = ops_panel.parse_wmic_datetime("20261206182403.123456+480")
    assert got == datetime(2026, 12, 6, 18, 24, 3)


def test_parse_wmic_datetime_handles_negative_offset_and_garbage():
    assert ops_panel.parse_wmic_datetime("20261206102403.000000-480") == datetime(2026, 12, 6, 10, 24, 3)
    assert ops_panel.parse_wmic_datetime("not-a-date") is None
    assert ops_panel.parse_wmic_datetime(None) is None


def test_parse_wmic_csv_is_header_driven_and_keeps_commas():
    raw = (
        "Node,ProcessId,CreationDate,CommandLine\n"
        'BOX,4321,20261206182403.000000+480,"C:\\x\\doubao.exe -C D:\\repo -p ""a, b"""\n'
    )
    rows = ops_panel.parse_wmic_csv(raw)
    assert len(rows) == 1
    assert rows[0]["pid"] == 4321
    assert "a, b" in rows[0]["cmdline"]
    assert rows[0]["created"] == datetime(2026, 12, 6, 18, 24, 3)


def test_parse_wmic_csv_without_commandline_column_returns_empty():
    assert ops_panel.parse_wmic_csv("Node,ProcessId\nBOX,1\n") == []


def test_list_sessions_filters_by_repo(monkeypatch):
    raw = (
        "Node,ProcessId,CreationDate,CommandLine\n"
        'BOX,11,20261206180000.000000+480,"C:\\doubao.exe -C D:\\repo -p ""x"""\n'
        'BOX,22,20261206180001.000000+480,"C:\\doubao.exe -C D:\\other -p ""y"""\n'
        'BOX,33,20261206180002.000000+480,"C:\\doubao.exe --type=service"\n'
    )

    class Fake:
        stdout = raw.encode("gbk")

    monkeypatch.setattr(ops_panel.subprocess, "run", lambda *a, **k: Fake())
    data = ops_panel.list_sessions(r"D:\repo")
    assert data["ok"] is True
    assert [s["pid"] for s in data["sessions"]] == [11]
    assert data["sessions"][0]["role"] == "会话"


def test_list_sessions_marks_dispatcher_tick(monkeypatch):
    raw = (
        "Node,ProcessId,CreationDate,CommandLine\n"
        'BOX,44,20261206180000.000000+480,"C:\\doubao.exe -C D:\\repo -p ""ops/dispatcher.py tick"""\n'
    )

    class Fake:
        stdout = raw.encode("utf-8")

    monkeypatch.setattr(ops_panel.subprocess, "run", lambda *a, **k: Fake())
    assert ops_panel.list_sessions(r"D:\repo")["sessions"][0]["role"] == "派工器 tick"


def test_list_sessions_reports_probe_failure(monkeypatch):
    def boom(*a, **k):
        raise OSError("wmic missing")

    monkeypatch.setattr(ops_panel.subprocess, "run", boom)
    data = ops_panel.list_sessions()
    assert data["ok"] is False and "wmic" in data["error"] and data["sessions"] == []


# ---------- 队列快照 ----------


def test_queue_snapshot_counts_and_in_progress(tmp_path):
    now = datetime(2026, 12, 6, 18, 30, 0)
    path = _write_queue(tmp_path, [
        {"id": "q-1", "status": "done", "closed_at": "2026-12-06T18:00:00",
         "claimed_at": "2026-12-06T17:50:00", "title": "a"},
        {"id": "q-2", "status": "failed", "closed_at": "2026-12-06T18:05:00", "title": "b"},
        {"id": "q-3", "status": "in_progress", "claimed_at": "2026-12-06T18:20:50",
         "title": "c", "accept": ["x", "y", "z"]},
        {"id": "q-4", "status": "pending", "defer_until": "2026-12-07T07:30:00"},
    ])
    snap = ops_panel.queue_snapshot(path=path, now=now)
    assert snap["counts"] == {"done": 1, "failed": 1, "in_progress": 1, "pending": 1}
    assert snap["today"] == {"done": 1, "failed": 1}
    assert snap["deferred"] == 1
    assert snap["in_progress"]["id"] == "q-3"
    assert snap["in_progress"]["elapsed_s"] == pytest.approx(551.0, abs=1.0)
    assert len(snap["in_progress"]["accept"]) == 2


def test_queue_snapshot_recent_is_newest_first_with_duration(tmp_path):
    now = datetime(2026, 12, 6, 19, 0, 0)
    path = _write_queue(tmp_path, [
        {"id": "old", "status": "done", "closed_at": "2026-12-06T17:00:00",
         "claimed_at": "2026-12-06T16:50:00"},
        {"id": "new", "status": "done", "closed_at": "2026-12-06T18:00:00",
         "claimed_at": "2026-12-06T17:30:00"},
    ])
    recent = ops_panel.queue_snapshot(path=path, now=now)["recent"]
    assert [r["id"] for r in recent] == ["new", "old"]
    assert recent[0]["duration_s"] == pytest.approx(1800.0)


def test_queue_snapshot_survives_missing_file(tmp_path):
    snap = ops_panel.queue_snapshot(path=tmp_path / "nope.json", now=datetime(2026, 12, 6))
    assert snap["counts"] == {} and snap["in_progress"] is None and snap["recent"] == []


# ---------- 派工器三态 ----------


def _dispatcher_files(tmp_path: Path, action: str, last_launch: str | None, beat_age_s: float):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "launches": {"2026-12-06": 3},
        "last_action": action,
        "last_launch_at": last_launch,
        "last_reason": "在跑 q-1，等它结束",
    }, ensure_ascii=False), encoding="utf-8")
    lock = tmp_path / "lock"
    lock.write_text("38808", encoding="utf-8")
    now = datetime(2026, 12, 6, 18, 30, 0)
    stamp = now.timestamp() - beat_age_s
    os.utime(lock, (stamp, stamp))
    return state, lock, now


def test_dispatcher_idle_when_heartbeat_fresh(tmp_path):
    state, lock, now = _dispatcher_files(tmp_path, "waiting", "2026-12-06T18:20:00", 10)
    snap = ops_panel.dispatcher_snapshot(state_path=state, lock_path=lock,
                                        off_path=tmp_path / "off", now=now)
    assert snap["state"] == "idle" and snap["alive"] is True
    assert snap["pid"] == 38808
    assert snap["launches_today"] == 3


def test_dispatcher_working_while_blocked_on_its_tick(tmp_path):
    state, lock, now = _dispatcher_files(tmp_path, "launching", "2026-12-06T18:20:00", 900)
    snap = ops_panel.dispatcher_snapshot(state_path=state, lock_path=lock,
                                        off_path=tmp_path / "off", now=now)
    assert snap["state"] == "working" and snap["alive"] is True
    assert snap["waiting_for_s"] == pytest.approx(600.0, abs=1.0)


def test_dispatcher_offline_when_stale_and_not_launching(tmp_path):
    state, lock, now = _dispatcher_files(tmp_path, "waiting", "2026-12-06T17:00:00", 900)
    snap = ops_panel.dispatcher_snapshot(state_path=state, lock_path=lock,
                                        off_path=tmp_path / "off", now=now)
    assert snap["state"] == "offline" and snap["alive"] is False


def test_dispatcher_offline_when_launch_exceeds_timeout(tmp_path):
    state, lock, now = _dispatcher_files(tmp_path, "launching", "2026-12-06T17:00:00", 1800)
    snap = ops_panel.dispatcher_snapshot(state_path=state, lock_path=lock,
                                        off_path=tmp_path / "off", now=now)
    assert snap["state"] == "offline"


def test_dispatcher_reports_switch_off_file(tmp_path):
    state, lock, now = _dispatcher_files(tmp_path, "waiting", None, 5)
    off = tmp_path / "off"
    off.write_text("", encoding="utf-8")
    snap = ops_panel.dispatcher_snapshot(state_path=state, lock_path=lock, off_path=off, now=now)
    assert snap["switch_off"] is True


# ---------- 时间与渲染 ----------


def test_next_cron_gap_targets_25_and_55(monkeypatch):
    monkeypatch.setattr(ops_panel, "CRON_MINUTES", (25, 55))
    assert ops_panel.next_cron_gap(datetime(2026, 12, 6, 18, 10, 0)) == 900
    assert ops_panel.next_cron_gap(datetime(2026, 12, 6, 18, 30, 0)) == 1500
    assert ops_panel.next_cron_gap(datetime(2026, 12, 6, 18, 56, 0)) == 29 * 60


def test_next_cron_gap_none_when_no_cron():
    # 2026-12-06 两条巡检 cron 已删除，派工器是唯一驱动；面板不能凭空显示"下次窗口"
    assert ops_panel.CRON_MINUTES == ()
    assert ops_panel.next_cron_gap(datetime(2026, 12, 6, 18, 10, 0)) is None


def test_age_s_handles_empty():
    now = datetime(2026, 12, 6, 18, 0, 0)
    assert ops_panel.age_s(None, now) is None
    assert ops_panel.age_s("2026-12-06T17:59:00", now) == 60.0


def test_render_contains_core_lines():
    data = {
        "asof": "2026-12-06T18:30:00",
        "workers": {"count": 1, "slots": 1, "probe_ok": True, "probe_error": None,
                    "sessions": [{"pid": 9, "role": "派工器 tick", "age_s": 60.0}]},
        "queue": {"counts": {"done": 47, "failed": 1}, "pending": 4, "deferred": 1,
                  "today": {"done": 36, "failed": 1},
                  "in_progress": {"id": "q-054", "title": "t", "elapsed_s": 30.0}},
        "dispatcher": {"alive": True, "state": "idle", "pid": 38808, "heartbeat_age_s": 5.0,
                       "launches_today": 3, "max_per_day": 12},
        "next": {"cron_in_s": 900, "dispatcher_in_s": 0},
    }
    text = ops_panel.render(data)
    assert "活跃会话 1 路" in text
    assert "q-054" in text
    assert "今日 完成 36" in text
    assert "3/12" in text


def test_render_marks_adaptive_budget():
    data = {
        "asof": "2026-12-06T22:10:00",
        "workers": {"count": 0, "slots": 0, "probe_ok": True, "probe_error": None, "sessions": []},
        "queue": {"counts": {"done": 53, "failed": 1}, "pending": 4, "deferred": 1,
                  "today": {"done": 5, "failed": 0}, "in_progress": None},
        "dispatcher": {"alive": True, "state": "idle", "pid": 1, "heartbeat_age_s": 5.0,
                       "launches_today": 7, "max_per_day": 36, "adaptive_budget": True},
        "next": {"cron_in_s": None, "dispatcher_in_s": 0},
    }
    text = ops_panel.render(data)
    assert "7/36" in text
    assert "自适应" in text
