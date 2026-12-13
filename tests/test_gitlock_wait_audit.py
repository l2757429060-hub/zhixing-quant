"""scripts/gitlock_wait_audit.py 的单测：正常配对 / 缺 release / 跨日重试 三例为主。

口径要点：journal 是并发写的，坏行不能被当成错误；缺 release 的锁必须单列成孤儿，
不许静默丢掉（否则持锁时长会被低估）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load():
    spec = importlib.util.spec_from_file_location(
        "gitlock_wait_audit", ROOT / "scripts" / "gitlock_wait_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = _load()
TH = {"WARN_AT": 300.0, "STALE": 600.0, "YIELD_AT": 120.0, "POLL": 1.0}


def _acq(ts, pid, actor):
    return {"ts": ts, "actor": actor, "action": "gitlock", "target": "ops/.git_write.lock",
            "detail": f"拿到写锁（holder pid {pid}）", "pid": 1, "host": "H"}


def _rel(ts, pid, owner, actor="manual"):
    return {"ts": ts, "actor": actor, "action": "gitunlock", "target": "ops/.git_write.lock",
            "detail": f"释放写锁（代放者 pid {pid} → 999，owner {owner}）", "pid": 999, "host": "H"}


def _wait(ts, actor, seconds, holder, holder_age=5, collisions=None):
    return {"ts": ts, "actor": actor, "action": "gitlock_wait", "target": "ops/.git_write.lock",
            "detail": (f"等锁 {seconds}s 建议让位（持有者 pid {holder} 已持有 {holder_age}s，"
                       f"撞锁 {collisions if collisions is not None else seconds} 次）"),
            "pid": 7, "host": "H"}


def test_normal_pairing_duration_and_owner():
    rows = [
        _acq("2026-12-07T10:00:00", 100, "tick:q-a"),
        _rel("2026-12-07T10:01:30", 100, "q-a", actor="tick:q-a"),
        _acq("2026-12-07T10:05:00", 200, "tick:q-b"),
        _rel("2026-12-07T10:05:02", 200, "q-b", actor="tick:q-b"),
    ]
    res = audit.pair_holds(rows)
    assert len(res["pairs"]) == 2 and res["orphans"] == []
    first = res["pairs"][0]
    assert first["seconds"] == 90.0
    assert first["owner"] == "q-a" and first["acquired_by"] == "q-a"
    assert first["released_by"] == "q-a"
    stats = audit.hold_stats(res["pairs"], datetime.fromisoformat("2026-12-07T11:00:00"),
                             TH["STALE"], TH["WARN_AT"])
    assert stats["p50"] == 2.0 and stats["max"] == 90.0 and stats["over_warn"] == 0


def test_missing_release_counted_as_orphan():
    rows = [
        _acq("2026-12-07T10:05:00", 111, "tick:q-a"),
        _acq("2026-12-07T10:10:00", 222, "tick:q-b"),
        _rel("2026-12-07T10:10:05", 222, "q-b", actor="tick:q-b"),
    ]
    res = audit.pair_holds(rows)
    assert len(res["pairs"]) == 1 and [o["pid"] for o in res["orphans"]] == [111]
    s = audit.summarize(rows, TH, (datetime.fromisoformat("2026-12-07T00:00:00"),
                                   datetime.fromisoformat("2026-12-07T10:10:05")))
    assert s["orphans"]["count"] == 1
    # 孤儿锁的年龄按「日志末尾」算：10:05 拿的、日志停在 10:10:05 → 305s，尚未越 STALE
    assert s["orphans"]["max_age"] == 305.0
    assert s["orphans"]["over_stale_at_log_end"] == 0
    # 缺 release 不能算成 0 秒持锁：它不进 pairs
    assert s["holds"]["count"] == 1


def test_cross_day_hold_and_retry():
    rows = [
        _acq("2026-12-06T23:58:00", 300, "tick:q-x"),
        _rel("2026-12-07T00:03:00", 300, "q-x", actor="tick:q-x"),
        _wait("2026-12-06T23:58:30", "tick:q-y", 120, 300),
        _wait("2026-12-06T23:59:40", "tick:q-y", 120, 300, holder_age=100),
    ]
    res = audit.pair_holds(rows)
    assert res["pairs"][0]["seconds"] == 300.0
    waits = audit.wait_stats(rows, TH["YIELD_AT"])
    assert len(waits["episodes"]) == 1, "跨日只隔 70s，应归为同一段等待"
    assert waits["retries"] == 1
    assert waits["by_kind"]["yield"] == 2


def test_synthetic_pid_skipped_but_release_kept():
    rows = [
        _acq("2026-12-07T09:00:00", 999999, "manual"),
        _rel("2026-12-07T09:00:01", 999999, "未记", actor="manual"),
        _acq("2026-12-07T09:05:00", 555, "tick:q-a"),
        _rel("2026-12-07T09:05:03", 555, "q-a", actor="tick:q-a"),
    ]
    res = audit.pair_holds(rows)
    assert res["synthetic_acquires"] == 1
    assert len(res["pairs"]) == 1 and res["pairs"][0]["holder_pid"] == 555


def test_timeout_detail_parsed_and_collisions_are_poll_counts():
    rows = [
        _acq("2026-12-07T11:00:00", 400, "tick:q-h"),
        {"ts": "2026-12-07T11:01:00", "actor": "tick:q-w", "action": "gitlock_wait",
         "detail": "等锁 60s 后按 --wait 60.0 让位（持有者 pid 400，撞锁 60 次）", "pid": 8, "host": "H"},
        _rel("2026-12-07T11:01:10", 400, "q-h", actor="tick:q-h"),
    ]
    waits = audit.wait_stats(rows, TH["YIELD_AT"])
    assert waits["by_kind"]["timeout"] == 1
    assert waits["events"][0]["holder"] == 400
    assert waits["collisions_match_wait"] == 1


def test_bad_line_skipped_and_busy_ratio(tmp_path, capsys):
    journal = tmp_path / "journal.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in (
        _acq("2026-12-07T10:00:00", 100, "tick:q-a"),
        _rel("2026-12-07T10:00:30", 100, "q-a", actor="tick:q-a"),
    )]
    journal.write_text("\n".join(lines) + '\nt": "HOST"}\n', encoding="utf-8")  # 末尾一条被撕裂的半行
    rc = audit.main(["--journal", str(journal), "--since", "2026-12-07T00:00:00",
                     "--window-start", "2026-12-07T10:00:00",
                     "--window-end", "2026-12-07T10:01:00", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["journal"]["bad_lines"] == 1
    assert out["holds"]["count"] == 1
    assert abs(out["busy"]["ratio"] - 0.5) < 1e-9


# --- 2026-12-07T14:03 真实样本回归：持锁 600s 的锁被 reclaim 收尾 -----------------


def _reclaim(ts, pid, seconds=600, trigger="acquire", actor="manual"):
    return {"ts": ts, "actor": actor, "action": "gitlock_reclaim", "target": "ops/.git_write.lock",
            "detail": (f"强制回收写锁（pid {pid}，持锁 {seconds}s 超过强制回收线 600s，"
                       f"触发场景 {trigger}）"), "pid": 1, "host": "H"}


def _warn(ts, pid, age):
    return {"ts": ts, "actor": "manual", "action": "gitlock_warn", "target": "ops/.git_write.lock",
            "detail": f"长持有告警（pid {pid} 已持有 {age}s，告警线 300s）", "pid": 1, "host": "H"}


def test_reclaim_closes_orphan_and_shows_over_threshold():
    """q-515 真实形状：13:53:03 拿锁、没 release，14:03:03 被按 STALE 回收。

    旧口径把它当「挂到日志末尾的孤儿」，报告里就写成「0 条越过 300s」——实际是
    一条 600s 的真实长持有。收尾必须按回收时刻，并进入 over_warn / over_stale。
    """
    rows = [
        _acq("2026-12-07T13:53:03", 28144, "tick:q-515"),
        _warn("2026-12-07T13:58:49", 28144, 346),
        _warn("2026-12-07T14:00:41", 28144, 459),
        _reclaim("2026-12-07T14:03:03", 28144, seconds=600),
    ]
    res = audit.pair_holds(rows)
    assert [o["pid"] for o in res["orphans"]] == [28144]
    closure = audit.reclaim_closure(rows, res["pairs"], res["orphans"])
    assert len(closure["closed"]) == 1 and res["orphans"] == []
    assert res["pairs"][0]["seconds"] == 600.0
    assert res["pairs"][0]["end_reason"] == "reclaim"
    stats = audit.hold_stats(res["pairs"], datetime.fromisoformat("2026-12-07T14:10:00"),
                             TH["STALE"], TH["WARN_AT"])
    assert stats["over_warn"] == 1 and stats["over_stale"] == 1
    assert stats["capped_by_reclaim"] == 1


def test_warn_without_release_flagged_but_synthetic_reclaim_ignored():
    rows = [
        _acq("2026-12-07T11:20:00", 111, "tick:q-a"),
        _warn("2026-12-07T11:21:53", 111, 468),
        _warn("2026-12-07T11:21:55", 111, 470),
        _reclaim("2026-12-07T11:30:00", 999999, seconds=218811614),  # pytest 哨兵，不该收真实孤儿
    ]
    res = audit.pair_holds(rows)
    audit.reclaim_closure(rows, res["pairs"], res["orphans"])
    assert [o["pid"] for o in res["orphans"]] == [111]
    w = audit.warn_stats(rows, res["orphans"])
    assert w["events"] == 2 and w["holders"] == 1 and w["max_age"] == 470
    assert w["holders_unreleased"] == 1


def test_reclaim_without_acquire_is_reported_not_dropped():
    rows = [_acq("2026-12-07T10:00:00", 222, "tick:q-b"),
            _rel("2026-12-07T10:00:05", 222, "q-b", actor="tick:q-b"),
            _reclaim("2026-12-07T10:10:00", 444, seconds=600)]
    s = audit.summarize(rows, TH, (datetime.fromisoformat("2026-12-07T00:00:00"),
                                   datetime.fromisoformat("2026-12-07T10:10:00")))
    assert s["reclaim_closed"]["count"] == 0
    assert s["reclaim_closed"]["unmatched"] == 1
    assert s["orphans"]["count"] == 0
