"""tests/test_gitlock_prod_wait_audit.py — 生产侧等锁/持锁审计的口径钉子（q-518）

钉的是三件容易悄悄错的事：
1) lock→unlock 必须按 holder pid 配对，且超过 PAIR_CAP 的不配（否则 pid 复用会把空档算成持锁，
   max 虚高到几小时——第一版就是这么错的）；
2) leaked / 孤立 unlock 要分开计数，不能拿"锁事件数 - 释放数"冒充泄漏；
3) history 里的 ok=false 是「等满 STALE 后放弃」，必须单独计数，不能被平均进 P95 里当成正常等待。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "gitlock_prod_wait_audit_under_test", ROOT / "scripts" / "gitlock_prod_wait_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = _load_script()


def _line(ts: str, action: str, pid: int) -> str:
    detail = f"拿到写锁（holder pid {pid}）" if action == "gitlock" else f"释放写锁（代放者 pid {pid} → 9999）"
    return json.dumps({"ts": ts, "action": action, "detail": detail}, ensure_ascii=False)


def _write_journal(path: Path) -> None:
    rows = [
        _line("2026-12-07T10:00:00", "gitlock", 111),     # 持 1s
        _line("2026-12-07T10:00:01", "gitunlock", 111),
        _line("2026-12-07T10:00:05", "gitlock", 222),     # 持 61s
        _line("2026-12-07T10:01:06", "gitunlock", 222),
        _line("2026-12-07T10:02:00", "gitlock", 333),     # 泄漏：没有对应 unlock
        # 同一 pid 隔 2h 才 release：超过 PAIR_CAP，不配对，必须记成孤立 unlock
        _line("2026-12-07T10:10:00", "gitlock", 444),
        _line("2026-12-07T12:10:00", "gitunlock", 444),
        "{坏行 not json",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_holds_pair_by_pid_and_drop_over_cap(tmp_path):
    journal = tmp_path / "journal.jsonl"
    _write_journal(journal)
    got = audit.hold_durations(journal)
    assert got["pairs"] == 2, got
    assert sorted(got["holds"]) == [1.0, 61.0], got["holds"]
    assert got["leaked"] == 1, "333 拿到没放，必须算泄漏"
    assert got["over_cap"] == 1, "444 的 2h 空档不能配成持锁，要单列成超上限释放"
    assert got["unlock_without_lock"] == 0
    assert got["bad_lines"] == 1


def test_history_separates_timeout_from_normal_wait(tmp_path):
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"t": "2026-12-07T14:05:15", "ok": True, "wait": 5.0, "by": "q-531", "collisions": 191},
        {"t": "2026-12-07T14:05:35", "ok": False, "wait": 600.06, "by": "tick", "collisions": 592},
        {"t": "2026-12-07T14:06:18", "ok": True, "wait": 194.5, "by": "q-525", "collisions": 169},
    ]), encoding="utf-8")
    got = audit.wait_history(history)
    assert got["samples"] == 3
    assert got["failed"] == 1
    assert audit.percentile(got["waits"], 0.50) == 194.5
    assert max(got["waits"]) == 600.06


def test_summarize_reports_thresholds_and_verdict(tmp_path):
    journal, history = tmp_path / "j.jsonl", tmp_path / "h.json"
    _write_journal(journal)
    history.write_text(json.dumps([{"ok": True, "wait": 594.44}]), encoding="utf-8")
    stat = audit.summarize(journal, history)
    assert stat["thresholds"]["source"].endswith("ops/gitlock.py"), "阈值必须读生产文件，不许写死"
    assert stat["thresholds"]["stale"] == 600
    assert stat["hold"]["pairs"] == 2
    assert stat["wait"]["max"] == 594.4
    # 594s 已经贴着 STALE 线：判读必须落到「排队」而不是「收紧 STALE」
    assert "排队" in audit.render(stat)


def test_wait_events_count_yield_vs_hint(tmp_path):
    """等满上限让位 与 120s 提示 必须分开数：前者是真丢了时间，后者只是提醒。"""
    journal = tmp_path / "j.jsonl"
    journal.write_text("\n".join([
        json.dumps({"ts": "2026-12-07T14:03:15", "action": "gitlock_wait",
                    "detail": "等锁 600s 后按 --wait 600.0 让位（持有者 pid 8112，撞锁 593 次）"}, ensure_ascii=False),
        json.dumps({"ts": "2026-12-07T14:05:35", "action": "gitlock_wait",
                    "detail": "等锁 600s 后按 --wait 600 让位（持有者 pid 4228，撞锁 592 次）"}, ensure_ascii=False),
        json.dumps({"ts": "2026-12-07T14:06:35", "action": "gitlock_wait",
                    "detail": "等锁 120s 建议让位（持有者 pid 21124 已持有 18s，撞锁 119 次）"}, ensure_ascii=False),
    ]) + "\n", encoding="utf-8")
    got = audit.wait_events(journal)
    assert got["events"] == 3
    assert got["yield_at_cap"] == 2 and got["hint_120"] == 1
    assert got["max_wait"] == 600 and got["cap"] == [600]


def test_missing_inputs_degrade_to_zeroes(tmp_path):
    stat = audit.summarize(tmp_path / "nope.jsonl", tmp_path / "nope.json")
    assert stat["hold"]["pairs"] == 0 and stat["wait"]["samples"] == 0
    assert stat["hold"]["max"] == 0.0
