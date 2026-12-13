"""tests/test_handoff_lock.py — 开工简报里的「写锁」一行（q-516）

接线验收：`handoff.py brief` 每轮开工都会跑一次 `lock_drift.inspect()`，
所以这里只验两件事——
    1) 一致/漂移两种状态在简报里各自显示 OK / RED；
    2) 巡检模块缺失或自身出错时降级，整份简报照样能渲染（不许把开工入口拖垮）。
全部写 tmp_path，不碰真实 `ops/.git_write.lock` 与 `data/logs/journal.jsonl`。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_handoff():
    spec = importlib.util.spec_from_file_location("handoff_under_test", ROOT / "ops" / "handoff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hd = _load_handoff()
NOW = datetime(2026, 12, 7, 13, 30, 0)


def _pair(tmp_path: Path, *, lock_owner: str, journal_actor: str) -> tuple[Path, Path]:
    at = (NOW - timedelta(seconds=30)).isoformat(timespec="seconds")
    lock = tmp_path / ".git_write.lock"
    lock.write_text(f"4242 1796621226.326 {at}" + (f" {lock_owner}" if lock_owner else ""), encoding="utf-8")
    journal = tmp_path / "journal.jsonl"
    journal.write_text(json.dumps({"ts": "2026-12-07T13:28:10", "actor": journal_actor, "task": "",
                                   "action": "gitlock", "target": "ops/.git_write.lock",
                                   "detail": "拿到写锁（holder pid 4242）"}, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    return lock, journal


def _payload(lock: dict) -> dict:
    return {"last_finish": None, "open_slots": [], "commits": [], "closed": [],
            "slots": {}, "journal": {}, "decisions": [], "lock": lock,
            "queue": {"done": 0, "failed": 0, "pending": 0, "claimable": 0, "deferred": 0,
                      "in_progress": None}}


def test_consistent_lock_line(tmp_path):
    lock, journal = _pair(tmp_path, lock_owner="q-508", journal_actor="tick:q-508")
    snap = hd.lock_snapshot(ROOT, lock=lock, journal=journal)
    assert snap["ok"] and snap["rc"] == 0
    assert "OK" in snap["line"] and "q-508" in snap["line"]


def test_drift_lock_line_is_red(tmp_path):
    lock, journal = _pair(tmp_path, lock_owner="q-508", journal_actor="tick:q-509")
    snap = hd.lock_snapshot(ROOT, lock=lock, journal=journal)
    assert snap["ok"] and snap["rc"] == 2 and snap["verdict"] == "RED"
    assert "RED" in snap["line"] and "q-508" in snap["line"] and "q-509" in snap["line"]


def test_missing_files_are_free(tmp_path):
    snap = hd.lock_snapshot(ROOT, lock=tmp_path / "none.lock", journal=tmp_path / "none.jsonl")
    assert snap["ok"] and snap["rc"] == 0 and "空闲" in snap["line"]


def test_missing_module_degrades(tmp_path):
    """root 下没有 ops/lock_drift.py：快照降级成 ok=false + error，不抛异常。"""
    snap = hd.lock_snapshot(tmp_path)
    assert snap["ok"] is False and "error" in snap


def test_render_shows_lock_section_and_red_hint(tmp_path):
    lock, journal = _pair(tmp_path, lock_owner="q-508", journal_actor="tick:q-509")
    snap = hd.lock_snapshot(ROOT, lock=lock, journal=journal)
    text = hd.render(_payload(snap))
    assert "## 写锁" in text
    assert "锁归属漂移" in text and "python ops/lock_drift.py" in text


def test_render_survives_degraded_lock(tmp_path):
    text = hd.render(_payload({"ok": False, "error": "ImportError: boom"}))
    assert "## 写锁" in text and "巡检降级" in text
    assert "## 接手建议" in text          # 简报主体照常出完
