"""q-575: 「进程层」段去噪——只留仍在跑的启动 + 最近 5 条已结束启动。

背景：派工器每个槽位写一条 `event=start`，正常收工写 `finish`；被 kill / 崩掉那一刻
来不及写 finish，于是 `open_slots()` 一天攒到 170+ 条。旧版 brief 全量打印，真正的
现状（这会儿几路在跑）被 170 行历史埋掉。

修法：`partition_start_slots()` 用 pid + 进程创建时间核验「这条 start 是不是还在跑」，
仍在跑的照实列，已停的只留最近 5 条（供查异常退出），更早的折叠成一行计数。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("handoff_ps", ROOT / "ops" / "handoff.py")
handoff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(handoff)


def _rec(pid, ts_start, event="start", **kw):
    return {"event": event, "pid": pid, "ts_start": ts_start, **kw}


def _starts(n, start_pid=1000):
    return [_rec(start_pid + i, f"2026-12-07T09:{i:02d}:00") for i in range(n)]


# --------------------------------------------------------------------------
# 1) 拆分：活着的全留，已停的只剩最近 keep 条，其余折叠成计数
# --------------------------------------------------------------------------
def test_partition_keeps_live_and_recent_tail():
    rows = [_rec(1, "2026-12-07T09:00:00")]
    rows += _starts(20, start_pid=2000)
    live_pids = {1}

    out = handoff.partition_start_slots(rows, keep=5, probe=lambda r: r["pid"] in live_pids)

    assert [r["pid"] for r in out["live"]] == [1]
    assert [r["pid"] for r in out["recent_stopped"]] == [2015, 2016, 2017, 2018, 2019]
    assert out["folded"] == 15
    assert out["total_open"] == 21


def test_partition_keep_zero_folds_all_stopped():
    rows = _starts(7)
    out = handoff.partition_start_slots(rows, keep=0, probe=lambda r: False)
    assert out["live"] == []
    assert out["recent_stopped"] == []
    assert out["folded"] == 7


def test_partition_excludes_finished_pairs():
    rows = [_rec(1, "2026-12-07T09:00:00"), _rec(1, "2026-12-07T09:30:00", event="finish")]
    rows += _starts(3, start_pid=3000)
    out = handoff.partition_start_slots(rows, keep=1, probe=lambda r: False)
    assert out["total_open"] == 3
    assert out["folded"] == 2
    assert [r["pid"] for r in out["recent_stopped"]] == [3002]


# --------------------------------------------------------------------------
# 2) 默认探针：pid 复用不能算活着（q-574 同款教训）
# --------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32", reason="creation-time probe is Windows-only")
def test_default_probe_rejects_pid_reused_from_earlier_launch():
    from datetime import datetime, timedelta

    now = datetime.now().isoformat(timespec="seconds")
    rec_now = _rec(os.getpid(), now)
    assert handoff._start_still_running(rec_now) is True
    # 同一个 pid（确实是本进程），但启动时间记成三小时前 → 创建时间对不上，是复用
    rec_old = _rec(os.getpid(), (datetime.now() - timedelta(hours=3)).isoformat(timespec="seconds"))
    assert handoff._start_still_running(rec_old) is False


def test_default_probe_dead_pid_is_not_running():
    assert handoff._start_still_running(_rec(999999, "2026-12-07T15:00:00")) is False


def test_default_probe_garbage_pid_is_not_running():
    assert handoff._start_still_running(_rec("not-a-pid", "2026-12-07T15:00:00")) is False


# --------------------------------------------------------------------------
# 3) 简报渲染：不再全量刷 170 行，折叠成一计数行；tail 带 hint
# --------------------------------------------------------------------------
def _brief_with_starts(tmp_path, monkeypatch, n=30):
    (tmp_path / "data" / "logs").mkdir(parents=True, exist_ok=True)
    rows = _starts(n, start_pid=5000)
    rows[-1]["hint"] = "q-123"
    (tmp_path / "data" / "logs" / "handoff.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(handoff, "git_commits", lambda *a, **k: [])
    monkeypatch.setattr(handoff, "closed_in_window", lambda *a, **k: [])
    return handoff.brief(root=tmp_path)


def test_render_folds_history_instead_of_dumping_all(tmp_path, monkeypatch):
    payload = _brief_with_starts(tmp_path, monkeypatch)
    text = handoff.render(payload)
    section = text.split("## 进程层", 1)[1].split("## 现在", 1)[0]

    assert "没有仍在跑的启动记录" in section
    assert "最近 5 条已结束启动" in section
    assert "另有 25 条更早的启动" in section
    assert "已折叠" in section
    # 30 条全打会每行一个 "起于"，折叠后只有 live(0) + tail(5)
    assert section.count("起于") <= 7


def test_render_tail_lines_carry_task_hint(tmp_path, monkeypatch):
    payload = _brief_with_starts(tmp_path, monkeypatch)
    section = handoff.render(payload).split("## 进程层", 1)[1].split("## 现在", 1)[0]
    assert "（q-123）" in section


def test_render_legacy_payload_without_liveness_still_prints_rows():
    """老 payload（--json 存过、或别的脚本手工拼）不能被静默吞掉。"""
    payload = {
        "last_finish": None,
        "open_slots": [_rec(1, "t1", log="a.log"), _rec(2, "t2", log="b.log")],
        "queue": {"done": 0, "failed": 0, "pending": 0, "claimable": 0, "deferred": 0,
                  "in_progress": None, "next": None},
    }
    text = handoff.render(payload)
    section = text.split("## 进程层", 1)[1].split("## 现在", 1)[0]
    assert "pid 1 起于 t1" in section and "pid 2 起于 t2" in section


def test_brief_payload_carries_slot_liveness(tmp_path, monkeypatch):
    payload = _brief_with_starts(tmp_path, monkeypatch)
    lv = payload["slot_liveness"]
    assert lv["total_open"] == 30
    assert lv["folded"] + len(lv["recent_stopped"]) == 30

# --------------------------------------------------------------------------
# 4) q-595: 进程层「存活启动」与槽位段交叉校验——多出 >2 条时点明外壳未退
# --------------------------------------------------------------------------
def _render_payload(live_n, slot_n, lane_n):
    return {
        "last_finish": None,
        "open_slots": [{"pid": 100 + i, "ts_start": "2026-12-07T15:00:00"} for i in range(live_n)],
        "slot_liveness": {
            "live": [{"pid": 100 + i, "ts_start": f"2026-12-07T15:{i:02d}:00"} for i in range(live_n)],
            "recent_stopped": [],
            "folded": 0,
        },
        "slots": {
            "rows": [{"task": f"q-{i}", "files": ["a.py"], "since": "2026-12-07T15:00:00",
                      "sources": ["slots"]} for i in range(lane_n)],
            "counts": {"slots": slot_n, "queue": lane_n, "board": lane_n},
            "consistent": True,
        },
        "journal": {},
        "lock": {},
        "audit": {"alerts": [], "counts": {}},
        "decisions": [],
        "queue": {"done": 0, "failed": 0, "pending": 0, "claimable": 0,
                  "deferred": 0, "in_progress": None, "next": None},
    }


def _process_section(payload):
    return handoff.render(payload).split("## 进程层", 1)[1].split("## 现在", 1)[0]


def test_shell_gap_note_fires_only_above_tolerance():
    assert handoff.shell_gap_note(11, 8, 8) is not None      # 多 3 条 -> 提示
    assert handoff.shell_gap_note(13, 8, 8) is not None      # 多 5 条 -> 提示
    assert handoff.shell_gap_note(10, 8, 8) is None          # 多 2 条 = 容差，不吵
    assert handoff.shell_gap_note(8, 8, 8) is None
    assert handoff.shell_gap_note(0, 8, 0) is None


def test_shell_gap_note_degrades_on_bad_slot_count():
    """槽位读数缺失/坏值时宁可不提示，也不掰一个假差额出来。"""
    assert handoff.shell_gap_note(12, None, 8) is None
    assert handoff.shell_gap_note(12, "?", 8) is None
    assert handoff.shell_gap_note(12, -1, 8) is None
    assert handoff.shell_gap_note(None, 8, 8) is None


def test_shell_gap_note_text_carries_numbers_and_lane_source():
    note = handoff.shell_gap_note(11, 8, 8)
    assert "11" in note and "8" in note and "多 3" in note
    assert "外壳" in note
    assert "8 路" in note


def test_render_warns_when_live_exceeds_slots(tmp_path):
    section = _process_section(_render_payload(live_n=11, slot_n=8, lane_n=8))
    assert "外壳未退" in section
    assert "多 3" in section


def test_render_quiet_when_gap_within_tolerance(tmp_path):
    section = _process_section(_render_payload(live_n=10, slot_n=8, lane_n=8))
    assert "外壳未退" not in section
    assert section.count("仍在跑 pid") == 10
