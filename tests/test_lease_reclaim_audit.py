"""q-519 reclaim 误杀审计单测：不读生产 journal/queue，全部用 tmp 造样本。

覆盖：时间戳（naive/Z/偏移）、detail 解析（时间线 vs 事件线）、证据反推矩阵、
journal 坏行/空文件/窗口过滤、stale_log 解析、journal+stale_log 去重后重建证据、
「无死亡证据」判据边界、自检（真 lease_death 全绿 / 假实现被抓住）、
CLI rc（干净=0、cutoff 后误杀=1、缺文件=2）以及 --check 不写盘。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import lease_reclaim_audit as lra  # noqa: E402

NOW = datetime(2026, 12, 7, 13, 40, 0)


def jline(ts: str, *, action: str = "reclaim", target: str = "q-1",
          detail: str = "提前回收｜自定义原因｜holder_pid=0｜存活=False",
          actor: str = "tick:q-1") -> str:
    return json.dumps({"ts": ts, "actor": actor, "task": target, "action": action,
                       "target": target, "detail": detail, "pid": 1, "host": "H"},
                      ensure_ascii=False)


def write_journal(tmp_path: Path, lines: list[str], name: str = "journal.jsonl") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return p


def write_queue(tmp_path: Path, items: list[dict], name: str = "queue.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 时间戳


def test_parse_ts_naive_z_and_offset_agree():
    naive = lra.parse_ts("2026-12-07T12:40:16")
    assert naive == datetime(2026, 12, 7, 12, 40, 16)
    assert naive.tzinfo is None
    # 同一时刻两种写法：UTC 的 Z 与 +00:00 都应换算到本地（东八区 → 20:40）
    z = lra.parse_ts("2026-12-07T04:40:16Z")
    off = lra.parse_ts("2026-12-07T04:40:16+00:00")
    assert z == off
    assert z.tzinfo is None
    if datetime.now().astimezone().utcoffset() == timedelta(hours=8):
        assert z == datetime(2026, 12, 7, 12, 40, 16)


def test_parse_ts_garbage_returns_none():
    assert lra.parse_ts("") is None
    assert lra.parse_ts(None) is None
    assert lra.parse_ts("not-a-time") is None
    assert lra.parse_ts("2026/12/07 12:40") is None


# ---------------------------------------------------------------- detail 解析


def test_parse_detail_time_line():
    head, reason, holder, expect = lra.parse_detail(
        "超时回收｜reclaim｜原 claimed_by=tick:q-1｜holder_pid=0｜存活=False")
    assert (head, reason, holder, expect) == ("超时回收", "reclaim", 0, 0)


def test_parse_detail_event_line_with_expect_pid():
    head, reason, holder, expect = lra.parse_detail(
        "pid_dead｜reap 确认｜原因=补容量｜原 claimed_by=tick:q-9｜holder_pid=4242｜expect_pid=4242")
    assert head == "pid_dead"
    assert holder == 4242 and expect == 4242
    assert reason == "reap 确认"


# ---------------------------------------------------------------- 证据反推矩阵


@pytest.mark.parametrize("holder,death,reason,expect,want", [
    (0, "hard_line", "x", 0, "hard_line"),          # 显式码优先
    (0, "pid_dead", "x", 0, "pid_dead"),
    (0, None, "reclaim", 0, "hard_line_inferred"),  # _stale_reason 只在这条硬线上给 reclaim
    (41052, None, "early_dead", 0, "pid_dead_inferred"),
    (41052, None, "timeout", 0, "pid_dead_inferred"),
    (0, None, "early_dead", 0, "none"),             # 没 pid 的 early_dead 不合口径 → 不算证据
    (0, None, "reap 二次确认进程树已死", 34672, "pid_dead"),  # expect_pid 是 reap 判死的那个
    (4242, None, "自定义原因", 0, "unproven"),       # 有 pid 但没留探活结果
    (0, None, "自定义原因", 0, "none"),
    # q-504 之后时间线路径写的是人话（机器码丢了），要靠文本反推
    (0, None, "超过 120 分钟硬线", 0, "hard_line_inferred"),
    (41052, None, "holder_pid 41052 已退出（按进程判定，不必等 90 分钟线）", 0, "pid_dead_inferred"),
    (0, None, "holder_pid 0 已退出（按进程判定）", 0, "none"),
])
def test_resolve_evidence_matrix(holder, death, reason, expect, want):
    assert lra.resolve_evidence(holder, death, reason, expect) == want


# ---------------------------------------------------------------- journal 采集


def test_collect_journal_empty_and_missing(tmp_path):
    empty = write_journal(tmp_path, [])
    events, stats = lra.collect_journal(str(empty), now=NOW)
    assert events == [] and stats["lines"] == 0
    events, stats = lra.collect_journal(str(tmp_path / "nope.jsonl"), now=NOW)
    assert events == [] and stats["lines"] == 0


def test_collect_journal_bad_lines_and_valid(tmp_path):
    p = write_journal(tmp_path, [
        "{not json",
        "[1,2,3]",
        json.dumps({"ts": "bad-ts", "action": "reclaim", "target": "q-2"}),
        jline("2026-12-07T12:40:16", target="q-2"),
    ])
    events, stats = lra.collect_journal(str(p), now=NOW)
    assert stats["bad_lines"] == 3
    assert stats["reclaim"] == 1
    assert [e.task for e in events] == ["q-2"]
    assert events[0].evidence == "none" and events[0].is_no_evidence_reclaim


def test_collect_journal_window_and_aggregate(tmp_path):
    old = (NOW - timedelta(days=9)).strftime("%Y-%m-%dT%H:%M:%S")
    p = write_journal(tmp_path, [
        jline(old, target="q-old"),
        jline("2026-12-07T12:40:16", action="release", target="q-444",
              detail="死租约还回队列：reap 二次确认（expect_pid=0）"),
        jline("2026-12-07T12:40:16", action="release", target="",
              detail="reap→release｜q-444, q-457 的持有进程已死"),
        jline("2026-12-07T12:48:12", action="release", target="q-474",
              detail="死租约还回队列：reap 二次确认（expect_pid=34672）"),
    ])
    events, stats = lra.collect_journal(str(p), since=NOW - timedelta(days=7), now=NOW)
    assert stats["skipped_old"] == 1
    assert stats["release"] == 3 and stats["release_aggregate"] == 1
    tasks = sorted(e.task for e in events)
    assert tasks == ["q-444", "q-474"]
    assert [e.evidence for e in events if e.task == "q-474"] == ["pid_dead"]


# ---------------------------------------------------------------- stale_log 采集


def test_collect_stale_log_filters_and_death_field(tmp_path):
    q = write_queue(tmp_path, [
        {"id": "q-1", "stale_log": [
            {"ts": "2026-12-07T10:55:10", "holder_pid": 0, "alive": False, "reason": "reclaim"},
            {"ts": "bad-ts", "holder_pid": 3},
            {"ts": "2026-11-01T00:00:00", "holder_pid": 9, "reason": "early_dead"},
            {"ts": "2026-12-07T13:30:00", "holder_pid": 77, "alive": False,
             "reason": "reap 确认", "death": "pid_dead"},
        ]},
        {"id": "q-2", "stale_log": "not-a-list"},
        "garbage",
    ])
    st, stats = lra.collect_stale_log(json.loads(q.read_text(encoding="utf-8")),
                                      since=NOW - timedelta(days=7), now=NOW)
    assert stats["bad_ts"] == 1
    assert stats["skipped_old"] == 1
    assert stats["entries"] == 2
    assert all(e.channel == "queue:stale_log" for e in st)
    first = next(e for e in st if e.ts == datetime(2026, 12, 7, 10, 55, 10))
    assert first.evidence == "hard_line_inferred"
    last = next(e for e in st if e.ts == datetime(2026, 12, 7, 13, 30))
    assert last.task == "q-1" and last.evidence == "pid_dead"


# ---------------------------------------------------------------- 去重 + 重建证据


def test_merge_dedups_release_and_stale_log_and_rebuilds_evidence():
    release = lra.ReclaimEvent(
        ts=datetime(2026, 12, 7, 12, 48, 12), channel="journal:release", task="q-474",
        actor="manual", holder_pid=0, detail="死租约还回队列（expect_pid=34672）",
        reason="reap 二次确认进程树已死", expect_pid=34672, evidence="none")
    stale = lra.ReclaimEvent(
        ts=datetime(2026, 12, 7, 12, 48, 12), channel="queue:stale_log", task="q-474",
        actor="", holder_pid=34672, detail="reap 二次确认进程树已死",
        reason="reap 二次确认进程树已死", evidence="unproven")
    merged = lra.merge_events([release], [stale])
    assert len(merged) == 1
    ev = merged[0]
    assert ev.holder_pid == 34672 and ev.actor == "manual"
    assert ev.channel == "journal:release"
    assert ev.evidence == "pid_dead" and ev.verdict == "pid_dead"


def test_merge_keeps_two_tasks_in_same_minute_apart():
    base = dict(ts=datetime(2026, 12, 7, 12, 40, 15), channel="queue:stale_log",
                actor="", holder_pid=0, detail="", reason="reclaim", evidence="hard_line_inferred")
    merged = lra.merge_events([], [lra.ReclaimEvent(task="q-a", **base),
                                   lra.ReclaimEvent(task="q-b", **base)])
    assert len(merged) == 2


# ---------------------------------------------------------------- 判据边界


def test_no_evidence_flag_boundary():
    hard = lra.ReclaimEvent(ts=NOW, channel="journal:reclaim", task="q-1", actor="a",
                            holder_pid=0, detail="超时回收｜reclaim", reason="reclaim",
                            evidence="hard_line_inferred")
    none = lra.ReclaimEvent(ts=NOW, channel="journal:reclaim", task="q-2", actor="a",
                            holder_pid=0, detail="提前回收｜自定义", reason="自定义", evidence="none")
    with_pid = lra.ReclaimEvent(ts=NOW, channel="journal:reclaim", task="q-3", actor="a",
                                holder_pid=4242, detail="x", reason="x", evidence="unproven")
    assert hard.is_no_evidence_reclaim is False   # 120 分钟硬线不算误杀
    assert none.is_no_evidence_reclaim is True
    assert with_pid.is_no_evidence_reclaim is False


# ---------------------------------------------------------------- 自检


def test_selftest_passes_with_real_lease_death():
    from ops.queue import lease_death
    cases = lra.selftest_lease_death(lease_death, NOW)
    assert len(cases) == 6
    assert all(c["ok"] for c in cases), cases


def test_selftest_catches_bad_implementation():
    cases = lra.selftest_lease_death(lambda item, alive=None, at=None: None, NOW)
    assert [c["ok"] for c in cases].count(False) >= 2   # 两个 hard_line 用例必须被抓住


# ---------------------------------------------------------------- 写出路径探针


def test_write_path_probe_all_green_with_real_modules():
    cases = lra.probe_write_path(NOW)
    assert len(cases) == 4
    assert all(c["ok"] for c in cases), cases


def test_write_path_probe_leaves_env_untouched(monkeypatch):
    """探针自己收尾：跑完必须把 ASTOCK_JOURNAL_PATH/DEDUP 恢复原值。"""
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", "should-be-restored.jsonl")
    monkeypatch.setenv("ASTOCK_JOURNAL_DEDUP", "on")
    lra.probe_write_path(NOW)
    import os
    assert os.environ["ASTOCK_JOURNAL_PATH"] == "should-be-restored.jsonl"
    assert os.environ["ASTOCK_JOURNAL_DEDUP"] == "on"


def test_audit_includes_write_path_and_probe_failure_is_rc1(tmp_path, monkeypatch):
    j = write_journal(tmp_path, [])
    q = write_queue(tmp_path, [])
    res = lra.audit(str(j), str(q), days=7, cutoff="2026-12-07T13:12", now=NOW)
    assert {"case", "expect", "actual", "ok"} <= set(res["write_path"][0])
    monkeypatch.setattr(lra, "probe_write_path",
                        lambda at, lease_max_min=120: [{"case": "bad", "expect": 1,
                                                        "actual": 2, "ok": False}])
    res2 = lra.audit(str(j), str(q), days=7, cutoff="2026-12-07T13:12", now=NOW)
    assert res2["rc"] == 1


# ---------------------------------------------------------------- 汇总 / CLI


def _clean_journal(tmp_path: Path) -> Path:
    return write_journal(tmp_path, [
        jline("2026-12-07T12:40:16", action="release", target="q-474",
              detail="死租约还回队列（expect_pid=34672）"),
        jline("2026-12-07T12:50:00", detail="超时回收｜reclaim｜原 claimed_by=tick:x｜holder_pid=0｜存活=False"),
    ])


def test_audit_clean_is_rc0(tmp_path):
    j = _clean_journal(tmp_path)
    q = write_queue(tmp_path, [])
    res = lra.audit(str(j), str(q), days=7, cutoff="2026-12-07T13:12", now=NOW)
    assert res["rc"] == 0
    assert res["totals"]["no_evidence_post_cutoff"] == 0
    assert res["totals"]["by_verdict"].get("pid_dead") == 1
    assert all(c["ok"] for c in res["selfcheck"])


def test_audit_post_cutoff_violation_is_rc1(tmp_path):
    j = write_journal(tmp_path, [
        jline("2026-12-07T13:30:00", detail="提前回收｜自定义原因｜holder_pid=0｜存活=False",
              actor="tick:q-519"),
    ])
    q = write_queue(tmp_path, [])
    res = lra.audit(str(j), str(q), days=7, cutoff="2026-12-07T13:12", now=NOW)
    assert res["rc"] == 1
    assert res["totals"]["no_evidence_post_cutoff"] == 1
    assert res["no_evidence_rows"][0]["task"] == "q-1"


def test_audit_missing_queue_is_rc2(tmp_path):
    j = _clean_journal(tmp_path)
    res = lra.audit(str(j), str(tmp_path / "nope.json"), days=7,
                    cutoff="2026-12-07T13:12", now=NOW)
    assert res["rc"] == 2 and res["missing"]


def test_run_check_does_not_write_and_reports(tmp_path):
    j = _clean_journal(tmp_path)
    q = write_queue(tmp_path, [])
    md = tmp_path / "out.md"
    rc, res, text = lra.run(["--check", "--journal", str(j), "--queue", str(q),
                             "--md-out", str(md), "--cutoff", "2026-12-07T13:12",
                             "--now", "2026-12-07T13:40:00"])
    assert rc == 0
    assert not md.exists()                     # --check 不写盘
    assert "结论：PASS" in text and "q-477" in text


def test_render_markdown_has_required_sections():
    # 用最小 result 直接渲染，避免依赖生产 journal/queue
    result = {
        "generated_at": "2026-12-07T13:40:00",
        "window": {"since": "2026-12-01T00:00:00", "until": "2026-12-07T13:40:00", "days": 7},
        "cutoff": "2026-12-07T13:12:00",
        "journal": {"lines": 0, "bad_lines": 0, "reclaim": 0, "release": 0,
                    "release_aggregate": 0, "skipped_old": 0, "skipped_notarget": 0},
        "stale_log": {"items": 0, "entries": 0, "skipped_old": 0, "bad_ts": 0},
        "events": [],
        "totals": {"events": 0, "by_channel": {}, "by_death": {}, "by_verdict": {},
                   "by_actor_top": [], "by_task_top": [], "post_cutoff_events": 0,
                   "no_evidence_total": 1, "no_evidence_post_cutoff": 1, "unproven_total": 0},
        "no_evidence_rows": [{"ts": "2026-12-07T13:30:00", "channel": "journal:reclaim",
                              "task": "q-9", "actor": "tick:q-9", "holder_pid": 0,
                              "death": None, "reason": "自定义", "evidence": "none",
                              "verdict": "no_evidence"}],
        "selfcheck": [{"case": "c1", "expect": None, "actual": None, "ok": True}],
        "stats": {"lease_max_min": 120, "stale_min": 90, "early_reclaim_min": 3},
        "missing": [], "rc": 1,
    }
    md = lra.render_markdown(result, [{"ts": "t", "actor": "a", "action": "patrol_hourly",
                                       "detail": "q-477 死租约重置"}])
    for key in ("结论：FAIL", "窗口真实读数", "无死亡证据却回收", "q-477 12:43 案例出处",
                "坏样本自检", "cutoff 后", "复现"):
        assert key in md
    assert "**是**" in md            # cutoff 后的误杀行要被标出来
