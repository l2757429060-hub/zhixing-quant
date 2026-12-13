"""tests/test_journal_dedup_audit.py — q-544 冷却状态体检的守门测试。

验收要求 3 例：正常文件 / 半截 JSON / 文件缺失。
另加 3 例锁住结论本身：entries 不是对象也静默空表、first_epoch 在未来必须被 q-558 消毒成
「夹到 now 并落盘」（q-544 的缺陷结论已随修复反转）、replay 的放大倍数口径。
全部样本合成在 tmp，不读生产 dedup.json、不写 journal。
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

from scripts.journal_dedup_audit import (
    analyze_entries,
    load_journal_module,
    raw_probe,
    replay,
    summarize,
)

MOD = load_journal_module()
KEY = "tick:q-544\x1fwarn\x1fdrill"


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _entry(now: float, count: int = 1) -> dict:
    return {"first_ts": "2026-12-07T14:00:00", "first_epoch": now, "last_ts": "2026-12-07T14:00:00",
            "last_epoch": now, "count": count, "actor": "tick:q-544", "action": "warn",
            "target": "drill", "detail": "冷却状态演练", "pid": 0, "host": "tmp"}


def _journal(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _warn(ts: dt.datetime, key_hint: str = "drill") -> dict:
    return {"ts": ts.isoformat(timespec="seconds"), "actor": "tick:q-544", "task": "q-544",
            "action": "warn", "target": key_hint, "detail": "冷却状态演练", "pid": 0, "host": "tmp"}


# ── 验收 1/3：正常文件 ────────────────────────────────────────────────
def test_probe_normal_counts_window_and_suppressed(tmp_path):
    now = time.time()
    p = _write(tmp_path / "journal.dedup.json",
               {"version": 1, "updated_at": "2026-12-07T14:00:00", "window": 1800.0,
                "entries": {KEY: _entry(now - 60, count=3)}})
    probe = raw_probe(p)
    assert probe["kind"] == "ok"
    assert probe["entries"] == 1
    assert probe["window"] == 1800.0

    st = MOD.load_dedup_state(p)
    an = analyze_entries(st["entries"], 1800.0, now, family=MOD.actor_family)
    assert (an["keys"], an["in_window"], an["expired"], an["future"], an["malformed"]) == (1, 1, 0, 0, 0)
    assert an["suppressed_events"] == 2          # count=3 表示压掉 2 条
    assert an["actors"] == {"tick:q-544": 1}


# ── 验收 2/3：半截 JSON ──────────────────────────────────────────────
def test_probe_truncated_json_is_silently_empty(tmp_path):
    p = tmp_path / "journal.dedup.json"
    p.write_text('{"version": 1, "entries": {"a": {"first_epoch": 17', encoding="utf-8")
    probe = raw_probe(p)
    assert probe["kind"] == "bad_json"
    assert probe["error"]
    st = MOD.load_dedup_state(p)                 # 真口径：吃掉 ValueError，不抛
    assert st["entries"] == {}


# ── 验收 3/3：文件缺失 ───────────────────────────────────────────────
def test_probe_missing_is_silently_empty(tmp_path):
    p = tmp_path / "journal.dedup.json"
    probe = raw_probe(p)
    assert probe["kind"] == "missing" and probe["exists"] is False
    assert MOD.load_dedup_state(p)["entries"] == {}


def test_entries_not_a_mapping_also_degrades(tmp_path):
    p = _write(tmp_path / "journal.dedup.json", {"version": 1, "window": 1800.0, "entries": []})
    assert raw_probe(p)["kind"] == "no_entries"
    assert MOD.load_dedup_state(p)["entries"] == {}


# ── 另一种静默：first_epoch 在未来 → 永不释放（q-558 起改成「夹到 now 并放行」）───
def test_future_first_epoch_is_clamped_not_swallowed(tmp_path):
    """q-544 记录的是缺陷（suppressed=True 永久吞）；q-558 消毒后这条必须落盘并自愈。

    行为反转是**规格变更**，不是放宽：验收从「吞掉」改成「夹到 now + 以当前这条重开窗口」。
    """
    now = time.time()
    journal = tmp_path / "probe_journal.jsonl"
    state = MOD.dedup_path_for(journal)
    entry = _entry(now + 3600)                   # 未来 1 小时，窗口才 1800s
    _write(state, {"version": 1, "window": 1800.0, "entries": {KEY: entry}})
    rec = {"ts": MOD.now_iso(), "actor": "tick:q-544", "task": "q-544", "action": "warn",
           "target": "drill", "detail": "冷却状态演练", "pid": 0, "host": "tmp"}
    suppressed, extra = MOD.dedup_decide(rec, journal, now)
    assert suppressed is False and extra == []   # 不是「永久吞」，当前这条必须落盘
    healed = MOD.load_dedup_state(state)["entries"][KEY]
    assert healed["first_epoch"] <= now + MOD.DEDUP_FUTURE_SLACK
    assert healed["count"] == 1                  # 以当前这条为界重开窗口，旧 count=1 无需收口
    an = analyze_entries(MOD.load_dedup_state(state)["entries"], 1800.0, now, family=MOD.actor_family)
    assert an["future"] == 0 and an["malformed"] == 0, "消毒后状态里不许再有挂在未来的条目"


# ── 放大倍数口径 ─────────────────────────────────────────────────────
def test_replay_merges_inside_window_only():
    t0 = 1_796_600_000.0
    out = replay([(t0 + i * 60.0, "k") for i in range(5)], 1800.0)   # 5 条都在同一窗口
    assert out["lines_without_dedup"] == 5
    assert out["lines_with_dedup"] == 2          # 首条 + 一条 x5 收口行
    assert out["ratio"] == 2.5

    far = replay([(t0 + i * 3600.0, "k") for i in range(3)], 1800.0)  # 跨 3 个窗口
    assert far["lines_with_dedup"] == 3 and far["ratio"] == 1.0


# ── 端到端：状态缺失 + 近期有 warn → FAIL(rc=1) ─────────────────────
def test_summarize_flags_missing_state_with_recent_noise(tmp_path):
    base = dt.datetime.now()
    journal = _journal(tmp_path / "journal.jsonl",
                       [_warn(base - dt.timedelta(seconds=60 * i)) for i in range(5)])
    stat = summarize(journal, None, MOD, with_drill=False)
    assert stat["dedup"]["kind"] == "missing"
    assert stat["amplification"]["recent_24h"]["events"] == 5
    assert stat["amplification"]["recent_24h"]["lines_with_dedup"] == 2
    assert stat["risks"] and stat["verdict"] == "FAIL" and stat["rc"] == 1


def test_summarize_pass_on_healthy_state(tmp_path):
    now = time.time()
    base = dt.datetime.now()
    journal = _journal(tmp_path / "journal.jsonl", [_warn(base - dt.timedelta(seconds=30))])
    _write(MOD.dedup_path_for(journal),
           {"version": 1, "updated_at": MOD.now_iso(), "window": 1800.0,
            "entries": {KEY: _entry(now - 30, count=2)}})
    stat = summarize(journal, None, MOD, with_drill=False)
    assert stat["dedup"]["kind"] == "ok"
    assert stat["verdict"] == "PASS" and stat["rc"] == 0
    assert stat["entries"]["in_window"] == 1
