"""scripts/heartbeat_sampling_audit.py 单测（q-505）。

审计脚本最容易出的错不是算错，而是**悄悄换口径**：它一旦把「供断」的公式写成自己的一套，
报告里的数就和 `ops/collab_health.py` 对不上，两张表互相打架。所以这里第一优先盖的是
**parity**——同参数下本脚本的读数必须等于 `ch.idle_minutes`；其余盖去重、分桶、封顶、
夜间、覆盖并集、空窗补齐、报告结构。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import collab_health as ch
from scripts import heartbeat_sampling_audit as hb


# ---------------------------------------------------------------- 夹具


def _samples(spec: list[tuple[str, int, int]]) -> list[tuple[datetime, int, int]]:
    return [(datetime.fromisoformat(ts), claim, slots) for ts, claim, slots in spec]


def _rows(spec: list[tuple[str, str, int]]) -> list[dict]:
    return [{"ts": ts, "action": act, "reason": "同一句", "claimable": c, "pending": 0}
            for ts, act, c in spec]


# ---------------------------------------------------------------- 1 去重与间隔


def test_dedupe_collapses_byte_identical_rows():
    rows = _rows([
        ("2026-12-07T01:25:40", "wait", 1),
        ("2026-12-07T01:25:40", "wait", 1),      # 双派工器写的同一行
        ("2026-12-07T01:26:40", "wait", 1),
    ])
    unique, dup = hb.dedupe_heartbeats(rows)
    assert dup == 1
    assert len(unique) == 2


def test_sample_gaps_takes_start_state():
    samples = _samples([
        ("2026-12-07T10:00:00", 0, 3),
        ("2026-12-07T10:30:00", 5, 8),
    ])
    g = hb.sample_gaps(samples)
    assert len(g) == 1
    assert g[0]["min"] == 30.0
    assert g[0]["claimable"] == 0            # 起点状态，不是终点
    assert g[0]["slots"] == 3


def test_zero_length_gap_dropped():
    samples = _samples([
        ("2026-12-07T10:00:00", 0, 3),
        ("2026-12-07T10:00:00", 0, 3),
        ("2026-12-07T10:05:00", 0, 3),
    ])
    assert len(hb.sample_gaps(samples)) == 1


# ---------------------------------------------------------------- 2 口径 parity


def test_idle_parity_with_collab_health_cap30():
    """同参数必须等于生产口径：不一致说明公式抄歪了。"""
    samples = _samples([
        ("2026-12-07T09:00:00", 0, 2),
        ("2026-12-07T10:00:00", 0, 2),      # 60 min 供断段，cap30 应记 30
        ("2026-12-07T10:05:00", 3, 8),
        ("2026-12-07T11:00:00", 0, 2),      # 55 min 供断段
        ("2026-12-07T11:10:00", 1, 8),
    ])
    mine = hb.idle_from_gaps(hb.sample_gaps(samples), 8, 30)
    prod = ch.idle_minutes(samples, 8, max_gap_min=30)
    assert prod["value"] is not None
    assert abs(float(prod["value"]) - mine["value"]) < 0.11


def test_idle_parity_uncapped():
    samples = _samples([
        ("2026-12-07T09:00:00", 0, 2),
        ("2026-12-07T10:00:00", 0, 2),
        ("2026-12-07T10:05:00", 0, 2),
    ])
    mine = hb.idle_from_gaps(hb.sample_gaps(samples), 8, None)
    prod = ch.idle_minutes(samples, 8, max_gap_min=10 ** 9)
    assert abs(float(prod["value"]) - mine["value"]) < 0.11


# ---------------------------------------------------------------- 3 封顶与夜间


def test_cap_monotonic_and_loss():
    samples = _samples([
        ("2026-12-07T09:00:00", 0, 2),
        ("2026-12-07T12:00:00", 0, 2),      # 180 min 供断段
        ("2026-12-07T12:05:00", 4, 8),      # 5 min 供断段（起点可干=0）
    ])
    gaps = hb.sample_gaps(samples)
    vals = {c: hb.idle_from_gaps(gaps, 8, c)["value"] for c in (20, 30, 60, None)}
    assert vals[20] == pytest.approx(20.0 + 5.0)
    assert vals[30] == pytest.approx(30.0 + 5.0)
    assert vals[60] == pytest.approx(60.0 + 5.0)
    assert vals[None] == pytest.approx(180.0 + 5.0)
    assert vals[20] <= vals[30] <= vals[60] <= vals[None]
    assert hb.cap_loss(gaps, 8, 30) == pytest.approx(150.0)


def test_cap_loss_zero_when_gap_under_cap():
    samples = _samples([
        ("2026-12-07T09:00:00", 0, 2),
        ("2026-12-07T09:10:00", 0, 2),
    ])
    assert hb.cap_loss(hb.sample_gaps(samples), 8, 30) == 0.0


def test_night_hours_excluded():
    """02–03 点起始的间隔不计（与 collab_health.NIGHT_HOURS 一致）。"""
    samples = _samples([
        ("2026-12-07T02:10:00", 0, 2),
        ("2026-12-07T03:00:00", 0, 2),
    ])
    assert hb.idle_from_gaps(hb.sample_gaps(samples), 8, None)["value"] == 0.0


def test_slots_full_not_counted():
    """槽位已满（slots>=limit）时不算供断，即使可干=0。"""
    samples = _samples([
        ("2026-12-07T09:00:00", 0, 8),
        ("2026-12-07T09:30:00", 0, 8),
    ])
    assert hb.idle_from_gaps(hb.sample_gaps(samples), 8, 30)["value"] == 0.0


# ---------------------------------------------------------------- 4 分布统计


def test_quantiles_known_values():
    q = hb.quantiles([1, 2, 3, 4, 5, 100])
    assert q["n"] == 6
    assert q["median"] == pytest.approx(3.5)
    assert q["max"] == pytest.approx(100.0)


def test_quantiles_empty():
    assert hb.quantiles([])["n"] == 0
    assert hb.quantiles([])["median"] is None


def test_bucketize_counts_sum_to_total():
    vals = [0.5, 2, 8, 20, 40, 90, 300]     # 分钟
    buckets = hb.bucketize(vals)
    assert sum(b["n"] for b in buckets) == len(vals)
    assert buckets[0]["n"] == 1             # 30 s → ≤70 s 桶
    assert buckets[-1]["n"] == 1            # 300 min → >120 min 桶


def test_hourly_table_counts_observations_per_hour():
    rows = _rows([
        ("2026-12-07T09:00:00", "wait", 0),
        ("2026-12-07T09:01:00", "wait", 0),
        ("2026-12-07T15:00:00", "launch", 0),
    ])
    gaps = hb.sample_gaps(_samples([
        ("2026-12-07T09:00:00", 0, 0),
        ("2026-12-07T09:01:00", 0, 0),
        ("2026-12-07T15:00:00", 0, 0),
    ]))
    table = hb.hourly_table(gaps, rows)
    assert len(table) == 24
    assert table[9]["observations"] == 2
    assert table[15]["observations"] == 1
    assert table[9]["n"] == 2               # 09:00→09:01、09:01→15:00 都归 9 点
    assert table[9]["median"] == pytest.approx(180.0)   # (1 + 359)/2
    assert table[9]["blank"] == 1           # 359 min 那段算空窗
    assert table[13]["observations"] == 0


# ---------------------------------------------------------------- 5 覆盖与空窗


def test_window_segments_merge_contiguous_non_night():
    start = datetime.fromisoformat("2026-12-07T01:00:00")
    end = datetime.fromisoformat("2026-12-07T05:00:00")
    segs = hb._window_segments(start, end)
    # 01 点（非夜间）+ 04 点（非夜间），02–03 为夜间；两段不连续
    assert segs[0][0] == start
    assert segs[0][1] == datetime.fromisoformat("2026-12-07T02:00:00")
    assert segs[1][0] == datetime.fromisoformat("2026-12-07T04:00:00")
    assert segs[1][1] == end


def test_clip_union_merges_overlaps():
    d = datetime.fromisoformat("2026-12-07T10:00:00")
    segs = [(d, d + timedelta(minutes=60))]
    iv = [(d + timedelta(minutes=5), d + timedelta(minutes=20)),
          (d + timedelta(minutes=18), d + timedelta(minutes=40))]
    out = hb._clip_union(iv, segs)
    assert len(out) == 1
    assert hb._sum_minutes(out) == pytest.approx(35.0)


def test_coverage_counts_tick_sessions_even_without_heartbeat():
    """tick 会话覆盖的分钟必须算进并集——否则「安静」会被当成「没在跑」。"""
    start = datetime.fromisoformat("2026-12-07T10:00:00")
    end = datetime.fromisoformat("2026-12-07T12:00:00")
    gaps_rows = [{"ts": start, "next": start + timedelta(minutes=1), "sec": 60.0, "min": 1.0}]
    journal = [
        {"ts": "2026-12-07T10:30:00", "action": "launch", "actor": "dispatcher:1", "task": "q-1"},
        {"ts": "2026-12-07T10:40:00", "action": "claim", "actor": "tick:q-1", "task": "q-1"},
        {"ts": "2026-12-07T11:10:00", "action": "done", "actor": "tick:q-1", "task": "q-1"},
    ]
    cov = hb.coverage_report(gaps_rows, journal, start, end, now=end)
    assert cov["heartbeat_minutes"] == pytest.approx(1.0)
    assert cov["tick_minutes"] >= 40.0
    assert cov["union_minutes"] > cov["heartbeat_minutes"]
    assert cov["dead_minutes"] == pytest.approx(cov["window_minutes"] - cov["union_minutes"], abs=0.2)


# ---------------------------------------------------------------- 6 组装与渲染


def test_build_empty_log_gives_empty_flag(tmp_path: Path):
    p = tmp_path / "dispatcher.jsonl"
    p.write_text("", encoding="utf-8")
    payload = hb.build(dispatcher_path=p, journal_path=tmp_path / "journal.jsonl",
                       now=datetime.fromisoformat("2026-12-07T13:00:00"))
    assert payload["empty"] is True
    assert "无法判定" in hb.render_markdown(payload)


def test_build_on_fixture_sets_parity_and_bounds(tmp_path: Path):
    d = datetime.fromisoformat("2026-12-07T09:00:00")
    rows = [{"ts": (d + timedelta(minutes=m)).isoformat(timespec="seconds"),
             "action": "wait", "reason": f"r{m}", "claimable": 0, "pending": 3}
            for m in (0, 1, 2, 200)]
    p = tmp_path / "dispatcher.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "journal.jsonl").write_text("", encoding="utf-8")
    payload = hb.build(dispatcher_path=p, journal_path=tmp_path / "journal.jsonl",
                       now=datetime.fromisoformat("2026-12-07T12:00:00"))
    assert payload["parity"]["equal"] is True
    b = payload["bounds"]
    assert b["current_cap30"] == pytest.approx(32.0)     # 1+1 两段短间隔 + 长空窗封顶 30
    assert b["persist_uncapped"] == pytest.approx(200.0, abs=0.2)   # 1+1+198
    assert b["unobserved_min"] == pytest.approx(30.0)    # 长空窗封顶后的 30 min 全在「未观测」里
    assert payload["days"][0]["sweep"][1]["cap"] == 30


def test_render_markdown_sections():
    payload = {
        "generated_at": "2026-12-07T13:20:00",
        "source": "x", "limit": 8, "samples": 5,
        "window": {"start": "2026-12-07T09:00:00", "end": "2026-12-07T12:00:00"},
        "rows": {"raw": 6, "unique": 5, "duplicates": 1},
        "gap_stats": {"n": 4, "median": 1.0, "p75": 2.0, "p90": 3.0, "p95": 4.0, "p99": 5.0, "max": 6.0},
        "buckets": [{"label": "a", "n": 4}],
        "hourly": [{"hour": 9, "observations": 3, "n": 2, "median": 1.0, "p90": 2.0,
                    "max": 3.0, "blank": 1}],
        "coverage": {"window_minutes": 100.0, "heartbeat_minutes": 10.0, "tick_minutes": 20.0,
                     "union_minutes": 30.0, "heartbeat_coverage": 0.1, "union_coverage": 0.3,
                     "dead_minutes": 70.0, "dead_spans": []},
        "idle_all": [{"cap": 20, "value": 20.0, "idle_samples": 1},
                     {"cap": 30, "value": 30.0, "idle_samples": 1},
                     {"cap": 60, "value": 40.0, "idle_samples": 1},
                     {"cap": None, "value": 40.0, "idle_samples": 1}],
        "cap_loss": {"20": 20.0, "30": 10.0, "60": 0.0},
        "days": [{"date": "2026-12-07", "observations": 5, "gaps": 4, "blank": 1, "max_gap": 40.0,
                  "sweep": [{"cap": c, "value": 20.0} for c in (20, 30, 60, None)]}],
        "bounds": {"trusted_covered": 5.0, "current_cap30": 30.0, "persist_uncapped": 40.0,
                   "dead_minutes": 70.0, "upper_if_all_dead_idle": 100.0, "trusted_gap_count": 1,
                   "current_gap_count": 1, "unobserved_min": 25.0, "unobserved_share": 0.833},
        "parity": {"production": 30.0, "audit": 30.0, "equal": True},
    }
    md = hb.render_markdown(payload)
    for token in ("采样结构", "按小时分布", "真实覆盖", "封顶敏感性", "分日读数",
                  "偏差方向与量级", "自检", "结论", "不封顶"):
        assert token in md
