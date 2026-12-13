"""tests/test_dispatcher_idle_heartbeat.py — 常驻循环「活着也留痕」的心跳（q-557）

背景：`dispatcher.jsonl` 是供断采样（`ops/collab_health.idle_minutes` /
`scripts/heartbeat_sampling_audit.py`）的唯一观测源，但真正常驻的 `multi_loop` 原先
从不写行，只有 `--once` 才 `record`，于是「派工器活着且闲着」的分钟全成了采样空窗
（实测连续覆盖 4.9%）。

本文件钉住三件事：
1. 空闲也写行，行格式与 `record` 同口径（claimable 必须是真值，不许补 0）；
2. 写行有频率上限：60s 内重复调用只落一行，1 小时的空转最多 61 行；
3. 心跳文件喂给审计脚本能算出高覆盖（心跳连续段 ≥90%、空窗 ≤10%）。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dispatcher_under_test", "ops/dispatcher.py")
audit = _load("heartbeat_audit_under_test", "scripts/heartbeat_sampling_audit.py")

T0 = datetime(2026, 12, 7, 14, 0, 0)
STATE = {"busy": "3/8", "claimable": 2, "pending": 5}


def beat_file(root: Path) -> Path:
    return Path(root) / "data" / "logs" / "dispatcher.jsonl"


def read_rows(root: Path) -> list[dict]:
    path = beat_file(root)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fresh(tmp_path: Path) -> Path:
    """每个用例独立 root：节流表是按 root 记的，残留会让下一例少写一行。"""
    dp._LAST_BEAT.clear()
    return tmp_path


def test_idle_heartbeat_writes_row_with_state(tmp_path):
    """空闲循环也落一行；claimable/pending 是真值，不是补出来的 0。"""
    root = fresh(tmp_path)
    assert dp.idle_heartbeat(STATE, root=root, now=T0) is True
    rows = read_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["action"] == "idle"
    assert row["claimable"] == 2 and row["pending"] == 5 and row["busy"] == "3/8"
    assert row["ts"] == T0.isoformat(timespec="seconds")
    assert "心跳" in row["reason"]


def test_idle_heartbeat_throttled_within_min_gap(tmp_path):
    """30 秒内被调用 15 次（模拟 2 秒一轮的循环）只许落 1 行。"""
    root = fresh(tmp_path)
    wrote = [dp.idle_heartbeat(STATE, root=root, now=T0 + timedelta(seconds=s))
             for s in range(0, 30, 2)]
    assert sum(wrote) == 1
    assert len(read_rows(root)) == 1


def test_idle_heartbeat_reopens_exactly_at_min_gap(tmp_path):
    """到 60s 边界就重新落一行；59s 时仍被节流（上限是「至少间隔」不是「至少 61s」）。"""
    root = fresh(tmp_path)
    assert dp.idle_heartbeat(STATE, root=root, now=T0) is True
    assert dp.idle_heartbeat(STATE, root=root, now=T0 + timedelta(seconds=59)) is False
    assert dp.idle_heartbeat(STATE, root=root, now=T0 + timedelta(seconds=60)) is True
    rows = read_rows(root)
    assert len(rows) == 2
    step = datetime.fromisoformat(rows[1]["ts"]) - datetime.fromisoformat(rows[0]["ts"])
    assert step.total_seconds() == 60.0


def test_idle_heartbeat_empty_state_not_written(tmp_path):
    """没拿到供给快照（异常轮）就不写：缺 claimable 的假 0 会被算成供断分钟。"""
    root = fresh(tmp_path)
    assert dp.idle_heartbeat({}, root=root, now=T0) is False
    assert read_rows(root) == []


def test_record_without_min_gap_keeps_once_semantics(tmp_path):
    """--once / 单路仍走 record(min_gap=0)：同一秒调两次落两行，行为不变。"""
    root = fresh(tmp_path)
    assert dp.record("wait", "在跑 1 路", STATE, root=root, now=T0) is True
    assert dp.record("wait", "在跑 1 路", STATE, root=root, now=T0) is True
    assert len(read_rows(root)) == 2


def test_one_hour_spin_keeps_log_bounded(tmp_path):
    """空转 1 小时（2s 一轮 × 1800 次）最多 61 行，且相邻间隔 ≤61s —— 不刷爆也不断档。"""
    root = fresh(tmp_path)
    wrote = [dp.idle_heartbeat(STATE, root=root, now=T0 + timedelta(seconds=2 * i))
             for i in range(1800)]
    rows = read_rows(root)
    assert len(rows) <= 61, f"1 小时落了 {len(rows)} 行，节流失效"
    assert sum(wrote) == len(rows)
    tss = [datetime.fromisoformat(r["ts"]) for r in rows]
    gaps = [(b - a).total_seconds() for a, b in zip(tss, tss[1:])]
    assert max(gaps) <= 61.0, f"最大间隔 {max(gaps)}s，覆盖会掉到 60s 以下"


def test_audit_reads_idle_rows_as_continuous_coverage(tmp_path):
    """把空转两小时的 idle 心跳喂给审计脚本：心跳连续段 ≥90%、空窗 ≤10%。"""
    root = fresh(tmp_path)
    for i in range(3600):
        dp.idle_heartbeat(STATE, root=root, now=T0 + timedelta(seconds=2 * i))
    start, end = T0, T0 + timedelta(hours=1)
    rows, _dup = audit.dedupe_heartbeats(audit.read_jsonl(beat_file(root)))
    gaps = audit.sample_gaps(audit.idle_samples(rows, [], 8))
    cov = audit.coverage_report(gaps, [], start, end, now=end)
    assert cov["heartbeat_coverage"] >= 0.90, cov
    assert (cov["dead_minutes"] / cov["window_minutes"]) <= 0.10, cov
