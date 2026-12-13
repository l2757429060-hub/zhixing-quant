"""tests/test_slot_claim_reconcile.py —— 槽位-认领对账器（q-801）

三条必测（验收口径）：正常配对、派出未claim、外壳存活无 task；
另补真抢跑、自领误报、口径差、冷却壳还原与合计对账。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "slot_claim_reconcile_under_test", ROOT / "scripts" / "slot_claim_reconcile.py")
mod = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mod
SPEC.loader.exec_module(mod)

NOW = datetime(2026, 12, 8, 12, 0, 0)


def _rec(ts, actor, action, task, detail, pid):
    return {"ts": ts.strftime("%Y-%m-%dT%H:%M:%S"), "actor": actor, "action": action,
            "task": task, "target": task, "detail": detail, "pid": pid,
            "host": "TEST"}


def _write(tmp_path, recs) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                    encoding="utf-8")
    return path


def _run(recs):
    rows, bad, err = mod.load_rows(_write(Path(_td), recs))
    assert not err and bad == 0
    return mod.reconcile(rows, NOW, 24)


_td = None


def _setup(tmp_path):
    global _td
    _td = tmp_path


def test_normal_pairing_no_warn(tmp_path):
    """正常配对：派出 → 自己 claim → 没有任何 mismatch warn，配对面记为 self。"""
    _setup(tmp_path)
    recs = [
        _rec(NOW - timedelta(hours=1), "dispatcher:1", "launch", "q-100",
             "正常任务 → pid 9001 日志 dispatcher_launch_x.log", 1),
        _rec(NOW - timedelta(hours=1) + timedelta(seconds=20), "tick:q-100", "claim", "q-100",
             "EVT=claim by=tick:q-100 id=q-100 rc=0", 7001),
        _rec(NOW - timedelta(minutes=30), "tick:q-100", "done", "q-100", "done", 7001),
    ]
    res = _run(recs)
    assert res["total"] == 0
    assert res["sum_ok"] is True
    assert res["pairing"]["self"] == 1
    assert res["pairing"]["none"] == 0 and res["pairing"]["cross"] == 0


def test_dispatched_never_claimed(tmp_path):
    """派出未claim：派了、没人 claim、tick pid 无活动证据 → 落 派出未claim。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=2)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-200", "任务 → pid 8002 日志 l.log", 1),
        _rec(t0 + timedelta(seconds=30), "dispatcher:1", "warn", "",
             "slot_task_mismatch｜派出 q-200，实际认领 无", 1),
    ]
    res = _run(recs)
    rec = res["records"][0]
    assert rec["bucket"] == mod.BUCKET_NEVER
    assert rec["task"] == "q-200"
    assert rec["grace"] == 30
    assert rec["verdict"] == "dead"


def test_shell_alive_without_task(tmp_path):
    """外壳存活无 task：任务始终没 claim，但该 tick 的 pid 在告警后仍有 journal 活动。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=3)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-300", "任务 → pid 8003 日志 l.log", 1),
        _rec(t0 + timedelta(seconds=10), "tick:q-300", "progress", "q-300", "read only", 7300),
        _rec(t0 + timedelta(seconds=60), "dispatcher:1", "warn", "",
             "slot_task_mismatch｜派出 q-300，实际认领 无", 1),
        _rec(t0 + timedelta(seconds=90), "tick:q-300", "done", "q-other", "把手里的活干完", 7300),
    ]
    res = _run(recs)
    rec = res["records"][0]
    assert rec["bucket"] == mod.BUCKET_SHELL
    assert rec["pid"] == 7300
    assert rec["verdict"] == "alive"


def test_real_race_and_mirror(tmp_path):
    """真抢跑：tick:q-400 去认领了 q-401，两条镜像 warn 各算一条但都归 真抢跑。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=4)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-400", "任务 → pid 8004", 1),
        _rec(t0, "dispatcher:1", "launch", "q-401", "任务 → pid 8005", 1),
        _rec(t0 + timedelta(seconds=40), "tick:q-400", "claim", "q-401",
             "EVT=claim by=tick:q-400 id=q-401 rc=0", 7400),
        _rec(t0 + timedelta(seconds=50), "dispatcher:1", "warn", "",
             "slot_task_mismatch｜派出 q-400，实际认领 q-401", 1),
        _rec(t0 + timedelta(seconds=51), "dispatcher:1", "warn", "",
             "slot_task_mismatch｜派出 q-401，实际认领 无（q-401 现由 tick:q-400 拿着）", 1),
    ]
    res = _run(recs)
    assert res["buckets"][mod.BUCKET_RACE] == 2
    first = res["records"][0]
    assert first["got"] == "q-401" and first["pid"] == 7400 and first["verdict"] == "alive"


def test_self_claim_false_positive(tmp_path):
    """自领误报：holder 去前缀后就是本任务，账目其实配对。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=5)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-500", "任务 → pid 8006", 1),
        _rec(t0 + timedelta(seconds=20), "tick:q-500", "claim", "q-500", "claim", 7500),
        _rec(t0 + timedelta(seconds=40), "dispatcher:1", "warn", "",
             "slot_task_mismatch｜派出 q-500，实际认领 无（q-500 现由 tick-q500 拿着）", 1),
    ]
    res = _run(recs)
    assert res["records"][0]["bucket"] == mod.BUCKET_SELF


def test_capacity_gap_bucket(tmp_path):
    """口径差：槽位差集 id 逐条带 pid 与存活判定。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=6)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-600", "任务 → pid 8007", 1),
        _rec(t0 + timedelta(seconds=10), "tick:q-600", "progress", "q-600", "recon", 7600),
        _rec(t0 + timedelta(seconds=20), "dispatcher:1", "warn", "",
             "口径差｜槽位另有 1 路已派未 claim（q-600）；按较紧的 3/8 判", 1),
    ]
    res = _run(recs)
    rec = res["records"][0]
    assert rec["bucket"] == mod.BUCKET_CAP_SLOT
    assert rec["slot_ids"] == ["q-600"]
    assert rec["per_task"][0]["pid"] == 7600
    assert rec["per_task"][0]["verdict"] == "alive"


def test_wrapper_restores_counts_and_sum(tmp_path):
    """冷却壳 x5 还原成 5 条，且桶计数之和 == 还原条数（对账 rc 的关键）。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=7)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-700", "任务 → pid 8008", 1),
        _rec(t0 + timedelta(seconds=30), "dispatcher:1", "warn", "",
             "同一问题窗内共 5 条（期间又 4 次｜x5）已合并｜首条 "
             + t0.strftime("%Y-%m-%dT%H:%M:%S")
             + "｜slot_task_mismatch｜派出 q-700，实际认领 无", 1),
    ]
    res = _run(recs)
    assert res["physical"] == 1
    assert res["total"] == 5
    assert res["sum"] == 5 and res["sum_ok"] is True
    assert res["buckets"][mod.BUCKET_NEVER] == 5
    assert res["records"][0]["ts_proxy"] is True


def test_render_marks_verdict_and_pid(tmp_path):
    """报告里必须逐行出现 task id、pid 与存活判定，且印出对账 PASS。"""
    _setup(tmp_path)
    t0 = NOW - timedelta(hours=8)
    recs = [
        _rec(t0, "dispatcher:1", "launch", "q-800", "任务 → pid 8009", 1),
        _rec(t0 + timedelta(seconds=30), "dispatcher:1", "warn", "",
             "slot_task_mismatch｜派出 q-800，实际认领 无", 1),
    ]
    res = _run(recs)
    text = mod.render(res, tmp_path / "r.md")
    assert "q-800" in text and "8009" in text and "dead" in text
    assert "PASS" in text
