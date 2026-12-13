"""tests/test_gitlock_wait_budget.py —— q-652 等锁预算与 pid_missing 分档口径钉。

三个最容易写错的地方：
1. `等锁 Ns` 有两种 detail（建议让位 / 按 --wait 让位），只认一种会漏一半样本；
2. pid_missing 的死亡证据只认 journal 回收行里的「不在进程表」，不能拿「持有者探不到」猜；
3. 60s 是提示线不是回收线——模拟结果必须把 journal(30s)/提示(60s)/回收(600s) 分开写。
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts import gitlock_wait_budget as gwb


def _rows(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
                    encoding="utf-8")
    return path


def test_parse_wait_understands_both_detail_forms():
    a = gwb.parse_wait({"action": "gitlock_wait", "actor": "tick:q-515",
                        "ts": "2026-12-07T13:54:00",
                        "detail": "等锁 121s 建议让位（持有者 pid 28144 已持有 346s，撞锁 120 次）"})
    b = gwb.parse_wait({"action": "gitlock_wait", "actor": "sync-guard",
                        "ts": "2026-12-07T18:12:49",
                        "detail": "等锁 301s 后按 --wait 300.0 让位（持有者 pid 27664，撞锁 298 次）"})
    assert a["wait_sec"] == 121 and a["holder_pid"] == 28144 and a["holder_age"] == 346
    assert b["wait_sec"] == 301 and b["holder_pid"] == 27664 and b["holder_age"] is None
    assert b["collisions"] == 298


def test_wait_budget_sums_by_actor_and_converts_to_tick_budget():
    rows = [
        {"action": "gitlock_wait", "actor": "tick:q-A", "ts": "2026-12-07T10:00:00",
         "detail": "等锁 60s 建议让位（持有者 pid 1 已持有 90s，撞锁 60 次）"},
        {"action": "gitlock_wait", "actor": "tick:q-A", "ts": "2026-12-07T10:01:00",
         "detail": "等锁 120s 建议让位（持有者 pid 1 已持有 200s，撞锁 120 次）"},
        {"action": "gitlock_wait", "actor": "tick:q-B", "ts": "2026-12-07T10:02:00",
         "detail": "等锁 30s 建议让位（持有者 pid 2 已持有 25s，撞锁 30 次）"},
    ]
    rep = gwb.wait_budget(rows)
    assert rep["events"] == 3 and rep["total_wait_sec"] == 210
    top = rep["leaders"][0]
    assert top["by"] == "tick:q-A" and top["wait_sec"] == 180
    assert top["tick_budget_share"] == round(180 / 2400, 4)
    assert rep["max_single_wait"] == 120


def test_pid_missing_tier_needs_explicit_death_evidence(tmp_path: Path):
    rows = [
        {"action": "gitlock_wait", "actor": "tick:q-A", "ts": "2026-12-07T12:10:00",
         "detail": "等锁 90s 建议让位（持有者 pid 32372 已持有 45s，撞锁 90 次）"},
        {"action": "gitlock_reclaim", "actor": "manual", "ts": "2026-12-07T12:11:00",
         "detail": "强制回收写锁（pid 32372，pid 32372 不在进程表（持有者已退出），触发场景 acquire）"},
    ]
    rep = gwb.wait_budget(rows)
    assert rep["tiers"]["pid_missing"] == 1
    # 没有死亡证据的那条不能算 pid_missing
    rows2 = [rows[0]]
    assert gwb.wait_budget(rows2)["tiers"]["alive_or_unknown"] == 1


def test_simulate_reclaim_separates_hint_from_reclaim():
    s5 = gwb.simulate_reclaim(5)
    assert s5["journal_wait_at"] is None and s5["hint_at"] is None
    assert s5["reclaim_at_current_policy"] == 600 and s5["reclaimable_now"] is False
    s90 = gwb.simulate_reclaim(90)
    assert (s90["journal_wait_at"], s90["hint_at"], s90["reclaim_at_current_policy"]) == (30, 60, 600)
    assert s90["reclaimable_now"] is False
    s600 = gwb.simulate_reclaim(600)
    assert s600["reclaimable_now"] is True and s600["reclaim_at_current_policy"] == 600
    assert "不是回收线" in gwb.simulate_reclaim(90)["note"]


def test_cli_does_not_duplicate_section(tmp_path: Path):
    j = _rows(tmp_path, [{"action": "gitlock_wait", "actor": "tick:q-A",
                          "ts": "2026-12-07T10:00:00",
                          "detail": "等锁 60s 建议让位（持有者 pid 1 已持有 90s，撞锁 60 次）"}])
    rep = tmp_path / "r.md"
    assert gwb.main(["--journal", str(j), "--report", str(rep)]) == 0
    assert gwb.main(["--journal", str(j), "--report", str(rep)]) == 0
    text = rep.read_text(encoding="utf-8")
    assert text.count("## 8. q-652") == 1
