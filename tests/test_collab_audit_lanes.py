#!/usr/bin/env python3
"""tests/test_collab_audit_lanes.py — q-870 车道超配额告警单测

钉死的东西：
- 逐车道按 `slot_policy.json` 名义配额比 running，超配记 warn（lane/running/quota/excess/tasks）；
- 正好压线不算超（running == quota）；不超配零条目；
- audit 集成：超配时 risks 里出现 lane_over_quota，不超配时一条都不多；
- 只读：audit 跑完 queue.json 字节不变。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ops import collab as C  # noqa: E402


def _item(i: str, lane: str | None = None, title: str = "", status: str = "in_progress") -> dict:
    it = {"id": i, "status": status, "title": title, "files": ["scripts/x.py"]}
    if lane:
        it["lane"] = lane
    return it


def _policy(lanes: dict | None = None) -> dict:
    return {"version": 2, "max_parallel": 8,
            "lanes": lanes if lanes is not None else {"orchestrate": 1, "research": 2, "ops": 1,
                                                      "data": 1, "audit": 1, "docs": 1},
            "elastic": 1}


def test_over_quota_flags_excess_and_tasks():
    items = [
        _item("q-901", "research"), _item("q-902", "research"), _item("q-903", "research"),
        _item("q-911", "ops"), _item("q-912", "ops"), _item("q-913", "ops"), _item("q-914", "ops"),
    ]
    risks = C.lane_overquota(_policy(), items)
    by_lane = {r["lane"]: r for r in risks}
    assert set(by_lane) == {"research", "ops"}
    assert by_lane["research"]["running"] == 3 and by_lane["research"]["quota"] == 2
    assert by_lane["research"]["excess"] == 1
    assert by_lane["research"]["tasks"] == ["q-901", "q-902", "q-903"]
    assert by_lane["ops"]["running"] == 4 and by_lane["ops"]["excess"] == 3
    assert by_lane["ops"]["tasks"] == ["q-911", "q-912", "q-913", "q-914"]
    assert all(r["severity"] == "warn" and r["kind"] == "lane_over_quota" for r in risks)


def test_at_quota_is_not_over():
    items = [_item("q-921", "research"), _item("q-922", "research"), _item("q-931", "ops")]
    assert C.lane_overquota(_policy(), items) == []


def test_pending_tasks_do_not_count():
    items = [_item("q-941", "ops"), _item("q-942", "ops", status="pending"),
             _item("q-943", "ops", status="done")]
    assert C.lane_overquota(_policy(), items) == []


def test_zero_quota_lane_with_one_task_warns():
    risks = C.lane_overquota(_policy({"research": 2, "ops": 1, "docs": 0}),
                             [_item("q-951", "docs")])
    assert len(risks) == 1 and risks[0]["quota"] == 0 and risks[0]["excess"] == 1


def _root(tmp_path: Path, items: list[dict], policy: dict | None = None) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ops" / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "ops" / "slot_policy.json").write_text(
        json.dumps(policy or _policy(), ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_audit_includes_lane_risk_and_is_readonly(tmp_path, monkeypatch):
    items = [_item(f"q-96{i}", "ops") for i in range(1, 4)]  # ops 3/1
    root = _root(tmp_path, items)
    monkeypatch.setattr(C.S, "audit", lambda r=None: {"risks": []})
    monkeypatch.setattr(C, "current_baseline", lambda r=None: {"rc": 0})
    before = (root / "ops" / "queue.json").read_bytes()
    payload = C.audit(root)
    assert (root / "ops" / "queue.json").read_bytes() == before
    lane_risks = [r for r in payload["risks"] if r["kind"] == "lane_over_quota"]
    assert len(lane_risks) == 1 and lane_risks[0]["lane"] == "ops"
    assert lane_risks[0]["tasks"] == ["q-961", "q-962", "q-963"]
    assert payload["verdict"] in ("warn", "critical")


def test_audit_without_over_adds_no_lane_risk(tmp_path, monkeypatch):
    items = [_item("q-971", "research"), _item("q-972", "research"), _item("q-973", "ops")]
    root = _root(tmp_path, items)
    monkeypatch.setattr(C.S, "audit", lambda r=None: {"risks": []})
    monkeypatch.setattr(C, "current_baseline", lambda r=None: {"rc": 0})
    payload = C.audit(root)
    assert [r for r in payload["risks"] if r["kind"] == "lane_over_quota"] == []
