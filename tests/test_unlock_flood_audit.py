"""tests/test_unlock_flood_audit.py — 解锁洪水审计（q-632）

三例对应验收：
1. **无洪水**：两条不同实体、各 1 条 → 最大同题 1，flood 为空；
2. **3 条同题**：同一实体 3 条 > 每批上限 2 → flood 记 1，分批把第 3 条推到下一批；
3. **跨日 not_before**：12-08 的条目单列进 cross_day，不进同批统计。
另：真实 backlog 只读跑一遍，确认输出与「同批 N 条 / 同题 M 条」口径一致。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "unlock_flood_under_test", ROOT / "scripts" / "unlock_flood_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

TH = "2026-12-07T22:35"


def _item(rid: str, nb: str, title: str, accept: str = "") -> dict[str, object]:
    return {"id": rid, "status": "open", "not_before": nb, "title": title,
            "accept": [accept] if accept else []}


def test_no_flood_two_entities():
    backlog = {"items": [
        _item("b-x", "2026-12-07T22:40", "12-07 首条真实前瞻快照核验"),
        _item("b-y", "2026-12-07T22:45", "2027 休市表到期核验"),
    ]}
    summary = audit.summarize(backlog, TH, max_same=2)
    assert summary["same_day_total"] == 2
    assert summary["max_same_entity"] == 1
    assert summary["flood_entities"] == {}
    assert summary["flood_extra"] == 0


def test_three_same_topic_is_flood():
    backlog = {"items": [
        _item("b-a", "2026-12-07T22:35", "12-07 首条真实前瞻快照核验"),
        _item("b-b", "2026-12-07T22:40", "A 级证据开张校验：首条 forward 快照"),
        _item("b-c", "2026-12-07T22:45", "首条真实 forward 快照的落盘审计"),
    ]}
    summary = audit.summarize(backlog, TH, max_same=2)
    assert summary["max_same_entity"] == 3
    assert summary["flood_extra"] == 1
    assert len(summary["batches"]) == 2          # 2 + 1，不把 3 条同题塞一批
    assert [len(b["items"]) for b in summary["batches"]] == [2, 1]
    ids = [r["id"] for b in summary["batches"] for r in b["items"]]
    assert ids == ["b-a", "b-b", "b-c"]          # 按 not_before 先后


def test_cross_day_not_before_is_separate():
    backlog = {"items": [
        _item("b-d", "2026-12-07T22:40", "首条快照核验"),
        _item("b-e", "2026-12-08T09:00", "首条快照的 cadence_obs 同源核验"),
    ]}
    summary = audit.summarize(backlog, TH, max_same=2)
    assert summary["same_day_total"] == 1
    assert summary["cross_day_total"] == 1
    assert summary["max_same_entity"] == 1      # 跨日不并入同批
    assert summary["buckets"]["cross_day"][0]["id"] == "b-e"


def test_items_before_threshold_and_non_open_are_ignored():
    backlog = {"items": [
        _item("b-f", "2026-12-07T22:30", "首条快照（早于阈值）"),
        {**_item("b-g", "2026-12-07T22:40", "首条快照（已 done）"), "status": "done"},
    ]}
    assert audit.summarize(backlog, TH)["same_day_total"] == 0


def test_real_backlog_is_read_only_and_reports_a_conclusion():
    path = ROOT / "ops" / "backlog.json"
    before = path.read_bytes()
    summary = audit.summarize(json.loads(before.decode("utf-8")), TH, max_same=2)
    text = audit.build_report(summary, max_same=2)
    assert "同批" in text and "分批建议" in text
    assert summary["same_day_total"] >= 1
    assert path.read_bytes() == before


def test_missing_backlog_returns_2(tmp_path: Path):
    assert audit.main(["--backlog", str(tmp_path / "nope.json")]) == 2
