"""tests/test_first_snapshot_task_merge.py — 差异表/最小命令集的纯函数与真实 backlog（q-631）"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import first_snapshot_task_merge as m  # noqa: E402

ACCEPT_A = "trade_date=2026-12-07、predicted_at 当日、backfill=0；结论落 reports/x.md"
ACCEPT_B = "trade_date=2026-12-07、backfill=0、权重与价格基准齐全"


def test_full_overlap_shares_every_field():
    items = [{"id": "b-1", "accept": [ACCEPT_A]}, {"id": "b-2", "accept": [ACCEPT_A]}]
    matrix = m.build_matrix(items)
    assert set(matrix["shared_fields"]) == {"trade_date", "predicted_at", "backfill"}
    assert matrix["unique_fields"] == {}


def test_partial_overlap_keeps_unique_fields():
    items = [{"id": "b-1", "accept": [ACCEPT_A]}, {"id": "b-2", "accept": [ACCEPT_B]}]
    matrix = m.build_matrix(items)
    assert set(matrix["shared_fields"]) == {"trade_date", "backfill"}
    assert matrix["unique_fields"]["predicted_at"] == "b-1"
    assert matrix["unique_fields"]["weights"] == "b-2"


def test_independent_items_have_no_shared_fields():
    items = [{"id": "b-1", "accept": [ACCEPT_A]},
             {"id": "b-2", "accept": ["连续性计数与归档在场"]}]
    matrix = m.build_matrix(items)
    assert matrix["shared_fields"] == {}
    assert set(matrix["unique_fields"]) == {"trade_date", "predicted_at", "backfill", "count", "archive", "continuity"}


def test_direction_priority_after_beats_failure_condition():
    """b-059 写法：「22:30 之后（早于则判 FAIL）」主方向必须是 after，不是 before。"""
    clause = "predicted_at 落在当日 22:30 之后（早于则判 FAIL 并写 incidents）"
    assert m.predicted_at_direction(clause) == "after"
    assert m.predicted_at_direction("predicted_at 早于对应 trade_date") == "before"
    assert m.predicted_at_direction("predicted_at 同日") == "same_day"
    assert m.predicted_at_direction("backfill=0") is None


def test_conflict_detected_between_before_and_after():
    items = [{"id": "b-1", "accept": ["predicted_at 早于 trade_date"]},
             {"id": "b-2", "accept": ["predicted_at 落在 22:30 之后"]}]
    assert m.build_matrix(items)["predicted_at_conflict"] is True


def test_classify_extracts_commands_reports_fields():
    out = m.classify(["跑 ops/check_ledger.py，产出 reports/forward_ledger_2026-12-07.md，核 backfill=0"])
    assert out["commands"] == ["ops/check_ledger.py"]
    assert out["reports"] == ["reports/forward_ledger_2026-12-07.md"]
    assert out["fields"] == ["backfill"]


def test_minimal_commands_cover_within_limit():
    catalog = (
        {"id": "a", "cmd": "cmd-a", "script": "scripts/forward_snapshot_check.py",
         "covers": {"trade_date", "predicted_at"}, "why": "x"},
        {"id": "b", "cmd": "cmd-b", "script": "scripts/forward_pick_diff.py",
         "covers": {"picks"}, "why": "x"},
    )
    result = m.minimal_commands({"trade_date", "predicted_at", "picks"}, catalog, limit=3)
    assert len(result["commands"]) == 2 and result["uncovered"] == []


def test_minimal_commands_reports_gap():
    catalog = ({"id": "a", "cmd": "cmd-a", "script": "scripts/forward_snapshot_check.py",
                "covers": {"backfill"}, "why": "x"},)
    result = m.minimal_commands({"backfill", "weights"}, catalog, limit=1)
    assert result["uncovered"] == ["weights"] and len(result["commands"]) == 1


def test_real_backlog_has_six_items_and_core_fields():
    items = m.load_items()
    assert [it["id"] for it in items] == list(m.TARGET_IDS)
    result = m.analyse(items)
    assert {"backfill", "predicted_at", "trade_date"} <= set(result["required_fields"])
    assert result["predicted_at_conflict"] is True  # b-035/b-331 早于 vs b-059 之后
    chosen = result["minimal"]["commands"]
    assert 1 <= len(chosen) <= 3
    # 三闸所在的 gate 必须入选（它是唯一带 incidents 的那条）
    assert any(c["id"] == "gate" for c in chosen)


def test_load_items_ignores_other_ids():
    items = m.load_items(ids=("b-059",))
    assert len(items) == 1 and items[0]["id"] == "b-059"
