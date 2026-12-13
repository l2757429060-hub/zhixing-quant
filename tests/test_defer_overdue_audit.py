"""`ops/defer_overdue_audit.py` 的单测（q-597 / b-480）。

钉住的四件事：
1. 三档分类：时点在未来 → future；时点已过仍 pending → overdue（带过期分钟）；
   没写时点 → unscheduled。两个时点一过一未来时，仍算 future（门还没开完）。
2. 排序：overdue 按过期分钟降序；两个时点都过时，以**更晚**的那个为放行起点。
3. refill 可灌数 M：只认 `refill_key` 指向的 backlog 源条目 `status == "open"`；
   queued / done / 源缺失 / 手工条目都不算。
4. 只读 + 坏的时点不静默：解析失败的单独进 bad 档；queue 读不了 rc=3；
   `--alert-min` 到阈值 rc=2。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ops import defer_overdue_audit as A  # noqa: E402

AT = datetime(2026, 12, 7, 15, 40, 0)


def _item(qid: str, *, status: str = "pending", defer_until=None, not_before=None,
          priority: int = 3, files: list[str] | None = None, refill_key=None,
          created_at: str = "2026-12-07T14:00:00", **_extra) -> dict:
    item = {
        "id": qid,
        "title": f"标题 {qid}",
        "priority": priority,
        "files": files or [f"x/{qid}.py"],
        "status": status,
        "created_at": created_at,
    }
    if defer_until is not None:
        item["defer_until"] = defer_until
    if not_before is not None:
        item["not_before"] = not_before
    if refill_key is not None:
        item["refill_key"] = refill_key
    item.update(_extra)
    return item


def _audit(items: list[dict], backlog: list[dict] | None = None, at: datetime = AT) -> dict:
    return A.audit({"items": items},
                   {"items": backlog} if backlog is not None else None, at)


def _backlog(bid: str, status: str) -> dict:
    return {"id": bid, "title": f"源 {bid}", "status": status, "files": [], "accept": []}


def test_future_schedule_is_future_bucket_not_overdue():
    result = _audit([_item("q-001", not_before="2026-12-07T16:05:00")])
    assert result["buckets"][A.BUCKET_FUTURE] == 1
    assert result["overdue_count"] == 0
    assert result["max_overdue_minutes"] == 0.0
    row = result["future"][0]
    assert row["gate_field"] == "not_before"
    assert row["overdue_minutes"] is None


def test_expired_defer_is_overdue_with_minutes_since_gate():
    result = _audit([_item("q-002", defer_until="2026-12-07T15:10:00")])
    assert result["buckets"][A.BUCKET_OVERDUE] == 1
    row = result["overdue"][0]
    assert row["gate_field"] == "defer_until"
    assert row["overdue_minutes"] == 30.0
    assert result["max_overdue_minutes"] == 30.0


def test_no_schedule_is_unscheduled_bucket():
    result = _audit([_item("q-003")])
    assert result["buckets"][A.BUCKET_UNSCHEDULED] == 1
    assert result["buckets"][A.BUCKET_OVERDUE] == 0
    assert result["unscheduled"][0]["overdue_minutes"] is None


def test_overdue_sorted_by_minutes_desc():
    result = _audit([
        _item("q-a", defer_until="2026-12-07T15:25:00"),  # 15 分钟
        _item("q-b", defer_until="2026-12-07T14:40:00"),  # 60 分钟
        _item("q-c", not_before="2026-12-07T15:34:00"),   # 6 分钟
    ])
    assert [r["queue_id"] for r in result["overdue"]] == ["q-b", "q-a", "q-c"]
    assert [r["overdue_minutes"] for r in result["overdue"]] == [60.0, 15.0, 6.0]


def test_one_future_field_keeps_item_in_future_even_if_other_expired():
    # defer 已过但 not_before 还在未来：门没开完，不能算过期未灌
    result = _audit([_item("q-004", defer_until="2026-12-07T15:00:00",
                           not_before="2026-12-07T16:20:00")])
    assert result["buckets"][A.BUCKET_FUTURE] == 1
    assert result["overdue_count"] == 0
    assert result["future"][0]["gate_field"] == "not_before"


def test_both_fields_expired_uses_later_gate():
    result = _audit([_item("q-005", defer_until="2026-12-07T14:30:00",
                           not_before="2026-12-07T15:20:00")])
    row = result["overdue"][0]
    assert row["gate_field"] == "not_before"
    assert row["overdue_minutes"] == 20.0  # 从更晚的 15:20 算，不是 14:30


def test_date_only_stamp_is_midnight():
    result = _audit([_item("q-006", not_before="2026-12-07",
                           created_at="2026-12-06T23:00:00")],
                    at=datetime(2026, 12, 7, 0, 5))
    row = result["overdue"][0]
    assert row["overdue_minutes"] == 5.0


def test_in_progress_is_not_audited():
    result = _audit([_item("q-007", status="in_progress", defer_until="2026-12-07T14:00:00")])
    assert result["pending_items"] == 0
    assert result["in_progress_items"] == 1
    assert result["overdue_count"] == 0


def test_refill_open_count_only_counts_open_source():
    backlog = [_backlog("b-1", "open"), _backlog("b-2", "queued"), _backlog("b-3", "done")]
    result = _audit([
        _item("q-1", defer_until="2026-12-07T15:00:00", refill_key="backlog:b-1"),
        _item("q-2", defer_until="2026-12-07T15:00:00", refill_key="backlog:b-2"),
        _item("q-3", defer_until="2026-12-07T15:00:00", refill_key="backlog:b-3"),
        _item("q-4", defer_until="2026-12-07T15:00:00", refill_key="backlog:b-9"),
        _item("q-5", defer_until="2026-12-07T15:00:00"),
    ], backlog)
    assert result["refill_open_count"] == 1
    by_id = {r["queue_id"]: r for r in result["overdue"]}
    assert by_id["q-1"]["refill_open"] is True
    assert by_id["q-2"]["refill_status"] == "queued"
    assert by_id["q-4"]["refill_status"] == "missing"
    assert by_id["q-5"]["refill_open"] is False


def test_bad_timestamp_is_separate_bucket_not_silently_dropped():
    result = _audit([_item("q-008", defer_until="明天早上")])
    assert result["buckets"][A.BUCKET_BAD] == 1
    assert result["bad"][0]["bad_fields"][0]["field"] == "defer_until"
    assert result["bad"][0]["bad_fields"][0]["value"] == "明天早上"


def test_file_conflict_with_running_dir_declaration_is_reported():
    result = _audit([
        _item("q-run", status="in_progress", files=["reports/"]),
        _item("q-009", defer_until="2026-12-07T15:00:00", files=["reports/x.md"]),
    ])
    row = result["overdue"][0]
    assert row["file_conflicts"] == ["q-run"]


def test_render_summary_line_and_json_main(tmp_path):
    qpath = tmp_path / "queue.json"
    bpath = tmp_path / "backlog.json"
    qpath.write_text(json.dumps({"items": [
        _item("q-010", defer_until="2026-12-07T15:10:00", priority=2, refill_key="backlog:b-1"),
        _item("q-011", not_before="2026-12-07T16:05:00"),
        _item("q-012"),
    ]}, ensure_ascii=False), encoding="utf-8")
    bpath.write_text(json.dumps({"items": [_backlog("b-1", "open")]}, ensure_ascii=False),
                     encoding="utf-8")

    rc = A.main(["--queue", str(qpath), "--backlog", str(bpath), "--as-of",
                 "2026-12-07T15:40:00"])
    assert rc == 0

    rc_json = A.main(["--queue", str(qpath), "--backlog", str(bpath), "--as-of",
                      "2026-12-07T15:40:00", "--json"])
    assert rc_json == 0


def test_render_text_contains_required_summary(tmp_path, capsys):
    qpath = tmp_path / "queue.json"
    qpath.write_text(json.dumps({"items": [
        _item("q-013", defer_until="2026-12-07T15:10:00"),
        _item("q-014", not_before="2026-12-07T16:05:00"),
        _item("q-015"),
    ]}, ensure_ascii=False), encoding="utf-8")
    A.main(["--queue", str(qpath), "--backlog", str(tmp_path / "nope.json"),
            "--as-of", "2026-12-07T15:40:00"])
    out = capsys.readouterr().out
    assert "过期未灌 1 条" in out
    assert "最长等待 30 分钟" in out
    assert "refill_key 仍 open 可灌 0 条" in out
    assert "backlog.json 没读到" in out


def test_alert_min_threshold_returns_2(tmp_path):
    qpath = tmp_path / "queue.json"
    qpath.write_text(json.dumps({"items": [
        _item("q-016", defer_until="2026-12-07T15:10:00"),
    ]}, ensure_ascii=False), encoding="utf-8")
    assert A.main(["--queue", str(qpath), "--backlog", str(tmp_path / "nope.json"),
                   "--as-of", "2026-12-07T15:40:00", "--alert-min", "20"]) == 2
    assert A.main(["--queue", str(qpath), "--backlog", str(tmp_path / "nope.json"),
                   "--as-of", "2026-12-07T15:40:00", "--alert-min", "45"]) == 0


def test_missing_queue_file_returns_3(tmp_path):
    assert A.main(["--queue", str(tmp_path / "missing.json")]) == 3


def test_birth_overdue_flags_gate_before_created():
    # q-601 的现实形态：not_before=15:22，却 15:34 才建单——一出生就已过期。
    # 过期分钟从建单算起（15:40 - 15:34:54 = 5.1），不能按 15:22 虚增到 18 分钟。
    result = _audit([_item("q-018", not_before="2026-12-07T15:22:00",
                           created_at="2026-12-07T15:34:54")])
    row = result["overdue"][0]
    assert row["gate_before_created_minutes"] == 12.9
    assert row["overdue_minutes"] == 5.1


def test_audit_never_mutates_input_items():
    items = [_item("q-017", defer_until="2026-12-07T15:10:00")]
    before = json.dumps(items, ensure_ascii=False, sort_keys=True)
    _audit(items)
    assert json.dumps(items, ensure_ascii=False, sort_keys=True) == before
