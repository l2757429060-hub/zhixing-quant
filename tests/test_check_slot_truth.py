"""check_slot_truth（槽位三方对账）的判定与容错。

覆盖 acceptance 的三类场景：完全一致 / 缺槽 / 串号，另加 q-392 型虚拟槽
和「文件半截写入时不崩」两条——后者是 8 路并发下最容易踩的。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import check_slot_truth as cst  # noqa: E402

NOW = datetime(2026, 12, 7, 10, 0, 0)


def _fixture(tmp_path: Path, *, slots, items, journal):
    """把三方写到临时目录，返回 build_payload 需要的三个路径。"""
    ops = tmp_path / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    slots_path = ops / ".dispatcher_slots.json"
    slots_path.write_text(json.dumps(slots, ensure_ascii=False, indent=2), encoding="utf-8")
    queue_path = ops / "queue.json"
    queue_path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False,
                                     indent=2), encoding="utf-8")
    logs = tmp_path / "data" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    journal_path = logs / "journal.jsonl"
    journal_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in journal), encoding="utf-8")
    return slots_path, queue_path, journal_path


def _payload(tmp_path, *, slots, items, journal, grace=240):
    s, q, j = _fixture(tmp_path, slots=slots, items=items, journal=journal)
    return cst.build_payload(slots_path=s, queue_path=q, journal_path=j,
                             now=NOW, grace_sec=grace)


def _slot(task, pid, ts, source="handle", pending=False):
    row = {"task": task, "pid": pid, "ts_start": ts, "source": source,
           "log": f"logs/{task}.log"}
    if pending:
        row["pending_claim"] = True
    return row


def _item(task, status="in_progress", claimed_by=None, holder=None, closed=None):
    return {"id": task, "title": f"{task} title", "status": status,
            "claimed_by": claimed_by, "claimed_at": "2026-12-07T09:58:30",
            "holder_pid": holder, "closed_at": closed}


def _claim(task, ts, actor=None, target=None, pid=9001):
    return {"ts": ts, "actor": actor or f"tick:{task}", "task": task, "action": "claim",
            "target": target or task, "pid": pid, "host": "TEST",
            "detail": f"{task} 认领（测试）"}


def test_all_three_sources_agree_and_pids_match(tmp_path):
    """完全一致：三方都在、claimed_by=tick:<任务>、槽位 pid=holder_pid → rc=0 无差异行。"""
    payload = _payload(
        tmp_path,
        slots=[_slot("q-001", 101, "2026-12-07T09:58:00", pending=True),
               _slot("q-002", 102, "2026-12-07T09:58:05", pending=True)],
        items=[_item("q-001", claimed_by="tick:q-001", holder=101),
               _item("q-002", claimed_by="tick:q-002", holder=102)],
        journal=[_claim("q-001", "2026-12-07T09:58:30"),
                 _claim("q-002", "2026-12-07T09:58:35")],
    )
    assert payload["rc"] == 0
    assert payload["findings"] == []
    assert payload["counts"]["ok"] == 2
    assert payload["counts"]["diffs"] == 0
    assert sorted(payload["ok_rows"][0]) == ["journal", "queue", "slot", "task"]


def test_queue_without_slot_is_missing_slot(tmp_path):
    """缺槽：队列 in_progress 有、槽位没有 → 报「缺槽」并给 queue.json 行号。"""
    payload = _payload(
        tmp_path,
        slots=[_slot("q-001", 101, "2026-12-07T09:58:00")],
        items=[_item("q-001", claimed_by="tick:q-001", holder=101),
               _item("q-002", claimed_by="tick:q-002", holder=102)],
        journal=[_claim("q-001", "2026-12-07T09:58:30"),
                 _claim("q-002", "2026-12-07T09:58:35")],
    )
    kinds = {(f["task"], f["kind"]) for f in payload["findings"]}
    assert ("q-002", "缺槽") in kinds
    row = next(f for f in payload["findings"] if f["kind"] == "缺槽")
    assert "queue.json L" in row["queue"]
    assert row["slot"].startswith("槽位无")
    assert payload["rc"] == 2


def test_actor_pid_and_double_lane_mismatches_are_flagged(tmp_path):
    """串号：一路压两号 + 槽位 pid 与 holder_pid 不同 + claim 的 actor 与 lane 对不上。"""
    payload = _payload(
        tmp_path,
        slots=[_slot("q-003", 111, "2026-12-07T09:58:00"),
               _slot("q-009", 999, "2026-12-07T09:58:05")],
        items=[_item("q-003", claimed_by="tick:q-009", holder=222),
               _item("q-009", claimed_by="tick:q-009", holder=999)],
        journal=[{"ts": "2026-12-07T09:58:30", "actor": "tick:q-007", "task": "q-008",
                  "action": "claim", "target": "q-003", "pid": 9001, "host": "TEST",
                  "detail": "跨路认领（测试）"}],
    )
    kinds = {f["kind"] for f in payload["findings"]}
    assert {"串号:claimed_by", "串号:pid", "串号:journal"} <= kinds
    pid_row = next(f for f in payload["findings"] if f["kind"] == "串号:pid")
    assert "pid=111" in pid_row["detail"] and "222" in pid_row["detail"]
    journal_row = next(f for f in payload["findings"] if f["kind"] == "串号:journal")
    assert "journal:L1" in journal_row["journal"]
    assert payload["rc"] == 2


def test_slot_left_behind_without_claim_is_virtual_slot(tmp_path):
    """q-392 型虚拟槽：槽位还挂着一路、队列不在跑、超出宽限仍无人认领。"""
    payload = _payload(
        tmp_path,
        slots=[_slot("q-004", 404, "2026-12-07T09:20:00")],
        items=[_item("q-004", status="pending")],
        journal=[],
    )
    row = next(f for f in payload["findings"] if f["task"] == "q-004")
    assert row["kind"] == "虚拟槽"
    assert "q-392" in row["detail"] and "派出" in row["detail"]
    assert "slots[0] L" in row["slot"]
    assert payload["rc"] == 2


def test_pending_claim_within_grace_is_not_a_diff(tmp_path):
    """派出未超宽限的槽位是正常认领窗口，不进差异表——哪怕 reconcile 还没打 pending_claim。

    2026-12-07 14:13 实测：刚派出 5s 的 q-541 槽位既没 pending_claim、source 也还没写，
    若按「带 pending_claim 才算宽限」会误判成虚拟槽。
    """
    payload = _payload(
        tmp_path,
        slots=[_slot("q-005", 505, "2026-12-07T09:59:00", pending=True),
               {"task": "q-006", "pid": 506, "ts_start": "2026-12-07T09:59:55"}],
        items=[_item("q-005", status="pending"),
               _item("q-006", status="pending")],
        journal=[],
    )
    assert payload["findings"] == []
    assert sorted(r["task"] for r in payload["pending_rows"]) == ["q-005", "q-006"]
    assert payload["rc"] == 0


def test_truncated_files_do_not_crash_and_mark_rc3(tmp_path):
    """半截写入（8 路并发的真实摩擦）：不抛异常，rc=3 且写明哪一路读不出。"""
    s, q, j = _fixture(tmp_path, slots=[_slot("q-001", 101, "2026-12-07T09:58:00")],
                       items=[_item("q-001", claimed_by="tick:q-001", holder=101)],
                       journal=[_claim("q-001", "2026-12-07T09:58:30")])
    s.write_text('[{"task": "q-001", "pid": 10', encoding="utf-8")
    payload = cst.build_payload(slots_path=s, queue_path=q, journal_path=j, now=NOW)
    assert payload["rc"] == 3
    assert any("slots" in e for e in payload["errors"])
    assert "读数告警" in cst.render(payload)


def test_render_marks_read_only_and_keeps_evidence_line_numbers(tmp_path):
    payload = _payload(
        tmp_path,
        slots=[_slot("q-004", 404, "2026-12-07T09:20:00")],
        items=[_item("q-004", status="pending")],
        journal=[],
    )
    text = cst.render(payload)
    assert "只读" in text and "不改队列状态" in text
    assert "slots[0] L" in text and "queue.json L" in text
    assert "q-392" in text


def test_cli_exit_code_and_json_output(tmp_path, capsys):
    s, q, j = _fixture(tmp_path, slots=[],
                       items=[_item("q-006", claimed_by="tick:q-006", holder=606)],
                       journal=[_claim("q-006", "2026-12-07T09:58:30")])
    rc = cst.main(["--slots", str(s), "--queue", str(q), "--journal", str(j),
                   "--now", "2026-12-07T10:00:00", "--json"])
    out = capsys.readouterr().out
    assert rc == 2
    payload = json.loads(out)
    assert payload["findings"][0]["kind"] == "缺槽"
