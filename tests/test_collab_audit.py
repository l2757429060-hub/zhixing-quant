"""协作事件流审计（board.py 消费端）的契约测试。

三类告警各钉一例，外加「正常认领不误报」与「显式回落不算静默」：

- UNAUTHORIZED_CLAIM：actor 对存活任务既无黑板声明、队列账也不归属它；
- SILENT_FALLBACK：先 claim_fail rc=4，窗口内异号 claim，中间没有 EVT=fallback；
- OWNER_MISSING：claim 行 by 为空 / unknown；
- 正常认领（黑板 + 队列双源归属一致）一条告警都不许出。

事件行按冻结契约 plaintext 写：``EVT=<...> by=<...> id=<...> rc=<...> at=<...>``；
另保留既有 JSONL 认领行的向后兼容映射用例。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_board():
    spec = importlib.util.spec_from_file_location("board_audit_under_test", ROOT / "ops" / "board.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _root(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "logs").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _queue(root: Path, items: list[dict]) -> None:
    (root / "ops" / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def _state(root: Path, lanes: list[dict]) -> None:
    (root / "ops" / ".collab_state.json").write_text(
        json.dumps({"lanes": lanes}, ensure_ascii=False), encoding="utf-8")


def _journal(root: Path, lines: list[str]) -> None:
    (root / "data" / "logs" / "journal.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def _kinds(audit: dict) -> list[str]:
    return [a["kind"] for a in audit["alerts"]]


def test_unauthorized_claim_flagged(tmp_path):
    """存活任务 q-901：黑板无声明，队列账挂的是 q-901，来认领的却是 agent-x → 越权。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-901", "status": "in_progress", "claimed_by": "tick:q-901"}])
    _state(root, [])
    _journal(root, [
        "EVT=claim by=outsider:agent-x id=q-901 rc=0 at=2026-12-07T10:00:00",
    ])

    events = board.read_collab_events(root)
    audit = board.detect_collab_audits(
        events, [], {"q-901": {"id": "q-901", "claimed_by": "tick:q-901"}},
        alive_tasks={"q-901"})

    assert "UNAUTHORIZED_CLAIM" in _kinds(audit)
    a = next(x for x in audit["alerts"] if x["kind"] == "UNAUTHORIZED_CLAIM")
    assert a["task"] == "q-901"
    assert audit["counts"]["unauthorized"] == 1


def test_silent_fallback_detected(tmp_path):
    """事故形态复现：claim q-selftest2 NOT_FOUND(rc=4)，未留 fallback 即回落认领 q-465。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-465", "status": "in_progress", "claimed_by": "tick:q-selftest2"}])
    _state(root, [])
    _journal(root, [
        "EVT=claim_fail by=tick:q-selftest2 id=q-selftest2 rc=4 at=2026-12-07T10:00:00",
        "EVT=claim by=tick:q-selftest2 id=q-465 rc=0 at=2026-12-07T10:00:30",
    ])

    events = board.read_collab_events(root)
    audit = board.detect_collab_audits(
        events, [], {"q-465": {"id": "q-465", "claimed_by": "tick:q-selftest2"}},
        alive_tasks={"q-465"})

    assert "SILENT_FALLBACK" in _kinds(audit)
    a = next(x for x in audit["alerts"] if x["kind"] == "SILENT_FALLBACK")
    assert a["task"] == "q-465"
    assert "q-selftest2" in a["detail"]
    assert audit["counts"]["silent_fallback"] == 1


def test_explicit_fallback_not_silent(tmp_path):
    """中间有 EVT=fallback 行（显式回落）→ 不算静默回落。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-465", "status": "in_progress", "claimed_by": "tick:q-selftest2"}])
    _state(root, [])
    _journal(root, [
        "EVT=claim_fail by=tick:q-selftest2 id=q-selftest2 rc=4 at=2026-12-07T10:00:00",
        "EVT=fallback by=tick:q-selftest2 id=q-465 rc=0 at=2026-12-07T10:00:20",
        "EVT=claim by=tick:q-selftest2 id=q-465 rc=0 at=2026-12-07T10:00:30",
    ])

    events = board.read_collab_events(root)
    audit = board.detect_collab_audits(
        events, [], {"q-465": {"id": "q-465", "claimed_by": "tick:q-selftest2"}},
        alive_tasks={"q-465"})

    assert "SILENT_FALLBACK" not in _kinds(audit)
    assert audit["counts"]["fallback"] == 1


def test_owner_missing_flagged(tmp_path):
    """claim 行 by=unknown（及空串）→ 归属缺失；活任务 q-902。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-902", "status": "in_progress", "claimed_by": ""}])
    _state(root, [])
    _journal(root, [
        'EVT=claim by=unknown id=q-902 rc=0 at=2026-12-07T10:01:00',
        'EVT=claim by= id=q-902 rc=0 at=2026-12-07T10:01:30',
    ])

    events = board.read_collab_events(root)
    audit = board.detect_collab_audits(
        events, [], {"q-902": {"id": "q-902", "claimed_by": ""}},
        alive_tasks={"q-902"})

    assert audit["counts"]["owner_missing"] == 2
    assert all(a["kind"] == "OWNER_MISSING" for a in audit["alerts"])


def test_normal_claim_no_alert(tmp_path):
    """黑板声明 + 队列账归属一致；既有 JSONL 认领行也映射正常 → 零告警。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [
        {"id": "q-903", "status": "in_progress", "claimed_by": "tick:q-903"},
        {"id": "q-904", "status": "in_progress", "claimed_by": "tick:q-904"},
    ])
    _state(root, [{"owner": "q-903", "task": "q-903", "files": [], "since": "2026-12-07T09:59:00"}])
    _journal(root, [
        "EVT=claim by=tick:q-903 id=q-903 rc=0 at=2026-12-07T10:02:00",
        json.dumps({"ts": "2026-12-07T10:02:10", "actor": "tick:q-904",
                    "task": "q-904", "action": "claim", "detail": ""}),
    ])

    events = board.read_collab_events(root)
    audit = board.detect_collab_audits(
        events, [{"owner": "q-903", "task": "q-903"}],
        {"q-903": {"id": "q-903", "claimed_by": "tick:q-903"},
         "q-904": {"id": "q-904", "claimed_by": "tick:q-904"}},
        alive_tasks={"q-903", "q-904"})

    assert audit["alerts"] == []
    assert audit["counts"] == {"unauthorized": 0, "silent_fallback": 0,
                               "owner_missing": 0, "fallback": 0}


def test_dead_historical_claim_not_flagged(tmp_path):
    """历史已收口任务不拿当前状态回溯判越权（防旧 journal 刷屏）。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [])
    _state(root, [])
    _journal(root, [
        "EVT=claim by=ancient:ghost id=q-001 rc=0 at=2026-12-06T08:00:00",
    ])

    events = board.read_collab_events(root)
    audit = board.detect_collab_audits(events, [], {}, alive_tasks=set())
    assert audit["alerts"] == []


def test_slot_owner_mismatch_flagged(tmp_path):
    """实拍形态：SLOT 任务 q-575，认领者却写 q-574（声明 yes）→ SLOT_OWNER_MISMATCH。"""
    board = _load_board()
    rows = [{"task": "q-575", "owner": "q-574", "sources": ["queue", "slots", "board"],
             "since": "2026-12-07T15:15:30"}]
    queue_items = {
        "q-575": {"id": "q-575", "status": "in_progress", "claimed_by": "q-574"},
        "q-574": {"id": "q-574", "status": "done", "claimed_by": None},
    }
    audit = board.detect_assignment_audits(rows, queue_items, [])
    kinds = [a["kind"] for a in audit["alerts"]]
    assert "SLOT_OWNER_MISMATCH" in kinds
    a = next(x for x in audit["alerts"] if x["kind"] == "SLOT_OWNER_MISMATCH")
    assert a["task"] == "q-575" and a["owner"] == "q-574"
    assert "queue" in a["sources"]
    assert audit["counts"]["slot_mismatch"] == 1


def test_prefixed_owner_is_legal_no_mismatch(tmp_path):
    """owner=tick:q-576 与任务 q-576 是合法等价形式，不许报错配（防误报锁定）。"""
    board = _load_board()
    rows = [{"task": "q-576", "owner": "tick:q-576", "sources": ["queue", "slots"],
             "since": "2026-12-07T15:10:00"}]
    queue_items = {"q-576": {"id": "q-576", "status": "in_progress", "claimed_by": "tick:q-576"}}
    audit = board.detect_assignment_audits(rows, queue_items, [])
    assert audit["alerts"] == []
    assert audit["counts"] == {"slot_mismatch": 0, "stale_assigned": 0}


def test_stale_assigned_flagged(tmp_path):
    """owner 指向的 q-580 已 done，却仍挂在 q-579 槽位 → STALE_ASSIGNED（记账滞后）。"""
    board = _load_board()
    rows = [{"task": "q-579", "owner": "q-580", "sources": ["queue"],
             "since": "2026-12-07T15:24:59"}]
    queue_items = {
        "q-579": {"id": "q-579", "status": "in_progress", "claimed_by": "q-580"},
        "q-580": {"id": "q-580", "status": "done", "claimed_by": None},
    }
    audit = board.detect_assignment_audits(rows, queue_items, [])
    assert "STALE_ASSIGNED" in [a["kind"] for a in audit["alerts"]]
    a = next(x for x in audit["alerts"] if x["kind"] == "STALE_ASSIGNED")
    assert a["task"] == "q-579" and a["owner"] == "q-580"
    assert "滞后" in a["detail"]
    assert audit["counts"]["stale_assigned"] == 1


def test_bare_owner_matches_task_no_mismatch(tmp_path):
    """owner=q-589（无前缀）与任务号一致，合法，不报错配。"""
    board = _load_board()
    rows = [{"task": "q-589", "owner": "q-589", "sources": ["queue", "slots"],
             "since": "2026-12-07T15:20:00"}]
    queue_items = {"q-589": {"id": "q-589", "status": "in_progress", "claimed_by": "q-589"}}
    audit = board.detect_assignment_audits(rows, queue_items, [])
    assert audit["alerts"] == []


def test_live_view_summary_and_rows(tmp_path):
    """live 视图：两路在跑，汇总行 + 槽位行齐全，纯文本可 grep。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [
        {"id": "q-910", "status": "in_progress", "claimed_by": "tick:q-910",
         "claimed_at": "2026-12-07T10:00:00"},
        {"id": "q-911", "status": "in_progress", "claimed_by": "tick:q-911",
         "claimed_at": "2026-12-07T10:05:00"},
    ])
    _state(root, [])
    _journal(root, [
        "EVT=claim by=tick:q-910 id=q-910 rc=0 at=2026-12-07T10:00:00",
        "EVT=claim by=tick:q-911 id=q-911 rc=0 at=2026-12-07T10:05:00",
    ])

    view = board.live_view(root)
    assert view["summary"]["running"] == 2
    assert view["summary"]["ownerless"] == 0
    assert view["summary"]["conflicts"] == 0
    assert view["summary"]["unauthorized"] == 0

    text = board.render_live(view)
    assert text.startswith("# 协作实时视图")
    assert "SUMMARY 在跑 2/8" in text
    assert "SLOT[1] q-910" in text
    assert "SLOT[2] q-911" in text
