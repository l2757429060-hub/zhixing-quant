"""tests/test_collide.py — 本轮互斥审计器（ROUND_PROTOCOL §12.1）六类判据单测。

覆盖：
- 六类判据各一正一反；
- 同一 ``by`` 连写同一文件不算互斥；
- ``files`` 不相交但同强耦合模块标 ``suspect``；
- ``slot_drift`` 单点只算 ``medium``，连续两点才 ``high``；
- 数据源缺失不许输出 ``clean``（标 unknown）；
- 同一份输入跑两次，输出必须完全一致（可复现，无随机/时间依赖）。

全部用内存 fixture 直喂 ``Sources``，不碰生产 ``data/``、队列、黑板与派工器。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_COLLIDE_PY = ROOT / "ops" / "collide.py"

spec = importlib.util.spec_from_file_location("collide_under_test", _COLLIDE_PY)
C = importlib.util.module_from_spec(spec)
sys.modules["collide_under_test"] = C
spec.loader.exec_module(C)


# ---- 夹具构造 ------------------------------------------------------------


def _j(line_no: int = 1, ts: str = "2026-12-07T10:00:00", by: str = "tick:q-1",
       action: str = "claim", target: str = "q-1", detail: str = "",
       raw: str = "", pid: object = None) -> C.JRec:
    return C.JRec(
        line_no=line_no, ts=ts, by=by, action=action, target=target,
        detail=detail, pid=pid, raw=raw or f"EVT={action} by={by} id={target}",
    )


def _src(journal=None, board=None, queue=None, dispatcher=None, git=None,
         ok: dict[str, bool] | None = None) -> C.Sources:
    s = C.Sources()
    s.journal = journal or []
    s.board = board or []
    s.queue = queue or []
    s.dispatcher = dispatcher or {"slots": [], "state": None}
    s.git = git or []
    s.ok = {k: True for k in s.ok}
    if ok:
        s.ok.update(ok)
    return s


def _report(src: C.Sources) -> dict:
    return C.build_report(src, None, None)


def _conflicts(report: dict, kind: str) -> list[dict]:
    return [c for c in report["conflicts"] if c["kind"] == kind]


# ---- file_overlap --------------------------------------------------------


def test_file_overlap_positive_two_active_tasks_intersect():
    """两条在跑任务声明同一文件 → high，当事人为两个不同 by。"""

    queue = [
        {"id": "q-1", "files": ["ops/queue.py", "tests/test_queue.py"],
         "claimed_by": "tick:q-1", "status": "in_progress"},
        {"id": "q-2", "files": ["ops/queue.py"],
         "claimed_by": "tick:q-2", "status": "in_progress"},
    ]
    report = _report(_src(queue=queue))
    hits = _conflicts(report, "file_overlap")
    assert len(hits) == 1
    assert hits[0]["severity"] == "high"
    assert "ops/queue.py" in hits[0]["files"]
    assert set(hits[0]["parties"]) == {"tick:q-1", "tick:q-2"}


def test_file_overlap_negative_same_by_repeated_write_not_conflict():
    """同一 by 连写同一文件两次，不算互斥。"""

    journal = [
        _j(1, by="tick:q-7", action="done", target="q-7",
           detail="落地 ops/queue.py 第一处", raw="EVT=done by=tick:q-7 ops/queue.py"),
        _j(2, by="tick:q-7", action="done", target="q-7",
           detail="补 ops/queue.py 第二处", raw="EVT=done by=tick:q-7 ops/queue.py"),
    ]
    report = _report(_src(journal=journal))
    assert _conflicts(report, "file_overlap") == []


def test_file_overlap_negative_disjoint_files():
    """文件集合不相交，不判 file_overlap。"""

    queue = [
        {"id": "q-1", "files": ["research/a.py"], "claimed_by": "tick:q-1",
         "status": "in_progress"},
        {"id": "q-2", "files": ["research/b.py"], "claimed_by": "tick:q-2",
         "status": "in_progress"},
    ]
    report = _report(_src(queue=queue))
    assert _conflicts(report, "file_overlap") == []


def test_file_overlap_journal_two_by_same_file_positive():
    """journal 里同一文件被两个不同 by 写入 → high。"""

    journal = [
        _j(1, by="tick:q-1", action="done", target="q-1",
           detail="改 scripts/x.py", raw="EVT=done by=tick:q-1 scripts/x.py"),
        _j(2, by="tick:q-2", action="done", target="q-2",
           detail="改 scripts/x.py", raw="EVT=done by=tick:q-2 scripts/x.py"),
    ]
    report = _report(_src(journal=journal))
    hits = _conflicts(report, "file_overlap")
    assert len(hits) == 1
    assert hits[0]["parties"] == ["tick:q-1", "tick:q-2"]
    assert hits[0]["evidence"][0]["source"] in {"journal", "git"}


# ---- claim_race ----------------------------------------------------------


def test_claim_race_positive_double_success_same_id():
    """同一 id 两次认领成功（两个不同 by）→ high。"""

    journal = [
        _j(1, by="tick:q-1", action="claim", target="q-9",
           raw="EVT=claim by=tick:q-1 id=q-9 rc=0"),
        _j(2, by="tick:q-2", action="claim", target="q-9",
           raw="EVT=claim by=tick:q-2 id=q-9 rc=0"),
    ]
    report = _report(_src(journal=journal))
    hits = _conflicts(report, "claim_race")
    assert len(hits) == 1
    assert hits[0]["severity"] == "high"


def test_claim_race_negative_same_route_two_signatures():
    """``tick:q-601`` 与 ``q-601`` 是同一路，不算两次认领。"""

    journal = [
        _j(1, by="tick:q-601", action="claim", target="q-601",
           raw="EVT=claim by=tick:q-601 id=q-601 rc=0"),
        _j(2, by="q-601", action="claim", target="q-601",
           raw="EVT=claim by=q-601 id=q-601 rc=0"),
    ]
    report = _report(_src(journal=journal))
    assert _conflicts(report, "claim_race") == []


def test_claim_race_fallback_after_fail_taken_by_other():
    """claim_fail 后紧跟 fallback，原任务被他人认领 → 命中。"""

    journal = [
        _j(1, by="tick:q-640", action="claim_refused", target="q-640",
           raw="EVT=claim_fail by=tick:q-640 id=q-640 rc=5"),
        _j(2, by="tick:q-640", action="fallback", target="q-641",
           detail="primary=q-640 rc=5", raw="EVT=fallback by=tick:q-640 id=q-641 rc=0"),
        _j(3, by="tick:q-638", action="claim", target="q-640",
           raw="EVT=claim by=tick:q-638 id=q-640 rc=0"),
    ]
    report = _report(_src(journal=journal))
    hits = _conflicts(report, "claim_race")
    assert hits, "fallback 后原任务被他人抢走应判 claim_race"


# ---- slot_drift -----------------------------------------------------------


def test_slot_drift_high_on_two_consecutive_samples():
    """连续 2 个采样点槽位账 ≠ in_progress → high。"""

    journal = [
        _j(1, ts="2026-12-07T16:18:20", action="warn", target="",
           detail="slot_task_mismatch｜派出 q-619，实际认领 无", raw="warn mismatch"),
        _j(2, ts="2026-12-07T16:18:21", action="warn", target="",
           detail="口径差｜槽位另有 2 路已派未 claim", raw="warn gap"),
    ]
    dispatcher = {"slots": [1, 2, 3], "state": {"updated_at": "2026-12-07T16:18:21"}}
    report = _report(_src(journal=journal, dispatcher=dispatcher))
    hits = _conflicts(report, "slot_drift")
    assert len(hits) == 1
    assert hits[0]["severity"] == "high"


def test_slot_drift_medium_single_sample_not_high():
    """单点不一致只算 medium，不许拔到 high。"""

    journal = [
        _j(1, ts="2026-12-07T16:18:20", action="warn", target="",
           detail="slot_task_mismatch｜派出 q-619，实际认领 无", raw="warn mismatch"),
    ]
    report = _report(_src(journal=journal, dispatcher={"slots": [], "state": None}))
    hits = _conflicts(report, "slot_drift")
    assert len(hits) == 1
    assert hits[0]["severity"] == "medium"


def test_slot_drift_unknown_when_dispatcher_source_missing():
    """派工器源不可用且无 journal 采样 → 标 unknown，不许装 clean。"""

    src = _src(dispatcher={"slots": [], "state": None},
               ok={"dispatcher": False, "journal": True, "board": True,
                   "queue": True, "git": True})
    report = C.build_report(src, None, None)
    assert "slot_drift" in report["unknown_kinds"]
    assert report["verdict"] != "clean"


# ---- double_launch --------------------------------------------------------


def test_double_launch_positive_same_id_launched_twice():
    """同一 id 出现两次 launch → high。"""

    journal = [
        _j(1, action="launch", target="q-31", raw="EVT=launch q-31 pid 1"),
        _j(2, action="launch", target="q-31", raw="EVT=launch q-31 pid 2"),
    ]
    report = _report(_src(journal=journal))
    hits = _conflicts(report, "double_launch")
    assert len(hits) == 1
    assert hits[0]["severity"] == "high"


def test_double_launch_negative_distinct_ids_once_each():
    """不同 id 各派一次，不算重复派出。"""

    journal = [
        _j(1, action="launch", target="q-31", raw="EVT=launch q-31"),
        _j(2, action="launch", target="q-32", raw="EVT=launch q-32"),
    ]
    report = _report(_src(journal=journal))
    assert _conflicts(report, "double_launch") == []


# ---- resource_share -------------------------------------------------------


def test_resource_share_positive_two_by_same_lock_near_in_time():
    """两路 90 秒内先后抢同一写锁 → medium。"""

    journal = [
        _j(1, ts="2026-12-07T17:08:20", by="tick:q-1", action="gitlock",
           target="ops/.git_write.lock", raw="gitlock holder"),
        _j(2, ts="2026-12-07T17:08:25", by="tick:q-2", action="gitlock",
           target="ops/.git_write.lock", raw="gitlock holder"),
    ]
    report = _report(_src(journal=journal))
    hits = _conflicts(report, "resource_share")
    assert len(hits) == 1
    assert hits[0]["severity"] == "medium"
    assert set(hits[0]["parties"]) == {"tick:q-1", "tick:q-2"}


def test_resource_share_negative_same_by_repeated_lock():
    """同一 by 反复拿同一把锁，不算两路争抢。"""

    journal = [
        _j(1, by="tick:q-1", action="gitlock", target="ops/.git_write.lock"),
        _j(2, by="tick:q-1", action="gitlock", target="ops/.git_write.lock"),
    ]
    report = _report(_src(journal=journal))
    assert _conflicts(report, "resource_share") == []


# ---- module_coupling ------------------------------------------------------


def test_module_coupling_positive_disjoint_files_same_group():
    """files 不相交但同属强耦合组（dispatcher.py ↔ orchestrator.py）→ suspect。"""

    board = [
        {"task": "q-1", "owner": "tick:q-1", "files": ["ops/dispatcher.py"]},
        {"task": "q-2", "owner": "tick:q-2", "files": ["ops/orchestrator.py"]},
    ]
    report = _report(_src(board=board))
    hits = _conflicts(report, "module_coupling")
    assert len(hits) == 1
    assert hits[0]["severity"] == "suspect"


def test_module_coupling_negative_unrelated_files():
    """不相交且不在同一耦合组，不标 suspect。"""

    board = [
        {"task": "q-1", "owner": "tick:q-1", "files": ["research/a.py"]},
        {"task": "q-2", "owner": "tick:q-2", "files": ["scripts/b.py"]},
    ]
    report = _report(_src(board=board))
    assert _conflicts(report, "module_coupling") == []


# ---- 数据源可用性 / 可复现 / 契约 ------------------------------------------


def test_missing_source_not_clean():
    """journal 源缺失：依赖它的判据标 unknown，verdict 不许是 clean。"""

    src = _src(ok={"journal": False, "board": True, "queue": True,
                   "dispatcher": True, "git": True})
    report = C.build_report(src, None, None)
    assert "claim_race" in report["unknown_kinds"]
    assert "resource_share" in report["unknown_kinds"]
    assert report["verdict"] != "clean"


def test_clean_report_has_empty_conflicts_array():
    """无命中时 conflicts 必须是空数组（不是缺字段），verdict=clean。"""

    report = _report(_src())
    assert report["conflicts"] == []
    assert report["verdict"] == "clean"
    assert report["summary"]["total"] == 0
    assert set(report["summary"]["by_kind"]) == set(C.ALL_KINDS)


def test_report_is_reproducible_two_runs_identical():
    """同一份输入喂两次，JSON 输出逐位一致（无随机/时间依赖）。"""

    fixture = _src(
        journal=[
            _j(1, by="tick:q-1", action="done", target="q-1",
               detail="改 scripts/x.py", raw="EVT=done q-1 scripts/x.py"),
            _j(2, by="tick:q-2", action="done", target="q-2",
               detail="改 scripts/x.py", raw="EVT=done q-2 scripts/x.py"),
        ],
        queue=[{"id": "q-1", "files": ["ops/queue.py"],
                "claimed_by": "tick:q-1", "status": "in_progress"}],
    )
    r1 = C.build_report(fixture, None, None)
    r2 = C.build_report(fixture, None, None)
    assert json.dumps(r1, ensure_ascii=False, sort_keys=True) == \
        json.dumps(r2, ensure_ascii=False, sort_keys=True)


def test_audit_on_empty_root_marks_sources_unavailable(tmp_path: Path):
    """空数据根目录：五类源都不可用，不崩，verdict=unknown，conflicts 为空。"""

    report = C.audit(tmp_path, None, None)
    assert report["sources_ok"] == {
        "journal": False, "board": False, "queue": False,
        "dispatcher": False, "git": False,
    }
    assert report["conflicts"] == []
    assert report["verdict"] == "unknown"


def test_round_missing_file_exits_rc2(tmp_path: Path, monkeypatch):
    """``--round N`` 找不到 round.json → rc=2 并提示改用 --since。"""

    monkeypatch.setenv("AQS_COLLIDE_ROOT", str(tmp_path))
    rc = C.main(["scan", "--round", "42", "--json"])
    assert rc == 2


def test_explain_unknown_kind_returns_rc2(tmp_path: Path, monkeypatch):
    """explain 传未知判据类型 → rc=2。"""

    monkeypatch.setenv("AQS_COLLIDE_ROOT", str(tmp_path))
    rc = C.main(["explain", "no_such_kind"])
    assert rc == 2


def test_conflict_evidence_entry_shape():
    """命中证据条目必须带 source / line_no / raw 三键。"""

    journal = [
        _j(7, by="tick:q-1", action="done", target="q-1",
           detail="改 scripts/x.py", raw="EVT=done q-1 scripts/x.py"),
        _j(8, by="tick:q-2", action="done", target="q-2",
           detail="改 scripts/x.py", raw="EVT=done q-2 scripts/x.py"),
    ]
    report = _report(_src(journal=journal))
    hit = report["conflicts"][0]
    for ev in hit["evidence"]:
        assert set(ev) == {"source", "line_no", "raw"}
        assert ev["raw"]
