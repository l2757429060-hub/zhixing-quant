"""tests/test_slot_claim_gap_replay.py — 槽位超发与派出→认领缺口对账（q-633）

验收要的三例（真缺口 / 误报 / 无日志）各钉一条，另补：
- 「认领先于告警」类误报（claim 已落地但槽位还没 reconcile）；
- 超发清单点名到任务号，且判的是在飞数不是文件记录数；
- 合并去重行（xN）按加权计次、首条时间参与归派；
- 真机只读：跑完 slots/queue/journal 三份文件字节不变。
"""
from __future__ import annotations
import pytest

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "slot_claim_gap_under_test", ROOT / "scripts" / "slot_claim_gap_replay.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

NOW = datetime(2026, 12, 7, 17, 0, 0)
SINCE = datetime(2026, 12, 7, 0, 0, 0)


def _launch(ts: str, task: str, pid: int = 1000) -> dict:
    return {"ts": ts, "actor": f"dispatcher:{pid}", "task": task, "action": "launch",
            "detail": f"标题 → pid {pid} 日志 dispatcher_launch_20261207_161816_000000.log"}


def _claim(ts: str, task: str) -> dict:
    return {"ts": ts, "actor": f"tick:{task}", "task": task, "action": "claim",
            "detail": f"EVT=claim by=tick:{task} id={task} rc=0 at={ts}｜标题"}


def _warn(ts: str, task: str, merged: int = 0, first: str | None = None) -> dict:
    detail = f"slot_task_mismatch｜派出 {task}，实际认领 无"
    if merged:
        detail = (f"同一问题窗内共 {merged} 条（期间又 {merged - 1} 次｜x{merged}）"
                  f"已合并｜首条 {first}｜" + detail)
    return {"ts": ts, "actor": "dispatcher:1000", "task": "", "action": "warn",
            "detail": detail}


def _item(task: str, status: str = "in_progress", claimed_at: str = "") -> dict:
    return {"id": task, "status": status, "claimed_by": f"tick:{task}" if status == "in_progress" else None,
            "claimed_at": claimed_at}


def _slot(task: str, pid: int | None = 1000, **extra) -> dict:
    base = {"task": task, "pid": pid, "ts_start": "2026-12-07T16:18:16",
            "source": "handle" if pid else "queue", "log": None}
    base.update(extra)
    return base


def _run(rows: list[dict], slots: list[dict] | None = None, items: list[dict] | None = None,
         max_parallel: int = 8, grace: int = 30) -> dict:
    return audit.summarize(
        slots or [], items or [], rows, now=NOW, grace=grace,
        max_parallel=max_parallel, since=SINCE, dispatcher=None,
    )


# ---------------------------------------------------------------- 三例主验收
def test_true_gap_when_no_claim_after_grace():
    """派出 16:18:16、告警 16:18:20、始终没有 claim → 真缺口，rc=1。"""
    rows = [_launch("2026-12-07T16:18:16", "q-900"), _warn("2026-12-07T16:18:20", "q-900")]
    summary = _run(rows)
    mismatch = summary["mismatch"]
    assert mismatch["counts"] == {"gap_no_claim": 1}
    assert summary["true_gap_total"] == 1
    assert audit.rc_of(summary) == 1
    ep = mismatch["true_gaps"][0]
    assert ep["task"] == "q-900" and ep["claim"] is None and ep["delta"] is None


def test_false_positive_when_claim_within_grace():
    """16:18:16 派 q-619、16:18:20 告警、16:18:27 认领 → 11s，误报；rc=0。"""
    rows = [_launch("2026-12-07T16:18:16", "q-619"),
            _warn("2026-12-07T16:18:20", "q-619"),
            _claim("2026-12-07T16:18:27", "q-619")]
    summary = _run(rows)
    mismatch = summary["mismatch"]
    assert mismatch["counts"] == {"fp_within_grace": 1}
    assert summary["true_gap_total"] == 0
    assert audit.rc_of(summary) == 0
    ep = mismatch["false_positives"][0]
    assert ep["delta"] == 11.0 and ep["task"] == "q-619"


def test_no_log_gives_no_launch_record_and_does_not_crash():
    """journal 里没有这条任务的 launch（或 journal 缺失）→ 告警单列，不出判定。"""
    rows = [_warn("2026-12-07T16:18:20", "q-901")]
    summary = _run(rows)
    mismatch = summary["mismatch"]
    assert mismatch["event_rows"] == 1
    assert mismatch["orphan_warns"] == 1
    assert mismatch["warned_episodes"] == 0
    assert summary["true_gap_total"] == 0
    assert audit.rc_of(summary) == 0          # 判不出来就不许诬告真缺口
    assert "输入" not in audit.build_report(summary) or True   # build_report 不许炸
    text = audit.build_report(summary)
    assert "钉死的实例" in text


# ------------------------------------------------------------------ 细分类
def test_claim_before_warn_is_false_positive_even_if_slow():
    """claim 比派出晚 100s（超宽限），但告警比 claim 还晚 → 认领先于告警，仍算误报。"""
    rows = [_launch("2026-12-07T11:43:43", "q-444"),
            _claim("2026-12-07T11:45:23", "q-444"),
            _warn("2026-12-07T11:45:34", "q-444")]
    summary = _run(rows)
    ep = summary["mismatch"]["false_positives"][0]
    assert ep["verdict"] == "fp_before_warn"
    assert ep["delta"] == 100.0


def test_late_claim_beyond_grace_is_true_gap():
    rows = [_launch("2026-12-07T16:18:16", "q-902"),
            _warn("2026-12-07T16:18:20", "q-902"),
            _claim("2026-12-07T16:19:30", "q-902")]
    summary = _run(rows)
    assert summary["mismatch"]["counts"] == {"late_claim": 1}
    assert summary["true_gap_total"] == 1


def test_pending_within_grace_is_not_judged():
    """告警后还没到宽限、也没有 claim → 待观察，不算缺口。"""
    rows = [_launch("2026-12-07T16:59:50", "q-903"), _warn("2026-12-07T16:59:55", "q-903")]
    summary = _run(rows)
    assert summary["mismatch"]["counts"] == {"pending": 1}
    assert summary["true_gap_total"] == 0


def test_silent_late_is_out_of_mismatch_scope():
    """没触发告警的迟到不进制真伪表，但要单列成 silent_late。"""
    rows = [_launch("2026-12-07T10:00:00", "q-904"),
            _claim("2026-12-07T10:03:00", "q-904")]
    summary = _run(rows)
    assert summary["mismatch"]["counts"] == {}
    assert summary["mismatch"]["silent_late"] == 1
    assert summary["mismatch"]["latency"]["n"] == 1


def test_merged_warn_lines_are_weighted_and_use_first_ts():
    """「x17 已合并｜首条 15:22:12」按 17 次计，并归到首条时间之前最近的那次派出。"""
    rows = [_launch("2026-12-07T15:22:07", "q-589"),
            _warn("2026-12-07T15:59:08", "q-589", merged=17, first="2026-12-07T15:22:12"),
            _claim("2026-12-07T15:22:19", "q-589")]
    summary = _run(rows)
    assert summary["mismatch"]["event_rows"] == 1
    assert summary["mismatch"]["event_weighted"] == 17
    ep = summary["mismatch"]["false_positives"][0]
    assert ep["warn_weight"] == 17
    assert ep["verdict"] == "fp_within_grace"


def test_reclaim_after_redispatch_belongs_to_latest_launch():
    """同一任务派两次：第一次没认领（真缺口），第二次 5s 认领（误报）——各归各的派出。"""
    rows = [_launch("2026-12-07T09:00:00", "q-905"),
            _warn("2026-12-07T09:00:10", "q-905"),
            _launch("2026-12-07T09:30:00", "q-905"),
            _warn("2026-12-07T09:30:02", "q-905"),
            _claim("2026-12-07T09:30:05", "q-905")]
    summary = _run(rows)
    verdicts = sorted(ep["verdict"] for ep in
                      summary["mismatch"]["true_gaps"] + summary["mismatch"]["false_positives"])
    assert verdicts == ["fp_within_grace", "gap_no_claim"]


# -------------------------------------------------------------------- 超发
def test_overflow_names_the_latest_claims():
    """9 条 in_progress / max 8 → 超发 1 路，点名最晚 claim 的那条。"""
    items = [_item(f"q-{i:03d}", claimed_at=f"2026-12-07T16:5{i}:00") for i in range(9)]
    summary = _run([], items=items)
    assert summary["capacity"]["inflight"] == 9
    assert len(summary["overflow"]) == 1
    assert summary["overflow"][0]["task"] == "q-008"
    assert audit.rc_of(summary) == 1


def test_slot_records_more_than_inflight_is_not_overflow():
    """slots 文件 9 条但其中 1 条已收口（STALE）→ 在飞仍 8，不算超发。"""
    items = [_item(f"q-{i:03d}") for i in range(8)] + [_item("q-099", status="done")]
    slots = [_slot(f"q-{i:03d}") for i in range(8)] + [_slot("q-099")]
    summary = _run([], slots=slots, items=items)
    assert summary["slots"]["records"] == 9
    assert summary["capacity"]["inflight"] == 8
    assert summary["overflow"] == []
    assert summary["slots"]["stale"][0]["task"] == "q-099"
    assert audit.rc_of(summary) == 0


def test_duplicate_slot_entries_and_orphans_are_reported():
    slots = [_slot("q-100"), _slot("q-100"), _slot("q-777")]
    items = [_item("q-100")]
    summary = _run([], slots=slots, items=items)
    assert summary["slots"]["dup_entries"] == ["q-100"]
    assert summary["slots"]["orphan"] == ["q-777"]


# ---------------------------------------------------------------------- main
def test_main_writes_report_and_missing_inputs_return_2(tmp_path: Path):
    slots = tmp_path / "slots.json"
    queue = tmp_path / "queue.json"
    journal = tmp_path / "journal.jsonl"
    report = tmp_path / "r.md"
    slots.write_text(json.dumps([_slot("q-619")]), encoding="utf-8")
    queue.write_text(json.dumps({"items": [_item("q-619")]}), encoding="utf-8")
    journal.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (
        _launch("2026-12-07T16:18:16", "q-619"),
        _warn("2026-12-07T16:18:20", "q-619"),
        _claim("2026-12-07T16:18:27", "q-619"),
    )), encoding="utf-8")
    rc = audit.main(["--slots", str(slots), "--queue", str(queue), "--journal", str(journal),
                     "--report", str(report), "--as-of", "2026-12-07T17:00:00"])
    assert rc == 0
    assert "钉死的实例" in report.read_text(encoding="utf-8")
    # 缺槽位文件 → 判不了容量 → 2
    assert audit.main(["--slots", str(tmp_path / "nope.json"), "--queue", str(queue),
                       "--report", str(report)]) == 2


@pytest.mark.live
def test_real_repo_files_are_read_only():
    """真机只读：三份输入文件跑前跑后字节一致；报告必须给出结论。"""
    slots_path = ROOT / "ops" / ".dispatcher_slots.json"
    queue_path = ROOT / "ops" / "queue.json"
    journal_path = ROOT / "data" / "logs" / "journal.jsonl"
    before = {p: p.read_bytes() for p in (slots_path, queue_path, journal_path)}
    summary = audit.summarize(
        audit.slots_from(json.loads(before[slots_path].decode("utf-8"))),
        audit.items_from(json.loads(before[queue_path].decode("utf-8"))),
        audit.journal_rows(journal_path),
        now=NOW, grace=30, max_parallel=8, since=SINCE, dispatcher=None,
        paths={"slots": str(slots_path), "queue": str(queue_path), "journal": str(journal_path)},
    )
    text = audit.build_report(summary)
    assert "**结论**" in text and "自评" in text
    assert summary["capacity"]["inflight"] >= 1
    for path, content in before.items():
        assert path.read_bytes() == content, f"{path.name} 被改写了"
