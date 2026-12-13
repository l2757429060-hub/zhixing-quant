"""tests/test_audit_idle_decision.py —— q-644 idle 决策行审计的口径钉。

审计脚本最容易犯的错不是算错，而是**把「归不出来」偷偷算成某一类**。
这里钉四件事：
1. 具体措辞（defer/槽位已满/等它结束/聚合其他闸）各归各类，认不出就返回 None；
2. idle 行归因优先级：同秒 stdout 判定 > busy 计数 > 上一条非 idle 决策 > 无法定位；
3. 聚合措辞占比与「无法定位」样本必须同时出现在报告数据里，不许只报一个好看的比例；
4. claimable 与 verdict「可干 N 条」的口径差要单列，别让审计把时点闸读成供给问题。
"""
from __future__ import annotations

import json
from pathlib import Path

from ops import audit_idle_decision as aud


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _idle(ts: str, busy: str, claimable: int, pending: int = 10) -> dict:
    return {"ts": ts, "action": "idle", "reason": "常驻循环心跳（本轮无唤起决策）",
            "busy": busy, "claimable": claimable, "pending": pending}


# ---------------------------------------------------------------- 措辞分类

def test_classify_reason_marks_concrete_gates():
    assert aud.classify_reason("可干 0 条（11 条被 defer 挡住）") == ("timepoint", "defer")
    assert aud.classify_reason("冷却中，还差 445 秒") == ("timepoint", "cooldown")
    assert aud.classify_reason("槽位已满（在跑 8/8）") == ("capacity", "slots_full")
    assert aud.classify_reason("在跑 q-387，等它结束") == ("lease", "serial_wait")
    assert aud.classify_reason("claim BUSY：q-644 已被认领") == ("lease", "claim_busy")
    assert aud.classify_reason("slot_task_mismatch｜派出 q-644，实际认领 无") == (
        "conflict", "slot_task")


def test_classify_reason_flags_aggregate_wording_instead_of_guessing():
    agg = aud.classify_reason("候选 files 与在跑零重叠，无文件冲突对（未派因独占/租约/其他闸）")
    assert agg == ("other", "aggregate_other_gate")
    assert aud.classify_reason("常驻循环心跳（本轮无唤起决策）") == ("other", "aggregate_idle")
    assert aud.classify_reason("一句谁也不认识的话") is None


# ---------------------------------------------------------------- 归因优先级

def test_same_second_verdict_outranks_counters():
    rows = [_idle("2026-12-07T18:40:23", "3/8", 9)]
    verdicts = [{"clock": "18:40:23", "kind": "idle",
                 "text": "可干 0 条（11 条被 defer 挡住）"}]
    out = aud.attribute_idle(rows, verdicts)[0]
    assert (out["category"], out["gate"], out["source"]) == ("timepoint", "defer", "stdout_verdict")


def test_overbooked_slots_are_lease_not_capacity():
    rows = [_idle("2026-12-07T23:00:00", "9/8", 5)]
    out = aud.attribute_idle(rows, [])[0]
    assert (out["category"], out["gate"]) == ("lease", "overbooked")


def test_full_slots_are_capacity():
    rows = [_idle("2026-12-07T23:00:00", "4/4", 5)]
    out = aud.attribute_idle(rows, [])[0]
    assert (out["category"], out["gate"], out["source"]) == ("capacity", "slots_full", "counter")


def test_prev_decision_within_window_explains_free_slot_idle():
    rows = [
        {"ts": "2026-12-07T20:07:43", "action": "wait", "busy": "", "claimable": 13,
         "pending": 22, "reason": "冷却中，还差 586 秒"},
        _idle("2026-12-07T20:08:43", "0/2", 13),
    ]
    out = aud.attribute_idle(rows, [])[0]
    assert (out["category"], out["gate"], out["source"]) == ("timepoint", "cooldown", "prev_decision")


def test_free_slot_idle_with_no_trace_stays_unlocated():
    rows = [_idle("2026-12-07T16:03:22", "0/8", 8, 21)]
    out = aud.attribute_idle(rows, [])[0]
    assert (out["category"], out["gate"]) == ("unknown", "unlocated")
    assert "没有可归因" in out["evidence"]


# ---------------------------------------------------------------- 汇总与口径差

def test_conflict_side_evidence_only_when_everything_else_fails():
    rows = [_idle("2026-12-07T16:03:22", "0/8", 8, 21)]
    near = [aud.datetime.fromisoformat("2026-12-07T16:03:22").timestamp() - 20]
    out = aud.attribute_idle(rows, [], conflict_times=near)[0]
    assert (out["category"], out["source"]) == ("conflict", "journal_warn")
    far = [x - 3600 for x in near]
    assert aud.attribute_idle(rows, [], conflict_times=far)[0]["category"] == "unknown"


def test_summarize_reports_aggregate_share_and_divergence(tmp_path: Path):
    log = _write(tmp_path / "dispatcher.jsonl", [
        json.dumps(_idle("2026-12-07T18:40:23", "3/8", 9), ensure_ascii=False),
        json.dumps(_idle("2026-12-07T18:41:24", "3/8", 9), ensure_ascii=False),
        json.dumps(_idle("2026-12-07T16:03:22", "0/8", 8, 21), ensure_ascii=False),
    ])
    stdout = _write(tmp_path / "dispatcher_stdout.log", [
        "18:40:23 idle｜可干 0 条（11 条被 defer 挡住）｜候选未派：q-146：defer 未到",
        "18:41:24 idle｜可干 0 条（11 条被 defer 挡住）｜候选未派：q-146：defer 未到",
        "19:00:00 idle｜候选 files 与在跑零重叠，无文件冲突对（未派因独占/租约/其他闸）",
    ])
    rep = aud.summarize(log, stdout)
    assert rep["log"]["idle_rows"] == 3
    assert rep["idle_aggregate_share"] == 1.0
    assert rep["buckets"]["timepoint"]["count"] == 2
    assert rep["buckets"]["unknown"]["count"] == 1
    assert rep["stdout"]["aggregate_other_gate"] == 1
    div = rep["divergence"]
    assert div["pairs"] == 2
    assert div["heartbeat_positive_verdict_zero"] == 2


def test_check_mode_fails_loudly_on_empty_idle_sample(tmp_path: Path):
    log = _write(tmp_path / "dispatcher.jsonl", [
        json.dumps({"ts": "2026-12-07T23:00:00", "action": "launch", "reason": "x",
                    "busy": "", "claimable": 1, "pending": 1}, ensure_ascii=False),
    ])
    md = tmp_path / "out.md"
    assert aud.main(["--log", str(log), "--stdout", str(tmp_path / "none.log"),
                     "--md", str(md), "--check"]) == 1
    assert aud.main(["--log", str(log), "--stdout", str(tmp_path / "none.log"),
                     "--md", str(md), "--no-write"]) == 0


def test_read_jsonl_tolerates_bom_and_bad_lines(tmp_path: Path):
    path = tmp_path / "x.jsonl"
    path.write_text('\ufeff{"a": 1}\nnot-json\n\n{"a": 2}\n', encoding="utf-8")
    rows, bad = aud.read_jsonl(path)
    assert rows == [{"a": 1}, {"a": 2}]
    assert bad == 1
