"""ops/journal_coverage.py 单测：claim↔done/fail 配对、缺口判定、重复 claim、让出与别名。"""
from __future__ import annotations

import json
from pathlib import Path

from ops import journal_coverage as jc

DAY = "2026-12-07"


def _ev(action: str, target: str, actor: str = "tick:q-001", ts: str | None = None,
        task: str = ""):
    return {"ts": ts or f"{DAY}T08:00:00", "actor": actor, "task": task,
            "action": action, "target": target, "detail": "", "pid": 1, "host": "h"}


def _queue(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def _journal(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def test_normal_pairing(tmp_path: Path) -> None:
    items = [{"id": "q-001", "status": "done", "title": "t", "closed_at": f"{DAY}T08:10:00"}]
    rows = [_ev("claim", "q-001"), _ev("done", "q-001"),
            _ev("gitlock", "ops/.git_write.lock")]  # 非三类事件不该进统计
    r = jc.audit(rows, queue_items=items, day=DAY)
    assert (r["claims"], r["closed"], r["pairing_rate"]) == (1, 1, 1.0)
    assert r["unclosed_stale"] == [] and r["unclosed_active"] == []
    assert r["actors"] == {"tick:q-001": {"claim": 1, "done": 1, "fail": 0}}


def test_missing_done_is_gap(tmp_path: Path, capsys) -> None:
    items = [{"id": "q-002", "status": "pending", "title": "没做完"}]
    rows = [_ev("claim", "q-002")]
    r = jc.audit(rows, queue_items=items, day=DAY)
    assert r["pairing_rate"] == 0.0
    assert [x["task"] for x in r["unclosed_stale"]] == ["q-002"]
    assert "缺口 q-002" in jc.format_text(r)
    jp, qp, rp = _journal(tmp_path, rows), _queue(tmp_path, items), tmp_path / "rep.md"
    assert jc.main(["--journal", str(jp), "--queue", str(qp), "--report", str(rp),
                    "--date", DAY]) == 1
    assert "q-002" in rp.read_text(encoding="utf-8")


def test_duplicate_claim_keeps_one_open(tmp_path: Path) -> None:
    items = [{"id": "q-003", "status": "done", "closed_at": f"{DAY}T08:10:00", "title": "t"}]
    rows = [_ev("claim", "q-003", actor="tick:a"),
            _ev("claim", "q-003", actor="tick:b", ts=f"{DAY}T08:05:00"),
            _ev("done", "q-003", actor="tick:b", ts=f"{DAY}T08:09:00")]
    r = jc.audit(rows, queue_items=items, day=DAY)
    assert len(r["duplicate_claims"]) == 1
    assert r["duplicate_claims"][0]["first"] == "tick:a"
    assert r["pairing_rate"] == 0.5  # 2 次 claim、1 次收口


def test_fail_closes_claim(tmp_path: Path) -> None:
    items = [{"id": "q-004", "status": "failed", "closed_at": f"{DAY}T08:10:00", "title": "t"}]
    rows = [_ev("claim", "q-004"), _ev("fail", "q-004")]
    r = jc.audit(rows, queue_items=items, day=DAY)
    assert r["closed"] == 1 and r["pairing_rate"] == 1.0
    assert r["orphan_closes"] == []
    assert r["actors"]["tick:q-001"]["fail"] == 1


def test_failed_alias_closes_like_fail(tmp_path: Path) -> None:
    rows = [_ev("claim", "q-005"), _ev("failed", "q-005")]
    r = jc.audit(rows, queue_items=[{"id": "q-005", "status": "failed"}], day=DAY)
    assert r["closed"] == 1 and r["pairing_rate"] == 1.0
    assert r["actors"]["tick:q-001"]["fail"] == 1


def test_defer_is_released_not_gap(tmp_path: Path) -> None:
    rows = [_ev("claim", "q-006"), _ev("defer", "q-006"), _ev("undefer", "q-006")]
    r = jc.audit(rows, queue_items=[{"id": "q-006", "status": "pending"}], day=DAY)
    assert r["released"] == 1
    assert r["unclosed_stale"] == [] and r["unclosed_active"] == []
    assert jc.main(["--journal", str(_journal(tmp_path, rows)),
                    "--queue", str(_queue(tmp_path, [{"id": "q-006", "status": "pending"}])),
                    "--date", DAY, "--no-report"]) == 0


def test_in_progress_claim_is_active_not_gap(tmp_path: Path) -> None:
    items = [{"id": "q-007", "status": "in_progress", "title": "在跑"}]
    r = jc.audit([_ev("claim", "q-007")], queue_items=items, day=DAY)
    assert [x["task"] for x in r["unclosed_active"]] == ["q-007"]
    assert r["unclosed_stale"] == []
    assert jc.main(["--journal", str(_journal(tmp_path, [_ev("claim", "q-007")])),
                    "--queue", str(_queue(tmp_path, items)),
                    "--date", DAY, "--no-report"]) == 0


def test_orphan_close_without_claim(tmp_path: Path) -> None:
    rows = [_ev("done", "q-008", actor="manual")]
    r = jc.audit(rows, queue_items=[], day=DAY)
    assert [x["task"] for x in r["orphan_closes"]] == ["q-008"]


def test_cross_midnight_claim_is_not_orphan() -> None:
    """12-06 认领、12-07 收口：只按当天配对会误报「done 无 claim」。"""
    rows = [_ev("claim", "q-009", ts="2026-12-06T23:50:00"),
            _ev("done", "q-009", ts=f"{DAY}T00:05:00")]
    r = jc.audit(rows, queue_items=[], day=DAY)
    assert r["orphan_closes"] == []          # 历史里有 claim
    assert r["claims"] == 0                  # 当天没有 claim 事件
    assert r["pairing_rate"] is None


def test_task_target_mismatch_is_recorded() -> None:
    rows = [_ev("done", "q-335", actor="tick:q-316", task="q-316")]
    r = jc.audit(rows, queue_items=[], day=DAY)
    assert r["task_target_mismatch"][0]["lane"] == "q-316"
    assert r["task_target_mismatch"][0]["target"] == "q-335"


def test_bad_line_counted_and_exit_2_without_journal(tmp_path: Path) -> None:
    path = _journal(tmp_path, [_ev("claim", "q-010")])
    with path.open("a", encoding="utf-8") as fh:
        fh.write("t\": \"DESKTOP-XXXXXXX\"}\n")   # 并发追加劈成两半的尾巴
    events, bad = jc._read_jsonl(path)
    assert bad == 1 and len(events) == 1
    assert jc.main(["--journal", str(tmp_path / "missing.jsonl"), "--no-report"]) == 2


def test_report_render_has_sections() -> None:
    r = jc.audit([_ev("claim", "q-011"), _ev("done", "q-011"),
                  _ev("done", "q-012", actor="manual")], queue_items=[], day=DAY)
    text = jc.render_report(r)
    for section in ("每 actor 计数", "缺口", "队列已关但 journal 无收口", "done/fail 无 claim"):
        assert section in text
    assert "q-012" in text
