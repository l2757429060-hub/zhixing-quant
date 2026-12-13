"""scripts/undeclared_files_audit.py 的单测（q-645 空声明挡人审计，只读）。

守四件事：
1. 拦截方从 journal detail 的**第一处** `file_conflict BUSY q-xxx` 取，不被后面抄写的
   `｜NOT_CLAIMABLE:` 尾巴带偏（首版按空格切就切出了 `q-483｜NOT_CLAIMABLE...`）；
2. 同一拦截方多次拒领按任务号聚合成一条，路数与时间窗都算对；
3. `--since` 只留窗口内记录；
4. 坏行（表头/半行 json）跳过，不让整份审计失败。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import undeclared_files_audit as audit_mod  # noqa: E402


def _journal(tmp_path: Path, rows: list[dict], bad_lines: list[str] | None = None) -> Path:
    p = tmp_path / "journal.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in rows] + list(bad_lines or [])
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _queue(tmp_path: Path, items: list[dict]) -> Path:
    p = tmp_path / "queue.json"
    p.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return p


def test_blocker_parsed_from_first_busy_and_grouped(tmp_path):
    detail = ("EVT=claim_fail by=tick:q-638 id=q-638 rc=6 reason=file_conflict BUSY q-483"
              "｜NOT_CLAIMABLE:file_conflict BUSY q-483 降频的相位平均")
    j = _journal(tmp_path, [
        {"ts": "2026-12-07T17:10:06", "actor": "tick:q-638", "target": "q-638", "detail": detail},
        {"ts": "2026-12-07T17:10:43", "actor": "tick:q-641", "target": "q-641", "detail": detail},
    ])
    q = _queue(tmp_path, [{"id": "q-483", "status": "done", "files": []}])
    res = audit_mod.audit(q, j)
    assert res["conflict_refusals"] == 2
    b = res["blockers"]["q-483"]
    assert b["count"] == 2
    assert b["actors"] == ["tick:q-638", "tick:q-641"]
    assert (b["first"], b["last"]) == ("2026-12-07T17:10:06", "2026-12-07T17:10:43")
    assert b["files_now"] == []


def test_since_filters_and_bad_lines_skipped(tmp_path):
    detail = "reason=file_conflict BUSY q-483｜NOT_CLAIMABLE:file_conflict BUSY q-483 x"
    j = _journal(
        tmp_path,
        [{"ts": "2026-12-07T16:00:00", "actor": "tick:old", "target": "q-1", "detail": detail},
         {"ts": "2026-12-07T17:00:00", "actor": "tick:new", "target": "q-2", "detail": detail}],
        bad_lines=["not-a-json", '{"ts": "2026-12-07T17'],
    )
    q = _queue(tmp_path, [])
    res = audit_mod.audit(q, j, since="2026-12-07T16:30")
    assert res["conflict_refusals"] == 1
    assert res["blockers"]["q-483"]["actors"] == ["tick:new"]


def test_running_empty_files_surfaced(tmp_path):
    q = _queue(tmp_path, [
        {"id": "q-483", "status": "in_progress", "files": []},
        {"id": "q-638", "status": "in_progress", "files": ["scripts/x.py"]},
    ])
    res = audit_mod.audit(q, _journal(tmp_path, []))
    assert res["running"] == 2
    assert res["running_empty_files"] == ["q-483"]
    assert res["conflict_refusals"] == 0


def test_render_marks_empty_blocker(tmp_path):
    q = _queue(tmp_path, [{"id": "q-483", "status": "done", "files": []}])
    j = _journal(tmp_path, [{"ts": "2026-12-07T17:10:00", "actor": "tick:q-638",
                             "target": "q-638",
                             "detail": "reason=file_conflict BUSY q-483｜x"}])
    text = audit_mod.render(audit_mod.audit(q, j))
    assert "BUSY q-483" in text and "空（未声明）" in text
