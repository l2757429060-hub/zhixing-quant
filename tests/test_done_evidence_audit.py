"""ops/done_evidence_audit.py 单测：证据分类、分档、journal 反查、hash 核验与 CLI 退出码。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ops import done_evidence_audit as dea

DAY = "2026-12-07"


def _item(qid: str, note: str, status: str = "done", closed: str | None = None,
          title: str = "t") -> dict:
    return {"id": qid, "title": title, "status": status, "note": note,
            "closed_at": closed or f"{DAY}T10:00:00"}


def _queue(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def _journal(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


# ---------- 分类 ----------

def test_strong_needs_commit_and_test_count() -> None:
    c = dea.classify("comment_only：新增 scripts/x.py，27 passed，提交 8f95650 已推")
    assert c["grade"] == "strong"
    assert "8f95650" in c["commit"]
    assert any("27" in t for t in c["test"])


def test_commit_alone_is_medium() -> None:
    c = dea.classify("新增 reports/a.md；提交 15b90cd")
    assert c["grade"] == "medium"
    assert c["commit"] == ["15b90cd"]


def test_rc_or_exit_alone_is_medium() -> None:
    assert dea.classify("真机跑完，rc=0")["grade"] == "medium"
    assert dea.classify("脚本 exit=0")["grade"] == "medium"
    assert dea.classify("跑 1901 collected 全绿")["grade"] == "medium"


def test_pure_conclusion_is_weak() -> None:
    for note in ("自检通过：add 已自动落 journal，本条关闭",
                 "快照事实与历史隔离，as_of 披露日对齐；pit.py+分批回填脚本"):
        assert dea.classify(note)["grade"] == "weak", note


def test_date_and_date_like_token_not_commit() -> None:
    c = dea.classify("2026-12-07 完成，测 1901 collected")
    assert c["commit"] == []
    # 纯 8 位日期/编号不能被当成 hash
    assert dea.classify("20261205 那天的数据")["commit"] == []
    # 纯字母也不是 hash
    assert dea.classify("deadbeef 风格")["commit"] == []


def test_artifact_plus_number_is_medium() -> None:
    c = dea.classify("体积统计：data/ 21151MB/12209 文件，全部被忽略")
    assert c["grade"] == "medium"
    assert "data/" in c["artifact"][0]


def test_empty_note_bucket() -> None:
    assert dea.classify("   ")["grade"] == "empty"
    assert dea.classify(None)["grade"] == "empty"


# ---------- 聚合 ----------

def test_audit_grades_and_weak_items() -> None:
    items = [
        _item("q-1", "提交 8f95650，27 passed"),
        _item("q-2", "提交 15b90cd"),
        _item("q-3", "已修复"),
        _item("q-4", ""),
        _item("q-5", "没做的", status="pending"),
    ]
    r = dea.audit(items, [])
    assert r["total_done"] == 4
    assert r["grades"] == {"strong": 1, "medium": 1, "weak": 1, "empty": 1}
    assert r["weak_share"] == pytest.approx(0.5)
    assert [w["id"] for w in r["weak_items"]] == ["q-3", "q-4"]


def test_weak_note_recoverable_from_journal_detail() -> None:
    items = [_item("q-9", "已修复")]
    rows = [{"ts": f"{DAY}T09:00:00", "actor": "tick:q-9", "task": "q-9",
             "action": "done", "target": "q-9", "detail": "提交 8f95650，27 passed"}]
    r = dea.audit(items, rows)
    assert [x["id"] for x in r["weak_items"]] == ["q-9"]
    assert [x["id"] for x in r["weak_recoverable_in_journal"]] == ["q-9"]
    assert r["weak_recoverable_in_journal"][0]["journal_grade"] == "strong"


def test_since_filter() -> None:
    items = [_item("q-1", "已修复", closed=f"{DAY}T01:00:00"),
             _item("q-2", "提交 8f95650，27 passed", closed=f"{DAY}T12:00:00")]
    assert dea.audit(items, [], since=f"{DAY}T06:00:00")["total_done"] == 1


# ---------- hash 核验 ----------

def test_verify_commits_parses_batch_output(monkeypatch) -> None:
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0,
                                           stdout="aaaaaaa commit 12\n"
                                                  "bbbbbbb missing\n"
                                                  "ccccccc tree 100\n")
    monkeypatch.setattr(dea.subprocess, "run", fake_run)
    vr = dea.verify_commits(["aaaaaaa", "bbbbbbb", "ccccccc"])
    assert vr == {"resolved": ["aaaaaaa"], "missing": ["bbbbbbb"],
                  "not_commit": ["ccccccc"]}


def test_verify_commits_real_repo() -> None:
    """真仓里 HEAD 的短 hash 必须解析成 commit；假 hash 必须 missing。"""
    head = dea.subprocess.run(["git", "-C", str(dea.REPO_ROOT), "rev-parse", "--short=8", "HEAD"],
                              capture_output=True, text=True)
    if head.returncode != 0:
        pytest.skip("不在 git 仓库里")
    vr = dea.verify_commits([head.stdout.strip(), "0abc1234"])
    assert head.stdout.strip() in vr["resolved"]
    assert "0abc1234" in vr["missing"]


# ---------- CLI ----------

def test_main_json_and_gate(tmp_path: Path, capsys) -> None:
    data = {"items": [_item("q-1", "已修复"), _item("q-2", "提交 8f95650，27 passed")]}
    qp = _queue(tmp_path, data["items"])
    jp = _journal(tmp_path, [])
    argv = ["--queue", str(qp), "--journal", str(jp), "--no-report", "--json",
            "--gate", "0.1"]
    assert dea.main(argv) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["total_done"] == 2 and out["weak_share"] == pytest.approx(0.5)
    # gate 足够宽 -> rc=0
    assert dea.main(["--queue", str(qp), "--journal", str(jp), "--no-report",
                     "--json", "--gate", "0.9"]) == 0


def test_main_missing_queue_is_2(tmp_path: Path, capsys) -> None:
    assert dea.main(["--queue", str(tmp_path / "nope.json"), "--no-report"]) == 2


def test_main_writes_report(tmp_path: Path) -> None:
    qp = _queue(tmp_path, [_item("q-3", "已修复")])
    rp = tmp_path / "rep.md"
    assert dea.main(["--queue", str(qp), "--journal", str(_journal(tmp_path, [])),
                     "--report", str(rp)]) == 0
    text = rp.read_text(encoding="utf-8")
    assert "只有结论" in text and "q-3" in text


def test_journal_bad_lines_counted(tmp_path: Path, capsys) -> None:
    qp = _queue(tmp_path, [_item("q-1", "提交 8f95650，27 passed")])
    jp = tmp_path / "journal.jsonl"
    jp.write_text('{"ok": 1}\n{broken\n', encoding="utf-8")
    assert dea.main(["--queue", str(qp), "--journal", str(jp), "--no-report",
                     "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["journal_bad_lines"] == 1
