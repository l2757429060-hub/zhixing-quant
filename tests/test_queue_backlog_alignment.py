"""tests/test_queue_backlog_alignment.py — 队列 refill_key↔backlog 漂移口径（q-546）

钉住的口径：
1. 一致（含标题只差空白的）→ OK，live 不报错；
2. live 标题异源 → MISMATCH（rc=2），源条目 queued 时点出「标了已入队、活不落地」；
3. live files 集合不一致（含顺序无关）→ FILES_DRIFT（rc=2）；
4. 指向不存在的 backlog id → NO_SOURCE（rc=2），建议改键；
5. 历史 done/failed 漂移只统计、不报错（rc=0）；
6. 真实语料复现 q-146↔b-103（写死这条是为了防止它被悄悄修好而没人知道）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import queue_backlog_alignment as T  # noqa: E402


def _write(path: Path, items: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "seq": 0, "items": items, "meta": {}},
                               ensure_ascii=False), encoding="utf-8")
    return path


def _audit(queue_items: list[dict], backlog_items: list[dict]) -> dict:
    return T.audit({"items": queue_items}, {"items": backlog_items})


def _b(bid: str, title: str, files: list[str], status: str = "queued", **kw) -> dict:
    item = {"id": bid, "title": title, "files": files, "status": status, "accept": []}
    item.update(kw)
    return item


def _q(qid: str, bid: str, title: str, files: list[str], status: str = "pending") -> dict:
    return {"id": qid, "refill_key": f"backlog:{bid}", "title": title, "files": files,
            "accept": [], "status": status}


def test_consistent_row_is_ok_even_if_whitespace_and_order_differ():
    result = _audit(
        [_q("q-001", "b-001", "标题  有 空格", ["b.py", "a.py"], status="in_progress")],
        [_b("b-001", "标题有空格", ["a.py", "b.py"])],
    )
    row = result["rows"][0]
    assert row["verdict"] == "OK"
    assert row["scope"] == "live"
    assert result["live_issues"] == []
    assert result["stats"]["live_by_verdict"]["OK"] == 1


def test_live_title_from_other_source_is_mismatch_with_stuck_source_hint():
    result = _audit(
        [_q("q-146", "b-103", "首条 A 级前瞻记录的端到端审计",
            ["scripts/forward_score.py"], status="pending")],
        [_b("b-103", "哨兵写入/恢复补 actor 留痕", ["ops/queue.py"], status="queued", queued_as="q-146")],
    )
    row = result["rows"][0]
    assert row["verdict"] == "TITLE_AND_FILES"
    assert row["scope"] == "live"
    assert len(result["live_issues"]) == 1
    assert "不会落地" in T._source_note(row)
    assert row["suggestion"]


def test_live_files_drift_is_mismatch_but_title_mismatch_alone_too():
    # 只有 files 不同
    r1 = _audit([_q("q-002", "b-002", "同一件事", ["x.py", "y.py"])],
                [_b("b-002", "同一件事", ["x.py"])])
    assert r1["rows"][0]["verdict"] == "FILES_DRIFT"
    assert r1["live_issues"]
    # 只有标题不同
    r2 = _audit([_q("q-003", "b-003", "别的事", ["x.py"])],
                [_b("b-003", "原来那件事", ["x.py"])])
    assert r2["rows"][0]["verdict"] == "TITLE_MISMATCH"
    assert r2["live_issues"]


def test_live_orphan_key_without_backlog_source_is_no_source():
    result = _audit([_q("q-194", "b-153", "手工补的前瞻核对", ["reports/a.md"])], [])
    row = result["rows"][0]
    assert row["verdict"] == "NO_SOURCE"
    assert len(result["live_issues"]) == 1
    assert "清空" in row["suggestion"]


def test_history_drift_is_statistics_only_not_an_error(tmp_path):
    queue = _write(tmp_path / "queue.json", [
        _q("q-103", "b-058", "行业暴露上限", ["a.py", "b.py"], status="done"),
        _q("q-104", "b-059", "完成的活", ["c.py"], status="done"),
    ])
    backlog = _write(tmp_path / "backlog.json", [
        _b("b-058", "行业暴露上限", ["a.py"], status="done"),
        _b("b-059", "完成的活", ["c.py"], status="done"),
    ])
    rc = T.main(["--queue", str(queue), "--backlog", str(backlog)])
    assert rc == 0  # 历史漂移不报错
    result = _audit(json.loads(queue.read_text(encoding="utf-8"))["items"],
                    json.loads(backlog.read_text(encoding="utf-8"))["items"])
    assert result["stats"]["history_by_verdict"]["FILES_DRIFT"] == 1
    assert result["live_issues"] == []


def test_live_mismatch_returns_rc2_and_json_shape(tmp_path, capsys):
    queue = _write(tmp_path / "queue.json", [_q("q-009", "b-009", "另一件事", ["z.py"])])
    backlog = _write(tmp_path / "backlog.json", [_b("b-009", "本来的事", ["z.py"])])
    rc = T.main(["--queue", str(queue), "--backlog", str(backlog), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["live_issues"][0]["queue_id"] == "q-009"
    assert payload["stats"]["live_by_verdict"]["TITLE_MISMATCH"] == 1


def test_unreadable_input_returns_rc3(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert T.main(["--queue", str(bad), "--backlog", str(bad)]) == 3


def test_real_corpus_reproduces_q146_b103():
    """真实语料：q-146 的 refill_key 挂着 b-103，但标题/files 是另一件事。"""
    queue_path = ROOT / "ops" / "queue.json"
    backlog_path = ROOT / "ops" / "backlog.json"
    if not (queue_path.exists() and backlog_path.exists()):
        pytest.skip("仓库语料不在")
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    backlog = json.loads(backlog_path.read_text(encoding="utf-8"))
    result = T.audit(queue, backlog)
    q146 = next((r for r in result["rows"] if r["queue_id"] == "q-146"), None)
    if q146 is None or q146["verdict"] == "OK":
        pytest.skip("q-146↔b-103 漂移已被处置（本用例的前提消失）")
    assert q146["backlog_id"] == "b-103"
    assert q146["verdict"] in {"TITLE_MISMATCH", "TITLE_AND_FILES"}
    b103 = {str(b.get("id")): b for b in backlog["items"]}.get("b-103") or {}
    assert b103.get("queued_as") == "q-146"  # 被标 queued，实际活没落地
