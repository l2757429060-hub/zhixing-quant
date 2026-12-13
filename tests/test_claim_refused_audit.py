"""tests/test_claim_refused_audit.py — claim_refused 白干归因审计（scripts/claim_refused_audit.py）。

钉住：两种 journal 行格式解析；12-07 q-580(pid 7504) 三路 / q-581(pid 37272) 两路复盘；
退出码阶梯 0/1/2；actor 拒绝率归并 tick: 前缀且分母含认领成功；坏行、窗口分钟、md/CLI。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import claim_refused_audit as audit

DATE = "2026-12-07"


def _evt(ts: str, caller: str, target: str, rc: int, reason: str, pid: int = 0) -> dict:
    detail = (
        f"EVT=claim_fail by={caller} id={target} rc={rc} at={ts} reason={reason}"
        + (f" pid={pid}" if pid else "")
        + f"｜caller={caller}"
    )
    return {"ts": ts, "actor": f"tick:{caller}" if caller.startswith("q-") else caller,
            "target": target, "action": "claim_refused", "detail": detail, "pid": pid or None}


def _legacy(ts: str, caller: str, target: str, detail: str) -> dict:
    return {"ts": ts, "actor": f"tick:{caller}", "target": target,
            "action": "claim_refused", "detail": detail, "pid": None}


def _claim(ts: str, actor: str, target: str) -> dict:
    return {"ts": ts, "actor": f"tick:{actor}", "target": target, "action": "claim",
            "detail": "CLAIMED"}


def _write(tmp: Path, rows: list[dict], queue_items: list[dict] | None = None,
           bad_lines: int = 0) -> tuple[Path, Path]:
    journal = tmp / "journal.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    lines += ["{broken json"] * bad_lines
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
    queue = tmp / "queue.json"
    queue.write_text(json.dumps({"items": queue_items or []}, ensure_ascii=False), encoding="utf-8")
    return journal, queue


def test_parse_v2_evt_marks_taken_by():
    row = _evt(f"{DATE}T15:15:04", "q-574", "q-580", 5, "reserved_by_other pid=7504", pid=7504)
    rec = audit.parse_refusal(row)
    assert rec["target"] == "q-580"
    assert rec["rc"] == 5
    assert rec["category"] == "TAKEN_BY"
    assert rec["pid"] == 7504
    assert rec["structured"] is True


def test_parse_legacy_slotfull_without_rc():
    row = _legacy(f"{DATE}T12:41:25", "q-469", "q-475", "并发已满 8/8｜caller=tick:q-469")
    rec = audit.parse_refusal(row)
    assert rec["rc"] == 7
    assert rec["category"] == "SLOTFULL"
    assert rec["structured"] is False
    assert rec["caller"] == "tick:q-469"


def test_replay_12_07_q580_three_routes_q581_two_routes(tmp_path):
    rows = [
        # q-580：q-574 / q-573 / q-571 三路被 RESERVED_BY pid=7504 拦下，本路自己还吃过一次文件冲突
        _evt(f"{DATE}T15:14:53", "q-580", "q-580", 6, "file_conflict BUSY q-570", pid=46292),
        _evt(f"{DATE}T15:15:04", "q-574", "q-580", 5, "reserved_by_other pid=7504", pid=14596),
        _evt(f"{DATE}T15:15:08", "q-573", "q-580", 5, "reserved_by_other pid=7504", pid=10348),
        _evt(f"{DATE}T15:15:27", "q-571", "q-580", 5, "reserved_by_other pid=7504", pid=27940),
        # q-581：q-573 / q-570 两路被 RESERVED_BY pid=37272 拦下
        _evt(f"{DATE}T15:15:51", "q-573", "q-581", 5, "reserved_by_other pid=37272", pid=20956),
        _evt(f"{DATE}T15:17:29", "q-570", "q-581", 5, "reserved_by_other pid=37272", pid=29524),
        _claim(f"{DATE}T15:19:59", "q-580", "q-580"),
        _claim(f"{DATE}T15:19:01", "q-581", "q-581"),
    ]
    journal, queue = _write(tmp_path, rows, [
        {"id": "q-580", "status": "done", "closed_at": f"{DATE}T15:20:03"},
        {"id": "q-581", "status": "done", "closed_at": f"{DATE}T15:20:02"},
    ])
    loaded, bad = audit.read_jsonl(journal)
    report = audit.build_report(loaded, audit.load_queue_items(queue), DATE, bad_lines=bad)

    assert report["refusals"] == 6
    assert [w["target"] for w in report["wasted"]][:2] == ["q-580", "q-581"]
    top, second = report["wasted"][0], report["wasted"][1]
    assert top["routes"] == 3 and set(top["actors"]) == {"q-574", "q-573", "q-571"}
    assert second["routes"] == 2 and set(second["actors"]) == {"q-573", "q-570"}
    # 窗口：首次被拒到 done，q-580 15:14:53→15:20:03 ≈ 5.2 分钟
    assert top["minutes"] == pytest.approx(5.2, abs=0.2)
    assert report["max_routes"] == 3
    assert report["exit_code"] == 2


def test_exit_code_ladder(tmp_path):
    # 无白干：每个 target 只有一路被拒
    rows = [
        _evt(f"{DATE}T10:00:00", "q-1", "q-9", 7, "并发已满 8/8"),
        _evt(f"{DATE}T10:01:00", "q-2", "q-8", 7, "并发已满 8/8"),
    ]
    loaded, bad = audit.read_jsonl(_write(tmp_path, rows)[0])
    assert audit.build_report(loaded, [], DATE, bad_lines=bad)["exit_code"] == 0

    # 有白干但 2 路
    rows.append(_evt(f"{DATE}T10:02:00", "q-3", "q-9", 7, "并发已满 8/8"))
    journal, _ = _write(tmp_path, rows)
    loaded, bad = audit.read_jsonl(journal)
    assert audit.build_report(loaded, [], DATE, bad_lines=bad)["exit_code"] == 1

    # 同任务 3 路
    rows.append(_evt(f"{DATE}T10:03:00", "q-4", "q-9", 7, "并发已满 8/8"))
    journal, _ = _write(tmp_path, rows)
    loaded, bad = audit.read_jsonl(journal)
    assert audit.build_report(loaded, [], DATE, bad_lines=bad)["exit_code"] == 2


def test_actor_refusal_rate_normalizes_tick_prefix(tmp_path):
    rows = [
        _evt(f"{DATE}T12:41:25", "q-469", "q-475", 7, "并发已满 8/8"),
        _legacy(f"{DATE}T12:43:55", "q-475", "q-475", "并发已满 8/8｜caller=tick:q-475"),
        _claim(f"{DATE}T12:50:00", "q-475", "q-475"),
        _claim(f"{DATE}T13:00:00", "q-469", "q-469"),
        _claim(f"{DATE}T13:10:00", "q-469", "q-470"),
    ]
    journal, _ = _write(tmp_path, rows)
    loaded, bad = audit.read_jsonl(journal)
    report = audit.build_report(loaded, [], DATE, bad_lines=bad)
    stats = {a["actor"]: a for a in report["actor_stats"]}
    assert stats["q-475"]["refused"] == 1 and stats["q-475"]["won"] == 1
    assert stats["q-475"]["refusal_rate"] == pytest.approx(0.5)
    assert stats["q-469"]["refused"] == 1 and stats["q-469"]["won"] == 2
    assert stats["q-469"]["refusal_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert report["total_claims"] == 3


def test_bad_lines_and_unclosed_window(tmp_path):
    rows = [
        _evt(f"{DATE}T15:15:04", "q-574", "q-580", 5, "reserved_by_other pid=7504", pid=7504),
        _evt(f"{DATE}T15:15:08", "q-573", "q-580", 5, "reserved_by_other pid=7504", pid=10348),
    ]
    journal, queue = _write(tmp_path, rows, [{"id": "q-580", "status": "in_progress"}], bad_lines=1)
    loaded, bad = audit.read_jsonl(journal)
    assert bad == 1
    report = audit.build_report(loaded, audit.load_queue_items(queue), DATE, bad_lines=bad)
    assert report["bad_lines"] == 1
    assert report["wasted"][0]["minutes"] is None
    assert report["unclosed_waste"] == ["q-580"]
    assert report["waste_minutes"] == 0


def test_md_render_contains_top_task_and_suggestions(tmp_path):
    rows = [
        _evt(f"{DATE}T15:15:04", "q-574", "q-580", 5, "reserved_by_other pid=7504", pid=7504),
        _evt(f"{DATE}T15:15:08", "q-573", "q-580", 5, "reserved_by_other pid=7504", pid=10348),
        _evt(f"{DATE}T15:15:27", "q-571", "q-580", 5, "reserved_by_other pid=7504", pid=27940),
    ]
    journal, _ = _write(tmp_path, rows, [{"id": "q-580", "status": "done",
                                          "closed_at": f"{DATE}T15:20:03"}])
    loaded, bad = audit.read_jsonl(journal)
    report = audit.build_report(loaded, [{"id": "q-580", "status": "done",
                                          "closed_at": f"{DATE}T15:20:03"}], DATE, bad_lines=bad)
    md = audit.render_md(report)
    assert "q-580" in md
    assert "改进建议（只提不改代码）" in md
    assert "TAKEN_BY" in md
    assert "退出码 2" in md
    suggestions = audit.suggestions(report)
    assert suggestions
    assert any("白干最重" in s for s in suggestions)


def test_slotfull_only_is_not_counted_as_contention(tmp_path):
    """只有 rc=7 的他路是容量闸，不是互抢：仍算白干，但不进「真抢」。"""
    rows = [
        _evt(f"{DATE}T15:20:30", "q-581", "q-588", 7, "并发已满 8/8"),
        _evt(f"{DATE}T15:20:32", "q-574", "q-588", 7, "并发已满 8/8"),
        _evt(f"{DATE}T15:20:33", "q-576", "q-588", 7, "并发已满 8/8"),
        _evt(f"{DATE}T15:15:04", "q-574", "q-580", 5, "reserved_by_other pid=7504", pid=7504),
        _evt(f"{DATE}T15:15:08", "q-573", "q-580", 5, "reserved_by_other pid=7504", pid=10348),
    ]
    journal, _ = _write(tmp_path, rows)
    loaded, bad = audit.read_jsonl(journal)
    report = audit.build_report(loaded, [], DATE, bad_lines=bad)
    by_target = {w["target"]: w for w in report["wasted"]}
    assert by_target["q-588"]["routes"] == 3
    assert by_target["q-588"]["contend_routes"] == 0
    assert by_target["q-588"]["only_slotfull"] is True
    assert by_target["q-580"]["contend_routes"] == 2
    assert report["contended_targets"] == 1
    assert report["max_routes"] == 3 and report["max_contend_routes"] == 2
    assert report["exit_code"] == 2  # 阶梯按「他路碰同一任务」计，槽满三路仍然算三路白干


def test_smoke_selftest_events_are_excluded(tmp_path):
    """smoke/自测事件不是真实白干：剔出去，但要在报告里留数。"""
    rows = [
        _legacy(f"{DATE}T10:00:00", "smoke", "q-selftest2", "并发已满 8/8｜caller=smoke"),
        _evt(f"{DATE}T10:01:00", "q-9", "q-8", 7, "并发已满 8/8"),
    ]
    journal, _ = _write(tmp_path, rows)
    loaded, bad = audit.read_jsonl(journal)
    report = audit.build_report(loaded, [], DATE, bad_lines=bad)
    assert report["noise"] == 1
    assert report["refusals"] == 1
    assert "q-selftest2" not in {w["target"] for w in report["wasted"]}


def test_cli_writes_md_and_returns_exit_code(tmp_path):
    rows = [
        _evt(f"{DATE}T15:15:04", "q-574", "q-580", 5, "reserved_by_other pid=7504", pid=7504),
        _evt(f"{DATE}T15:15:08", "q-573", "q-580", 5, "reserved_by_other pid=7504", pid=10348),
        _evt(f"{DATE}T15:15:27", "q-571", "q-580", 5, "reserved_by_other pid=7504", pid=27940),
    ]
    journal, queue = _write(tmp_path, rows, [{"id": "q-580", "status": "done",
                                              "closed_at": f"{DATE}T15:20:03"}])
    out = tmp_path / "report.md"
    rc = audit.main([
        "--journal", str(journal), "--queue", str(queue),
        "--date", DATE, "--write-md", str(out), "--format", "text",
    ])
    assert rc == 2
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "claim_refused 白干归因" in text


def test_cli_no_data_returns_4(tmp_path):
    journal, queue = _write(tmp_path, [_claim(f"{DATE}T10:00:00", "q-1", "q-1")])
    rc = audit.main(["--journal", str(journal), "--queue", str(queue), "--date", DATE])
    assert rc == 4
