"""tests/test_journal_actor_norm.py — q-857 留痕 actor 归单单测

验收：
1. stats 把同一任务的 `tick:q-XXX` 与 `q-XXX` 合成一行（明细保留原始两种写法）；
2. query --by q-XXX / --by tick:q-XXX 都命中原样的两种写法；
3. 纯 `tick:`、裸号、无关 actor 不误并（不同任务仍分开）；
4. 只读：统计/查询不改 journal 一个字。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "journal_under_test", ROOT / "ops" / "journal.py")
journal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(journal)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    return path


def _row(ts: str, actor: str, action: str = "claim", detail: str = "d") -> dict:
    return {"ts": ts, "actor": actor, "task": "", "action": action,
            "target": "q-1", "detail": detail, "pid": 1, "host": "H"}


def test_canonical_actor_only_tick_prefix():
    assert journal.canonical_actor("tick:q-842") == "q-842"
    assert journal.canonical_actor(" q-842 ") == "q-842"
    assert journal.canonical_actor("tick:") == "tick:"          # 空尾巴原样
    assert journal.canonical_actor("manual") == "manual"        # 无关 actor 不动
    assert journal.canonical_actor("dispatcher:6812") == "dispatcher:6812"
    assert journal.canonical_actor("tick:not-a-task") == "tick:not-a-task"


def test_stats_merges_tick_and_bare(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-08T01:00:00", "tick:q-842"),
        _row("2026-12-08T02:00:00", "tick:q-842", action="done"),
        _row("2026-12-08T03:00:00", "q-842", action="done"),
        _row("2026-12-08T04:00:00", "tick:q-998"),
    ])
    assert journal.main(["--path", str(p), "stats", "--date", "2026-12-08"]) == 0
    out = capsys.readouterr().out
    merged = [ln for ln in out.splitlines() if ln.strip().startswith("q-842")]
    assert len(merged) == 1, out
    assert "3 条" in merged[0]
    assert "tick:q-842×2" in merged[0] and "q-842×1" in merged[0]
    # 另一条路不因归并被并进来（只有一种写法时保持原样显示）
    other = [ln for ln in out.splitlines() if ln.strip().startswith("tick:q-998")]
    assert len(other) == 1 and "1 条" in other[0] and "原始写法" not in other[0]


def test_stats_single_actor_text_unchanged(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-08T01:00:00", "manual", action="claim"),
        _row("2026-12-08T02:00:00", "manual", action="push"),
    ])
    assert journal.main(["--path", str(p), "stats", "--date", "2026-12-08"]) == 0
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if ln.strip().startswith("manual")][0]
    assert "2 条" in line and "claim×1、push×1" in line
    assert "原始写法" not in line  # 只有一种写法时不加噪


def test_pure_tick_not_merged_with_bare(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-08T01:00:00", "tick:"),
        _row("2026-12-08T02:00:00", "q-1"),
    ])
    assert journal.main(["--path", str(p), "stats", "--date", "2026-12-08"]) == 0
    out = capsys.readouterr().out
    names = [ln.strip().split()[0] for ln in out.splitlines() if "条｜" in ln]
    assert "tick:" in names and "q-1" in names


def test_query_by_bare_hits_both(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-08T01:00:00", "tick:q-1", action="claim", detail="A"),
        _row("2026-12-08T02:00:00", "q-1", action="done", detail="B"),
        _row("2026-12-08T03:00:00", "tick:q-2", action="claim", detail="C"),
        _row("2026-12-08T04:00:00", "manual", action="claim", detail="D"),
    ])
    assert journal.main(["--path", str(p), "query", "--by", "q-1"]) == 0
    out = capsys.readouterr().out
    assert "2 条匹配" in out and "detail" not in out
    assert "A" in out and "B" in out and "C" not in out and "D" not in out


def test_query_by_tick_hits_both(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-08T01:00:00", "tick:q-1", detail="A"),
        _row("2026-12-08T02:00:00", "q-1", detail="B"),
    ])
    assert journal.main(["--path", str(p), "query", "--by", "tick:q-1"]) == 0
    out = capsys.readouterr().out
    assert "2 条匹配" in out and "A" in out and "B" in out


def test_query_action_and_date_filter(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-07T01:00:00", "q-1", action="claim", detail="old"),
        _row("2026-12-08T01:00:00", "q-1", action="done", detail="new-done"),
        _row("2026-12-08T02:00:00", "q-1", action="claim", detail="new-claim"),
    ])
    assert journal.main(["--path", str(p), "query", "--by", "q-1",
                         "--date", "2026-12-08", "--action", "claim"]) == 0
    out = capsys.readouterr().out
    assert "1 条匹配" in out and "new-claim" in out
    assert "old" not in out and "new-done" not in out


def test_query_no_match_is_rc0(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [_row("2026-12-08T01:00:00", "q-1")])
    assert journal.main(["--path", str(p), "query", "--by", "q-9"]) == 0
    assert "没有匹配的记录" in capsys.readouterr().out


def test_stats_and_query_readonly(tmp_path, capsys):
    p = _write(tmp_path / "j.jsonl", [
        _row("2026-12-08T01:00:00", "tick:q-1", action="claim"),
        _row("2026-12-08T02:00:00", "q-1", action="done"),
    ])
    before = p.read_bytes()
    mtime = p.stat().st_mtime_ns
    assert journal.main(["--path", str(p), "stats", "--date", "2026-12-08"]) == 0
    assert journal.main(["--path", str(p), "query", "--by", "q-1"]) == 0
    capsys.readouterr()
    assert p.read_bytes() == before
    assert p.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("bad", ["tick:tick:q-1", "tick:q-1 extra", "TICK:q-1"])
def test_weird_shapes_not_normalized(bad):
    assert journal.canonical_actor(bad) == bad
