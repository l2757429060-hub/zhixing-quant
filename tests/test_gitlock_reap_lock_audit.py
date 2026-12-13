"""tests/test_gitlock_reap_lock_audit.py — q-600 reap→lock 收锁巡检单测。

覆盖：空 journal（可读但无收锁记录 → rc=1）、混合 reclaim 类别只认 trigger=reap、
坏行跳过、journal 读不出（rc=2）、nearest-rank p90 与中位数、三代细节文案的
trigger/持锁秒解析、按日分档、CLI --json 结构。
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.gitlock_reap_lock_audit import (
    audit_journal,
    held_seconds_of,
    main,
    parse_row,
    percentile,
    reclaim_trigger,
)


def write_journal(path: Path, rows: list[dict | str], raw_tail: str | None = None) -> Path:
    lines = [row if isinstance(row, str) else json.dumps(row, ensure_ascii=False) for row in rows]
    text = "\n".join(lines)
    if raw_tail is not None:
        text = (text + "\n" if text else "") + raw_tail
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")
    return path


def reap(ts: str, task: str, rc: str = "0") -> dict:
    return {"ts": ts, "action": "reap",
            "detail": f"槽位回收 task={task} pid=1234 rc={rc}（cmd 包装与后代均无存活，二次确认 2s）"}


def reclaim(ts: str, task: str, *, trigger: str = "reap", held: str | None = None,
            legacy: bool = False) -> dict:
    if legacy:
        detail = f"强制回收超时写锁（pid 999 持锁 {held or '0'}s，阈值 600s，{trigger}）"
    elif trigger == "reap":
        detail = (f"reap 判死顺手回收写锁（pid 999，task={task}，trigger=reap，匹配=owner，"
                  f"持有者已退出，已持有 {held or '0'}s；免等 600s 强制回收线）")
    else:
        detail = (f"强制回收写锁（pid 999，pid 999 不在进程表（持有者已退出），"
                  f"触发场景 {trigger}）")
    return {"ts": ts, "action": "gitlock_reclaim", "detail": detail}


def test_empty_journal_is_readable_but_no_hits(tmp_path):
    journal = write_journal(tmp_path / "journal.jsonl", [])
    assert main(["--journal", str(journal), "--json"]) == 1
    audit = audit_journal(journal)
    stats = audit.stats()
    assert stats["lines"] == 0
    assert stats["reap_events"] == 0
    assert stats["reap_reclaims"] == 0
    assert stats["hit_rate"] is None


def test_mixed_reclaim_categories_only_reap_counts(tmp_path):
    rows = [
        reap("2026-12-07T10:00:00", "q-1", rc="1"),
        reap("2026-12-07T10:05:00", "q-2", rc="0"),
        reclaim("2026-12-07T10:00:01", "q-1", trigger="reap", held="42"),
        reclaim("2026-12-07T10:01:00", "q-2", trigger="reap", held="601"),
        reclaim("2026-12-07T10:02:00", "q-3", trigger="acquire", held="120"),
        reclaim("2026-12-07T10:03:00", "q-4", trigger="test", held="5"),
        reclaim("2026-12-07T10:04:00", "q-5", trigger="manual"),
    ]
    journal = write_journal(tmp_path / "journal.jsonl", rows)
    audit = audit_journal(journal)
    stats = audit.stats()
    assert stats["reap_events"] == 2
    assert stats["reap_killed"] == 1
    assert stats["reap_reclaims"] == 2
    assert stats["hit_rate"] == 1.0
    assert stats["trigger_mix"] == {"acquire": 1, "manual": 1, "reap": 2, "test": 1}
    assert stats["held_seconds"] == {"n": 2, "min": 42.0, "median": 321.5,
                                     "p90": 601.0, "max": 601.0, "over_stale": 1}
    assert main(["--journal", str(journal)]) == 0


def test_bad_lines_are_skipped(tmp_path):
    journal = write_journal(
        tmp_path / "journal.jsonl",
        [reap("2026-12-07T10:00:00", "q-1"),
         reclaim("2026-12-07T10:00:01", "q-1", held="10")],
        raw_tail="{not json}\n[1, 2, 3]\n" + json.dumps({"action": "reap", "detail": "缺 ts"}),
    )
    audit = audit_journal(journal)
    assert audit.skipped == 3
    assert audit.stats()["reap_reclaims"] == 1
    assert main(["--journal", str(journal), "--json"]) == 0


def test_missing_journal_returns_2(tmp_path):
    assert main(["--journal", str(tmp_path / "absent.jsonl")]) == 2


def test_percentile_nearest_rank():
    assert percentile([], 90) is None
    assert percentile([7], 90) == 7
    assert percentile(list(range(1, 11)), 90) == 9
    assert percentile(list(range(1, 11)), 50) == 5


def test_detail_formats_parse_trigger_and_held_seconds():
    assert reclaim_trigger("reap 判死顺手回收写锁（pid 1，trigger=reap，匹配=owner）") == "reap"
    assert reclaim_trigger("强制回收写锁（pid 1，pid 1 不在进程表，触发场景 acquire）") == "acquire"
    assert reclaim_trigger("强制回收超时写锁（pid 1 持锁 12s，阈值 600s，reap）") == "reap"
    assert reclaim_trigger("手动强制回收写锁（pid 1 @ 2026-12-07T10:20:43，代放者 5968）") == "manual"
    assert held_seconds_of("已持有 42s；免等 600s 强制回收线") == 42.0
    assert held_seconds_of("持锁 218795496s，阈值 600s，test") == 218795496.0
    assert held_seconds_of("强制回收写锁（pid 1，不在进程表）") is None

    row = {"ts": "2026-12-07T10:00:00", "action": "gitlock_reclaim",
           "detail": "reap 判死顺手回收写锁（pid 9，task=q-9，trigger=reap，已持有 77s）"}
    parsed = parse_row(row)
    assert parsed is not None and parsed.task == "q-9" and parsed.held_seconds == 77.0
    assert parse_row({"ts": "", "action": "reap", "detail": ""}) is None
    assert parse_row(["not", "a", "dict"]) is None


def test_by_day_buckets(tmp_path):
    rows = [
        reap("2026-12-06T23:50:00", "q-1", rc="1"),
        reclaim("2026-12-07T00:01:00", "q-1", held="30"),
        reap("2026-12-07T10:00:00", "q-2"),
        reclaim("2026-12-07T10:00:01", "q-2", held="20"),
        reclaim("2026-12-07T10:00:02", "q-3", trigger="acquire", held="10"),
    ]
    journal = write_journal(tmp_path / "journal.jsonl", rows)
    stats = audit_journal(journal).stats()
    days = {row["day"]: row for row in stats["by_day"]}
    assert days["2026-12-06"]["reap_reclaims"] == 0
    assert days["2026-12-06"]["hit_rate"] == 0.0
    assert days["2026-12-07"]["reap_reclaims"] == 2
    assert days["2026-12-07"]["reap_events"] == 1
    assert days["2026-12-07"]["hit_rate"] == 2.0   # 跨日收锁归到收锁当日，允许 >1


def test_cli_json_shape(tmp_path, capsys):
    rows = [reap("2026-12-07T10:00:00", "q-1"),
            reclaim("2026-12-07T10:00:01", "q-1", held="15")]
    journal = write_journal(tmp_path / "journal.jsonl", rows)
    assert main(["--journal", str(journal), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reap_events"] == 1
    assert payload["reap_reclaims"] == 1
    assert payload["held_seconds"]["median"] == 15.0
    assert payload["stale_seconds"] >= 300
