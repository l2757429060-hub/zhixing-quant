"""tests/test_journal_origin_probe.py — q-867 早期 done 无 journal 行成因核对的单测。

accept 要求「造有行 / 无行 / 坏行样本，断言结论口径」。这里把三种判词和边界都钉住：

* 有行：target 命中 → 判「有行」，最早/最晚 ts、action 分布照实给；
* 无行且 closed_at 早于 journal 出生 → 判「机制未启用」；
* 无行且 closed_at 晚于 journal 出生 → 判「写入丢失（疑似）」，rc=1；
* 队列里没有 closed_at → 判「无法定」，rc=1，不瞎猜；
* 匹配口径：target 或 task 任一命中都算（target 空、只有 task 也算）；
* 坏行：并发追加的半行跳过、计数，不影响判词；出生时间按 ts 最小值取，不按文件首行；
* 整体对照：出生前收口的任务有行数、出生后 done 缺 done 行数都要对；
* 只读：跑完 journal / queue 文件字节不变；
* rc：0 收敛 / 1 疑似丢行或无法定 / 2 读不出或结构不对或 --ids 为空。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import journal_origin_probe as p  # noqa: E402

BIRTH = "2026-12-06T23:01:21"


def _write_journal(path: Path, rows: list, bad: list[str] | None = None) -> Path:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    lines += list(bad or [])
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _write_queue(path: Path, items: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def _row(ts: str, action: str, target: str = "", task: str = "", detail: str = "x") -> dict:
    return {"ts": ts, "actor": "manual", "task": task, "action": action,
            "target": target, "detail": detail, "pid": 1, "host": "h"}


# ---------------------------------------------------------------- 单条判词

def test_hit_by_target_marks_has_lines():
    rows = [_row("2026-12-07T10:00:00", "claim", "q-007"),
            _row("2026-12-07T10:05:00", "done", "q-007")]
    items = [{"id": "q-007", "status": "done", "closed_at": "2026-12-07T10:05:00"}]
    res = p.probe(["q-007"], rows, items)
    e = res["entries"][0]
    assert e["verdict"] == p.HAS_LINES
    assert e["count"] == 2
    assert (e["first_ts"], e["last_ts"]) == ("2026-12-07T10:00:00", "2026-12-07T10:05:00")
    assert e["actions"] == {"claim": 1, "done": 1}
    assert p.exit_code(res) == 0


def test_no_lines_closed_before_birth_is_not_enabled():
    rows = [_row(BIRTH, "add", "q-073"), _row("2026-12-06T23:03:38", "done", "q-073")]
    items = [{"id": "q-007", "status": "done", "closed_at": "2026-12-05T23:28:34"}]
    res = p.probe(["q-007"], rows, items)
    assert res["entries"][0]["verdict"] == p.NOT_ENABLED
    assert p.exit_code(res) == 0


def test_no_lines_closed_after_birth_is_suspected_loss():
    rows = [_row(BIRTH, "add", "q-073")]
    items = [{"id": "q-099", "status": "done", "closed_at": "2026-12-07T09:00:00"}]
    res = p.probe(["q-099"], rows, items)
    assert res["entries"][0]["verdict"] == p.SUSPECT_LOSS
    assert p.exit_code(res) == 1


def test_missing_closed_at_is_unknown():
    rows = [_row(BIRTH, "add", "q-073")]
    items = [{"id": "q-099", "status": "done"}]
    res = p.probe(["q-099"], rows, items)
    assert res["entries"][0]["verdict"] == p.UNKNOWN
    assert p.exit_code(res) == 1


def test_id_absent_from_queue_is_unknown_not_silent():
    rows = [_row(BIRTH, "add", "q-073")]
    res = p.probe(["q-404"], rows, [])
    assert res["entries"][0]["verdict"] == p.UNKNOWN
    assert res["entries"][0]["title"] == ""


# ---------------------------------------------------------------- 匹配口径 / 出生时间 / 坏行

def test_match_by_task_field_and_whitespace():
    rows = [_row("2026-12-07T10:00:00", "done", target="  ", task="q-007")]
    items = [{"id": "q-007", "status": "done", "closed_at": "2026-12-07T10:00:00"}]
    res = p.probe(["q-007"], rows, items)
    assert res["entries"][0]["verdict"] == p.HAS_LINES


def test_birth_is_min_ts_not_first_line_and_earliest_done_wins():
    # 文件首行是较新的 ts：出生时间必须取最小值；done 只认最早那条
    rows = [_row("2026-12-07T12:00:00", "done", "q-200"),
            _row(BIRTH, "add", "q-073"),
            _row("2026-12-06T23:03:38", "done", "q-073"),
            _row("2026-12-06T23:02:00", "claim", "q-064")]
    birth = p.journal_birth(rows)
    assert birth["first_ts"] == BIRTH
    assert birth["first_done_ts"] == "2026-12-06T23:03:38"
    assert birth["first_claim_ts"] == "2026-12-06T23:02:00"


def test_bad_lines_skipped_counted_and_do_not_flip_verdict(tmp_path: Path):
    jp = _write_journal(tmp_path / "journal.jsonl",
                        [_row("2026-12-06T23:03:38", "done", "q-073")],
                        bad=['{"ts": "2026-12-07T1', '不是 JSON'])
    rows, bad, blank = p.read_jsonl(jp)
    assert bad == 2 and blank == 0 and len(rows) == 1
    # 坏行里的半截 ts 不参与出生时间
    assert p.journal_birth(rows)["first_ts"] == "2026-12-06T23:03:38"


def test_non_object_json_line_counts_as_bad(tmp_path: Path):
    jp = tmp_path / "journal.jsonl"
    jp.write_text('[1,2]\n{"ts":"2026-12-06T23:03:38","action":"done","target":"q-073"}\n', encoding="utf-8")
    rows, bad, blank = p.read_jsonl(jp)
    assert bad == 1 and len(rows) == 1


# ---------------------------------------------------------------- 整体对照

def test_aggregate_pre_birth_lines_and_post_birth_gaps():
    rows = [
        _row(BIRTH, "add", "q-073"),
        _row("2026-12-06T23:03:38", "done", "q-073"),
        _row("2026-12-07T09:00:00", "claim", "q-090"),
        _row("2026-12-07T09:05:00", "done", "q-090"),
    ]
    items = [
        {"id": "q-007", "status": "done", "closed_at": "2026-12-05T23:28:34"},   # 出生前，无行
        {"id": "q-073", "status": "done", "closed_at": BIRTH},                   # 出生那一刻，有行
        {"id": "q-090", "status": "done", "closed_at": "2026-12-07T09:05:00"},   # 出生后，有 done 行
        {"id": "q-095", "status": "done", "closed_at": "2026-12-07T10:00:00"},   # 出生后，缺 done 行
    ]
    res = p.probe(["q-007"], rows, items)
    agg = res["aggregate"]
    assert agg["pre_birth_closed"] == 2
    assert agg["pre_birth_with_any_line"] == 1
    assert agg["pre_birth_with_any_line_ids"] == ["q-073"]
    assert agg["post_birth_done"] == 2
    assert agg["post_birth_done_missing_done_line"] == 1
    assert agg["post_birth_missing_ids"] == ["q-095"]


def test_headline_says_not_enabled_only_when_pre_birth_all_empty():
    rows = [_row(BIRTH, "add", "q-073")]
    items = [{"id": "q-007", "status": "done", "closed_at": "2026-12-05T23:28:34"}]
    res = p.probe(["q-007"], rows, items)
    assert "机制未启用，不是写入丢失" in res["headline"]
    # 出生前有行的反例：headline 不应再下「未启用」的结论
    rows2 = [_row("2026-12-05T23:00:00", "done", "q-007"), _row(BIRTH, "add", "q-073")]
    res2 = p.probe(["q-007"], rows2, items)
    assert "机制未启用，不是写入丢失" not in res2["headline"]


# ---------------------------------------------------------------- CLI / rc / 只读

def _fixture(tmp_path: Path, items: list[dict], rows: list[dict]):
    jp = _write_journal(tmp_path / "journal.jsonl", rows)
    qp = _write_queue(tmp_path / "queue.json", items)
    return jp, qp


def test_cli_converged_rc0_and_read_only(tmp_path: Path, capsys):
    rows = [_row(BIRTH, "add", "q-073"), _row("2026-12-06T23:03:38", "done", "q-073")]
    items = [{"id": "q-007", "status": "done", "closed_at": "2026-12-05T23:28:34"}]
    jp, qp = _fixture(tmp_path, items, rows)
    before = (jp.read_bytes(), qp.read_bytes())
    rc = p.main(["--ids", "q-007", "--journal", str(jp), "--queue", str(qp)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "机制未启用" in out and "整体对照" in out
    assert (jp.read_bytes(), qp.read_bytes()) == before


def test_cli_json_shape(tmp_path: Path, capsys):
    rows = [_row(BIRTH, "add", "q-073")]
    items = [{"id": "q-009", "status": "done", "closed_at": "2026-12-07T09:00:00"}]
    jp, qp = _fixture(tmp_path, items, rows)
    rc = p.main(["--ids", "q-009", "--journal", str(jp), "--queue", str(qp), "--json"])
    assert rc == 1  # 出生后仍无行 → 疑似丢行
    payload = json.loads(capsys.readouterr().out)
    assert payload["entries"][0]["verdict"] == p.SUSPECT_LOSS
    assert payload["journal_lines"]["ok"] == 1
    assert payload["journal_birth"]["first_ts"] == BIRTH


def test_cli_missing_files_rc2(tmp_path: Path, capsys):
    rc = p.main(["--journal", str(tmp_path / "nope.jsonl"),
                 "--queue", str(tmp_path / "nope.json")])
    assert rc == 2
    assert "读不出" in capsys.readouterr().err


def test_cli_bad_queue_structure_rc2(tmp_path: Path, capsys):
    jp = _write_journal(tmp_path / "journal.jsonl", [_row(BIRTH, "add", "q-073")])
    qp = tmp_path / "queue.json"
    qp.write_text('{"version": 1}', encoding="utf-8")
    rc = p.main(["--journal", str(jp), "--queue", str(qp)])
    assert rc == 2
    assert "queue" in capsys.readouterr().err


def test_cli_empty_ids_rc2(capsys):
    rc = p.main(["--ids", " , "])
    assert rc == 2
    assert "--ids" in capsys.readouterr().err


# ---------------------------------------------------------------- --mentions 旁证

def test_mentions_mark_foreign_and_bad_line_without_changing_verdict(tmp_path: Path, capsys):
    jp = tmp_path / "journal.jsonl"
    rows = [
        _row(BIRTH, "add", "q-073"),
        _row("2026-12-06T23:53:46", "done", "q-083", detail="断言 note 含 q-007 不重复追加"),
    ]
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    body += "\n" + '{"ts": "2026-12-07T01:00:00", "action": "do' + ' q-007 残片\n'
    jp.write_text(body, encoding="utf-8")
    qp = _write_queue(tmp_path / "queue.json",
                      [{"id": "q-007", "status": "done", "closed_at": "2026-12-05T23:28:34"}])
    rc = p.main(["--ids", "q-007", "--journal", str(jp), "--queue", str(qp),
                 "--mentions", "--json"])
    assert rc == 0  # 旁证不改 rc
    payload = json.loads(capsys.readouterr().out)
    assert payload["entries"][0]["verdict"] == p.NOT_ENABLED
    kinds = sorted(h["kind"] for h in payload["mentions"]["q-007"])
    assert kinds == ["bad_line", "foreign"]


def test_mentions_bad_line_only_still_not_enabled(tmp_path: Path):
    jp = tmp_path / "journal.jsonl"
    jp.write_text('{"ts": "2026-12-07T01:00:00", "action": "done", "target": "q-01\n', encoding="utf-8")
    mentions = p.find_mentions(["q-007"], jp)
    assert mentions["q-007"] == []  # 残片里没有这个号
    jp.write_text('{"ts": "2026-12-07T01:00:00", "target": "q-007 的半行\n', encoding="utf-8")
    mentions = p.find_mentions(["q-007"], jp)
    assert mentions["q-007"][0]["kind"] == "bad_line"


def test_mentions_own_row_is_row_kind(tmp_path: Path):
    jp = _write_journal(tmp_path / "journal.jsonl", [_row("2026-12-07T10:00:00", "done", "q-007")])
    mentions = p.find_mentions(["q-007"], jp)
    assert [h["kind"] for h in mentions["q-007"]] == ["row"]
