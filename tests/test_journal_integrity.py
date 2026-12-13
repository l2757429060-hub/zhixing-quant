"""tests/test_journal_integrity.py —— journal 只读巡检的口径钉子（q-827）

这里钉的是四类行必须分开计数：正常 JSON / 半行截断 / 非法字符 / 空行；
外加两类易混：EVT 明文行是合法格式（不能算坏），有花括号但 json 失败才是 unparsable。
坏行多少都不许改 rc（只读巡检不是门禁）；隔离清单只写 reports/ 旁挂，不碰 journal 本体。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "journal_integrity.py", "journal_integrity_under_test")

OK1 = json.dumps({"ts": "2026-12-07T07:29:00", "actor": "tick:q-1", "action": "note"},
                 ensure_ascii=False).encode("utf-8")
OK2 = json.dumps({"ts": "2026-12-07T07:29:50", "actor": "tick:q-2", "action": "note"},
                 ensure_ascii=False).encode("utf-8")
HEAD_TRUNC = b'{"ts": "2026-12-07T07:29:00", "actor": "tick:q-3"'
TAIL_TRUNC = b't": "DESKTOP-XXXXXXX"}'
BAD_UTF8 = b'{"ts": "2026-12-07T07:29:00"} \xff'
BRACE_BAD = b'{"ts": "2026-12-07T07:29:00", "a": }'
EVT = b"EVT=claim by=tick:q-9 id=q-9 rc=0 at=2026-12-07T07:29:00"


def _journal(tmp_path: Path, rows: list[bytes]) -> Path:
    p = tmp_path / "journal.jsonl"
    p.write_bytes(b"\n".join(rows) + b"\n")
    return p


def test_four_kinds_counted_separately(tmp_path):
    p = _journal(tmp_path, [OK1, HEAD_TRUNC, BAD_UTF8, b"", b"   ", OK2])
    rep = mod.analyze(p)
    k = rep["kinds"]
    assert k["ok_json"] == 2
    assert k["truncated"] == 1
    assert k["invalid_utf8"] == 1
    assert k["empty"] == 2
    assert k["unparsable"] == 0
    assert rep["strict_bad"] == 2          # 坏行只算真损伤三类
    assert rep["lines"] == 6               # 空行也计入总行


def test_evt_plaintext_is_legal_not_bad(tmp_path):
    p = _journal(tmp_path, [OK1, EVT])
    rep = mod.analyze(p)
    assert rep["kinds"]["text_event"] == 1
    assert rep["strict_bad"] == 0
    assert rep["naive_bad"] == 1           # 与 q-810「按 json 失败」口径对齐，但不叫损坏


def test_brace_but_unparsable_vs_truncated(tmp_path):
    p = _journal(tmp_path, [OK1, BRACE_BAD, TAIL_TRUNC])
    rep = mod.analyze(p)
    assert rep["kinds"]["unparsable"] == 1
    assert rep["kinds"]["truncated"] == 1
    kinds = {it["kind"] for it in rep["first_bad"]}
    assert kinds == {"unparsable", "truncated"}


def test_non_object_json_is_unparsable(tmp_path):
    p = _journal(tmp_path, [OK1, b'[1, 2, 3]'])
    rep = mod.analyze(p)
    assert rep["kinds"]["unparsable"] == 1
    assert rep["quarantine"][0]["why"] == "not a JSON object"


def test_buckets_group_by_prior_ts_and_rank(tmp_path):
    rows = [OK1, HEAD_TRUNC, OK2, HEAD_TRUNC, OK2,
            json.dumps({"ts": "2026-12-07T07:35:00"}).encode(), HEAD_TRUNC]
    rep = mod.analyze(_journal(tmp_path, rows), window=300)
    assert len(rep["buckets"]) == 2
    top = rep["buckets"][0]
    assert top["start"] == "2026-12-07 07:25:00"
    assert top["count"] == 2
    assert rep["buckets"][1]["start"] == "2026-12-07 07:35:00"
    assert top["count"] > rep["buckets"][1]["count"]


def test_leading_bad_line_uses_next_ts(tmp_path):
    rows = [HEAD_TRUNC, OK1]
    rep = mod.analyze(_journal(tmp_path, rows))
    assert rep["first_bad"][0]["ts"] == "2026-12-07 07:29:00"


def test_analyze_is_read_only(tmp_path):
    p = _journal(tmp_path, [OK1, HEAD_TRUNC, EVT, b""])
    before = p.read_bytes()
    before_stat = p.stat()
    rep = mod.analyze(p)
    assert p.read_bytes() == before
    assert p.stat().st_size == before_stat.st_size
    assert rep["read_only"] is True


def test_cli_rc_zero_with_bad_lines_and_quarantine_not_touching_journal(tmp_path, capsys):
    p = _journal(tmp_path, [OK1, HEAD_TRUNC, BAD_UTF8])
    out = tmp_path / "reports" / "quarantine.md"
    rc = mod.main(["--path", str(p), "--quarantine-out", str(out), "--json"])
    assert rc == 0
    assert p.read_bytes() == b"\n".join([OK1, HEAD_TRUNC, BAD_UTF8]) + b"\n"
    text = out.read_text(encoding="utf-8")
    assert "未改动原文件" in text
    assert "truncated" in text and "invalid_utf8" in text
    assert "sha256" in text
    printed = capsys.readouterr().out
    assert '"quarantine_count": 2' in printed
    assert '"quarantine":' not in printed


def test_cli_rc_two_when_file_missing(tmp_path):
    assert mod.main(["--path", str(tmp_path / "nope.jsonl")]) == 2


def test_cli_rc_three_on_bad_window(tmp_path):
    p = _journal(tmp_path, [OK1])
    assert mod.main(["--path", str(p), "--window", "0"]) == 3
