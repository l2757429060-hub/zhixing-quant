#!/usr/bin/env python3
"""tests/test_journal_evt_split_dryrun.py — q-874 journal JSON/EVT 拆分干跑单测

钉死的东西：
- 混合样本按 q-865 口径分成 json / evt / damaged 三股，行数/字节/时间跨度/EVT 构成准确；
- 字节按物理行计（含 CRLF 的 \\r），三股之和等于文件字节数；无末尾换行也守恒；
- 只读：scan() 前后文件字节与 mtime 不变；
- 文件读不出 rc=2；有损坏行 rc=1，只有两股 rc=0；
- 消费方注册表校验会点名「文件没了 / evidence 锚点没了」的过期条目；
- 代码面普查按源码特征分 dual / evt_aware / json_only / unknown，并排除脚本自身。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "journal_evt_split_dryrun.py"

JSON_A = '{"ts": "2026-12-08T00:00:00", "actor": "manual", "action": "done"}'
JSON_B = '{"ts": "2026-12-08T00:10:00", "actor": "tick:q-2", "action": "claim"}'
EVT_A = 'EVT=claim by=tick:q-1 id=q-1 rc=0 at=2026-12-08T00:05:00'
EVT_B = 'EVT=claim_fail by=tick:q-3 id=q-3 rc=7 at=2026-12-08T00:15:00 reason=并发已满 8/8'
DAMAGED = 't": "DESKTOP-XXXXXXX"}'


def load_mod():
    spec = importlib.util.spec_from_file_location("_journal_evt_split_dryrun", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


SPLIT = load_mod()


def write_lines(path: Path, lines: list[str], newline: bytes = b"\n",
                trailing: bool = True) -> bytes:
    data = newline.join(x.encode("utf-8") for x in lines)
    if trailing:
        data += newline
    path.write_bytes(data)
    return data


def test_mixed_sample_split_counts(tmp_path):
    data = write_lines(tmp_path / "journal.jsonl", [JSON_A, EVT_A, DAMAGED, JSON_B, EVT_B])
    res = SPLIT.split_streams(data)
    assert res["total_lines"] == 5
    assert res["total_bytes"] == len(data)
    assert res["streams"]["json"]["lines"] == 2
    assert res["streams"]["evt"]["lines"] == 2
    assert res["streams"]["damaged"]["lines"] == 1
    assert res["rc"] == 1
    # 字节逐股精确：JSON 两行、EVT 两行、残片一行，含行尾 \n
    assert res["streams"]["json"]["bytes"] == len(JSON_A.encode()) + 1 + len(JSON_B.encode()) + 1
    assert res["streams"]["evt"]["bytes"] == len(EVT_A.encode()) + 1 + len(EVT_B.encode()) + 1
    assert res["streams"]["damaged"]["bytes"] == len(DAMAGED.encode()) + 1
    assert res["byte_accounting_complete"] is True


def test_time_span_and_evt_kinds(tmp_path):
    data = write_lines(tmp_path / "j.jsonl", [JSON_A, EVT_A, EVT_B, JSON_B])
    res = SPLIT.split_streams(data)
    assert res["streams"]["json"]["first_ts"] == "2026-12-08T00:00:00"
    assert res["streams"]["json"]["last_ts"] == "2026-12-08T00:10:00"
    assert res["streams"]["evt"]["first_ts"] == "2026-12-08T00:05:00"
    assert res["streams"]["evt"]["last_ts"] == "2026-12-08T00:15:00"
    assert res["evt_kinds"] == {"claim": 1, "claim_fail": 1}
    assert res["streams"]["json"]["first_line"] == 1
    assert res["streams"]["json"]["last_line"] == 4
    assert res["streams"]["evt"]["first_line"] == 2
    assert res["streams"]["evt"]["last_line"] == 3


def test_evt_line_is_not_damaged_even_with_colon_in_reason(tmp_path):
    tricky = 'EVT=start_degraded want={"a": 1} missing=["b", "c"] at=2026-12-08T00:20:00'
    data = write_lines(tmp_path / "j.jsonl", [tricky])
    res = SPLIT.split_streams(data)
    assert res["streams"]["evt"]["lines"] == 1
    assert res["streams"]["damaged"]["lines"] == 0
    assert res["evt_kinds"] == {"start_degraded": 1}
    assert res["rc"] == 0


def test_crlf_and_no_trailing_newline_byte_accounting(tmp_path):
    crlf = write_lines(tmp_path / "crlf.jsonl", [JSON_A, EVT_A, DAMAGED], newline=b"\r\n")
    no_tail = write_lines(tmp_path / "notail.jsonl", [JSON_A, EVT_A], trailing=False)
    for data, path in ((crlf, tmp_path / "crlf.jsonl"), (no_tail, tmp_path / "notail.jsonl")):
        res = SPLIT.split_streams(data)
        assert res["byte_accounting_complete"] is True
        assert sum(b["bytes"] for b in res["streams"].values()) == len(data)
        assert SPLIT.scan(path)["total_bytes"] == len(data)


def test_scan_is_read_only(tmp_path):
    p = tmp_path / "journal.jsonl"
    write_lines(p, [JSON_A, EVT_A, DAMAGED])
    before = p.stat()
    before_bytes = p.read_bytes()
    res = SPLIT.scan(p)
    after = p.stat()
    assert res["total_lines"] == 3
    assert p.read_bytes() == before_bytes
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_missing_file_rc2(tmp_path):
    rc = SPLIT.main(["--path", str(tmp_path / "nope.jsonl"), "--json"])
    assert rc == 2


def test_main_json_rc1_on_damage(tmp_path, capsys):
    p = tmp_path / "j.jsonl"
    write_lines(p, [JSON_A, EVT_A, DAMAGED])
    rc = SPLIT.main(["--path", str(p), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["streams"]["damaged"]["lines"] == 1


def test_registry_validation_points_at_stale_entries(tmp_path):
    for name, ev in (("ops/board.py", "_parse_evt_line"), ("scripts/journal_verify.py", "json.loads")):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'JOURNAL = "data/logs/journal.jsonl"\n{ev}\n', encoding="utf-8")
    orig = SPLIT.CONSUMERS
    try:
        SPLIT.CONSUMERS = (
            {"path": "ops/board.py", "role": "r", "format": "dual",
             "evidence": "_parse_evt_line", "impact": "i", "risk": "high"},
            {"path": "scripts/journal_verify.py", "role": "r", "format": "json_only",
             "evidence": "does-not-exist", "impact": "i", "risk": "high"},
        )
        reg = SPLIT.validate_registry(tmp_path)
        assert reg["ok"] is False
        assert [c["path"] for c in reg["stale"]] == ["scripts/journal_verify.py"]
    finally:
        SPLIT.CONSUMERS = orig


def test_discover_consumers_modes_and_self_exclusion(tmp_path):
    (tmp_path / "ops").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "research").mkdir()
    (tmp_path / "ops" / "dual.py").write_text(
        'P="data/logs/journal.jsonl"\nX="_parse_evt_line"\njson.loads\n', encoding="utf-8")
    (tmp_path / "scripts" / "evt.py").write_text(
        'P="data/logs/journal.jsonl"\n"EVT="\n', encoding="utf-8")
    (tmp_path / "scripts" / "jsononly.py").write_text(
        'P="data/logs/journal.jsonl"\njson.loads\n', encoding="utf-8")
    (tmp_path / "research" / "mention.py").write_text(
        'P="data/logs/journal.jsonl"\n', encoding="utf-8")
    (tmp_path / "research" / "unrelated.py").write_text("print(1)\n", encoding="utf-8")
    self_p = tmp_path / "scripts" / "self.py"
    self_p.write_text('P="data/logs/journal.jsonl"\njson.loads\n', encoding="utf-8")
    inv = SPLIT.discover_consumers(tmp_path, self_path=self_p)
    assert inv["candidates"] == 4
    assert inv["counts"] == {"dual": 1, "evt_aware": 1, "json_only": 1, "unknown": 1}
    assert "scripts/self.py" not in [f["path"] for f in inv["files"]]


def test_real_profile_has_both_streams_and_registry_paths_exist():
    res = SPLIT.scan(REPO / "data" / "logs" / "journal.jsonl")
    assert res["streams"]["json"]["lines"] > 0
    assert res["streams"]["evt"]["lines"] > 0
    assert res["byte_accounting_complete"] is True
    for c in SPLIT.CONSUMERS:
        assert (REPO / c["path"]).is_file(), c["path"]
        assert c["format"] in {"json_only", "evt_aware", "dual"}
        assert c["risk"] in {"low", "medium", "high"}


def test_markdown_contains_stream_numbers(tmp_path):
    data = write_lines(tmp_path / "j.jsonl", [JSON_A, EVT_A, DAMAGED])
    res = SPLIT.collect(tmp_path / "j.jsonl", root=tmp_path)
    md = SPLIT.build_markdown(res)
    assert "# journal JSON/EVT 流拆分干跑报告" in md
    assert "JSON **1 行**" in md
    assert "EVT **1 行**" in md
    assert "真损坏 **1 行**" in md
    assert "`claim` | 1" in md
    # tmp root 里没有注册表文件 → 必须如实标记过期，不能假装通过
    assert "注册表过期" in md
