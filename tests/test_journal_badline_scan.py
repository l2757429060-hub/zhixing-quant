#!/usr/bin/env python3
"""tests/test_journal_badline_scan.py — q-865 journal 坏行扫描单测

钉死的东西：
- 五类形态各自归类：未闭合 JSON / 截断键值残片 / 非 JSON 文本 / NUL 或控制字符 / 仅空白；
- `EVT=` 契约事件线归到非 JSON 文本的 contract_evt 子类（合法第二格式，单列计数），
  嵌了 JSON 值也不会被误判成残片；
- 相邻行字面拼接能解析成 JSON 时给 join_prev / join_next；
- rc：0 无坏行、1 有坏行、2 文件读不出；
- 只读：跑完字节与 mtime 都不变。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "journal_badline_scan.py"

VALID = '{"ts": "2026-12-08T00:00:00", "actor": "manual", "action": "done"}'


def load_mod():
    spec = importlib.util.spec_from_file_location("_journal_badline_scan", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


SCAN = load_mod()


def write(path: Path, lines: list[bytes]) -> Path:
    path.write_bytes(b"\n".join(lines) + b"\n")
    return path


def kinds(res):
    return {k: v["n"] for k, v in res["kinds"].items() if v["n"]}


def test_five_forms_classified(tmp_path):
    p = write(tmp_path / "j.jsonl", [
        VALID.encode(),
        b'{"ts": "2026-12-08T00:00:00", "actor": "half',          # 未闭合 JSON
        b't": "DESKTOP-XXXXXXX"}',                                  # 截断键值残片
        b'hello world',                                             # 非 JSON 文本
        b'\x00\x01garbage\x02',                                     # 控制字符
        b'   ',                                                     # 仅空白
    ])
    res = SCAN.scan(p)
    assert res["bad_total"] == 5
    assert kinds(res) == {
        "unclosed_json": 1,
        "truncated_kv": 1,
        "non_json_text": 1,
        "control_char": 1,
        "whitespace_only": 1,
    }
    assert res["rc"] == 1


def test_contract_evt_is_not_damage_and_not_fragment(tmp_path):
    p = write(tmp_path / "j.jsonl", [
        VALID.encode(),
        b'EVT=claim_fail by=q-542 id=q-557 rc=7 at=2026-12-07T14:33:09 reason=8/8',
        # 内嵌 JSON 值里带 ":，旧启发式会误判成截断键值
        b'EVT=start_degraded want={"a": 1} missing=["b", "c"]',
    ])
    res = SCAN.scan(p)
    assert res["bad_total"] == 2 and res["contract_evt_n"] == 2
    assert res["damaged_total"] == 0
    assert res["kinds"]["non_json_text"]["subkinds"] == {"contract_evt": 2}
    assert res["kinds"]["truncated_kv"]["n"] == 0


def test_join_prev_repair_detected(tmp_path):
    p = write(tmp_path / "j.jsonl", [
        b'{"ts": "2026-12-08T00:00:00", "actor": "x"',
        b', "action": "done"}',
    ])
    res = SCAN.scan(p)
    assert res["bad_total"] == 2
    assert res["repair"]["join_prev"] >= 1
    assert res["repair"]["join_next"] >= 1
    assert res["kinds"]["unclosed_json"]["repairable_n"] == 1
    assert res["kinds"]["truncated_kv"]["repairable_n"] == 1


def test_unrepairable_fragment_stays_none(tmp_path):
    p = write(tmp_path / "j.jsonl", [
        VALID.encode(),
        b't": "DESKTOP-XXXXXXX"}',
    ])
    res = SCAN.scan(p)
    assert res["bad_total"] == 1 and res["repair"]["none"] == 1
    assert res["kinds"]["truncated_kv"]["repairable_n"] == 0


def test_clean_file_rc0(tmp_path):
    p = write(tmp_path / "j.jsonl", [VALID.encode(), VALID.encode()])
    res = SCAN.scan(p)
    assert res["bad_total"] == 0 and res["rc"] == 0
    assert SCAN.main(["--path", str(p)]) == 0


def test_missing_file_rc2(tmp_path, capsys):
    assert SCAN.main(["--path", str(tmp_path / "nope.jsonl")]) == 2
    assert "rc=2" in capsys.readouterr().err


def test_readonly_bytes_and_mtime(tmp_path):
    p = write(tmp_path / "j.jsonl", [VALID.encode(), b't": "x"}'])
    before = p.read_bytes()
    mtime = p.stat().st_mtime_ns
    SCAN.scan(p)
    SCAN.main(["--path", str(p)])
    assert p.read_bytes() == before
    assert p.stat().st_mtime_ns == mtime


def test_json_payload_and_span(tmp_path, capsys):
    p = write(tmp_path / "j.jsonl", [
        VALID.encode(),
        b'EVT=claim by=tick:q-1 id=q-1 rc=0 at=2026-12-07T14:33:09',
        VALID.encode(),
        b'EVT=claim by=tick:q-2 id=q-2 rc=0 at=2026-12-07T14:35:10',
    ])
    rc = SCAN.main(["--path", str(p), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1 and payload["rc"] == 1
    b = payload["kinds"]["non_json_text"]
    assert b["first_line"] == 2 and b["last_line"] == 4
    assert b["first_ts"] == "2026-12-07T14:33:09"
    assert b["last_ts"] == "2026-12-07T14:35:10"


def test_evt_subtype_sample_kept(tmp_path):
    p = write(tmp_path / "j.jsonl", [b'EVT=relinquish by=cycle id=q-1 rc=0 at=2026-12-07T14:00:00'])
    res = SCAN.scan(p, max_samples=1)
    s = res["kinds"]["non_json_text"]["samples"]
    assert len(s) == 1 and "EVT=relinquish" in s[0]["sample"]
