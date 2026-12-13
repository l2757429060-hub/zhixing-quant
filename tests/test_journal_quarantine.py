"""tests/test_journal_quarantine.py —— journal strict 坏行按 sha 归档 + 登记的口径钉子（q-837）

钉住五件事：
  1) 归档的是**完整原行**，不是 journal_integrity 的 120 字节预览；journal 本体字节不变；
  2) 只收 strict_bad（truncated / unparsable / invalid_utf8），EVT 明文行/空行/ok_json 不收；
  3) 幂等按 sha：同 sha 再跑不重复追加、不重复登记；行号漂移不影响匹配；
  4) 登记表坏掉时按空表继续跑，坏文件改名留档（不删、不炸）；
  5) --dry-run 一个字节都不写。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "journal_quarantine.py", "journal_quarantine_under_test")

OK1 = json.dumps({"ts": "2026-12-07T07:29:00", "actor": "tick:q-1", "action": "note"},
                 ensure_ascii=False).encode("utf-8")
OK2 = json.dumps({"ts": "2026-12-07T07:29:50", "actor": "tick:q-2", "action": "note"},
                 ensure_ascii=False).encode("utf-8")
HEAD_TRUNC = b'{"ts": "2026-12-07T07:29:00", "actor": "tick:q-3"'
TAIL_TRUNC = b't": "DESKTOP-XXXXXXX"}'          # 真机行 2147 的形态
BRACE_BAD = b'{"ts": "2026-12-07T07:29:00", "a": }'
BAD_UTF8 = b'{"ts": "2026-12-07T07:29:00"} \xff'
EVT = b"EVT=claim by=tick:q-9 id=q-9 rc=0 at=2026-12-07T07:29:00"


def _write_journal(tmp_path: Path, rows: list[bytes], name: str = "journal.jsonl") -> Path:
    p = tmp_path / name
    p.write_bytes(b"\n".join(rows) + b"\n")
    return p


def _corrupt_rows(p: Path) -> list[bytes]:
    if not p.exists():
        return []
    return mod.split_lines(p.read_bytes())


def _registry(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _shas(rows: list[bytes]) -> list[str]:
    return [hashlib.sha256(r).hexdigest() for r in rows]


def test_archives_full_line_and_keeps_journal_bytes(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, OK2, HEAD_TRUNC])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"
    before = jp.read_bytes()

    rep = mod.run(jp, cp, rp, note="单测")

    assert rep["strict_bad"] == 1
    assert rep["archived"] == [hashlib.sha256(HEAD_TRUNC).hexdigest()]
    rows = _corrupt_rows(cp)
    assert rows == [HEAD_TRUNC]                    # 完整原行，不是预览
    reg = _registry(rp)
    assert [e["sha256"] for e in reg["entries"]] == [hashlib.sha256(HEAD_TRUNC).hexdigest()]
    entry = reg["entries"][0]
    assert entry["first_seen_lineno"] == 3
    assert entry["kind"] == "truncated"
    assert entry["note"] == "单测"
    # journal 本体一个字节都不许动
    assert jp.read_bytes() == before
    assert rep["journal_bytes_before"] == rep["journal_bytes_after"] == len(before)
    assert rep["journal_prefix_unchanged"] is True


def test_second_run_is_idempotent(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, TAIL_TRUNC])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"

    first = mod.run(jp, cp, rp)
    corrupt_bytes = cp.read_bytes()
    registry_bytes = rp.read_bytes()
    second = mod.run(jp, cp, rp)

    assert first["archived"] and second["archived"] == []
    assert second["already_archived"] == 1
    assert second["already_registered"] == 1
    assert second["registered_new"] == []
    assert cp.read_bytes() == corrupt_bytes          # 不重复追加，字节不变
    assert rp.read_bytes() == registry_bytes         # 连 updated_at 都不翻新
    assert len(_corrupt_rows(cp)) == 1
    assert len(_registry(rp)["entries"]) == 1


def test_only_strict_kinds_archived(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, EVT, b"   ", HEAD_TRUNC, BRACE_BAD, BAD_UTF8, OK2])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"

    rep = mod.run(jp, cp, rp)

    rows = _corrupt_rows(cp)
    assert rep["strict_bad"] == 3
    assert _shas(rows) == _shas([HEAD_TRUNC, BRACE_BAD, BAD_UTF8])
    kinds = {e["kind"] for e in _registry(rp)["entries"]}
    assert kinds == {"truncated", "unparsable", "invalid_utf8"}
    # EVT / 空行 / ok_json 一律不进档案
    assert hashlib.sha256(EVT).hexdigest() not in _shas(rows)
    assert BAD_UTF8 in rows                          # 非法 UTF-8 原字节照样可复原


def test_lineno_drift_does_not_duplicate(tmp_path: Path) -> None:
    bad = TAIL_TRUNC
    jp1 = _write_journal(tmp_path, [OK1, bad], name="journal_a.jsonl")
    jp2 = _write_journal(tmp_path, [OK1, OK2, OK1, OK2, bad], name="journal_b.jsonl")
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"

    mod.run(jp1, cp, rp)
    rep2 = mod.run(jp2, cp, rp)

    assert rep2["bad"][0]["lineno"] == 5              # 行号确实漂了
    assert rep2["archived"] == []                     # 但按 sha 认得出来
    assert rep2["registered_new"] == []
    assert len(_corrupt_rows(cp)) == 1
    assert len(_registry(rp)["entries"]) == 1


def test_corrupt_registry_treated_as_empty_and_backed_up(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, HEAD_TRUNC])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"
    garbage = '{"entries": [ this is not json'
    rp.write_text(garbage, encoding="utf-8")

    rep = mod.run(jp, cp, rp)

    assert rep["registry_state"] == "corrupt"
    assert len(rep["registry_backups"]) == 1
    backup = Path(rep["registry_backups"][0])
    assert backup.exists() and backup.read_text(encoding="utf-8") == garbage  # 留档不删
    reg = _registry(rp)                               # 新表可读且收进了这条
    assert [e["sha256"] for e in reg["entries"]] == [hashlib.sha256(HEAD_TRUNC).hexdigest()]
    assert _corrupt_rows(cp) == [HEAD_TRUNC]


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, HEAD_TRUNC])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"

    rep = mod.run(jp, cp, rp, dry_run=True)

    assert rep["append_pending"] == [hashlib.sha256(HEAD_TRUNC).hexdigest()]
    assert rep["register_pending"] == [hashlib.sha256(HEAD_TRUNC).hexdigest()]
    assert rep["archived"] == [] and rep["registered_new"] == []
    assert not cp.exists() and not rp.exists()
    assert jp.read_bytes().endswith(HEAD_TRUNC + b"\n")


def test_registry_keeps_old_entries_and_extra_keys(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, HEAD_TRUNC])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"
    old_sha = "f" * 64
    rp.write_text(json.dumps({
        "version": 1,
        "updated_at": "2026-12-07T08:51:53",
        "journal": "D:\\somewhere\\journal.jsonl",
        "owner": "keep-me",                     # 未知顶层键不许丢
        "entries": [{"sha256": old_sha, "preview": "old", "first_seen_lineno": 2147,
                     "registered_at": "2026-12-07T08:51:53", "note": "留档"}],
    }, ensure_ascii=False), encoding="utf-8")

    mod.run(jp, cp, rp, note="新增")

    reg = _registry(rp)
    assert reg["owner"] == "keep-me"
    shas = [e["sha256"] for e in reg["entries"]]
    assert old_sha in shas and hashlib.sha256(HEAD_TRUNC).hexdigest() in shas
    assert reg["entries"][0]["note"] == "留档"        # 老条目原样保留


def test_main_reports_json_and_rc(tmp_path: Path) -> None:
    jp = _write_journal(tmp_path, [OK1, HEAD_TRUNC])
    cp, rp = tmp_path / "journal.corrupt.jsonl", tmp_path / "journal.known_bad.json"

    rc = mod.main(["--path", str(jp), "--corrupt", str(cp), "--registry", str(rp), "--json"])
    assert rc == 0
    # 第二次跑仍 rc=0（有没有坏行、是不是重复，都不该变成门禁）
    assert mod.main(["--path", str(jp), "--corrupt", str(cp), "--registry", str(rp)]) == 0
    # journal 不存在 → rc=2
    assert mod.main(["--path", str(tmp_path / "nope.jsonl"), "--corrupt", str(cp),
                     "--registry", str(rp)]) == 2
