"""tests/test_journal_atomic_append.py — journal 并发追加的原子性与坏行隔离（q-486）

现场：2026-12-07 12:39 巡检 `data/logs/journal.jsonl`，14072 行里 1 行
`json.loads` 抛 `Expecting value: line 1 column 1`（L2147 = `t": "DESKTOP-XXXXXXX"}`
——某次并发追加把一整行劈成两截，任何按行解析的审计一碰到就整批崩。

本文件守两道门：
1. 并发写入：4 进程 × 400 行 = 1600 行，必须一行不少、一行不劈、全部可 json.loads；
2. 坏行处理：verify 只读报 rc=2 且不改文件；--quarantine 显式要求才搬走坏行、
   原文件恢复为纯合法 JSONL、碎片原文进 corrupt 文件、完整备份留在旁边；
   拿不到写锁时拒绝改动（rc=3）。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load("ops_journal_atomic_under_test", "ops/journal.py")
jv = _load("scripts_journal_verify_under_test", "scripts/journal_verify.py")

# 子进程：走生产 write()，不拿任何额外协调，压的就是真实并发路径
CHILD = '''
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("journal_atomic_child", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out, tag, n = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for i in range(n):
    mod.write({"action": "note", "detail": f"{tag}-{i}:" + "x" * 160,
               "actor": tag, "task": ""}, out)
'''


def _run_writers(out: Path, tags: list[str], per: int) -> None:
    script = out.parent / "writer.py"
    script.write_text(CHILD, encoding="utf-8")
    src = str(ROOT / "ops" / "journal.py")
    procs = [subprocess.Popen([sys.executable, str(script), src, str(out), tag, str(per)])
             for tag in tags]
    for proc in procs:
        assert proc.wait(timeout=180) == 0


def test_四进程各写400行_一行不少一行不劈(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    tags = ["a", "b", "c", "d"]
    _run_writers(out, tags, 400)

    report = jv.scan(out)
    assert report["total"] == 1600, f"期望 1600 行，实际 {report['total']}"
    assert report["bad"] == 0, f"坏行：{report['entries'][:3]}"
    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1600
    for tag in tags:
        assert sum(r["actor"] == tag for r in rows) == 400
    assert jn.scan_bad_entries(out) == []
    assert not jn.corrupt_path_for(out).exists(), "干净并发不该产生隔离文件"


def test_verify_干净文件_rc0(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    for i in range(5):
        jn.write({"action": "note", "detail": f"n{i}"}, out)
    report = jv.scan(out)
    assert report["total"] == 5 and report["bad"] == 0
    assert jv.main(["--path", str(out), "--json"]) == 0


def test_verify_坏行rc2且默认不改文件(tmp_path: Path, capsys):
    out = tmp_path / "journal.jsonl"
    out.write_text('{"ts": "2026-12-07T12:00:00", "actor": "x"}\n'
                   't": "tail"}\n'
                   '{"ts": "2026-12-07T12:00:01", "actor": "y"}\n', encoding="utf-8")
    before = out.read_bytes()
    assert jv.main(["--path", str(out), "--json"]) == 2
    assert out.read_bytes() == before, "默认只读，不许改文件"
    payload = json.loads(capsys.readouterr().out)
    assert payload["bad"] == 1 and payload["entries"][0]["lineno"] == 2
    assert "Expecting value" in payload["entries"][0]["error"]
    assert not jn.corrupt_path_for(out).exists()


def test_quarantine_搬走坏行_原文件恢复纯JSONL(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    out.write_text('{"a": 1}\n'
                   '"t": "DESKTOP-XXXXXXX"}\n'
                   '{"b": 2}\n', encoding="utf-8")
    rc = jv.main(["--path", str(out), "--quarantine", "--json"])
    assert rc == 0
    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines == ['{"a": 1}', '{"b": 2}']
    assert jv.scan(out)["bad"] == 0

    corrupt = jn.corrupt_path_for(out)
    assert corrupt.name == "journal.corrupt.jsonl"
    recs = [json.loads(ln) for ln in corrupt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 1
    assert recs[0]["kind"] == "whole-line" and recs[0]["lineno"] == 2
    assert recs[0]["text"] == '"t": "DESKTOP-XXXXXXX"}'


def test_quarantine_先留完整备份(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    original = '{"a": 1}\nbroken\n'
    out.write_text(original, encoding="utf-8")
    assert jv.main(["--path", str(out), "--quarantine", "--json"]) == 0
    backups = list(tmp_path.glob("journal.jsonl.bak.*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == original


def test_quarantine_无可搬时不动文件(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    out.write_text('{"a": 1}\n', encoding="utf-8")
    before = out.read_bytes()
    assert jv.main(["--path", str(out), "--quarantine", "--json"]) == 0
    assert out.read_bytes() == before
    assert not list(tmp_path.glob("journal.jsonl.bak.*"))


def test_quarantine_拿不到写锁时拒绝改动(tmp_path: Path, capsys):
    out = tmp_path / "journal.jsonl"
    out.write_text('{"a": 1}\nbroken\n', encoding="utf-8")
    before = out.read_bytes()
    holder = jn.acquire_lock(jn.lock_path_for(out))
    assert holder is not None
    try:
        q = jv.quarantine(out, jv.scan(out), wait=0.05)
        assert q["ok"] is False and q["rc"] == 3
        assert out.read_bytes() == before
        assert not list(tmp_path.glob("journal.jsonl.bak.*"))
    finally:
        jn._unlock(holder)
        holder.close()


def test_尾部半行_下次写入前被搬走而不是粘成新坏行(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    out.write_text('{"a": 1}\n{"ts": "2026-12-07T12:00:00", "detail": "半截', encoding="utf-8")
    jn.write({"action": "note", "detail": "新的"}, out)

    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2, f"半行应被截掉，实际 {lines}"
    assert [json.loads(ln) for ln in lines][-1]["detail"] == "新的"
    assert jv.scan(out)["bad"] == 0
    recs = [json.loads(ln) for ln in
            jn.corrupt_path_for(out).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 1 and recs[0]["kind"] == "tail-fragment"
    assert "半截" in recs[0]["text"]


def test_空行不算坏行_非对象JSON算坏行(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    out.write_text('{"a": 1}\n\n[1, 2]\n{"b": 2}\n', encoding="utf-8")
    report = jv.scan(out)
    assert report["total"] == 4
    assert report["bad"] == 1 and report["entries"][0]["lineno"] == 3
    assert report["entries"][0]["error"] == "not an object"


def test_隔离文件与锁都跟着日志路径走(tmp_path: Path):
    out = tmp_path / "custom.jsonl"
    assert jn.corrupt_path_for(out).name == "custom.corrupt.jsonl"
    jn.write({"action": "note", "detail": "x"}, out)
    assert jn.lock_path_for(out).name == "custom.jsonl.lock"
