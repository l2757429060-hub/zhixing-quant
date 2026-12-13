"""tests/test_journal_cr_audit.py — journal 行尾 CR 混排审计（q-565）的单测。

守五件事：
  1 normalize 是“只剥 \\r”的纯函数：LF 原样、CRLF 剥掉、空格不动、幂等、类型错要报；
  2 混排文件的分类/偏移：LF、CRLF、裸 CR、末尾无换行各数对，raw[start:end] 能复原原片段；
  3 时间线：首条 CR 的行号/偏移/ts 对得上，按小时漂移能分出 CR 与 LF 的时段；
  4 踩坑清单：__pycache__ / 虚拟环境不扫；RISK / HANDLED / SAFE / RISK_HASH 判得准；
  5 只读：审计前后字节完全相同（任何写入都算审计失败）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


jca = _load("journal_cr_audit_under_test", "scripts/journal_cr_audit.py")


def _rec(ts, action="gitlock", extra=""):
    return json.dumps({"ts": ts, "actor": "tick:q-275", "task": "", "action": action,
                       "target": "ops/.git_write.lock", "detail": extra,
                       "pid": 992, "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False)


# ---------------------------------------------------------------- normalize
def test_normalize_pure_lf_untouched():
    line = b'{"ts":"2026-12-07T10:00:00","a":1}'
    assert jca.normalize(line) == line
    assert jca.normalize(b"  keep trailing spaces  ") == b"  keep trailing spaces  "


def test_normalize_pure_crlf_strips_only_cr():
    line = b'{"ts":"2026-12-07T10:00:00","a":1}\r'
    assert jca.normalize(line) == line[:-1]
    assert jca.normalize("x\r") == "x"
    assert jca.normalize(b" a \r") == b" a "      # 空格不能被顺手 strip 掉
    assert jca.normalize(b"a\r\r") == b"a"        # 多连 \r 一并剥


def test_normalize_is_idempotent_and_type_strict():
    once = jca.normalize(b'{"a":1}\r')
    assert jca.normalize(once) == once
    with pytest.raises(TypeError):
        jca.normalize(123)


# ---------------------------------------------------------------- 分类与偏移
def test_mixed_file_classification_and_offsets(tmp_path):
    p = tmp_path / "journal.jsonl"
    p.write_bytes(b'{"ts":"2026-12-07T10:00:00"}\n'
                  b'{"ts":"2026-12-07T11:00:00"}\r\n'
                  b'{"ts":"2026-12-07T12:00:00"}\r\n'
                  b'legacy\rcr\n'
                  b'{"ts":"2026-12-07T13:00:00"}')
    st = jca.audit_file(p)
    assert st["unchanged"] is True
    assert (st["lf"], st["crlf"], st["eof_no_term"]) == (2, 2, 1)
    assert st["bare_cr_lines"] == 1 and st["bare_cr_total"] == 1
    assert st["mixed"] is True
    assert abs(st["crlf_ratio"] - 0.5) < 1e-9

    raw = p.read_bytes()
    recs = jca.split_records(raw)
    assert [r.term for r in recs] == ["LF", "CRLF", "CRLF", "LF", "EOF"]
    for r in recs:
        assert raw[r.start:r.end].rstrip(b"\r") == r.body
        assert r.end <= len(raw)
    assert recs[-1].end == len(raw)
    # 相邻行的偏移首尾相接：end 不含 \n，下一行 start = end + 1
    assert all(recs[i + 1].start == recs[i].end + 1 for i in range(len(recs) - 1))


def test_timeline_first_cr_and_hourly_drift(tmp_path):
    p = tmp_path / "journal.jsonl"
    p.write_bytes((b'{"ts":"2026-12-07T09:00:00","a":1}\n'
                   b'{"ts":"2026-12-07T10:00:00","a":2}\r\n'
                   b'{"ts":"2026-12-07T10:30:00","a":3}\n'
                   b'{"ts":"2026-12-07T11:00:00","a":4}\r\n'))
    st = jca.audit_bytes(p.read_bytes())
    assert st["first_cr"]["lineno"] == 2
    assert st["first_cr"]["ts"] == "2026-12-07T10:00:00"
    assert st["last_cr"]["lineno"] == 4
    hours = {h["hour"]: h for h in st["hours"]}
    assert hours["2026-12-07T10"]["crlf"] == 1 and hours["2026-12-07T10"]["lf"] == 1
    assert hours["2026-12-07T09"]["lf"] == 1
    assert st["tail_lf_streak"] == 0     # 末行还是 CRLF


def test_sha_divergence_is_one_byte():
    raw = b'{"ts":"2026-12-07T10:00:00"}\r\n'
    div = jca.sha_divergence(raw)
    assert div["lineno"] == 1
    assert div["len_with_cr"] == div["len_without_cr"] + 1
    assert div["sha_with_cr"] != div["sha_without_cr"]
    assert div["equal"] is False


# ---------------------------------------------------------------- 踩坑清单
def test_pycache_and_venv_not_scanned(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "audit.py").write_text(
        'lines = raw.split(b"\\n")\nprint("journal")\n', encoding="utf-8")
    for junk in ("__pycache__", ".venv"):
        d = tmp_path / "scripts" / junk
        d.mkdir()
        (d / "ghost.py").write_text('x = raw.split(b"\\n")  # journal\n', encoding="utf-8")
    files = [p.as_posix() for p in jca.iter_py_files(tmp_path)]
    assert any("audit.py" in f for f in files)
    assert not any("ghost.py" in f for f in files)
    rows = jca.risky_tools(tmp_path)
    assert [r["path"] for r in rows] == ["scripts/audit.py"]


@pytest.mark.parametrize("src,verdict", [
    ('x = raw.split(b"\\n")  # journal\n', "RISK"),                                  # 裸切，不剥 \r
    ('x = raw.split(b"\\n")\ny = l.rstrip("\\r")  # journal\n', "HANDLED"),          # 显式剥
    ('for line in open("j.jsonl").read_text().splitlines():  # journal\n', "SAFE"),  # splitlines
    ('def line_sha256(l):\n    return hashlib.sha256(l.rstrip("\\n"))  # journal\n',
     "RISK_HASH"),                                                                   # 只剥 \n
    ('x = raw.split(b"\\r\\n")  # journal\n', "RISK"),                               # 按 CRLF 切
])
def test_classify_source_verdicts(src, verdict):
    assert jca.classify_source(src)[0] == verdict


def test_read_only_contract(tmp_path):
    p = tmp_path / "journal.jsonl"
    body = b'{"ts":"2026-12-07T10:00:00"}\r\n{"ts":"2026-12-07T11:00:00"}\n'
    p.write_bytes(body)
    st = jca.audit_file(p)
    assert st["unchanged"] is True and st["crlf"] == 1 and st["lf"] == 1
    assert p.read_bytes() == body          # 一个字节都没改

    missing = jca.audit_file(tmp_path / "nope.jsonl")
    assert missing["error"] and missing["unchanged"] is None


def test_drill_passes_and_cleans_up(capsys):
    result = jca.drill(verbose=True)
    assert result["ok"] is True
    assert all(c["ok"] for c in result["checks"])
    assert not (ROOT / "data" / "probe" / "journal_cr_drill.jsonl").exists()
