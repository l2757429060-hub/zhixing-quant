"""tests/test_push_guard_outbox_line.py — q-796 `push_guard --status` 的 OUTBOX 行

要钉死四件事：
1. 空目录打 `OUTBOX 0 组`，不报错、不写盘；
2. 组数/文件数/最老小时/超 24h/需人工全部与 `scripts/push_outbox_triage.py` 的
   build_result 同源（同一结构），与 `--json` 落盘的计数逐项相等；
3. 三种积压形态读数正确：有积压未到期 / 超 24h / 需人工标记；
4. OUTBOX 只展示，**不改** `--status` 原有的 rc 0/1/2 语义。
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


pg = _load(ROOT / "ops" / "push_guard.py", "push_guard_outbox_under_test")
pot = _load(ROOT / "scripts" / "push_outbox_triage.py", "push_outbox_triage_under_test")

NOW = datetime(2026, 12, 8, 4, 0, 0)


def _head_sha() -> str:
    import subprocess

    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                         capture_output=True, text=True, encoding="utf-8")
    return (out.stdout or "").strip()


def _write(tmp_path: Path, name: str, **over) -> Path:
    base = {
        "remote": "github", "branch": "main", "sha": _head_sha(),
        "reason": "NETWORK_DOWN", "needs_human": False, "retry_count": 0,
        "last_try": "2026-12-08T02:00:00", "created_at": "2026-12-08T02:00:00",
        "detail": "直连失败", "attempts": [{"via": "direct", "rc": 128, "output": "x"}],
    }
    base.update(over)
    p = tmp_path / name
    p.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    return p


FIELD_RE = re.compile(r"组数=(\d+)|OUTBOX 0 组")
NUM_RE = re.compile(r"文件=(\d+) 最老=([^\s]+) 超24h=(\d+) 需人工=(\d+)")


def _numbers(line: str) -> dict:
    groups = 0 if "OUTBOX 0 组" in line else int(FIELD_RE.search(line).group(1))
    m = NUM_RE.search(line)
    assert m, line
    return {"groups": groups, "files": int(m.group(1)), "oldest": m.group(2),
            "overdue": int(m.group(3)), "human": int(m.group(4))}


def _counts_from_result(result: dict) -> dict:
    rows = result["rows"]
    oldest = max((r["age_h"] for r in rows if r["age_h"] is not None), default=None)
    return {"groups": result["groups"], "files": result["files"],
            "oldest": "-" if oldest is None else f"{oldest:.1f}h",
            "overdue": sum(1 for r in rows if r["overdue"]),
            "human": sum(1 for r in rows if r["needs_human"])}


# ---------------------------------------------------------------- 1 空目录

def test_empty_dir_prints_zero_group(tmp_path, capsys):
    _pg_print = pg._print_outbox(tmp_path / "missing", NOW)
    assert _pg_print is not None and _pg_print["groups"] == 0
    out = capsys.readouterr().out
    assert "OUTBOX 0 组" in out
    nums = _numbers(out)
    assert nums["files"] == 0 and nums["overdue"] == 0 and nums["human"] == 0


# ---------------------------------------------------------------- 2 三种形态

def test_backlog_not_overdue(tmp_path, capsys):
    _write(tmp_path, "20261208_020000_" + _head_sha()[:8] + "_github.json")
    reading = pg._print_outbox(tmp_path, NOW)
    out = capsys.readouterr().out
    nums = _numbers(out)
    assert reading["groups"] == 1
    assert nums == {"groups": 1, "files": 1, "oldest": "2.0h", "overdue": 0, "human": 0}


def test_overdue_counts_as_human(tmp_path, capsys):
    _write(tmp_path, "20261207_010000_" + _head_sha()[:8] + "_github.json",
           created_at="2026-12-07T01:00:00", last_try="2026-12-07T01:00:00")
    pg._print_outbox(tmp_path, NOW)
    out = capsys.readouterr().out
    nums = _numbers(out)
    assert nums["groups"] == 1 and nums["overdue"] == 1 and nums["human"] == 1
    assert nums["oldest"] == "27.0h"


def test_flag_needs_human_without_overdue(tmp_path, capsys):
    _write(tmp_path, "20261208_020000_" + _head_sha()[:8] + "_github.json",
           needs_human=True)
    pg._print_outbox(tmp_path, NOW)
    nums = _numbers(capsys.readouterr().out)
    assert nums["overdue"] == 0 and nums["human"] == 1


# ---------------------------------------------------------------- 3 与 triage --json 同源

def test_parity_with_triage_json(tmp_path, capsys):
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    _write(outbox, "20261208_020000_" + _head_sha()[:8] + "_github.json")
    _write(outbox, "20261207_010000_" + _head_sha()[:8] + "_backup.json",
           branch="backup/x", created_at="2026-12-07T01:00:00",
           last_try="2026-12-07T01:00:00", reason="NETWORK_UNREACHABLE")
    json_path = tmp_path / "triage.json"
    rc = pot.main(["--dir", str(outbox), "--now", "2026-12-08T04:00:00",
                   "--print", "--json", str(json_path)])
    capsys.readouterr()
    with json_path.open(encoding="utf-8") as fh:
        tri = json.load(fh)

    reading = pg.outbox_reading(outbox, NOW)
    line_nums = _numbers(pg.outbox_line(reading))
    assert line_nums == _counts_from_result(tri)
    assert line_nums["groups"] == tri["groups"] == reading["groups"]
    assert rc == tri["rc"] == 2


# ---------------------------------------------------------------- 4 不改 rc 语义

def _fake_divergence(state: str) -> dict:
    same = state == "same"
    return {"local_head": "a" * 40, "local_tree": "b" * 40,
            "remote_head": "a" * 40 if same else "c" * 40,
            "remote_tree": "b" * 40 if same else "d" * 40,
            "state": state, "error": "" if same else "boom",
            "ahead": 1 if state == "diverge" else 0, "behind": 0, "forked": False,
            "baseline": "pushed_state", "baseline_local": "a" * 40,
            "baseline_remote": "a" * 40}


@pytest.mark.parametrize("state,expected", [("same", 0), ("diverge", 1), ("unknown", 2)])
def test_status_rc_unchanged_by_outbox(monkeypatch, capsys, tmp_path, state, expected):
    monkeypatch.setattr(pg, "divergence", lambda: _fake_divergence(state))
    monkeypatch.setattr(pg, "ref_drift", lambda: {"ahead": 0, "behind": 0, "ref": "a" * 40})
    monkeypatch.setattr(pg, "OUTBOX_DIR", tmp_path)
    monkeypatch.setattr(pg, "BACKLOG_SUMMARY",
                        {"oldest": None, "total": 0, "age_seconds": 0, "by_line": {}})
    _write(tmp_path, "20261207_010000_" + _head_sha()[:8] + "_github.json",
           created_at="2026-12-07T01:00:00", last_try="2026-12-07T01:00:00")
    rc = pg._cmd_status_body(align=False)
    out = capsys.readouterr().out
    assert rc == expected
    assert "OUTBOX 组数=1" in out and "超24h=1" in out
