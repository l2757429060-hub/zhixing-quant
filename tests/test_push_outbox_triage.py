"""tests/test_push_outbox_triage.py — outbox 推送积压分诊（q-758）的单测。

守七件事：1 空目录 rc=0；2 单条未到期 rc=1；3 单条超 24h rc=2；4 自带 needs_human 也 rc=2；
5 提交不在 HEAD（缺失/orphan/读不出/缺 sha）rc=2 且状态点明；6 同一 sha 跨车道归并成一组；
7 只读：扫一遍 + 出报告，outbox 文件字节一个都不变。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pytest

from scripts import push_outbox_triage as pot

NOW = datetime(2026, 12, 8, 4, 0, 0)
ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "data" / "outbox" / "push"


def _resolver(state: str = "in_head"):
    return lambda sha: {"state": state, "commit_at": "2026-12-07 18:14:14 +0800",
                        "subject": f"subject of {sha[:8]}", "error": ""}


def _write(tmp_path: Path, name: str, **over) -> Path:
    base = {
        "remote": "github", "branch": "main", "sha": "a" * 40,
        "reason": "NETWORK_DOWN", "needs_human": False, "retry_count": 0,
        "last_try": "2026-12-08T02:00:00", "created_at": "2026-12-08T02:00:00",
        "detail": "直连失败", "attempts": [{"via": "direct", "rc": 128, "output": "x"}],
    }
    base.update(over)
    p = tmp_path / name
    p.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    return p


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- rc 分级

def test_missing_dir_is_clear(tmp_path, capsys):
    assert pot.main(["--dir", str(tmp_path / "nope"), "--print"], resolver=_resolver()) == 0
    assert "files=0 groups=0" in capsys.readouterr().out


def test_empty_dir_is_clear(tmp_path):
    assert pot.main(["--dir", str(tmp_path), "--print"], resolver=_resolver()) == 0


def test_single_not_overdue_is_backlog(tmp_path, capsys):
    _write(tmp_path, "20261208_020000_aaaaaaaa_github.json")
    rc = pot.main(["--dir", str(tmp_path), "--print", "--now", "2026-12-08T04:00:00"],
                  resolver=_resolver())
    out = capsys.readouterr().out
    assert rc == 1
    assert "verdict=BACKLOG" in out
    assert "remain=22.0h" in out          # 02:00 + 24h - 04:00
    assert "state=in_head" in out


def test_single_overdue_is_human(tmp_path, capsys):
    _write(tmp_path, "20261207_010000_aaaaaaaa_github.json",
           created_at="2026-12-07T01:00:00", last_try="2026-12-07T01:00:00")
    rc = pot.main(["--dir", str(tmp_path), "--print", "--now", "2026-12-08T04:00:00"],
                  resolver=_resolver())
    out = capsys.readouterr().out
    assert rc == 2
    assert "verdict=HUMAN" in out
    assert "remain=-3.0h" in out
    assert "超 24h" in out


def test_needs_human_flag_escalates_before_deadline(tmp_path):
    _write(tmp_path, "20261208_020000_aaaaaaaa_github.json", needs_human=True)
    assert pot.main(["--dir", str(tmp_path), "--print", "--now", "2026-12-08T04:00:00"],
                    resolver=_resolver()) == 2


@pytest.mark.parametrize("state", ["missing", "orphan", "unknown"])
def test_bad_commit_states_are_human(tmp_path, capsys, state):
    _write(tmp_path, "20261208_020000_aaaaaaaa_github.json")
    rc = pot.main(["--dir", str(tmp_path), "--print", "--now", "2026-12-08T04:00:00"],
                  resolver=_resolver(state))
    out = capsys.readouterr().out
    assert rc == 2
    assert pot.STATE_LABEL[state] in out


def test_invalid_json_is_human_and_not_silently_dropped(tmp_path, capsys):
    (tmp_path / "20261208_020000_bad_github.json").write_text("{not json", encoding="utf-8")
    rc = pot.main(["--dir", str(tmp_path), "--print"], resolver=_resolver())
    out = capsys.readouterr().out
    assert rc == 2 and "files=1" in out
    result = pot.build_result(pot.scan_dir(tmp_path), NOW, _resolver())
    assert result["rows"][0]["state"] == "unreadable"


def test_short_or_empty_sha_is_no_sha(tmp_path):
    _write(tmp_path, "20261208_020000_x_github.json", sha="abc")
    result = pot.build_result(pot.scan_dir(tmp_path), NOW, _resolver())
    assert result["rows"][0]["state"] == "no_sha"
    assert result["rc"] == 2


# ---------------------------------------------------------------- 归并与时间

def test_same_sha_two_lanes_grouped_once(tmp_path):
    _write(tmp_path, "20261207_184817_2c6b3e9d_github.json", sha="2c6b3e9dd5d169a",
           branch="backup/2026-12-07-1848-2c6b3e9", reason="NETWORK_DOWN",
           created_at="2026-12-07T18:48:17")
    _write(tmp_path, "20261207_184825_2c6b3e9_github.json", sha="2c6b3e9dd5d169a",
           branch="main", reason="NETWORK_UNREACHABLE", needs_human=True,
           created_at="2026-12-07T18:48:25")
    result = pot.build_result(pot.scan_dir(tmp_path), NOW, _resolver())
    assert result["files"] == 2 and result["groups"] == 1
    row = result["rows"][0]
    assert row["sha8"] == "2c6b3e9d"
    assert row["lanes"] == ["backup", "main"]
    assert row["reasons"] == ["NETWORK_DOWN", "NETWORK_UNREACHABLE"]
    assert len(row["files"]) == 2
    assert row["needs_human_flag"] is True
    # 归并取最早建时：18:48:17 而不是 18:48:25
    assert row["created_at"] == "2026-12-07T18:48"


def test_falls_back_to_filename_then_last_try(tmp_path):
    a = _write(tmp_path, "20261207_181432_aaaaaaaa_github.json", created_at="", last_try="")
    b = _write(tmp_path, "no-stamp_bbbbbbbb_github.json",
               sha="b" * 40, created_at="", last_try="2026-12-07T20:00:00")
    entries = pot.scan_dir(tmp_path)
    by_file = {e.file: e for e in entries}
    assert by_file[a.name].created_at_source == "filename"
    assert by_file[a.name].created_at == datetime(2026, 12, 7, 18, 14, 32)
    assert by_file[b.name].created_at_source == "last_try"
    assert by_file[b.name].created_at == datetime(2026, 12, 7, 20, 0, 0)


def test_unknown_created_at_stays_unknown(tmp_path):
    _write(tmp_path, "no-stamp_aaaaaaaa_github.json", created_at="", last_try="")
    result = pot.build_result(pot.scan_dir(tmp_path), NOW, _resolver())
    assert result["rows"][0]["created_at_source"] == "unknown"
    assert result["rows"][0]["age_h"] is None
    assert result["rc"] != 0            # 算不出了期 → 不能当「未到期」放行


# ---------------------------------------------------------------- 只读与报告

def test_read_only_and_report_written(tmp_path, capsys):
    files = [_write(tmp_path, "20261207_184817_2c6b3e9d_github.json", sha="2c6b3e9dd5d169a",
                    branch="backup/x", created_at="2026-12-07T18:48:17"),
             _write(tmp_path, "20261208_020000_aaaaaaaa_github.json", sha="a" * 40)]
    before = {f.name: _sha(f) for f in files}
    report = tmp_path / "out" / "triage.md"
    rc = pot.main(["--dir", str(tmp_path), "--report", str(report),
                   "--now", "2026-12-08T04:00:00"], resolver=_resolver())
    assert rc == 1
    assert {f.name: _sha(f) for f in files} == before
    text = report.read_text(encoding="utf-8")
    assert "按提交／车道归类" in text and "已在本地 HEAD" in text
    assert "2c6b3e9d" in text and "距 24h 剩 h" in text
    assert "1 已推送到远端" not in text  # 口径必须带否定：in_head ≠ 上云
    assert "不等于" in text or "≠" in text


def test_json_sidecar(tmp_path):
    _write(tmp_path, "20261208_020000_aaaaaaaa_github.json")
    out = tmp_path / "res.json"
    pot.main(["--dir", str(tmp_path), "--print", "--json", str(out),
              "--now", "2026-12-08T04:00:00"], resolver=_resolver())
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["files"] == 1 and data["groups"] == 1 and data["rc"] == 1
    assert data["urgent_hours"] == 24.0


# ---------------------------------------------------------------- 真实核验

def test_real_repo_head_resolves_in_head():
    head = pot.head_sha()
    assert head
    info = pot.resolve_commit_state(head)
    assert info["state"] == "in_head"


def test_real_outbox_snapshot_stable_and_classified(capsys):
    if not REAL_DIR.is_dir():
        pytest.skip("本机没有 outbox 目录")
    files = sorted(REAL_DIR.glob("*.json"))
    before = {f.name: _sha(f) for f in files}
    rc = pot.main(["--dir", str(REAL_DIR), "--print"])
    out = capsys.readouterr().out
    assert {f.name: _sha(f) for f in files} == before   # 跑完一个字节都没变
    assert f"files={len(files)}" in out
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8-sig"))
        assert data["sha"][:8] in out or data["sha"][:7] in out
    assert rc in (0, 1, 2)
