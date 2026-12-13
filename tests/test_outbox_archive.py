"""tests/test_outbox_archive.py — outbox 归档安全子命令（q-820）的单测。

守这几件事：1 dry-run 一个文件都不动、不建 archive 目录；2 --apply 只搬 archive 组，
replay 组留在原地；3 human 组拒绝搬动；4 搬完 outbox 计数下降、archive 计数上升、
journal 追加一行（actor/文件名单）；5 每组处置类别都打印（归档/重放/需人工）；
6 目录读不出 → rc=2。
"""
from __future__ import annotations

import json
from pathlib import Path

from ops import outbox_archive as oa

NOW = "2026-12-08T05:00:00"
SHA_A = "a" * 40
SHA_B = "b" * 40


def _write_entry(dir_path: Path, name: str, **over) -> Path:
    base = {
        "remote": "github", "branch": "main", "sha": SHA_A,
        "reason": "NETWORK_DOWN", "needs_human": False, "retry_count": 0,
        "last_try": "2026-12-08T01:00:00", "created_at": "2026-12-08T01:00:00",
        "detail": "直连失败", "attempts": [{"via": "direct", "rc": 128, "output": "x"}],
    }
    base.update(over)
    p = dir_path / name
    p.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    return p


def _pushed(tmp_path: Path) -> Path:
    """基线文件放扫描目录之外，否则它自己会被当成一条 outbox 记录。"""
    p = tmp_path.with_name(tmp_path.name + "_state") / "pushed_state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"local_head": SHA_A, "remote_head": "c" * 40,
                             "at": "2026-12-08T03:00:00"}), encoding="utf-8")
    return p


def _resolver(state: str = "in_head"):
    return lambda sha: {"state": state, "commit_at": "2026-12-07 18:14:14 +0800",
                        "subject": f"subject of {sha[:8]}", "error": ""}


def _run(tmp_path: Path, *extra: str, apply: bool = False,
         resolver=None, ancestor=None) -> int:
    argv = ["--dir", str(tmp_path), "--archive-dir", str(tmp_path / "archive"),
            "--pushed-state", str(_pushed(tmp_path)), "--now", NOW, "--print", *extra]
    if apply:
        argv.append("--apply")
    if resolver is None and ancestor is None:
        # 默认：A 已随上次推送覆盖（归档），其余提交未覆盖（重放）
        resolver, ancestor = _resolver(), (lambda sha, ref: sha == SHA_A)
    return oa.main(argv, resolver=resolver, ancestor=ancestor)


def _journal_lines(tmp_path: Path) -> list[dict]:
    p = tmp_path / "journal.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------- dry-run

def test_dry_run_moves_nothing(tmp_path, capsys, monkeypatch):
    """默认 dry-run：只打印计划，文件不动、archive 目录不建、不写 journal。"""
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(tmp_path / "journal.jsonl"))
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    rc = _run(tmp_path)
    out = capsys.readouterr().out
    assert rc == 0
    assert "mode=DRY-RUN" in out
    assert "归档" in out and "→ 搬 1 个" in out
    assert (tmp_path / "20261208_010000_aaaaaaaa_github.json").exists()
    assert not (tmp_path / "archive").exists()
    assert _journal_lines(tmp_path) == []


# ---------------------------------------------------------------- 只搬 archive 组

def test_apply_moves_archive_only(tmp_path, capsys, monkeypatch):
    """--apply 只搬 archive 组；replay 组留在原地（搬走会丢记录）。"""
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(tmp_path / "journal.jsonl"))
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    _write_entry(tmp_path, "20261208_020000_bbbbbbbb_github.json", sha=SHA_B)
    rc = _run(tmp_path, apply=True)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "APPLIED moved=1" in out
    assert "重放" in out and "不动" in out
    assert (tmp_path / "archive" / "20261208_010000_aaaaaaaa_github.json").exists()
    assert not (tmp_path / "20261208_010000_aaaaaaaa_github.json").exists()
    assert (tmp_path / "20261208_020000_bbbbbbbb_github.json").exists()
    assert sorted(p.name for p in (tmp_path / "archive").glob("*.json")) == [
        "20261208_010000_aaaaaaaa_github.json"]


# ---------------------------------------------------------------- human 组拒动

def test_human_group_refused(tmp_path, capsys, monkeypatch):
    """记录缺 sha → human 组；--apply 拒绝搬动并保留文件，rc=1。"""
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(tmp_path / "journal.jsonl"))
    _write_entry(tmp_path, "20261208_030000_no_sha.json", sha="")
    rc = _run(tmp_path, apply=True)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "需人工" in out and "不动" in out
    assert (tmp_path / "20261208_030000_no_sha.json").exists()
    assert not (tmp_path / "archive").exists()


# ---------------------------------------------------------------- 计数 + journal

def test_counts_and_journal(tmp_path, monkeypatch):
    """搬完 outbox 计数下降、archive 计数上升；journal 一行记录 actor 与文件名单。"""
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(tmp_path / "journal.jsonl"))
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    _write_entry(tmp_path, "20261208_010100_aaaaaaaa_github.json")
    _write_entry(tmp_path, "20261208_030000_no_sha.json", sha="")
    rc = oa.main(
        ["--dir", str(tmp_path), "--archive-dir", str(tmp_path / "archive"),
         "--pushed-state", str(_pushed(tmp_path)), "--now", NOW, "--print",
         "--by", "q-820-test", "--apply"],
        resolver=_resolver(), ancestor=lambda sha, ref: sha == SHA_A)
    assert rc == 1  # 还有一条 human 组未处置
    assert oa.count_json(tmp_path) == 1
    assert oa.count_json(tmp_path / "archive") == 2
    lines = _journal_lines(tmp_path)
    assert len(lines) == 1
    rec = lines[0]
    assert rec["action"] == "outbox_archive"
    assert rec["actor"] == "q-820-test"
    assert "20261208_010000_aaaaaaaa_github.json" in rec["detail"]
    assert "20261208_010100_aaaaaaaa_github.json" in rec["detail"]


# ---------------------------------------------------------------- 三类类别都要打印

def test_prints_each_category(tmp_path, capsys):
    """归档/重放/需人工三类都要逐组打印，别只打印要搬的那类。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    _write_entry(tmp_path, "20261208_020000_bbbbbbbb_github.json", sha=SHA_B)
    _write_entry(tmp_path, "20261208_030000_no_sha.json", sha="")
    rc = _run(tmp_path, apply=False, resolver=_resolver(),
              ancestor=lambda sha, ref: sha == SHA_A)
    out = capsys.readouterr().out
    assert rc == 1
    assert "归档" in out
    assert "重放" in out
    assert "需人工" in out
    assert "计数：归档 1 组/1 文件" in out
    assert "重放 1 组/1 文件" in out
    assert "需人工 1 组/1 文件" in out


# ---------------------------------------------------------------- 目录读不出

def test_unreadable_dir(tmp_path, capsys):
    """outbox 目录不存在 → rc=2，不下任何结论。"""
    rc = oa.main(["--dir", str(tmp_path / "nope"), "--archive-dir",
                  str(tmp_path / "nope" / "archive")])
    out = capsys.readouterr().out
    assert rc == 2
    assert "UNREADABLE" in out or "读不出" in out
