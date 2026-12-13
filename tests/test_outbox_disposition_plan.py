"""tests/test_outbox_disposition_plan.py — outbox 逐组处置清单（q-805）的单测。

守这几件事：1 内容未被推送覆盖 → 重放（rc 0）；2 已被后续推送覆盖 → 归档（rc 0）；
3 积压产生前就已上云 → 重复积压归档；4 无推送基线 → 重放且要求先 --status；
5 记录读不出 / 提交不在本地 → 需人工（rc 1）；6 outbox 目录读不出 → rc 2；
7 同一 sha 跨车道归并成一组且 backup 车道有提示；8 只读：跑完 outbox 文件字节一个都不变；
9 报告真的落盘并含三类处置列。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import outbox_disposition_plan as odp

NOW = "2026-12-08T05:00:00"
ROOT = Path(__file__).resolve().parents[1]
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


def _pushed(path: Path, local_head: str, at: str, remote_head: str = "c" * 40) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"local_head": local_head, "remote_head": remote_head, "at": at}),
                    encoding="utf-8")
    return path


def _state_path(tmp_path: Path) -> Path:
    """基线放扫描目录之外，否则它自己会被当成一条 outbox 记录。"""
    return tmp_path.with_name(tmp_path.name + "_state") / "pushed_state.json"


def _resolver(state: str = "in_head"):
    return lambda sha: {"state": state, "commit_at": "2026-12-07 18:14:14 +0800",
                        "subject": f"subject of {sha[:8]}", "error": ""}


def _sha_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(tmp_path: Path, *extra: str, pinned: str = NOW,
         resolver=None, ancestor=None, pushed_at: str | None = "2026-12-08T03:00:00") -> int:
    """扫 tmp 下的 outbox，基线默认写成 SHA_B @2026-12-08T03:00（放在扫描目录之外）；ancestor 由用例给。"""
    pushed = _state_path(tmp_path)
    if pushed_at is not None:
        _pushed(pushed, SHA_B, pushed_at)
    argv = ["--dir", str(tmp_path), "--pushed-state", str(pushed), "--print", "--now", pinned,
            *extra]
    return odp.main(argv, resolver=resolver or _resolver(), ancestor=ancestor)


# ---------------------------------------------------------------- 三类处置

def test_uncovered_commit_is_replay(tmp_path, capsys):
    """本地有、但不是上次推送 local_head 的祖先 → 重放（内容还没送出去）。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    rc = _run(tmp_path, ancestor=lambda sha, ref: False)
    out = capsys.readouterr().out
    assert rc == 0
    assert "REPLAY" in out
    assert "replay 1" not in out  # 汇总行用的是中文计数
    assert "重放 1 / 归档 0 / 需人工 0" in out


def test_covered_commit_is_archive(tmp_path, capsys):
    """已被后续推送覆盖（提交是 local_head 的祖先）→ 归档，理由带推送时刻。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    rc = _run(tmp_path, ancestor=lambda sha, ref: True)
    out = capsys.readouterr().out
    assert rc == 0
    assert "ARCHIVE" in out
    assert "2026-12-08T03:00" in out
    assert "重放 0 / 归档 1 / 需人工 0" in out


def test_stale_duplicate_archive_when_push_predates_record(tmp_path, capsys):
    """推送发生在积压记录之前 → 重复积压，仍归档，但理由不能写成「后续推送」。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json", created_at="2026-12-08T04:00:00")
    rc = _run(tmp_path, ancestor=lambda sha, ref: True, pushed_at="2026-12-08T02:00:00")
    out = capsys.readouterr().out
    assert rc == 0
    assert "重复积压" in out
    assert "上次推送（2026-12-08T02:00）推的" not in out


def test_no_push_baseline_is_replay_with_status_confirm(tmp_path, capsys):
    """没有可用的 .git/pushed_state.json：按「下次推送会带上」判重放，并要求先看 --status。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    report = tmp_path / "plan.md"
    state = _state_path(tmp_path)
    rc = odp.main(["--dir", str(tmp_path), "--pushed-state", str(state), "--now", NOW,
                   "--report", str(report)], resolver=_resolver())
    out = capsys.readouterr().out
    text = report.read_text(encoding="utf-8")
    assert rc == 0
    assert "REPLAY" in out
    assert "无基线" in out
    assert "--status" in text


# ---------------------------------------------------------------- 需人工 / rc 分级

def test_unreadable_record_is_human(tmp_path, capsys):
    """写坏的 JSON 判不出对应提交 → 需人工，rc=1。"""
    (tmp_path / "20261208_010000_deadbeef_github.json").write_text("{ bad json", encoding="utf-8")
    rc = _run(tmp_path)
    out = capsys.readouterr().out
    assert rc == 1
    assert "HUMAN" in out
    assert "需人工 1" in out


def test_missing_commit_object_is_human(tmp_path, capsys):
    """提交对象不在本地仓库 → 需人工（内容只剩文本，不能重放），rc=1。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    rc = _run(tmp_path, resolver=_resolver("missing"))
    out = capsys.readouterr().out
    assert rc == 1
    assert "HUMAN" in out


def test_orphan_commit_is_human(tmp_path, capsys):
    """对象在但不在 HEAD 链上 → 需人工，理由点明只能重放内容。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    rc = _run(tmp_path, resolver=_resolver("orphan"))
    assert rc == 1
    assert "只能人工重放内容" in capsys.readouterr().out


def test_unreadable_dir_is_rc2(tmp_path, capsys):
    """outbox 目录不存在／读不出 → rc=2，且不写任何报告。"""
    report = tmp_path / "should_not_exist.md"
    rc = odp.main(["--dir", str(tmp_path / "nope"), "--report", str(report), "--print", "--now", NOW],
                  resolver=_resolver())
    out = capsys.readouterr().out
    assert rc == 2
    assert "UNREADABLE" in out
    assert not report.exists()


# ---------------------------------------------------------------- 归并 / 车道 / 只读

def test_same_sha_across_lanes_is_one_group_with_backup_hint(tmp_path, capsys):
    """同一提交两车道两条记录 → 一组；backup 车道要在确认项里提醒别动 main。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    _write_entry(tmp_path, "20261208_010500_aaaaaaaa_github.json",
                 branch="backup/2026-12-08-0100-aaaa", reason="NETWORK_UNREACHABLE")
    rc = _run(tmp_path, ancestor=lambda sha, ref: False)
    out = capsys.readouterr().out
    assert rc == 0
    assert "groups=1" in out
    assert "重放 1 / 归档 0 / 需人工 0" in out
    report = tmp_path / "plan.md"
    odp.main(["--dir", str(tmp_path), "--pushed-state", str(_state_path(tmp_path)),
              "--now", NOW, "--report", str(report)], resolver=_resolver(),
             ancestor=lambda sha, ref: False)
    assert "backup/* 分支" in report.read_text(encoding="utf-8")


def test_read_only_outbox_bytes_unchanged(tmp_path):
    """只出建议：跑完 outbox 文件字节一个都不变。"""
    p1 = _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    p2 = _write_entry(tmp_path, "20261208_010500_aaaaaaaa_github.json", branch="backup/x")
    before = {p.name: _sha_bytes(p) for p in (p1, p2)}
    rc = _run(tmp_path, ancestor=lambda sha, ref: True)
    after = {p.name: _sha_bytes(p) for p in (p1, p2)}
    assert rc == 0
    assert before == after
    assert sorted(x.name for x in tmp_path.iterdir() if x.suffix == ".json") == sorted(before)


def test_report_written_with_all_three_columns(tmp_path):
    """报告真落盘，含三类处置的中文列名与证据行。"""
    _write_entry(tmp_path, "20261208_010000_aaaaaaaa_github.json")
    _pushed(_state_path(tmp_path), SHA_B, "2026-12-08T03:00:00")
    report = tmp_path / "out" / "plan.md"
    rc = odp.main(["--dir", str(tmp_path), "--pushed-state", str(tmp_path / "pushed_state.json"),
                   "--now", NOW, "--report", str(report)], resolver=_resolver(),
                  ancestor=lambda sha, ref: True)
    text = report.read_text(encoding="utf-8")
    assert rc == 0
    assert "## 一、逐组处置" in text
    for word in ("重放", "归档", "需人工"):
        assert word in text
    assert "本地状态" in text and "证据" in text
