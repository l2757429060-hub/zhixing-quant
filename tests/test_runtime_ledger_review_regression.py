"""tests/test_runtime_ledger_review_regression.py — q-753。

q-714 把 ops/queue.json / ops/backlog.json 撤出索引并写进 .gitignore 之后，
复核口径要能守住两件事：

1. 脏工作区里只剩运行态（runtime）改动时，review.findings 不许再出 WARN——
   两条取数分支各钉一例：注入 report（纯函数路径）与真跑 triage（集成路径）；
2. 撤出只改索引，本机账本文件仍在，归因器照旧可读（否则复核会退化成全 unknown）。
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from ops import review as rv


def _ev(dirty, day="2026-12-08"):
    """最小事件：一条小提交 + 给定脏文件 + 当天有决策留痕（排除无关 WARN）。"""
    return {
        "day": day,
        "commits": [{
            "hash": "abc1234", "time": "10:00", "subject": "x", "parents": ["p"],
            "files": [{"path": "ops/foo.py", "add": 5, "del": 1}], "adds": 5, "dels": 1,
        }],
        "dirty": dirty,
        "decisions_today": 1,
    }


def _dirty_warns(items):
    return [text for level, text in items if level == "WARN" and "工作区" in text]


def test_findings_runtime_only_dirty_with_injected_report_has_no_warn(monkeypatch):
    """分支一：报告由调用方注入（单测不碰真仓）——运行态改动不出 WARN。"""
    report = {"items": [
        {"path": "ops/queue.json", "categ": "runtime"},
        {"path": "ops/backlog.json", "categ": "runtime"},
    ]}
    monkeypatch.setattr(rv, "workspace_dirty_report", lambda *a, **k: report)

    ev = _ev([" M ops/queue.json", " M ops/backlog.json"])
    items = rv.findings(ev)
    assert rv.verdict(items) == "PASS"
    assert _dirty_warns(items) == []


@pytest.fixture()
def repo(tmp_path):
    """带真实 triage 模块的临时仓：queue/backlog 已跟踪，之后只改内容（脏）。"""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "ops").mkdir()
    (tmp_path / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")  # 别让 import 的字节码当脏文件
    shutil.copy(rv.ROOT / "ops" / "workspace_triage.py", tmp_path / "ops" / "workspace_triage.py")
    for name in ("queue.json", "backlog.json"):
        (tmp_path / "ops" / name).write_text('{"items": []}', encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=tmp_path, check=True)
    for name in ("queue.json", "backlog.json"):
        (tmp_path / "ops" / name).write_text('{"items": [], "seq": 1}', encoding="utf-8")
    return tmp_path


def test_findings_runtime_only_dirty_with_real_triage_has_no_warn(repo):
    """分支二：不注入，真跑 triage（走 workspace_dirty_report）——同样不出 WARN。"""
    ev = _ev([" M ops/queue.json", " M ops/backlog.json"])
    items = rv.findings(ev, root=repo)
    assert rv.verdict(items) == "PASS"
    assert _dirty_warns(items) == []

    view = rv.dirty_buckets(ev, root=repo)
    assert view["degraded"] is False
    assert view["counts"]["runtime"] == 2
    assert view["counts"]["orphan"] == 0 and view["counts"]["unknown"] == 0
