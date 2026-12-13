#!/usr/bin/env python3
"""tests/test_push_verify_mismatch_triage.py — q-873 四类归因单测

- classify_record 纯判定四类 + unknown；
- triage 用注入 inspector，不跑真 git；
- 缺远端 sha / 单边缺失归 unknown，不许瞎猜；
- run() 在 verify unknown 时 rc=2（用 monkeypatch 顶掉 verify_blobs）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "push_verify_mismatch_triage.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("_push_verify_triage", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


T = load_mod()


def test_uncommitted_local():
    assert T.classify_record({"head": "aaaa", "remote": "aaaa", "dirty": True}) == "uncommitted_local"


def test_remote_older():
    assert T.classify_record({"head": "bbbb", "remote": "aaaa", "dirty": False,
                              "remote_in_history": True}) == "remote_older"


def test_both_changed_when_remote_blob_not_in_history():
    assert T.classify_record({"head": "cccc", "remote": "aaaa", "dirty": False,
                              "remote_in_history": False}) == "both_changed"


def test_both_changed_when_dirty_and_head_differs():
    assert T.classify_record({"head": "cccc", "remote": "aaaa", "dirty": True,
                              "remote_in_history": True}) == "both_changed"


def test_unknown_for_missing_side_or_error():
    assert T.classify_record({"side": "missing-remote", "remote": ""}) == "unknown"
    assert T.classify_record({"side": "missing-local", "remote": ""}) == "unknown"
    assert T.classify_record({"error": "git status rc=128", "head": "a", "remote": "b"}) == "unknown"
    assert T.classify_record({"head": "", "remote": "aaaa"}) == "unknown"


def test_triage_uses_inspector_and_labels():
    mismatches = [
        {"path": "a.py", "side": "blob", "local": "aaaaaaaa", "remote": "11111111"},
        {"path": "b.py", "side": "blob", "local": "bbbbbbbb", "remote": "22222222"},
        {"path": "c.py", "side": "blob", "local": "cccccccc", "remote": "33333333"},
        {"path": "d.py", "side": "missing-remote", "local": "dddddddd"},
    ]
    table = {
        "a.py": {"head": "11111111", "remote": "11111111", "dirty": True},
        "b.py": {"head": "99999999", "remote": "22222222", "dirty": False,
                 "remote_in_history": True},
        "c.py": {"head": "88888888", "remote": "33333333", "dirty": False,
                 "remote_in_history": False},
    }
    rows = T.triage(mismatches, inspector=lambda p, r: dict(table[p], path=p, remote=r))
    assert [x["verdict"] for x in rows] == ["uncommitted_local", "remote_older",
                                            "both_changed", "unknown"]
    assert rows[0]["label"] == "本机未提交"


def test_run_verify_unknown_rc2(monkeypatch):
    class FakeGuard:
        @staticmethod
        def verify_blobs():
            return {"state": "unknown", "error": "远端取不到"}

    monkeypatch.setattr(T, "load_guard", lambda: FakeGuard)
    res = T.run()
    assert res["rc"] == 2 and res["rows"] == []
