"""tests/test_watchdog_guard.py — watchdog 与 guard 的职责边界。

- watchdog 只做定时探活并调 guard，**自己不抢锁、不自行拉起**：guard 文件缺失时
  只报 error/unknown，不走旧的 dispatcher.revive 兜底（那等于巡检器自己双开）。
- guard `--once` 的结构化结论（status / why / gate / instances）原样透传进快照。

全部打桩，不起子进程、不读真实队列。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_guard_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()


def test_guard_missing_does_not_revive(monkeypatch, tmp_path):
    """guard 缺失：watchdog 不许自己 import dispatcher.revive 兜底拉起。"""
    monkeypatch.setattr(wd, "ROOT", tmp_path)
    calls: list = []

    def _run(*a, **k):
        calls.append(a)
        raise AssertionError("guard 缺失时不该再调子进程")

    monkeypatch.setattr(wd.subprocess, "run", _run)
    res = wd.dispatcher_state_safe()
    assert res["status"] == "error"
    assert "不自行拉起" in res["why"]
    assert calls == []


def test_guard_result_passthrough(monkeypatch, tmp_path):
    """guard --once 的 status/why/gate/instances 原样进快照。"""
    monkeypatch.setattr(wd, "ROOT", tmp_path)
    (tmp_path / "ops").mkdir()
    (tmp_path / "ops" / "dispatcher_guard.py").write_text("# stub", encoding="utf-8")
    payload = {
        "status": "waiting",
        "why": "旧实例仍在 claim，等待 drain",
        "age_s": 30,
        "pid": 222,
        "instances": 1,
        "instance_conflicts": [],
        "gate": {"ok": False, "gone": False, "mode": "old-alive", "in_progress": 5,
                 "reason": "旧实例仍在 claim"},
    }

    class FakeProc:
        returncode = 0
        stdout = json.dumps(payload)
        stderr = ""

    monkeypatch.setattr(wd.subprocess, "run", lambda *a, **k: FakeProc())
    res = wd.dispatcher_state_safe()
    assert res["status"] == "waiting"
    assert res["why"] == payload["why"]
    assert res["gate"] == payload["gate"]
    assert res["instances"] == 1
