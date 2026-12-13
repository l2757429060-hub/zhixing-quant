# -*- coding: utf-8 -*-
"""patrol 的锁视图只认 gitlock `status --json` 这一份口径（q-532）。

背景：q-514 把「json.loads 读文本锁」修成 patrol 自带文本解析，但巡逻手里仍握着第二套口径
——自己解析锁记录、自己抄 300/600 两个阈值、自己判 healthy/long_hold/stale/unreadable。
gitlock 早已给出唯一合同（q-515：LOCK_JSON_SCHEMA=1，state/reclaimable/thresholds 一次给全），
patrol 再判一遍就是下一次漂移的来源（实测三处各解析已经漂过两回）。
本文件钉住：
  ① 本地解析与阈值副本**不存在**（_parse_lock / _gitlock_thresholds / WARN_DEFAULT 全删）；
  ② 字段逐项来自 payload（含 thresholds），patrol 不拿 age 跟本地阈值比；
  ③ 真实 CLI 端到端：ASTOCK_GITLOCK_PATH 注入临时锁，`status --json` 一行 JSON 读得通；
  ④ CLI 挂了要显式说「查不到」，不能静默当成空闲（旧实现最贵的错误就是这个）。
"""

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location("astock_patrol_lock", ROOT / "ops" / "patrol.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _iso(seconds_ago: float) -> str:
    return (datetime.now() - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")


def _payload(**over) -> dict:
    """gitlock status --json 的真实字段集（只改本用例要盯的那几项）。"""
    base = {
        "schema": 1, "ts": "2026-12-07T14:05:00", "held": True, "state": "healthy",
        "pid": 4242, "owner": "q-532", "age": 41.0, "alive": True,
        "reclaimable": False, "reason": None, "thresholds": {"warn_at": 300, "stale": 600},
    }
    base.update(over)
    return base


def _stub(monkeypatch, payload, err: str = ""):
    monkeypatch.setattr(P, "_gitlock_payload", lambda: (payload, err))


# --- ① 不再有第二套口径 ------------------------------------------------------

def test_local_parser_and_threshold_copies_are_gone():
    """q-532 的验收点：自带解析、阈值副本、路径副本一个都不许留。"""
    for gone in ("_parse_lock", "_gitlock_thresholds", "_lock_path",
                 "WARN_DEFAULT", "STALE_DEFAULT", "GITLOCK_LOCK"):
        assert not hasattr(P, gone), f"patrol 又长出了第二套锁口径：{gone}"


# --- ② 字段与阈值逐项来自 payload --------------------------------------------

def test_payload_fields_pass_through(monkeypatch):
    _stub(monkeypatch, _payload(state="pid_missing", pid=4242, owner="q-x", age=123.4,
                                alive=False, reason="pid 4242 不在进程表"))
    got = P._git_lock()
    assert got["held"] is True and got["state"] == "pid_missing"
    assert got["pid"] == 4242 and got["by"] == "q-x"
    assert got["age"] == 123.4 and got["alive"] is False
    assert "不在进程表" in got["reason"]
    assert got["source"] == "gitlock status --json"


def test_thresholds_come_from_payload_not_constants(monkeypatch):
    """gitlock 调线，patrol 跟着变——patrol 里没有 300/600 可抄。"""
    _stub(monkeypatch, _payload(thresholds={"warn_at": 111, "stale": 222}))
    got = P._git_lock()
    assert (got["warn_at"], got["stale"]) == (111, 222)


def test_age_is_not_rejudged_locally(monkeypatch):
    """回归点：payload 说 healthy、age 5000s，patrol 也必须照抄 healthy。

    旧实现自己拿 age 跟本地 stale 比——阈值一漂，两处结论就会互相打架。
    """
    _stub(monkeypatch, _payload(state="healthy", age=5000.0))
    got = P._git_lock()
    assert got["state"] == "healthy" and got["age"] == 5000.0
    assert P._lock_findings(got) == {"warns": [], "notes": []}


def test_free_lock_is_not_held(monkeypatch):
    _stub(monkeypatch, _payload(held=False, state="free", pid=None, owner=None,
                                age=None, alive=None))
    got = P._git_lock()
    assert got["held"] is False and got["pid"] is None and got["by"] is None
    assert P._lock_findings(got) == {"warns": [], "notes": []}


# --- ④ 查不到要显式说，不能静默 ---------------------------------------------

def test_cli_failure_is_unknown_not_free(monkeypatch):
    _stub(monkeypatch, None, "rc=1 boom")
    got = P._git_lock()
    assert got["held"] is None and got["state"] == "unknown"
    assert "boom" in got["error"]
    warns = P._lock_findings(got)["warns"]
    assert len(warns) == 1 and "查不到" in warns[0]


def test_contaminated_stdout_is_unparseable(monkeypatch):
    """--json 的 stdout 掺了中文解释 = 违约，patrol 必须判「查不到」而不是硬解析。"""
    fake = type("R", (), {"returncode": 0, "stdout": "LOCKED 拿锁进程 pid 1\n{}", "stderr": ""})
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: fake)
    monkeypatch.setattr(P, "_load", lambda name: type("M", (), {
        "status_payload": staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("回落也失败")))}))
    payload, err = P._gitlock_payload()
    assert payload is None and "不是 status 合同" in err


# --- 状态 → 话术：僵尸进 warns，抢不了进 notes ------------------------------

def test_stale_lock_warns_zombie(monkeypatch):
    _stub(monkeypatch, _payload(state="stale", age=700.0, reclaimable=True,
                                reason="持锁 700s 超过强制回收线 600s"))
    found = P._lock_findings(P._git_lock())
    assert found["notes"] == [] and len(found["warns"]) == 1
    assert "疑似僵尸" in found["warns"][0] and "600" in found["warns"][0]


def test_pid_reused_lock_warns_zombie(monkeypatch):
    _stub(monkeypatch, _payload(state="pid_reused", age=320.0, reclaimable=True,
                                reason="pid 4242 复用（epoch 不符）"))
    found = P._lock_findings(P._git_lock())
    assert found["warns"] and "疑似僵尸" in found["warns"][0]


def test_pid_missing_and_young_are_notes_only(monkeypatch):
    for state, needle in (("pid_missing", "持有者已退出"), ("pid_reused_young", "宽限")):
        _stub(monkeypatch, _payload(state=state, age=120.0, reclaimable=False,
                                    reason=f"{state} reason"))
        found = P._lock_findings(P._git_lock())
        assert found["warns"] == [], f"{state} 不该进 warns（patrol 从不 release）"
        assert found["notes"] and needle in found["notes"][0]


# --- ③ 真实 CLI 端到端 ------------------------------------------------------

def _cli_run(lock: Path) -> tuple[subprocess.CompletedProcess, dict]:
    env = dict(os.environ, ASTOCK_GITLOCK_PATH=str(lock), ASTOCK_GITLOCK_JOURNAL="off")
    proc = subprocess.run([sys.executable, str(ROOT / "ops" / "gitlock.py"), "status", "--json"],
                          cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=30, env=env)
    return proc, json.loads(proc.stdout.strip())


def test_status_json_is_one_clean_line(tmp_path):
    """q-515 合同的硬约束：stdout 只有一行 JSON，谁掺解释谁违约。"""
    lock = tmp_path / ".git_write.lock"
    # 旧三字段格式（无 epoch 列）：pid 就是本进程，epoch 未知 → 判 healthy 而不是 pid_reused
    lock.write_text(f"{os.getpid()} {_iso(30)} q-532", encoding="utf-8")
    proc, payload = _cli_run(lock)
    assert proc.returncode == 0
    assert len(proc.stdout.strip().splitlines()) == 1
    assert payload["schema"] == 1 and payload["pid"] == os.getpid()
    assert payload["owner"] == "q-532" and payload["state"] == "healthy"


def test_patrol_reads_real_cli_through_env(tmp_path, monkeypatch):
    """端到端：不 stub 任何东西，patrol 走子进程读临时锁。"""
    lock = tmp_path / ".git_write.lock"
    lock.write_text(f"{os.getpid()} {_iso(700)} q-532", encoding="utf-8")
    monkeypatch.setenv("ASTOCK_GITLOCK_PATH", str(lock))
    monkeypatch.setenv("ASTOCK_GITLOCK_JOURNAL", "off")
    got = P._git_lock()
    assert got["held"] is True and got["state"] == "stale"
    assert got["pid"] == os.getpid() and got["by"] == "q-532"
    assert got["age"] >= 600 and (got["warn_at"], got["stale"]) == (300, 600)
    assert got["reclaimable"] is True
    assert "疑似僵尸" in P._lock_findings(got)["warns"][0]


def test_patrol_reads_free_lock_through_env(tmp_path, monkeypatch):
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setenv("ASTOCK_GITLOCK_PATH", str(lock))
    monkeypatch.setenv("ASTOCK_GITLOCK_JOURNAL", "off")
    got = P._git_lock()
    assert got["held"] is False and got["state"] == "free"


# --- 渲染：谁抱着、什么状态要看得见 ------------------------------------------

def _rep(lock: dict) -> dict:
    return {
        "at": "2026-12-07T13:40:00",
        "dispatcher": {"alive": True, "pid": 5964, "heartbeat": 12},
        "slots": {"running": 8, "max": 8, "pids": [1]},
        "queue": {"claimable": 3, "pending": 2, "deferred": 0, "done": 476},
        "actions": [], "warns": [], "notes": [],
        "git_lock": lock,
    }


def test_render_stale_shows_pid_owner_and_thresholds():
    text = P.render(_rep({"held": True, "age": 700, "pid": 17108, "by": "q-532",
                          "state": "stale", "warn_at": 300, "stale": 600}))
    assert "写锁" in text and "17108" in text and "q-532" in text
    assert "疑似僵尸" in text and "600" in text


def test_render_free_lock_line():
    assert "写锁     空闲" in P.render(_rep({"held": False, "state": "free"}))


def test_render_unknown_lock_line():
    text = P.render(_rep({"held": None, "state": "unknown", "error": "rc=1 boom"}))
    assert "写锁     状态查不到" in text and "boom" in text
