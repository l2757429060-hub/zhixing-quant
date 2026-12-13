"""tests/test_forward_audit_wire_retry.py — q-681：22:35 之后补一次 --wire。

背景（复跑实证）：22:30 链唯一那次 `forward_e2e_audit.py --wire` 的结论是
「未到 22:35 验收时点，PENDING 不写 alert/health」，于是 MISSING 分支在调度链上不可达：
`system_health.json` 的 `forward_audit` 恒 null、alerts 里从来没有 MISSING 行。

本文件测两层：
1. `scripts/forward_audit_wire_retry.py` 的门与幂等（窗口 / 交易日 / 已问过 / 当日有记录 /
   判不了 / 审计失败），以及一次真实端到端（合成台账 → 真审计 → health=missing + alert 行）；
2. `ops/watchdog.py::forward_audit_wire_retry_safe` 的接线（不跑真子进程，runner 注入）。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAY = "2026-12-07"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wr = _load("forward_audit_wire_retry_under_test", "scripts/forward_audit_wire_retry.py")
wd = _load("ops_watchdog_faw_under_test", "ops/watchdog.py")


def _at(hour: int = 22, minute: int = 40, day: int = 7) -> datetime:
    return datetime(2026, 12, day, hour, minute)


def _stub_gates(monkeypatch, *, trading: bool = True, has_record=False,
                eligibility: str = "disabled"):
    """把交易日与「当日有没有 eligible 记录」两门固定住，测试不依赖真实台账/日历。"""
    monkeypatch.setattr(wr, "is_trading_day", lambda day: trading)
    if eligibility == "disabled":
        monkeypatch.setattr(wr, "eligible_today",
                            lambda day, data_dir: (has_record, f"当日 {1 if has_record else 0} 条记录"))


def _writes_health(health: Path, *, state: str = "missing"):
    def runner(cmd):
        payload = {"verdict": "PENDING", "missing": True, "trade_date": DAY,
                   "wire": {"action": "missing-alert", "alert": "alerts_202612.log",
                            "wrote": ["alerts", "health"]},
                   "reason": f"{DAY} 已过 22:35，无 eligible 记录 → MISSING"}
        health.parent.mkdir(parents=True, exist_ok=True)
        health.write_text(json.dumps({"forward_audit": {"state": state, "trade_date": DAY}},
                                     ensure_ascii=False), encoding="utf-8")
        return 3, json.dumps(payload, ensure_ascii=False)
    return runner


def _paths(tmp_path: Path):
    return {"data_dir": tmp_path / "data",
            "state_path": tmp_path / "data" / "logs" / ".fawr.json",
            "alerts_dir": tmp_path / "data" / "alerts",
            "health_path": tmp_path / "data" / "logs" / "system_health.json"}


# ── 脚本本身 ────────────────────────────────────────────────────────────────

def test_before_22_35_does_nothing(monkeypatch, tmp_path):
    """22:34 还没到验收时点：MISSING 根本判不出来，一次也不许调审计。"""
    calls = []
    _stub_gates(monkeypatch)
    p = _paths(tmp_path)
    result = wr.retry(at=_at(22, 34), **p, runner=lambda cmd: calls.append(cmd) or (3, "{}"))
    assert result["status"] == "skip" and result["reason"] == "before_accept_by"
    assert not calls


def test_missing_record_triggers_one_audit_and_writes_health(monkeypatch, tmp_path):
    """22:40、当日无 eligible：调一次 --wire，health 段带回 missing（不许再是 null）。"""
    calls = []
    _stub_gates(monkeypatch, has_record=False)
    p = _paths(tmp_path)
    runner = _writes_health(p["health_path"])
    seen = []

    def run(cmd):
        seen.append(cmd)
        return runner(cmd)

    result = wr.retry(at=_at(22, 40), **p, runner=run)
    assert result["status"] == "retried" and result["audit_rc"] == 3
    assert result["missing"] is True
    cmd = seen[0]
    assert cmd[1:6] == [str(wr.AUDIT_SCRIPT), "--data-dir", str(p["data_dir"]), "--date", DAY]
    assert "--wire" in cmd
    # health 段被带回，watchdog 才能原样写进快照
    assert result["forward_audit"]["state"] == "missing"
    state = json.loads(p["state_path"].read_text(encoding="utf-8"))
    assert state["date"] == DAY and state["attempts"] == 1 and state["rc"] == 3


def test_same_day_second_call_is_noop(monkeypatch, tmp_path):
    """同一天第二次进来只认状态文件，不再起审计（alert/health 不重复写）。"""
    calls = []
    _stub_gates(monkeypatch)
    p = _paths(tmp_path)
    runner = _writes_health(p["health_path"])
    first = wr.retry(at=_at(22, 40), **p, runner=lambda c: calls.append(c) or runner(c))
    assert first["status"] == "retried"
    second = wr.retry(at=_at(23, 30), **p, runner=lambda c: calls.append(c) or runner(c))
    assert second["status"] == "skip" and second["reason"] == "already_attempted"
    assert len(calls) == 1


def test_eligible_record_present_does_nothing(monkeypatch, tmp_path):
    """当日已有 eligible 记录：不是断档，什么都不做（rc=0 不动作）。"""
    calls = []
    _stub_gates(monkeypatch, has_record=True)
    p = _paths(tmp_path)
    result = wr.retry(at=_at(22, 40), **p, runner=lambda cmd: calls.append(cmd) or (0, "{}"))
    assert result["status"] == "skip" and result["reason"] == "record_exists"
    assert not calls


def test_non_trading_day_does_nothing(monkeypatch, tmp_path):
    """周末/节假日没有当日快照是预期，不写 MISSING（假警报比漏报更伤巡检信誉）。"""
    calls = []
    _stub_gates(monkeypatch, trading=False)
    p = _paths(tmp_path)
    result = wr.retry(at=_at(22, 40), **p, runner=lambda cmd: calls.append(cmd) or (3, "{}"))
    assert result["status"] == "skip" and result["reason"] == "non_trading_day"
    assert not calls


def test_eligibility_unknown_does_nothing(monkeypatch, tmp_path):
    """判不了（缺 pandas / 台账读坏）就不动手，绝不把「不知道」写成 MISSING。"""
    calls = []
    _stub_gates(monkeypatch, eligibility="enabled")
    monkeypatch.setattr(wr, "eligible_today", lambda day, data_dir: (None, "台账读不出"))
    p = _paths(tmp_path)
    result = wr.retry(at=_at(22, 40), **p, runner=lambda cmd: calls.append(cmd) or (3, "{}"))
    assert result["status"] == "skip" and result["reason"] == "eligibility_unavailable"
    assert not calls


def test_audit_crash_marks_attempt_and_is_not_retried(monkeypatch, tmp_path):
    """审计起不来（rc=2）也要落状态：每天最多问一次，不让巡检每 5 分钟撞一次坏脚本。"""
    calls = []
    _stub_gates(monkeypatch)
    p = _paths(tmp_path)
    result = wr.retry(at=_at(22, 40), **p, runner=lambda c: calls.append(c) or (2, "参数坏"))
    assert result["status"] == "retry_failed" and result["audit_rc"] == 2
    again = wr.retry(at=_at(22, 55), **p, runner=lambda c: calls.append(c) or (2, "参数坏"))
    assert again["reason"] == "already_attempted" and len(calls) == 1


def test_midnight_of_next_day_does_not_write_missing(monkeypatch, tmp_path):
    """跨过零点就是新的一天，00:05 早于 22:35——不能给刚开始的这天判 MISSING。"""
    calls = []
    _stub_gates(monkeypatch)
    p = _paths(tmp_path)
    result = wr.retry(at=_at(0, 5, day=8), **p, runner=lambda cmd: calls.append(cmd) or (3, "{}"))
    assert result["status"] == "skip" and result["reason"] == "before_accept_by"
    assert result["trade_date"] == "2026-12-08" and not calls


def test_dry_run_shows_command_without_writing(monkeypatch, tmp_path):
    """--dry-run 只报「将执行什么」，不调审计、不写状态（预演用）。"""
    calls = []
    _stub_gates(monkeypatch)
    p = _paths(tmp_path)
    result = wr.retry(at=_at(22, 40), **p, dry_run=True,
                      runner=lambda cmd: calls.append(cmd) or (3, "{}"))
    assert result["status"] == "dry_run" and "--wire" in result["cmd"]
    assert not calls and not p["state_path"].exists()


def test_real_audit_writes_missing_end_to_end(tmp_path, monkeypatch):
    """真审计接进来跑一遍：合成空台账 → verdict PENDING/missing → health=missing + MISSING 行。

    这是验收口径里「跑一次后 forward_audit 不再恒为 null」的最小可复现证据，
    全程只碰 tmp 目录，不写真实 data/。
    """
    _stub_gates(monkeypatch)
    p = _paths(tmp_path)
    ledger = p["data_dir"] / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"version": 1, "records": []}), encoding="utf-8")

    result = wr.retry(at=_at(22, 40), **p)
    assert result["status"] == "retried" and result["audit_rc"] == 3
    assert result["missing"] is True
    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["forward_audit"]["state"] == "missing"
    assert health["forward_audit"]["trade_date"] == DAY
    alerts = list((p["alerts_dir"]).glob("alerts_*.log"))
    assert alerts and f"MISSING forward_audit trade_date={DAY}" in alerts[0].read_text(encoding="utf-8")

    # 同日再来一次：不重复写 alert/health
    before = (p["health_path"].read_text(encoding="utf-8"),
              alerts[0].read_text(encoding="utf-8"))
    again = wr.retry(at=_at(23, 10), **p)
    after = (p["health_path"].read_text(encoding="utf-8"),
             alerts[0].read_text(encoding="utf-8"))
    assert again["reason"] == "already_attempted" and before == after


# ── watchdog 接线 ───────────────────────────────────────────────────────────

def test_watchdog_skips_outside_window(monkeypatch):
    calls = []
    block = wd.forward_audit_wire_retry_safe(at=_at(22, 34),
                                             state_path=Path("unused.json"),
                                             runner=lambda: calls.append(1) or (0, "{}"))
    assert block["status"] == "skip" and block["reason"] == "outside_window" and not calls


def test_watchdog_skips_when_already_attempted(monkeypatch, tmp_path):
    state = tmp_path / ".fawr.json"
    state.write_text(json.dumps({"date": DAY, "attempts": 1, "rc": 3,
                                 "forward_audit": {"state": "missing"}}, ensure_ascii=False),
                     encoding="utf-8")
    calls = []
    monkeypatch.setattr(wd, "_trading_day_local", lambda day: True)
    block = wd.forward_audit_wire_retry_safe(at=_at(22, 45), state_path=state,
                                             runner=lambda: calls.append(1) or (0, "{}"))
    assert block["reason"] == "already_attempted" and not calls
    assert block["forward_audit"]["state"] == "missing"


def test_watchdog_parses_script_json(monkeypatch, tmp_path):
    payload = {"status": "retried", "reason": None, "audit_rc": 3, "missing": True,
               "action": "missing-alert", "forward_audit": {"state": "missing"}}
    monkeypatch.setattr(wd, "_trading_day_local", lambda day: True)
    block = wd.forward_audit_wire_retry_safe(
        at=_at(22, 45), state_path=tmp_path / ".fawr.json",
        runner=lambda: (0, json.dumps(payload, ensure_ascii=False)))
    assert block["status"] == "retried" and block["audit_rc"] == 3
    assert block["forward_audit"]["state"] == "missing"


def test_watchdog_spawn_failure_is_reported_not_raised(monkeypatch, tmp_path):
    monkeypatch.setattr(wd, "_trading_day_local", lambda day: True)
    block = wd.forward_audit_wire_retry_safe(
        at=_at(22, 45), state_path=tmp_path / ".fawr.json",
        runner=lambda: (1, "Traceback: boom"))
    assert block["status"] == "spawn_failed" and "boom" in block["why"]
