"""forward_e2e_audit.wire_effects：三态接链的副作用（未到点 PENDING 不动 / PASS 记账 / FAIL alert）。"""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta

import pytest

from scripts import forward_e2e_audit as fea

AT = datetime(2026, 12, 7, 22, 35, tzinfo=timezone(timedelta(hours=8)))
PRE_ACCEPT = datetime(2026, 12, 7, 22, 20, tzinfo=timezone(timedelta(hours=8)))


def _paths(tmp_path):
    return {"state_path": tmp_path / "state.json", "alerts_dir": tmp_path / "alerts",
            "health_path": tmp_path / "system_health.json"}


def test_pending_writes_nothing(tmp_path):
    """静默只保留给「未到点」：q-258 起 22:35 之后仍无当日记录要写 MISSING（见 test_forward_e2e_audit_missing）。"""
    p = _paths(tmp_path)
    health = p["health_path"]
    health.write_text(json.dumps({"ports": {"dashboard_8091": True}}, ensure_ascii=False), encoding="utf-8")
    out = fea.wire_effects({"verdict": "PENDING", "state": "PENDING", "trade_date": None},
                           at=PRE_ACCEPT, **p)
    assert out["action"] == "pending"
    assert out["wrote"] == []
    assert not p["state_path"].exists()
    assert not p["alerts_dir"].exists()
    # 既有 health 段原样保留
    assert json.loads(health.read_text(encoding="utf-8")) == {"ports": {"dashboard_8091": True}}


def test_pass_records_state_and_dedups_by_date(tmp_path):
    p = _paths(tmp_path)
    result = {"verdict": "PASS", "trade_date": "2026-12-07", "run_id": "r-1",
              "checks": [{"name": "a", "ok": True}]}
    first = fea.wire_effects(result, at=AT, **p)
    assert first["action"] == "pass-recorded"
    state = json.loads(p["state_path"].read_text(encoding="utf-8"))
    assert list(state["passes"]) == ["2026-12-07"]
    assert state["passes"]["2026-12-07"]["run_id"] == "r-1"
    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["forward_audit"]["state"] == "pass"
    assert health["forward_audit"]["n_dates"] == 1

    second = fea.wire_effects(result, at=AT, **p)
    assert second["action"] == "pass-dedup"
    state = json.loads(p["state_path"].read_text(encoding="utf-8"))
    assert len(state["passes"]) == 1


def test_fail_appends_alert_and_sets_health_fail(tmp_path):
    p = _paths(tmp_path)
    p["health_path"].write_text(json.dumps({"queue": {"pending": 3}}), encoding="utf-8")
    result = {"verdict": "FAIL", "trade_date": "2026-12-07", "run_id": "r-2",
              "reason": "3/8 项通过；未过项: hash、archive",
              "checks": [{"name": "provenance", "ok": True},
                         {"name": "hash", "ok": False},
                         {"name": "archive", "ok": False}]}
    out = fea.wire_effects(result, at=AT, **p)
    assert out["action"] == "fail-alert"
    alert = p["alerts_dir"] / "alerts_202612.log"
    lines = alert.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("[2026-12-07 22:35:00] FAIL forward_audit trade_date=2026-12-07")
    assert "failed=hash,archive" in lines[0]

    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["queue"] == {"pending": 3}          # 其余段保留
    assert health["forward_audit"]["state"] == "fail"
    assert health["forward_audit"]["failed"] == ["hash", "archive"]
    assert health["forward_audit"]["alert"] == str(alert)


def test_fail_appends_to_existing_alert_file(tmp_path):
    p = _paths(tmp_path)
    p["alerts_dir"].mkdir(parents=True)
    alert = p["alerts_dir"] / "alerts_202612.log"
    alert.write_text("[2026-12-06 22:35:00] FAIL forward_audit trade_date=2026-12-04\n", encoding="utf-8")
    fea.wire_effects({"verdict": "FAIL", "trade_date": "2026-12-07", "checks": []}, at=AT, **p)
    assert len(alert.read_text(encoding="utf-8").splitlines()) == 2


def test_daily_bat_keeps_five_segment_end_line():
    """接链只加一条 AUDIT 行：END 行仍是五段 rc，且审计 rc 不并入 RC。"""
    bat = (fea.ROOT / "scripts" / "forward_ledger_daily_run.bat").read_text(encoding="utf-8")
    end_lines = [ln for ln in bat.splitlines() if "] END record_rc=" in ln]
    assert len(end_lines) == 1
    for seg in ("record_rc=%RC1%", "verify_rc=%RC2%", "score_rc=%RC3%",
                "picks_rc=%RC4%", "paper_rc=%RC5%"):
        assert seg in end_lines[0]
    assert "forward_e2e_audit.py --data-dir data --wire" in bat
    assert "set RC=%RC6%" not in bat          # 审计 rc 不许并进链 rc
    audit_line = [ln for ln in bat.splitlines() if "FORWARD_AUDIT audit_rc=%RC6%" in ln]
    assert len(audit_line) == 1

