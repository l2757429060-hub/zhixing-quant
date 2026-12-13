"""tests/test_watchdog_forward.py — q-140：watchdog 每小时巡一次 forward 逐日连续性。

只测 ops/watchdog.py 里的 forward_continuity_safe / run_forward_continuity / _last_json_line，
不起子进程、不读真实台账：`run_forward_continuity` 整体打桩，返回脚本 --json 的原文形状。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_forward_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()


def _payload(state: str, *, gaps: list | None = None) -> dict:
    return {
        "state": state,
        "rc": 0 if state == "OK" else 1,
        "window": ["2026-12-04", "2026-12-09"],
        "counts": {"valid": 2, "missing": 2, "empty": 1, "backfill": 1, "mislabelled": 0},
        "longest_run": 2,
        "gaps": gaps or [],
        "reason": "窗口内没有 ≥2 交易日的连续断更" if state == "OK" else "断更 2 个交易日",
    }


def _stub(monkeypatch, rc: int, out, calls: list | None = None):
    def fake(timeout=wd.FC_CHECK_TIMEOUT):
        if calls is not None:
            calls.append(timeout)
        return rc, out

    monkeypatch.setattr(wd, "run_forward_continuity", fake)


def test_ok_block_from_json(monkeypatch):
    """rc=0 + OK：state=OK、warn=false，counts 原样带进快照。"""
    _stub(monkeypatch, 0, json.dumps(_payload("OK"), ensure_ascii=False))
    block = wd.forward_continuity_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "OK" and block["warn"] is False
    assert block["counts"]["missing"] == 2 and block["longest_run"] == 2
    assert block["cached"] is False
    assert block["checked_at"] == "2026-12-07T01:05:00"


def test_alert_block_marks_warn_and_keeps_signatures(monkeypatch):
    """rc=1 + ALERT：warn=true，把签名带出来（便于人一眼看到哪段断了）。"""
    payload = _payload("ALERT", gaps=[{"signature": "gap:2026-12-08~2026-12-09", "trading_days": 2}])
    _stub(monkeypatch, 1, json.dumps(payload, ensure_ascii=False))
    block = wd.forward_continuity_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "ALERT" and block["warn"] is True
    assert block["alerts"] == ["gap:2026-12-08~2026-12-09"]


def test_same_hour_reuses_snapshot_without_rerun(monkeypatch):
    """同一小时内第二次巡检复用快照（cached=true），checked_at 不被刷新成「刚查过」。"""
    calls: list[int] = []
    _stub(monkeypatch, 0, json.dumps(_payload("OK")), calls)
    first = wd.forward_continuity_safe(at=datetime(2026, 12, 7, 1, 5))
    second = wd.forward_continuity_safe(prev={"forward_continuity": first},
                                        at=datetime(2026, 12, 7, 1, 8))
    assert len(calls) == 1
    assert second["cached"] is True
    assert second["checked_at"] == first["checked_at"] == "2026-12-07T01:05:00"


def test_next_hour_reruns(monkeypatch):
    """跨小时就重跑：断更不是一次性事实，下一小时要能自己恢复成 OK。"""
    calls: list[int] = []
    _stub(monkeypatch, 0, json.dumps(_payload("OK")), calls)
    first = wd.forward_continuity_safe(at=datetime(2026, 12, 7, 1, 5))
    second = wd.forward_continuity_safe(prev={"forward_continuity": first},
                                        at=datetime(2026, 12, 7, 2, 5))
    assert len(calls) == 2 and second["cached"] is False


def test_unjudgeable_rc_is_unknown_not_ok(monkeypatch):
    """rc=2（台账缺失/无基线）→ unknown：判不了不能冒充健康，也不能标 warn。"""
    _stub(monkeypatch, 2, json.dumps({"state": "NO_BASELINE", "reason": "台账里没有任何记录"},
                                     ensure_ascii=False))
    block = wd.forward_continuity_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "unknown" and block["warn"] is False
    assert "台账" in block["why"]


def test_spawn_failure_is_unknown(monkeypatch):
    """脚本起不来（rc=-1）→ unknown，附一行原因，不抛异常。"""
    _stub(monkeypatch, -1, "TimeoutExpired: 60s")
    block = wd.forward_continuity_safe(at=datetime(2026, 12, 7, 1, 5))
    assert block["state"] == "unknown" and "Timeout" in block["why"]


def test_last_json_line_ignores_prefix_text():
    """脚本可能先打提示行再打 JSON；只认最后一条 JSON，读不懂就 None。"""
    text = "写盘：1 段新告警\n" + json.dumps(_payload("ALERT"), ensure_ascii=False)
    assert wd._last_json_line(text)["state"] == "ALERT"
    assert wd._last_json_line("WARN 本地 HEAD 与远端不一致") is None


# ── q-261：22:35 归档晚到的 record 补跑 ─────────────────────────────────────

DAY261 = "2026-12-07"


def _data261(tmp_path: Path, *, record=False, archive=True) -> Path:
    data = tmp_path / "data"
    ledger = data / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"version": 1, "records": (
        [{"trade_date": DAY261}] if record else [])}), encoding="utf-8")
    if archive:
        (data / "archive").mkdir(parents=True, exist_ok=True)
        (data / "archive" / f"{DAY261}_223000.json").write_text("{}", encoding="utf-8")
    return data


def _log261(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "data" / "logs" / "forward_ledger_daily.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _at261(hour=22, minute=36) -> datetime:
    return datetime(2026, 12, 7, hour, minute)


def test_late_archive_triggers_one_retry(tmp_path):
    data = _data261(tmp_path)
    log = _log261(tmp_path, f"[{DAY261} 22:30:02] END record_rc=3 verify_rc=0\n")
    calls = []

    def runner(cmd):
        calls.append(cmd)
        return 0, "forward ledger 落盘: records_for_date: 1"

    state = tmp_path / "data" / "logs" / ".retry.json"
    result = wd.forward_late_retry_safe(_at261(), data_dir=data, log_path=log,
                                        state_path=state, runner=runner)
    assert result["status"] == "retried" and result["rc"] == 0
    assert calls and calls[0][2:5] == ["record", "--data-dir", str(data)]
    assert json.loads(state.read_text(encoding="utf-8"))["attempts"] == 1

    again = wd.forward_late_retry_safe(_at261(22, 41), data_dir=data, log_path=log,
                                       state_path=state, runner=runner)
    assert again["reason"] == "already_attempted"
    assert len(calls) == 1


def test_archive_missing_does_not_retry(tmp_path):
    data = _data261(tmp_path, archive=False)
    log = _log261(tmp_path, f"[{DAY261} 22:30:02] END record_rc=3\n")
    calls = []
    result = wd.forward_late_retry_safe(_at261(), data_dir=data, log_path=log,
                                        state_path=tmp_path / "s.json",
                                        runner=lambda cmd: calls.append(cmd) or (0, ""))
    assert result["reason"] == "archive_missing" and not calls


def test_end_ok_does_not_retry(tmp_path):
    data = _data261(tmp_path)
    log = _log261(tmp_path, f"[{DAY261} 22:30:02] END record_rc=0 verify_rc=0\n")
    calls = []
    result = wd.forward_late_retry_safe(_at261(), data_dir=data, log_path=log,
                                        state_path=tmp_path / "s.json",
                                        runner=lambda cmd: calls.append(cmd) or (0, ""))
    assert result["reason"] == "end_ok" and not calls


def test_outside_window_does_not_retry(tmp_path):
    data = _data261(tmp_path)
    log = _log261(tmp_path, f"[{DAY261} 22:30:02] END record_rc=3\n")
    calls = []
    result = wd.forward_late_retry_safe(_at261(23, 31), data_dir=data, log_path=log,
                                        state_path=tmp_path / "s.json",
                                        runner=lambda cmd: calls.append(cmd) or (0, ""))
    assert result["reason"] == "outside_window" and not calls


def test_record_exists_does_not_retry(tmp_path):
    data = _data261(tmp_path, record=True)
    log = _log261(tmp_path, f"[{DAY261} 22:30:02] END record_rc=3\n")
    result = wd.forward_late_retry_safe(_at261(), data_dir=data, log_path=log,
                                        state_path=tmp_path / "s.json",
                                        runner=lambda cmd: (0, ""))
    assert result["reason"] == "record_exists"


def test_failed_retry_still_marks_attempt(tmp_path):
    data = _data261(tmp_path)
    log = _log261(tmp_path, f"[{DAY261} 22:30:02] END record_rc=3\n")
    state = tmp_path / "s.json"
    result = wd.forward_late_retry_safe(_at261(), data_dir=data, log_path=log,
                                        state_path=state, runner=lambda cmd: (3, "blocked"))
    assert result["status"] == "retry_failed" and result["rc"] == 3
    again = wd.forward_late_retry_safe(_at261(22, 40), data_dir=data, log_path=log,
                                       state_path=state, runner=lambda cmd: (0, ""))
    assert again["reason"] == "already_attempted"
