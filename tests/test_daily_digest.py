"""ops/daily_digest.py 的契约测试（q-360）。

三行日报的价值全在「格式固定 + 异常不漏」：一旦某天多打一行，或者红点被安静吞掉，
它就从体检变成了装饰。这里钉住三件事：恰好三行、全绿 rc=0、各类异常各自 rc=1。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("daily_digest", ROOT / "ops" / "daily_digest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _green() -> dict:
    return {
        "ts": "2026-12-07T08:44:06",
        "action": "",
        "refill": "REFILL +0（候选 1：核查工作区临时脚本归属）",
        "ports": {"dashboard_8091": True, "legacy_8090": True, "teacher_8081": True},
        "queue": {"done": 347, "pending": 15, "failed": 2, "running": "q-366"},
        "distill": {"done": 1229, "target": 2000, "stalled": False,
                    "eta_at": "2026-12-07T11:52:26+08:00"},
        "ledger": {"status": "ok", "red": False, "latest_trade_date": "2026-12-04", "days_since": 1},
        "night_train": {"today_runs": 0, "paused": True, "warn": False, "state": "ok"},
        "dispatcher": {"status": "alive", "pid": 32800},
        "push": {"state": "same", "warn": False, "forked": False},
        "forward_continuity": {"state": "OK", "warn": False},
        "postclose": {"state": "warn", "warn": True, "non_trading_day": True},
    }


def test_green_gives_exactly_three_lines_and_rc0(tmp_path):
    mod = _load()
    p = tmp_path / "health.json"
    p.write_text(json.dumps(_green(), ensure_ascii=False), encoding="utf-8")
    assert mod.main(["--path", str(p)]) == 0
    lines = mod.digest(_green())
    assert len(lines) == 3
    assert lines[0].startswith("跑了什么")
    assert lines[1].startswith("修了什么")
    assert lines[2].startswith("有无异常：无异常")
    assert "1229/2000" in lines[0] and "3/3" in lines[0]


def test_port_down_is_an_anomaly(tmp_path):
    mod = _load()
    h = _green()
    h["ports"]["legacy_8090"] = False
    p = tmp_path / "health.json"
    p.write_text(json.dumps(h, ensure_ascii=False), encoding="utf-8")
    assert mod.main(["--path", str(p)]) == 1
    bad = mod.anomalies(h)
    assert any("legacy_8090" in x for x in bad)
    assert mod.digest(h)[2].startswith("有无异常：服务掉线")


def test_ledger_red_is_an_anomaly():
    mod = _load()
    h = _green()
    h["ledger"] = {"status": "red", "red": True, "latest_trade_date": "2026-11-30", "days_since": 5}
    bad = mod.anomalies(h)
    assert any("台账断更" in x for x in bad)
    assert "5 个交易日" in mod.digest(h)[2]


def test_night_train_warn_and_distill_stalled_are_anomalies():
    mod = _load()
    h = _green()
    h["night_train"] = {"today_runs": 0, "paused": True, "warn": True,
                        "state": "mismatch", "why": "哨兵说停线但任务仍 Enabled"}
    h["distill"] = {"done": 1229, "target": 2000, "stalled": True}
    bad = mod.anomalies(h)
    assert len(bad) == 2, bad
    assert any("夜训可疑" in x for x in bad) and any("蒸馏停滞" in x for x in bad)
    line = mod.digest(h)[2]
    assert "夜训可疑" in line and "蒸馏停滞" in line


def test_non_trading_day_postclose_is_not_an_anomaly():
    """盘后空跑在非交易日属预期：postclose 自己置了 non_trading_day，别再报红。"""
    mod = _load()
    h = _green()
    h["postclose"] = {"state": "warn", "warn": True, "non_trading_day": False, "why": "三处全空"}
    assert any("盘后空跑" in x for x in mod.anomalies(h))
    h["postclose"]["non_trading_day"] = True
    assert mod.anomalies(h) == []


def test_refill_nonzero_shows_up_in_fixed_line():
    mod = _load()
    h = _green()
    h["action"] = "拉起 8091"
    h["refill"] = "REFILL +2（候选 3：journal check、check_report_sync）"
    fixed = mod.digest(h)[1]
    assert "拉起 8091" in fixed and "REFILL +2" in fixed


def test_missing_health_file_degrades_without_false_alarm(tmp_path):
    mod = _load()
    p = tmp_path / "missing.json"
    assert mod.main(["--path", str(p)]) == 0
    lines = mod.digest({})
    assert len(lines) == 3 and "没有健康快照" in lines[0]
