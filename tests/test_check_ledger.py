"""tests/test_check_ledger.py — forward ledger 断更检查器

四条必须覆盖：文件缺失 / 只有 backfill=1 / 正常连续 / 断更超 2 个交易日。
另加两条护栏：退出码与 system_health 写入（AUTONOMY §6 的告警不能只活在日志里）。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cl = _load("check_ledger_under_test", "ops/check_ledger.py")


def write_snap(root: Path, records: list) -> None:
    p = root / cl.SNAP
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False), encoding="utf-8")


def rec(trade_date: str, predicted_at: str, backfill: int = 0, cand: int = 38, picks: int = 1) -> dict:
    return {"trade_date": trade_date, "predicted_at": predicted_at, "backfill": backfill,
            "input_summary": {"valid_candidates": cand}, "predictions": {"consensus_count": picks}}


def test_missing_file_is_red(tmp_path):
    st = cl.ledger_state(tmp_path, date(2026, 12, 6))
    assert st["status"] == "missing" and st["red"] is True
    assert cl.main(["--root", str(tmp_path), "--today", "2026-12-06"]) == 1


def test_only_backfill_record_still_counts_but_is_flagged(tmp_path):
    write_snap(tmp_path, [rec("2026-12-04", "2026-12-05T19:43:18+08:00", backfill=1)])
    st = cl.ledger_state(tmp_path, date(2026, 12, 6))
    assert st["status"] == "ok" and st["red"] is False
    assert st["backfill1"] == 1 and st["backfill"] == 1
    assert "backfill=1" in cl.render(st)


def test_normal_daily_records_are_green(tmp_path):
    write_snap(tmp_path, [rec("2026-12-03", "2026-12-03T22:30:00+08:00"),
                          rec("2026-12-04", "2026-12-04T22:30:00+08:00", cand=41, picks=2)])
    st = cl.ledger_state(tmp_path, date(2026, 12, 4))
    assert st["status"] == "ok" and st["red"] is False
    assert st["days_since"] == 0 and st["valid_candidates"] == 41 and st["picks"] == 2
    assert st["predicted_after"] is False


def test_gap_over_two_business_days_is_red(tmp_path):
    write_snap(tmp_path, [rec("2026-12-01", "2026-12-01T22:30:00+08:00")])
    st = cl.ledger_state(tmp_path, date(2026, 12, 4))  # 12-01 → 12-04 = 3 个工作日
    assert st["days_since"] == 3
    assert st["status"] == "stale" and st["red"] is True
    assert "超过 2 天阈值" in st["note"]
    assert cl.main(["--root", str(tmp_path), "--today", "2026-12-04"]) == 1


def test_weekend_does_not_count_as_gap(tmp_path):
    write_snap(tmp_path, [rec("2026-12-04", "2026-12-04T22:30:00+08:00")])
    assert cl.ledger_state(tmp_path, date(2026, 12, 6))["status"] == "ok"       # 周五 → 周日 = 0
    st = cl.ledger_state(tmp_path, date(2026, 12, 8))                            # 周五 → 周二 = 2，正好等于阈值
    assert st["days_since"] == 2 and st["status"] == "ok"
    assert cl.ledger_state(tmp_path, date(2026, 12, 9))["status"] == "stale"     # 再晚一天才红


def test_merge_health_keeps_other_fields(tmp_path):
    write_snap(tmp_path, [rec("2026-12-04", "2026-12-04T22:30:00+08:00")])
    hp = tmp_path / cl.HEALTH
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps({"ts": "old", "ports": {"dashboard_8091": True}}), encoding="utf-8")
    cl.main(["--root", str(tmp_path), "--today", "2026-12-04", "--write-health"])
    payload = json.loads(hp.read_text(encoding="utf-8"))
    assert payload["ports"]["dashboard_8091"] is True
    assert payload["ledger"]["latest_trade_date"] == "2026-12-04"
    assert payload["ledger"]["red"] is False


def test_watchdog_includes_ledger_section(tmp_path, monkeypatch):
    """watchdog 的巡检器不许因 ledger 崩；真跑一次确认 payload 里有 ledger 段。"""
    wd = _load("watchdog_under_test", "ops/watchdog.py")
    monkeypatch.setattr(wd, "ROOT", tmp_path)
    monkeypatch.setattr(wd, "LOGS", tmp_path / "data" / "logs")
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "data" / "logs" / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "data" / "logs" / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / "data" / "logs" / ".watchdog.lock")
    st = wd.ledger_state_safe()
    assert st["status"] == "missing" and st["red"] is True  # 无快照 → 红，但结构完整
    assert set(st) >= {"status", "red", "latest_trade_date", "days_since", "backfill", "valid_candidates", "picks"}


# ── 真实前瞻 vs 事后补录（b-012）────────────────────────────────────────────
# 口径: predicted_at 的日期 ≤ trade_date 才算真实前瞻。
# 三种情形必须分清，否则 12-05 补跑的 12-04 记录会被当成 A 级证据。

def test_same_day_after_close_is_forward(tmp_path):
    """当日 22:30 收盘后落盘：预测的是次日开盘，算真实前瞻。"""
    write_snap(tmp_path, [rec("2026-12-04", "2026-12-04T22:30:00+08:00")])
    st = cl.ledger_state(tmp_path, date(2026, 12, 6))
    assert cl.is_forward({"trade_date": "2026-12-04", "predicted_at": "2026-12-04T22:30:00+08:00"})
    assert st["forward_records"] == 1 and st["posthoc_records"] == 0
    assert st["forward_ready"] is True
    assert st["latest_forward_trade_date"] == "2026-12-04"
    assert "真实前瞻=1/1" in cl.render(st)


def test_previous_day_prediction_is_forward(tmp_path):
    """前一晚预测次一交易日：日期更早，也是真实前瞻。"""
    write_snap(tmp_path, [rec("2026-12-04", "2026-12-03T22:30:00+08:00")])
    st = cl.ledger_state(tmp_path, date(2026, 12, 4))
    assert st["forward_records"] == 1 and st["backfill_mislabelled"] == 0


def test_next_day_prediction_is_posthoc_and_not_evidence(tmp_path):
    """隔天补跑同一个 trade_date：predicted_at 晚一天，不算真实前瞻。

    这才是 2026-12-05 写下 12-04 两条记录的真实形态（其中一条 backfill=0），
    必须被单独点出来，不能靠 backfill 标记自证。
    """
    write_snap(tmp_path, [rec("2026-12-04", "2026-12-05T19:43:18+08:00", backfill=1),
                          rec("2026-12-04", "2026-12-05T21:53:20+08:00", backfill=0)])
    st = cl.ledger_state(tmp_path, date(2026, 12, 6))
    assert st["status"] == "ok" and st["red"] is False       # 不是断更，不该变红
    assert st["forward_records"] == 0 and st["posthoc_records"] == 2
    assert st["forward_ready"] is False
    assert st["latest_forward_trade_date"] is None
    assert st["backfill_mislabelled"] == 1                    # backfill=0 却是事后补录
    assert "真实前瞻 0 条" in st["note"]
    assert "真实前瞻=0/2" in cl.render(st)


def test_broken_timestamp_counts_as_posthoc(tmp_path):
    """时间戳缺失/不可解析：宁可低估证据，不能当成前瞻。"""
    write_snap(tmp_path, [{"trade_date": "2026-12-04", "predicted_at": "", "backfill": 0}])
    st = cl.ledger_state(tmp_path, date(2026, 12, 6))
    assert st["forward_records"] == 0 and cl.is_forward({"trade_date": "2026-12-04"}) is False
