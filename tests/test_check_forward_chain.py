"""tests/test_check_forward_chain.py — 22:35 验收脚本的三态（q-127）

守三件事：
1. PENDING 只在「当天、且未到 22:35」出现，不是「没数据就 PASS」；
2. FAIL 分两种：当日没有 END 行（没跑/日志截断）、record_rc≠0（门禁拦下）；
3. record_rc=0 但台账里没有「当日」的 forward 记录也要判 FAIL——写进补录、或拿
   昨天那条 forward 给今天盖章，都不算 A 级证据；
4. record_rc=0 但当日归档不在位 → FAIL（台账指向的 source_archive 无从复核）。

全部走 tmp 日志 / tmp 归档 / tmp 台账，不读真实台账（十二条并发 tick 在改它）。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_forward_chain_under_test",
                                               ROOT / "scripts" / "check_forward_chain.py")
cfc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfc)

DATE = "2026-12-07"


def _log(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _end(date: str, record: int = 0) -> str:
    return (f"[周一 {date.replace('-', '/')} 22:30:29.83] END record_rc={record} "
            "verify_rc=0 score_rc=0 picks_rc=0 paper_rc=0")


def _selections(tmp: Path, date: str, *, exists: bool = True) -> Path:
    d = tmp / "selections"
    d.mkdir(exist_ok=True)
    if exists:
        (d / f"{date}_215853_654238").mkdir()
    return d


def _ledger(tmp: Path, records: list[dict]) -> Path:
    p = tmp / "daily_snapshots.json"
    p.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False), encoding="utf-8")
    return p


def _forward_record(date: str = DATE) -> dict:
    return {"trade_date": date, "predicted_at": f"{date}T22:30:05+08:00", "backfill": 0,
            "data_cutoff": {"archive_generated_at": f"{date}T21:58:53"}}


def test_pass_needs_end_zero_and_forward_count(tmp_path):
    """PASS 的充要条件：当日 END record_rc=0 且台账里真有一条 forward。"""
    log = _log(tmp_path / "log.txt", [_end(DATE)])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T22:35:30"), log,
                    _selections(tmp_path, DATE), _ledger(tmp_path, [_forward_record()]))
    assert out["state"] == "PASS" and out["rc"] == 0
    assert out["forward"] == 1 and out["rcs"]["record"] == 0


def test_fail_when_record_rc_nonzero(tmp_path):
    """门禁拦下（rc=3）就是 FAIL：零预测/归档缺失时宁可留空，也不许写成 PASS。"""
    log = _log(tmp_path / "log.txt", [_end(DATE, record=3)])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T22:36:00"), log,
                    _selections(tmp_path, DATE, exists=False), _ledger(tmp_path, []))
    assert out["state"] == "FAIL" and out["rc"] == 1
    assert "记录" not in out["reason"] and "3" in out["reason"]


def test_fail_when_today_has_no_end_line(tmp_path):
    """日志里只有昨天的 END：不能拿昨天的成功当今天过。"""
    log = _log(tmp_path / "log.txt", [_end("2026-12-06")])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T23:00:00"), log,
                    _selections(tmp_path, DATE, exists=False), _ledger(tmp_path, []))
    assert out["state"] == "FAIL" and out["rc"] == 1
    assert "END" in out["reason"]


def test_fail_when_rc_zero_but_no_forward_record(tmp_path):
    """record_rc=0 却只有 backfill 记录：写着成功，A 级证据仍然是 0。"""
    backfill = {**_forward_record(), "trade_date": "2026-12-04",
                "predicted_at": f"{DATE}T22:30:05+08:00", "backfill": 1}
    log = _log(tmp_path / "log.txt", [_end(DATE)])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T22:40:00"), log,
                    _selections(tmp_path, DATE), _ledger(tmp_path, [backfill]))
    assert out["state"] == "FAIL" and out["rc"] == 1
    assert out["forward"] == 0


def test_fail_when_only_yesterday_has_forward(tmp_path):
    """昨天已有一条 forward、今天 rc=0 却只写了补录：不许跨日借证据判 PASS。"""
    yesterday = {**_forward_record("2026-12-06"), "trade_date": "2026-12-06"}
    today_backfill = {**_forward_record(), "backfill": 1}
    log = _log(tmp_path / "log.txt", [_end(DATE)])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T22:40:00"), log,
                    _selections(tmp_path, DATE), _ledger(tmp_path, [yesterday, today_backfill]))
    assert out["state"] == "FAIL" and out["rc"] == 1
    assert out["forward"] == 0 and out["forward_total"] == 1


def test_fail_when_archive_missing_despite_rc_zero(tmp_path):
    """record_rc=0 但当日归档不在位：source_archive 无从复核，不能当 A 级证据。"""
    log = _log(tmp_path / "log.txt", [_end(DATE)])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T22:40:00"), log,
                    _selections(tmp_path, DATE, exists=False), _ledger(tmp_path, [_forward_record()]))
    assert out["state"] == "FAIL" and out["rc"] == 1
    assert "归档" in out["reason"]


def test_pending_before_pivot(tmp_path):
    """22:30 才起跑，22:00 去判只能 PENDING（rc=2），不许提前判 FAIL。"""
    log = _log(tmp_path / "log.txt", [])
    out = cfc.judge(DATE, datetime.fromisoformat(f"{DATE}T22:00:00"), log,
                    _selections(tmp_path, DATE, exists=False), _ledger(tmp_path, []))
    assert out["state"] == "PENDING" and out["rc"] == 2
    assert "未到验收时点" in out["reason"]


def test_main_is_read_only_and_defaults_to_pending_or_verdict(tmp_path):
    """命令行入口：只读跑一遍不抛异常，退出码在 {0,1,2} 里。"""
    log = _log(tmp_path / "log.txt", [_end(DATE)])
    rc = cfc.main(["--date", DATE, "--log", str(log), "--selections", str(_selections(tmp_path, DATE)),
                   "--ledger", str(_ledger(tmp_path, [_forward_record()])),
                   "--now", f"{DATE}T23:00:00"])
    assert rc in (0, 1), "结果只可能 PASS/FAIL；PENDING 需要 22:35 之前"


# --- --record 记账（q-128） -------------------------------------------------

def _result(state="PASS", rc=0, date=DATE):
    return {"date": date, "state": state, "rc": rc, "reason": "ok", "archive": True,
            "forward": 1, "forward_total": 2, "rcs": {"record": 0},
            "check_at": f"{date}T22:36:00"}


def test_record_writes_state(tmp_path):
    path = tmp_path / ".forward_chain_state.json"
    cfc.record(_result(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[DATE]["state"] == "PASS"
    assert data[DATE]["forward"] == 1
    assert data[DATE]["checked_at"] == f"{DATE}T22:36:00"


def test_record_keeps_history_and_leaves_no_tmp(tmp_path):
    path = tmp_path / ".forward_chain_state.json"
    cfc.record(_result(date="2026-12-04"), path)
    cfc.record(_result(state="FAIL", rc=1), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert {"2026-12-04", DATE} <= set(data)
    assert data[DATE]["state"] == "FAIL"
    assert not path.with_suffix(".tmp").exists()


def test_record_refuses_pending(tmp_path):
    """PENDING 一旦落键，当天 22:35 的验收任务就再也不会被补出来。"""
    path = tmp_path / ".forward_chain_state.json"
    with pytest.raises(ValueError, match="PENDING"):
        cfc.record(_result(state="PENDING", rc=2), path)
    assert not path.exists()


def test_record_cli_writes_and_returns_verdict_rc(tmp_path):
    log = _log(tmp_path / "log.txt", [_end(DATE)])
    state = tmp_path / ".forward_chain_state.json"
    rc = cfc.main(["--date", DATE, "--log", str(log), "--selections", str(_selections(tmp_path, DATE)),
                   "--ledger", str(_ledger(tmp_path, [_forward_record()])),
                   "--now", f"{DATE}T22:36:00", "--record", "--state-file", str(state)])
    assert rc == 0
    assert json.loads(state.read_text(encoding="utf-8"))[DATE]["state"] == "PASS"


def test_record_cli_pending_does_not_write(tmp_path):
    log = _log(tmp_path / "log.txt", [])
    state = tmp_path / ".forward_chain_state.json"
    rc = cfc.main(["--date", DATE, "--log", str(log), "--selections", str(_selections(tmp_path, DATE)),
                   "--ledger", str(_ledger(tmp_path, [])),
                   "--now", f"{DATE}T22:00:00", "--record", "--state-file", str(state)])
    assert rc == 2 and not state.exists()
