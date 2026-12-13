"""tests/test_forward_gap_sentinel.py — forward 断更 + A 级计数哨兵（q-646）。

守六件事（对应 q-646 的 accept 六条坏样本：连续 / 断更 / 首条缺失 / 坏 JSON / 空文件 / 时区）：

1. 连续三个交易日全真实 → OK / rc=0，streak=3，gap=0；
2. 中间缺一个交易日 → 断更按**交易日**数 1，streak 从断点重算，rc=1；
3. 台账里只有补录（backfill≠0）→ 没有真实记录，CANNOT_RUN / rc=2（不许把补录当 A 级证据）；
4. 台账 JSON 坏了 → rc=2 并说清读不懂；
5. 空文件 → rc=2（不是「0 条真实记录」这种看似健康的结论）；
6. 时区：``+08:00`` 当日晚间算真实；跨日 ``Z`` 时间戳被拒；``--now`` 无时区按上海；22:35 之前
   当天还不算「该落盘」，参考日回退到上一交易日。

另加三条：backfill=0 但隔日补跑必须单列「标签异常」（2026-12-04 实账就是这个坑）、
183 天与 ``autonomy_gate_check.SIX_MONTH_DAYS`` 不漂移、满 6 个月的名义日落在周六时
首个可达成交易日顺延。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclass 要按 __module__ 反查命名空间
    spec.loader.exec_module(module)
    return module


sentinel = _load("forward_gap_sentinel_under_test", "scripts/forward_gap_sentinel.py")


def rec(trade_date: str, *, backfill: int = 0, predicted_at: str | None = None) -> dict:
    """一条最小现实记录；``predicted_at`` 缺省=当日 22:40（可判真实）。"""
    predicted = predicted_at if predicted_at is not None else f"{trade_date}T22:40:00+08:00"
    return {
        "record_type": "daily_forecast_snapshot",
        "trade_date": trade_date,
        "predicted_at": predicted,
        "backfill": backfill,
        "predictions_status": "ok",
        "data_cutoff": {"archive_generated_at": f"{trade_date}T15:10:00+08:00"},
    }


def at(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp)


# ---------------------------------------------------------------- accept 六条

def test_continuous_three_days_is_ok():
    rows = [rec("2026-12-01"), rec("2026-12-02"), rec("2026-12-03")]
    result = sentinel.analyze(rows, now=at("2026-12-03T23:00:00+08:00"))
    assert result["verdict"] == "OK" and result["rc"] == 0
    assert result["real_days"] == 3 and result["streak_days"] == 3
    assert result["gap_trading_days"] == 0
    assert result["first_real"] == "2026-12-01" and result["last_real"] == "2026-12-03"
    assert result["per_day"] == {"2026-12-01": 1, "2026-12-02": 1, "2026-12-03": 1}


def test_gap_counts_trading_days_not_calendar_days():
    rows = [rec("2026-12-01"), rec("2026-12-03")]  # 12-02 缺
    result = sentinel.analyze(rows, now=at("2026-12-04T23:00:00+08:00"))
    assert result["verdict"] == "GAP" and result["rc"] == 1
    assert result["last_real"] == "2026-12-03"
    assert result["gap_trading_days"] == 1  # 12-04 该落盘而没落；12-02 已在首尾之间，不重复算
    assert result["streak_days"] == 1 and result["streak_start"] == "2026-12-03"
    assert result["today_has_real"] is False


def test_no_real_record_is_cannot_run():
    rows = [rec("2026-12-04", backfill=1)]
    result = sentinel.analyze(rows, now=at("2026-12-07T23:00:00+08:00"))
    assert result["verdict"] == "CANNOT_RUN" and result["rc"] == 2
    assert "没有一条真实前瞻" in result["reason"]
    assert [e["reason"] for e in result["excluded"]][0].startswith("backfill=1")


def test_bad_json_rc2(tmp_path):
    bad = tmp_path / "daily_snapshots.json"
    bad.write_text('{"records": [', encoding="utf-8")
    assert sentinel.main(["--ledger", str(bad)]) == 2


def test_empty_file_rc2(tmp_path):
    empty = tmp_path / "daily_snapshots.json"
    empty.write_text("", encoding="utf-8")
    assert sentinel.main(["--ledger", str(empty)]) == 2


def test_timezone_handling_and_ready_gate():
    # 当日晚间 +08:00 → 真实；跨日 Z（= 次日 14:30 上海）→ 拒
    rows = [rec("2026-12-04"),
            rec("2026-12-04", predicted_at="2026-12-05T06:30:00Z"),
            rec("2026-12-07", predicted_at="2026-12-07T22:40:00+08:00")]
    before = sentinel.analyze(rows, now=at("2026-12-07T18:00:00+08:00"))
    after = sentinel.analyze(rows, now=at("2026-12-07T23:00:00+08:00"))
    # 18:00 还没到 22:35：参考日仍是 12-04，12-07 那条不算「该落盘」
    assert before["reference_day"] == "2026-12-04"
    assert before["today_due"] is False
    assert before["gap_trading_days"] == 0
    # 23:00 已过落盘时点：参考日=12-07，当日有真实记录 → 仍 OK
    assert after["reference_day"] == "2026-12-07"
    assert after["today_due"] is True and after["today_has_real"] is True
    assert after["verdict"] == "OK"
    # 跨日 Z 时间戳不算真实，且原因点到「晚于 trade_date」
    z_reason = [e["reason"] for e in after["excluded"] if "Z" in e["reason"] or "晚于" in e["reason"]]
    assert any("2026-12-05T06:30:00Z" in r for r in z_reason)
    # 无时区的 --now 按上海解释（naive 注入不得让参考日漂成 UTC 的前一天）
    assert sentinel.analyze(rows, now=datetime(2026, 12, 7, 23, 0))["reference_day"] == "2026-12-07"


# ---------------------------------------------------------------- 额外三条

def test_backfill0_but_late_is_labelled_not_counted():
    """实账 12-04 第 2 行：backfill 写 0，predicted_at 却在 12-05 —— 必须单列标签异常。"""
    rows = [rec("2026-12-04", backfill=0, predicted_at="2026-12-05T21:53:20+08:00")]
    result = sentinel.analyze(rows, now=at("2026-12-07T23:00:00+08:00"))
    assert result["verdict"] == "CANNOT_RUN" and result["rc"] == 2
    assert result["backfill0_rows"] == 1 and result["backfill0_real_rows"] == 0
    assert result["excluded"][0]["reason"].endswith("（隔日补跑，标签异常）")


def test_six_month_constant_matches_autonomy_gate():
    gate = _load("autonomy_gate_check_under_test", "scripts/autonomy_gate_check.py")
    assert sentinel.SIX_MONTH_DAYS == gate.SIX_MONTH_DAYS == 183


def test_six_month_target_rolls_forward_over_weekend():
    rows = [rec("2026-12-04")]
    result = sentinel.analyze(rows, now=at("2026-12-07T18:00:00+08:00"))
    six = result["six_month"]
    assert six["target_calendar"] == "2027-06-05"  # 周六
    assert six["first_possible_day"] == "2027-06-07"  # 顺延到周一
    assert six["remaining_calendar_days"] == 182
    assert six["satisfied"] is False and six["span_days"] == 0


def test_cli_ok_rc0_and_json(tmp_path, capsys):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": [rec("2026-12-01"), rec("2026-12-02")]}),
                      encoding="utf-8")
    rc = sentinel.main(["--ledger", str(ledger), "--now", "2026-12-02T23:00:00+08:00", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["verdict"] == "OK" and payload["streak_days"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
