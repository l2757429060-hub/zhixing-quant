"""tests/test_forward_settle_calendar.py — q-335 结算日历。

口径只有一条：入场日 = 信号日的下一个交易日，入场日记为第 1 根 bar，
结算日 = 入场日后第 horizon-1 个交易日（与 pipeline/forward_score.py 的
exit_pos = i + horizon - 1 对齐）。四条样例各守一类边界：

* 正常 5 日；
* 跨周末；
* 跨 2026 国庆长假（交易所日历核实段）；
* 末日窗口落在 2027（日历未核实段，必须标 provisional，不许冒充 verified）。

另加两条：与 paper_calendar 逐日对账差异必须为 0；paper 的 HOLIDAYS 一旦变化，
对账假设立即失效并报出来。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "forward_settle_calendar_under_test", ROOT / "scripts" / "forward_settle_calendar.py")
fsc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fsc)


def test_normal_five_days():
    row = fsc.settlement(date(2026, 12, 7), 5)
    assert row == {"horizon": 5, "entry_date": "2026-12-08",
                   "settle_date": "2026-12-14", "level": "verified"}


def test_cross_weekend():
    # 2026-12-10 周四 → 入场 12-11 周五；第 5 根 bar 落在下周四
    row = fsc.settlement(date(2026, 12, 10), 5)
    assert (row["entry_date"], row["settle_date"]) == ("2026-12-11", "2026-12-17")
    assert row["level"] == "verified"


def test_cross_long_holiday():
    # 2026-09-29 的信号在 09-30 入场；第 2~5 根 bar 跨过 10-01~10-07 休市
    row = fsc.settlement(date(2026, 9, 29), 5)
    assert (row["entry_date"], row["settle_date"]) == ("2026-09-30", "2026-10-13")
    assert row["level"] == "verified"


def test_window_end_falls_in_unverified_year():
    payload = fsc.calendar(date(2026, 12, 31))
    rows = {row["horizon"]: row for row in payload["rows"]}
    assert rows[5]["settle_date"] == "2027-01-08" and rows[5]["level"] == "provisional"
    assert rows[20]["settle_date"] == "2027-01-29" and rows[20]["level"] == "provisional"
    assert set(payload["coverage_gap"]) == {"5日", "20日"}
    assert "2027" in payload["coverage_gap"]["20日"]


def test_first_snapshot_calendar_matches_goal_nodes():
    """12-07 快照：5 日 12-14 与 GOAL 一致；20 日落到 2027，必须显式 provisional。"""
    payload = fsc.calendar(date(2026, 12, 7))
    rows = {row["horizon"]: row for row in payload["rows"]}
    assert rows[5]["settle_date"] == "2026-12-14"
    assert rows[20]["level"] == "provisional"
    assert payload["coverage"]["provisional_years"] == [2027]
    assert "provisional" in payload["coverage"]["provisional_source"]
    assert "2027" in payload["coverage_gap"]["20日"]


def test_cross_check_with_paper_calendar_has_zero_drift():
    # 只对已核实段（到 2026-12-31）对账：2027 春节之后 paper 只认元旦，两边必然分叉，
    # 分叉不是 bug，是「没有第三方可比」——所以窗口收在年末，不硬凑 0 差异（q-405）。
    result = fsc.cross_check()
    assert result["checked"] > 50
    assert result["diffs"] == []


def test_paper_holidays_contract_guard():
    paper = fsc._load_paper_calendar()
    assert set(paper.HOLIDAYS) == {date(2027, 1, 1)}, "paper 的临时休市变了，对账假设要重定"


def test_non_trading_signal_is_cannot_run(capsys):
    assert fsc.main(["--date", "2026-12-05"]) == 2
    assert "不是交易日" in capsys.readouterr().out


def test_cli_writes_json(tmp_path, capsys):
    out = tmp_path / "cal.json"
    rc = fsc.main(["--date", "2026-12-07", "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "forward_settle_calendar_v1"
    assert payload["entry_rule"] == "next_trading_day"
    assert [row["horizon"] for row in payload["rows"]] == [5, 20]
    assert "2027-01-05" in capsys.readouterr().out


def test_entry_is_strictly_next_trading_day():
    entry, level = fsc.next_trading_day(date(2026, 12, 11))   # 周五 → 下周一
    assert entry == date(2026, 12, 14) and level == "verified"
    entry, _ = fsc.next_trading_day(date(2026, 12, 31))      # 年末 → 2027-01-04
    assert entry == date(2027, 1, 4)
    assert fsc.next_trading_day(date(2026, 12, 31))[1] == "provisional"
    assert fsc.nth_after(date(2026, 12, 8), 0) == (date(2026, 12, 8), "verified")


def test_settlement_rejects_bad_horizon():
    import pytest
    with pytest.raises(ValueError):
        fsc.settlement(date(2026, 12, 7), 0)
