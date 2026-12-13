"""tests/test_trading_calendar_coverage_gate.py — 结算日越界哨兵（q-350 / q-405）。

守五件事：

1. 2026 内正常结算不误杀（rc=0）；
2. 跨到 2027 **不再判死**：2027 有 provisional 休市表（q-405），但输出必须打
   ``OK(provisional)``，JSON 里 ``provisional=true``——覆盖 ≠ 已核实；
3. 跨到**没登记**的年份（2028）仍必须 FAIL 并点名，不许静默按「周末近似」推进；
4. 休市区间真的参与计数：合成日历里跨过国庆 10-01~07 后，20 个交易日必须落在
   10-30，而不是把假期当交易日数出来；
5. 建仓日落在非交易日要顺延并写明；覆盖年要求 `sources` 与 `closed_ranges` 同时存在。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "trading_calendar_coverage_gate_under_test",
    ROOT / "scripts" / "trading_calendar_coverage_gate.py")
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)

REAL_CALENDAR = ROOT / "config" / "trading_calendar.json"


def _fixture(tmp_path, closed_ranges, sources=None, provisional=None):
    path = tmp_path / "calendar.json"
    payload = {
        "exchange": "CN_A",
        "sources": sources if sources is not None else {y: f"https://example.com/{y}" for y in closed_ranges},
        "closed_ranges": closed_ranges,
    }
    if provisional is not None:
        payload["provisional"] = provisional
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_2026_settlement_in_range_returns_0(capsys):
    rc = gate.main(["--trade-date", "2026-11-20", "--calendar", str(REAL_CALENDAR)])
    out = capsys.readouterr().out
    assert rc == 0, "2026 内的结算不该被判越界"
    assert "结算 2026-12-18" in out and "2024–2027" in out
    assert "provisional" not in out, "2026 已核实，不许打 provisional 标记"


def test_crossing_into_2027_passes_but_flags_provisional(capsys):
    """2027 有推算表：不再判死，但必须写明未核实（q-405）。"""
    rc = gate.main(["--trade-date", "2026-12-15", "--calendar", str(REAL_CALENDAR)])
    out = capsys.readouterr().out
    assert rc == 0, "2027 已经有 provisional 表，结算日不该再判死"
    assert "2027-01-13" in out and "OK(provisional)" in out
    assert "未核实" in out and "整年替换" in out


def test_unregistered_year_still_fails_and_names_it(capsys):
    """2028 完全没登记 → 照旧 FAIL 并点名（覆盖 ≠ 猜）。"""
    rc = gate.main(["--trade-date", "2027-12-15", "--calendar", str(REAL_CALENDAR)])
    out = capsys.readouterr().out
    assert rc == 1, "没登记的年份必须 FAIL"
    assert "缺 2028 年" in out and "超出交易日历覆盖" in out


def test_settlement_really_skips_holiday_ranges(tmp_path):
    """9-28 建仓 + 20 交易日，跨过 10-01~07 长假 → 结算 11-02（长假 5 个工作日不算）。"""
    cal = _fixture(tmp_path, {"2026": [["10-01", "10-07"]]})
    res = gate.check("2026-09-28", 20, cal)
    assert res["entry"] == "2026-09-28" and res["entry_adjusted"] is False
    assert res["settle"] == "2026-11-02", "假期被当成交易日会把结算日算早 5 天"
    assert res["ok"] is True and res["missing_years"] == []
    assert res["provisional"] is False


def test_non_trading_entry_rolls_forward(tmp_path):
    """10-03 是周六 → 顺延到 10-08（长假后首个交易日），结算 11-05。"""
    cal = _fixture(tmp_path, {"2026": [["10-01", "10-07"]]})
    res = gate.check("2026-10-03", 20, cal)
    assert res["entry_adjusted"] is True
    assert res["entry"] == "2026-10-08"
    assert res["settle"] == "2026-11-05"


def test_year_with_ranges_but_no_source_is_not_covered(tmp_path, capsys):
    """只有休市区间、没有来源 → 仍算未覆盖，越界照样 FAIL。"""
    cal = _fixture(tmp_path, {
        "2026": [["10-01", "10-07"]],
        "2028": [["01-01", "01-03"]],
    }, sources={"2026": "https://example.com/2026"})
    rc = gate.main(["--trade-date", "2026-12-15", "--calendar", str(cal)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "缺 2027 年" in out
    res = gate.check("2026-12-15", 20, cal)
    assert res["missing_years"] == [2027] and 2026 in res["covered_years"]


def test_provisional_is_recognised_two_ways(tmp_path):
    """显式 `provisional` 段与来源前缀 `provisional://`，两种写法都必须认出来。"""
    declared = _fixture(tmp_path, {"2026": [["10-01", "10-07"]], "2027": [["01-01", "01-01"]]},
                        sources={"2026": "https://example.com/2026", "2027": "https://example.com/2027"},
                        provisional={"2027": {"basis": "test"}})
    assert gate.check("2026-12-15", 20, declared)["provisional_years"] == [2027]

    prefixed = _fixture(tmp_path, {"2026": [["10-01", "10-07"]], "2027": [["01-01", "01-01"]]},
                        sources={"2026": "https://example.com/2026",
                                 "2027": "provisional://not-published"})
    assert gate.check("2026-12-15", 20, prefixed)["provisional_years"] == [2027]


def test_missing_calendar_returns_cannot_run(capsys, tmp_path):
    rc = gate.main(["--trade-date", "2026-11-20", "--calendar", str(tmp_path / "nope.json")])
    out = capsys.readouterr().out
    assert rc == 2 and "CANNOT_RUN" in out


def test_json_is_machine_readable(capsys):
    rc = gate.main(["--trade-date", "2026-12-15", "--calendar", str(REAL_CALENDAR), "--json"])
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert rc == 0 and payload["ok"] is True
    assert payload["settle"] == "2027-01-13"
    assert payload["missing_years"] == [] and payload["provisional_years"] == [2027]
    assert payload["provisional"] is True
