"""q-750 tests：闸门触发/不触发边界、峰值时点、窗口过滤、两种反事实读数与真实 dump 端到端。

全部离线：小 JSON 夹具 + 只读真实 dump；不跑回测、不写正式报告（只用 tmp_path）。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import fuse_gate_history as m  # noqa: E402

REAL_DUMP = Path(__file__).resolve().parent.parent / "data" / "logs" / "q387_b020_engine.json"


# ---------- 夹具 ----------

def _row(date, nav, cash=0.0):
    return {"date": date, "nav": float(nav), "cash": float(cash)}


def _rows(navs, start_day=1):
    """连续日线：2021-12-{start_day+i}，cash=0（敞口 100%，只关心净值判定）。"""
    return [_row(f"2021-12-{start_day + i:02d}", n) for i, n in enumerate(navs)]


def _doc(rows, fuse_override="research", days=None):
    return {
        "at": "2026-12-08T03:00:00",
        "meta": {"start": "2021-12-06", "end": "2026-12-04",
                 "days": days if days is not None else len(rows),
                 "fuse_override": fuse_override},
        "rows": [{"frozen": False}],
        "navs": {"nav": rows, "cash": rows},
    }


def _write_dump(tmp_path, doc):
    path = tmp_path / "dump.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


# ---------- 结构校验 ----------

def test_check_series_rejects_decreasing_dates():
    rows = [_row("2021-12-02", 100), _row("2021-12-01", 100)]
    with pytest.raises(ValueError):
        m.check_series(rows)


def test_check_series_rejects_negative_nav():
    with pytest.raises(ValueError):
        m.check_series([_row("2021-12-01", 100), _row("2021-12-02", -5), _row("2021-12-03", 90)])


def test_check_series_rejects_too_short():
    with pytest.raises(ValueError):
        m.check_series([_row("2021-12-01", 100)])


# ---------- 不触发样本 ----------

def test_no_trigger_series_has_no_events():
    rows = _rows([100, 101, 100.5, 99, 100, 102])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    assert scan["events"] == []
    assert scan["first_event"] is None
    assert scan["dd_events"] == [] and scan["daily_events"] == []


def test_exact_threshold_is_not_a_trigger():
    # 回撤正好 15.00%（每天 -1%，逐日走到 85）→ 严格小于判定，不触发
    rows = _rows([100.0 - i for i in range(16)])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    assert scan["events"] == []
    assert scan["dd_events"] == []

    # 单日正好 -3.00% → 不触发
    rows = _rows([100, 97.0])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    assert scan["events"] == []


# ---------- 触发样本 ----------

def test_drawdown_trigger_just_past_threshold():
    rows = _rows([100.0 - i for i in range(15)] + [84.9])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    assert len(scan["dd_events"]) == 1
    ev = scan["dd_events"][0]
    assert ev["dd_hit"] is True and ev["daily_hit"] is False
    assert ev["dd_pct"] == pytest.approx(-15.1, abs=1e-6)
    assert ev["reasons"] == ["drawdown"]


def test_daily_loss_trigger_just_past_threshold():
    rows = _rows([100, 96.99])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    assert len(scan["daily_events"]) == 1
    ev = scan["daily_events"][0]
    assert ev["daily_hit"] is True and ev["dd_hit"] is False
    assert ev["day_pct"] == pytest.approx(-3.01, abs=1e-6)


def test_both_lines_same_day_reports_both_reasons():
    rows = _rows([100, 88, 84])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    last = scan["events"][-1]
    assert last["dd_hit"] is True and last["daily_hit"] is True
    assert last["reasons"] == ["drawdown", "daily_loss"]


def test_peak_excludes_the_current_row():
    # 120 是当日新高：回撤 0%（当日不与自己比），但次日 100 要以 120 为峰 → -16.67%
    rows = _rows([100, 120, 100])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    assert [e["date"] for e in scan["events"]] == ["2021-12-03"]
    assert scan["events"][0]["peak"] == 120.0
    assert scan["events"][0]["peak_date"] == "2021-12-02"
    assert scan["events"][0]["dd_pct"] == pytest.approx(-16.6667, abs=1e-4)


def test_window_start_filters_events_but_peak_still_sees_history():
    # 12-02 的 -16% 在窗口外不记；但 12-04 判闸时峰仍是窗口前的 120
    rows = _rows([100, 84, 120, 100])
    scan = m.scan_gate_history(rows, start="2021-12-03", end=None)
    assert [e["date"] for e in scan["events"]] == ["2021-12-04"]
    assert scan["events"][0]["peak"] == 120.0
    assert scan["window_days"] == 2
    assert scan["pre_rows"] == 2


def test_window_end_excludes_later_rows():
    rows = _rows([100, 84, 83, 82])
    scan = m.scan_gate_history(rows, start="2021-12-01", end="2021-12-02")
    assert [e["date"] for e in scan["events"]] == ["2021-12-02"]
    assert scan["window_days"] == 2


def test_year_counts_split_by_calendar_year():
    rows = [_row("2021-12-30", 100), _row("2021-12-31", 84), _row("2022-01-03", 83)]
    scan = m.scan_gate_history(rows, start="2021-12-30", end=None)
    counts = m.yearly_counts(scan["dd_events"], "2021-12-30", "2022-01-03", "dd_pct")
    assert counts[0]["count"] == 1 and counts[1]["count"] == 1


# ---------- 连续段 ----------

def test_episodes_group_consecutive_days_and_split_on_gaps():
    rows = _rows([100, 84, 83, 100, 84])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    eps = m.group_episodes(scan["dd_events"], "dd_hit")
    assert [e["days"] for e in eps] == [2, 1]
    assert eps[0]["start_date"] == "2021-12-02" and eps[0]["end_date"] == "2021-12-03"
    assert eps[1]["start_date"] == "2021-12-05"


# ---------- 静态整日空仓 ----------

def test_one_day_flat_skips_the_day_after_the_trigger():
    rows = _rows([100, 90, 95, 96])
    res = m.simulate_one_day_flat(rows, [1])
    assert res["flat_days"] == 1
    assert res["skipped"][0]["flat_date"] == "2021-12-03"
    assert res["skipped"][0]["flat_day_return_pct"] == pytest.approx(5.5556, abs=1e-4)
    assert res["up_days"] == 1 and res["down_days"] == 0
    # 跳过 +5.56% 的一天 → gated 终值低于原路径
    assert res["terminal_nav_raw"] == pytest.approx(96.0)
    assert res["terminal_nav_gated"] == pytest.approx(90.0 * 96.0 / 95.0, abs=0.01)
    assert res["terminal_nav_gated"] < res["terminal_nav_raw"]


def test_one_day_flat_last_row_has_no_next_day():
    rows = _rows([100, 90])
    res = m.simulate_one_day_flat(rows, [1])
    assert res["flat_days"] == 0
    assert res["no_next_day"] == ["2021-12-02"]
    assert res["terminal_nav_gated"] == pytest.approx(res["terminal_nav_raw"])


def test_one_day_flat_cumulative_log_matches_terminal():
    rows = _rows([100, 84, 80, 90])
    res = m.simulate_one_day_flat(rows, [1])
    # 触发 12-02，跳过 12-03（80/84-1 = -4.7619%，log = -0.048790）
    assert res["skipped"][0]["flat_day_log"] == pytest.approx(-0.048790, abs=1e-6)
    assert res["flat_days_sum_log"] == pytest.approx(-0.048790, abs=1e-6)
    # gated 终值 = 84 × 90/80（跳过那一天的跌幅不再计入）
    assert res["terminal_nav_gated"] == pytest.approx(84.0 * 90.0 / 80.0, abs=0.01)
    assert res["terminal_nav_gated"] > res["terminal_nav_raw"]


# ---------- 动态：清仓+次日重建 ----------

def test_rebuild_gate_single_trigger_then_resume():
    rows = _rows([100, 84, 90, 95, 99])
    res = m.simulate_rebuild_gate(rows, start="2021-12-01", end=None)
    assert res["trigger_count"] == 1
    assert res["flat_days"] == 1
    assert res["first_trigger"]["date"] == "2021-12-02"
    assert res["first_flat"]["date"] == "2021-12-03"
    # 反事实：84 之后空一天，再按 95/90 恢复（终值保留两位小数）
    assert res["terminal_nav"] == pytest.approx(84.0 * 95.0 / 90.0 * 99.0 / 95.0, abs=0.01)


def test_rebuild_gate_cascades_when_still_below_the_line():
    rows = _rows([100, 84, 90, 84, 90, 84, 90])
    res = m.simulate_rebuild_gate(rows, start="2021-12-01", end=None)
    assert res["trigger_count"] == 3
    assert res["flat_days"] == 3
    # 触发/空仓交替：空仓日都在触发日的次日
    assert [t["idx"] for t in res["triggers"]] == [1, 3, 5]
    assert [f["idx"] for f in res["flats"]] == [2, 4, 6]


def test_rebuild_gate_without_trigger_is_identity():
    rows = _rows([100, 101, 100.5, 99, 100])
    res = m.simulate_rebuild_gate(rows, start="2021-12-01", end=None)
    assert res["trigger_count"] == 0 and res["flat_days"] == 0
    assert res["terminal_nav"] == pytest.approx(100.0, abs=0.01)
    assert res["max_dd_pct_gated"] == pytest.approx((99.0 / 101.0 - 1.0) * 100.0, abs=1e-4)


def test_rebuild_gate_daily_only_has_no_drawdown_cascade():
    rows = _rows([100, 96, 97, 98])
    res = m.simulate_rebuild_gate(rows, dd_limit=1.0, daily_limit=0.03, start="2021-12-01", end=None)
    assert res["trigger_count"] == 1
    assert res["flat_days"] == 1
    assert res["terminal_nav"] == pytest.approx(96.0 * 98.0 / 97.0, abs=0.01)


# ---------- 生产 permanent ----------

def test_production_freeze_counts_days_after_first_event():
    rows = _rows([100, 96.9, 96.8, 96.7, 96.6])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    prod = m.production_freeze(scan)
    assert prod["triggered"] is True
    assert prod["frozen_at"] == "2021-12-02"
    assert prod["reason"] == "daily_loss"
    assert prod["window_offset"] == 1
    assert prod["trading_days_after"] == scan["window_days"] - 1 - 1


def test_production_freeze_untriggered():
    rows = _rows([100, 101, 100.5])
    scan = m.scan_gate_history(rows, start="2021-12-01", end=None)
    prod = m.production_freeze(scan)
    assert prod["triggered"] is False
    assert prod["trading_days_after"] == 0


# ---------- 真实 dump 端到端 ----------

@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 未落盘")
def test_real_dump_trigger_counts_reconcile():
    doc = m.dea.load_dump(str(REAL_DUMP))
    rows = doc["navs"]["nav"]
    m.check_series(rows)
    scan = m.scan_gate_history(rows)
    assert scan["series_rows"] == 1213
    assert scan["window_days"] == 1212
    assert len(scan["dd_events"]) == 1147
    assert len(scan["daily_events"]) == 32
    assert scan["both_events"] == 31
    assert scan["first_dd_event"]["date"] == "2022-03-14"
    assert scan["first_daily_event"]["date"] == "2022-01-27"
    assert scan["first_dd_event"]["dd_pct"] == pytest.approx(-15.3125, abs=1e-4)
    assert scan["first_daily_event"]["dd_pct"] == pytest.approx(-8.3666, abs=1e-4)


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 未落盘")
def test_real_dump_total_return_matches_q387():
    doc = m.dea.load_dump(str(REAL_DUMP))
    rows = doc["navs"]["nav"]
    res = m.simulate_one_day_flat(rows, [])
    assert res["total_pct_raw"] == pytest.approx(m.EXPECTED_TOTAL_PCT, abs=0.01)
    assert res["terminal_nav_gated"] == pytest.approx(res["terminal_nav_raw"])


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 未落盘")
def test_main_writes_report_and_json(tmp_path):
    out = tmp_path / "r.md"
    js = tmp_path / "r.json"
    rc = m.main(["--out", str(out), "--json-out", str(js)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "# q-750" in text and "## 结论" in text and "## 五、验收对账" in text
    assert "1147 / 1212" in text
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["flags"] == []
    assert payload["window"]["days_in_window"] == 1212
    assert payload["rebuild_gate_both"]["max_dd_pct_gated"] < 0
    assert payload["scan"]["next_returns"]["2022-01-27"] == pytest.approx(0.91, abs=1e-2)


def test_main_flags_non_research_dump(tmp_path):
    rows = [_row("2021-12-03", 100, 100), _row("2021-12-06", 99, 99), _row("2026-12-04", 80, 80)]
    dump = _write_dump(tmp_path, _doc(rows, fuse_override="permanent"))
    rc = m.main(["--dump", str(dump), "--start", "2021-12-06", "--end", "2026-12-04",
                 "--out", str(tmp_path / "r.md"), "--json-out", str(tmp_path / "r.json")])
    assert rc == 1
    payload = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert "dump_not_research_mode" in payload["flags"]


def test_main_returns_2_on_missing_dump(tmp_path):
    rc = m.main(["--dump", str(tmp_path / "nope.json"), "--json"])
    assert rc == 2


def test_main_returns_2_on_bad_structure(tmp_path):
    dump = tmp_path / "bad.json"
    dump.write_text(json.dumps({"navs": {"nav": [_row("2021-12-01", 100)]}}), encoding="utf-8")
    rc = m.main(["--dump", str(dump), "--json"])
    assert rc == 2
