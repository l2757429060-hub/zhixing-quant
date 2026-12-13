"""pipeline/forward_score.py 的离线单测：不联网、不读真实台账、不碰券商口径。"""
from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from pipeline import forward_score as fs


def _bars(rows):
    """rows: [(date, open, close), ...] 允许乱序传入。"""
    return pd.DataFrame(rows, columns=["date", "open", "close"])


def _weekday_bars(n: int = 30):
    """从 2026-12-07 起的工作日序列（与真实台账同一时区口径，纯造数）。"""
    days = pd.bdate_range("2026-12-07", periods=n)
    return _bars([(d, 10.0 + i, 10.0 + i * 1.5) for i, d in enumerate(days)])


# ── normalize_bars ──────────────────────────────────────────────────────────

def test_normalize_bars_sorts_and_trims():
    raw = _bars([("2026-12-09", 11.0, 11.5), ("2026-12-07", 10.0, 10.5), ("2026-12-08", 10.5, 11.0)])
    out = fs.normalize_bars(raw)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert list(out.columns) == ["date", "open", "close"]


def test_normalize_bars_rejects_empty_and_missing_columns():
    with pytest.raises(ValueError):
        fs.normalize_bars(_bars([]))
    with pytest.raises(ValueError):
        fs.normalize_bars(pd.DataFrame([{"date": "2026-12-07", "open": 10.0}]))


def test_normalize_bars_drops_bad_dates():
    raw = _bars([("2026-12-07", 10.0, 10.5), ("not-a-date", 9.0, 9.5)])
    out = fs.normalize_bars(raw)
    assert len(out) == 1


# ── entry_position ──────────────────────────────────────────────────────────

def test_entry_position_is_next_session():
    bars = _weekday_bars(3)
    assert fs.entry_position(bars, "2026-12-06") == 0        # 周日 → 周一
    assert fs.entry_position(bars, "2026-12-08") == 2        # 已在该日 → 取下一日
    assert fs.entry_position(bars, "2026-12-31") is None     # 数据还没到


def test_entry_position_empty_bars():
    assert fs.entry_position(None, "2026-12-07") is None
    assert fs.entry_position(_bars([]), "2026-12-07") is None


# ── score_pick ──────────────────────────────────────────────────────────

def test_score_pick_closed_uses_next_open_and_horizon_close():
    bars = _weekday_bars(10)  # 12-07 open 10.0；12-11 是第 5 个交易日
    got = fs.score_pick(bars, "2026-12-06", 5, cost_one_side=0.0025)
    assert got["status"] == "closed"
    assert got["entry_date"] == "2026-12-07" and got["entry_open"] == 10.0
    assert got["exit_date"] == "2026-12-11"
    assert got["days_held"] == 5
    expected_exit = float(bars.at[4, "close"])
    assert got["exit_close"] == round(expected_exit, 4)
    assert got["gross_return"] == pytest.approx(expected_exit / 10.0 - 1, abs=1e-6)
    assert got["net_return"] == pytest.approx(got["gross_return"] - 0.005, abs=1e-6)


def test_score_pick_pending_when_no_session_after_trade_date():
    bars = _weekday_bars(3)
    got = fs.score_pick(bars, "2026-12-09", 5)
    assert got["status"] == "pending" and got["reason"] == "no_session_after_trade_date"
    assert got["net_return"] is None


def test_score_pick_marks_when_horizon_not_reached():
    bars = _weekday_bars(7)  # 入场 12-07，只走到第 7 个交易日
    got = fs.score_pick(bars, "2026-12-06", 10)
    assert got["status"] == "mark"
    assert got["days_held"] == 7 < 10
    assert got["exit_date"] == "2026-12-15"
    assert got["net_return"] is not None


def test_score_pick_skips_bad_prices_and_bad_horizon():
    bars = _bars([("2026-12-07", 0.0, 10.0), ("2026-12-08", 10.0, 11.0)])
    got = fs.score_pick(bars, "2026-12-06", 1)
    assert got["status"] == "skipped" and got["reason"] == "bad_entry_open"

    bars2 = _bars([("2026-12-07", 10.0, None), ("2026-12-08", 10.0, 11.0)])
    got2 = fs.score_pick(bars2, "2026-12-06", 1)
    assert got2["status"] == "skipped" and got2["reason"] == "bad_exit_close"

    with pytest.raises(ValueError):
        fs.score_pick(_weekday_bars(3), "2026-12-06", 0)

    got3 = fs.score_pick(None, "2026-12-06", 5)
    assert got3["status"] == "skipped" and got3["reason"] == "行情为空"


def test_score_pick_zero_cost_is_pure_gross():
    bars = _weekday_bars(10)
    got = fs.score_pick(bars, "2026-12-06", 5, cost_one_side=0.0)
    assert got["net_return"] == got["gross_return"]


# ── score_snapshot ──────────────────────────────────────────────────────────

def _record(trade_date="2026-12-06", codes=("000001",), backfill=0):
    return {
        "trade_date": trade_date,
        "predicted_at": f"{trade_date}T22:30:00+08:00",
        "backfill": backfill,
        "data_cutoff": {"signal_date": trade_date,
                        "archive_generated_at": f"{trade_date}T21:58:53+08:00",
                        "data_as_of": trade_date},
        "model_fingerprint": {"fingerprint": f"fp-{trade_date}"},
        "predictions": {
            "consensus": [
                {"rank": i + 1, "code": c, "name": f"票{c}"} for i, c in enumerate(codes)
            ]
        },
    }


def test_score_snapshot_without_predictions():
    got = fs.score_snapshot({"trade_date": "2026-12-06", "predictions": {"consensus": []}}, {})
    assert got["status"] == "no_predictions" and got["n_picks"] == 0


def test_score_snapshot_aggregates_closed_and_mark():
    bars = _weekday_bars(8)
    got = fs.score_snapshot(_record(codes=("000001", "000002")), {"000001": bars, "000002": bars}, horizons=(5, 10))
    assert got["status"] == "scored"
    five = got["horizons"][5]["summary"]
    ten = got["horizons"][10]["summary"]
    assert five["status"] == "closed" and five["n_closed"] == 2 and five["n_pending"] == 0
    assert ten["status"] == "mark" and ten["n_mark"] == 2
    assert five["realized_net_equal_weight"] == pytest.approx(five["mark_net_equal_weight"], abs=1e-9)
    assert ten["realized_net_equal_weight"] is None


def test_score_snapshot_marks_missing_bars_as_skipped():
    got = fs.score_snapshot(_record(), {"000001": _weekday_bars(8)}, horizons=(5,))
    assert got["horizons"][5]["summary"]["status"] == "closed"

    got2 = fs.score_snapshot(_record(), {}, horizons=(5,))
    summary = got2["horizons"][5]["summary"]
    assert summary["status"] == "pending" and summary["n_skipped"] == 1
    assert got2["horizons"][5]["picks"][0]["reason"] == "no_bars"


# ── score_ledger ──────────────────────────────────────────────────────────

def test_score_ledger_excludes_backfill_by_default():
    records = [_record("2026-12-06", backfill=0), _record("2026-12-03", backfill=1)]
    got = fs.score_ledger(records, {"000001": _weekday_bars(30)}, horizons=(5,))
    assert got["n_records"] == 2 and got["n_scored_days"] == 1
    assert [d["trade_date"] for d in got["days"]] == ["2026-12-06"]

    got2 = fs.score_ledger(records, {"000001": _weekday_bars(30)}, horizons=(5,), include_backfill=True)
    assert got2["n_scored_days"] == 2 and got2["include_backfill"] is True


def test_score_ledger_excludes_mislabelled_forward_rows():
    """backfill=0 但隔天补跑：不能进前瞻评分，要单独计数并写进报告。"""
    fake = _record("2026-12-04")
    fake["predicted_at"] = "2026-12-05T21:53:20+08:00"
    got = fs.score_ledger([fake], {"000001": _weekday_bars(30)}, horizons=(5,))
    assert got["days"] == [] and got["n_scored_days"] == 0
    assert got["n_mislabelled_records"] == 1
    assert "标签异常已剔除 1 条" in fs.render_markdown(got)


def test_score_ledger_averages_days_and_skips_empty():
    bars = _weekday_bars(30)
    got = fs.score_ledger(
        [_record("2026-12-06"), {"trade_date": "2026-12-07", "backfill": 0,
                                 "predictions": {"consensus": []}}],
        {"000001": bars}, horizons=(5,),
    )
    block = got["by_horizon"][5]
    assert block["n_snapshots"] == 1  # 空快照不计入
    assert block["n_with_realized"] == 1
    assert block["realized_net_avg"] == pytest.approx(
        got["days"][0]["horizons"][5]["summary"]["realized_net_equal_weight"], abs=1e-9
    )


def test_dedupe_prefers_real_forward_over_backfill_same_day():
    """同日两条：补录在前、真前瞻在后，不能把真记录折叠掉。"""
    posthoc = _record("2026-12-04", backfill=1)
    real = _record("2026-12-04")
    kept, dropped = fs.dedupe_by_trade_date([posthoc, real])
    assert dropped == 1 and kept == [real]


def test_score_ledger_dedupes_same_trade_date():
    """同一天落了两条（内容指纹变了就会再写一条），兑现时只能算一次。"""
    records = [_record("2026-12-06"), _record("2026-12-06"), _record("2026-12-07")]
    got = fs.score_ledger(records, {"000001": _weekday_bars(30)}, horizons=(5,))
    assert got["n_records"] == 3
    assert got["n_unique_days"] == 2 and got["n_duplicate_records"] == 1
    assert [d["trade_date"] for d in got["days"]] == ["2026-12-06", "2026-12-07"]
    assert got["by_horizon"][5]["n_snapshots"] == 2


def test_score_ledger_keeps_earliest_and_reports_zero_without_dupes():
    """保留最早一条：它最接近当时，最少被事后信息污染。"""
    first = _record("2026-12-06")
    second = _record("2026-12-06")
    second["predictions"] = {"consensus": [{"code": "000002", "rank": 1}]}
    kept, dropped = fs.dedupe_by_trade_date([first, second])
    assert dropped == 1 and kept == [first]

    got = fs.score_ledger([first], {"000001": _weekday_bars(30)}, horizons=(5,))
    assert got["n_duplicate_records"] == 0 and got["n_unique_days"] == 1


def test_score_ledger_all_pending_gives_none_average():
    bars = _weekday_bars(3)  # 12-07 / 12-08 / 12-09
    got = fs.score_ledger([_record("2026-12-09")], {"000001": bars}, horizons=(5,))
    block = got["by_horizon"][5]
    assert block["n_with_realized"] == 0
    assert block["realized_net_avg"] is None and block["mark_net_avg"] is None


# ── render_markdown / load_ledger ──────────────────────────────────────────

def test_render_markdown_has_tables_and_disclaimer():
    got = fs.score_ledger([_record("2026-12-06")], {"000001": _weekday_bars(30)}, horizons=(5, 10, 20))
    text = fs.render_markdown(got)
    assert "## 分期汇总" in text and "| 5 日 |" in text
    assert "逐日明细" in text and "000001" in text
    assert "不构成收益承诺" in text


def test_render_markdown_handles_empty_and_no_predictions():
    got = fs.score_ledger([], {}, horizons=(5,))
    text = fs.render_markdown(got)
    assert "快照 0 条" in text and "| 5 日 | 0 | 0 | — | — |" in text

    got2 = fs.score_snapshot({"trade_date": "2026-12-06", "predictions": {"consensus": []}}, {}, horizons=(5,))
    assert "no_predictions" in fs.render_markdown({"by_horizon": {}, "days": [got2]})


def test_load_ledger_reads_records(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"version": 1, "records": [_record()]}, ensure_ascii=False), encoding="utf-8")
    assert len(fs.load_ledger(str(path))) == 1

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError):
        fs.load_ledger(str(bad))


def test_format_pct():
    assert fs._fmt_pct(None) == "—"
    assert fs._fmt_pct(0.0123) == "+1.23%"
    assert fs._fmt_pct(-0.02) == "-2.00%"
