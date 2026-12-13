"""scripts/forward_slippage.py 的单测：纯造数，不联网、不读真实台账、不碰真实行情。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from utils.csv_manager import CSVManager

ROOT = Path(__file__).resolve().parents[1]


def _load_cli():
    path = ROOT / "scripts" / "forward_slippage.py"
    spec = importlib.util.spec_from_file_location("forward_slippage_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bars(rows):
    """rows: [(date, open, high, low, close, volume), ...]，允许乱序。"""
    return pd.DataFrame(
        rows, columns=["date", "open", "high", "low", "close", "volume"]
    )


def _flat(dates, close=10.0, open_=None, high=None, low=None, volume=1000):
    open_ = close if open_ is None else open_
    return _bars([
        (d, open_, high if high is not None else open_ + 0.1,
         low if low is not None else open_ - 0.1, close, volume)
        for d in dates
    ])


SIGNAL_DAYS = ["2026-12-03", "2026-12-04"]


# ── limit_pct / limit_prices ──────────────────────────────────────────────────

def test_limit_pct_by_board_and_st():
    fs = _load_cli()
    assert fs.limit_pct("600000") == 0.10
    assert fs.limit_pct("000001") == 0.10
    assert fs.limit_pct("300750") == 0.20
    assert fs.limit_pct("688981") == 0.20
    assert fs.limit_pct("830799") == 0.30
    assert fs.limit_pct("600000", "ST 某某") == 0.05
    assert fs.limit_pct("600000", "*ST 某某") == 0.05


def test_limit_prices_rounds_to_cent():
    fs = _load_cli()
    up, down = fs.limit_prices(10.00, 0.10)
    assert (up, down) == (11.00, 9.00)
    up, down = fs.limit_prices(3.33, 0.10)
    assert up == 3.66 and down == 3.0
    up, _ = fs.limit_prices(7.77, 0.20)
    assert up == 9.32


# ── gap_bp / tick_bp / percentile ─────────────────────────────────────────────

def test_gap_and_tick_bp():
    fs = _load_cli()
    assert fs.gap_bp(10.05, 10.00) == pytest.approx(50.0)
    assert fs.gap_bp(9.95, 10.00) == pytest.approx(-50.0)
    assert fs.tick_bp(10.00) == pytest.approx(10.0)
    assert fs.tick_bp(2.00) == pytest.approx(50.0)


def test_percentile_linear_interpolation():
    fs = _load_cli()
    assert fs.percentile([], 50) is None
    assert fs.percentile([5], 50) == 5
    assert fs.percentile([0, 10], 50) == pytest.approx(5.0)
    assert fs.percentile([0, 10, 20, 30], 75) == pytest.approx(22.5)
    assert fs.percentile([0, 10, 20], 100) == 20


# ── classify_entry ────────────────────────────────────────────────────────────

def test_classify_entry_ok_gap():
    fs = _load_cli()
    bars = _flat(SIGNAL_DAYS + ["2026-12-07"], close=10.0, open_=10.05)
    prof = fs.classify_entry(bars, "2026-12-04", "600000", "测试")
    assert prof["status"] == "ok"
    assert prof["entry_date"] == "2026-12-07"
    assert prof["gap_bp"] == pytest.approx(50.0)
    assert prof["tick_bp"] == pytest.approx(10.0)
    assert prof["flags"] == []


def test_classify_entry_no_next_bar():
    fs = _load_cli()
    bars = _flat(SIGNAL_DAYS, close=10.0)
    prof = fs.classify_entry(bars, "2026-12-04", "600000")
    assert prof["status"] == "no_next_bar"
    assert prof["reason"] == "no_session_after_signal_date"
    assert prof["ref_close"] == pytest.approx(10.0)


def test_classify_entry_limit_up_open_and_one_word():
    fs = _load_cli()
    bars = _bars([
        ("2026-12-04", 9.0, 9.2, 8.9, 10.0, 1000),
        ("2026-12-07", 11.0, 11.0, 11.0, 11.0, 500),
    ])
    prof = fs.classify_entry(bars, "2026-12-04", "600000")
    assert prof["status"] == "ok"
    assert "limit_up_open" in prof["flags"]
    assert "one_word_board" in prof["flags"]


def test_classify_entry_limit_down_open():
    fs = _load_cli()
    bars = _bars([
        ("2026-12-04", 10.0, 10.2, 9.9, 10.0, 1000),
        ("2026-12-07", 9.0, 9.3, 8.8, 9.1, 500),
    ])
    prof = fs.classify_entry(bars, "2026-12-04", "600000")
    assert "limit_down_open" in prof["flags"]
    assert prof["status"] == "ok"


def test_classify_entry_halted_zero_volume():
    fs = _load_cli()
    bars = _bars([
        ("2026-12-04", 10.0, 10.2, 9.9, 10.0, 1000),
        ("2026-12-07", 10.0, 10.0, 10.0, 10.0, 0),
    ])
    prof = fs.classify_entry(bars, "2026-12-04", "600000")
    assert prof["status"] == "halted"
    assert prof["reason"] == "zero_volume"


def test_classify_entry_no_bar_on_signal_date():
    fs = _load_cli()
    bars = _flat(["2026-12-03", "2026-12-07"], close=10.0)
    prof = fs.classify_entry(bars, "2026-12-04", "600000")
    assert prof["status"] == "no_ref"
    assert prof["reason"] == "no_bar_on_signal_date"


def test_classify_entry_unusable_bars():
    fs = _load_cli()
    prof = fs.classify_entry(pd.DataFrame(), "2026-12-04", "600000")
    assert prof["status"] == "no_ref"
    assert "bars_unusable" in prof["reason"]


# ── summarize / verdict ───────────────────────────────────────────────────────

def _pick(status="ok", gap=None, tick=10.0, flags=None):
    return {"status": status, "gap_bp": gap, "tick_bp": tick, "flags": flags or []}


def test_summarize_counts_and_distribution():
    fs = _load_cli()
    picks = [
        _pick(gap=10.0), _pick(gap=40.0), _pick(gap=70.0),
        _pick(status="no_next_bar"), _pick(status="halted", flags=["halted"]),
        _pick(status="ok", gap=20.0, flags=["limit_up_open"]),
    ]
    s = fs.summarize(picks)
    assert s["n_picks"] == 6
    assert s["n_valid"] == 4
    assert s["n_unfillable"] == 3            # no_next_bar + halted + limit_up_open
    assert s["n_limit_up_open"] == 1
    assert s["median_gap_bp"] == pytest.approx(30.0)
    assert s["p75_gap_bp"] == pytest.approx(47.5)
    assert s["worst_gap_bp"] == pytest.approx(70.0)
    assert s["median_tick_bp"] == pytest.approx(10.0)
    assert s["n_abs_gap_over_tick"] == 3      # 10bp 等于 1 tick，不算「超过」


def test_verdict_insufficient_sample():
    fs = _load_cli()
    s = fs.summarize([_pick(gap=5.0), _pick(gap=6.0)])
    v = fs.verdict(s, min_sample=5)
    assert v["label"] == "样本不足"
    assert "可判样本 2" in v["reasons"][0]


def test_verdict_unfillable_fails():
    fs = _load_cli()
    picks = [_pick(gap=0.0) for _ in range(20)] + [
        _pick(status="no_next_bar"), _pick(status="halted", flags=["halted"])]
    v = fs.verdict(fs.summarize(picks), min_sample=20)
    assert v["label"] == "不成立"
    assert v["fillability"] == "不成立"
    assert "买入不可成交" in v["reasons"][0]


def test_verdict_drift_exceeds_tick():
    fs = _load_cli()
    picks = [_pick(gap=50.0, tick=10.0) for _ in range(20)]
    v = fs.verdict(fs.summarize(picks), min_sample=20)
    assert v["label"] == "不成立"
    assert v["fillability"] == "成立"
    assert v["drift"] == "不成立"
    assert any("75 分位" in r for r in v["reasons"])


def test_verdict_pass_when_drift_within_tick():
    fs = _load_cli()
    picks = [_pick(gap=5.0, tick=10.0) for _ in range(20)]
    v = fs.verdict(fs.summarize(picks), min_sample=20)
    assert v["label"] == "成立"
    assert v["fillability"] == "成立" and v["drift"] == "成立"


def test_verdict_always_warns_about_double_counting():
    fs = _load_cli()
    v = fs.verdict(fs.summarize([_pick(gap=5.0)]), min_sample=1)
    assert any("不可与 cost_grid 27.2bp" in r for r in v["reasons"])


# ── 端到端：临时台账 + 临时行情 ───────────────────────────────────────────────

def _make_data_dir(tmp_path, picks, next_open=10.05, include_next=True):
    data = tmp_path / "data"
    data.mkdir()
    days = ["2026-12-04", "2026-12-07"]
    for code, _name in picks:
        rows = [{"date": "2026-12-04", "open": 10.0, "high": 10.2, "low": 9.9,
                 "close": 10.0, "volume": 1000, "amount": 1e7, "turnover": 1.0,
                 "market_cap": 1e10}]
        if include_next:
            rows.append({"date": "2026-12-07", "open": next_open, "high": next_open + 0.1,
                         "low": next_open - 0.1, "close": next_open, "volume": 1000,
                         "amount": 1e7, "turnover": 1.0, "market_cap": 1e10})
        pd.DataFrame(rows).to_csv(CSVManager(str(data)).get_stock_path(code),
                                  index=False, encoding="utf-8")
    ledger_dir = data / "reports" / "forward_ledger"
    ledger_dir.mkdir(parents=True)
    record = {
        "record_type": "daily_forecast_snapshot",
        "trade_date": "2026-12-04",
        "predicted_at": "2026-12-04T22:30:00+08:00",
        "backfill": 0,
        "source_archive": "2026-12-04_215853_654238",
        "predictions": {
            "consensus": [
                {"rank": i + 1, "code": code, "name": name}
                for i, (code, name) in enumerate(picks)
            ],
            "consensus_count": len(picks),
        },
    }
    (ledger_dir / "daily_snapshots.json").write_text(
        json.dumps({"version": 1, "records": [record]}, ensure_ascii=False), encoding="utf-8"
    )
    return data


PICKS = [("600000", "浦发银行"), ("000001", "平安银行"), ("300750", "宁德时代")]


def test_cli_end_to_end_writes_report(tmp_path, capsys):
    data = _make_data_dir(tmp_path, PICKS, next_open=10.01)
    cli = _load_cli()
    md = tmp_path / "slip.md"
    rc = cli.main(["--data-dir", str(data), "--date", "2026-12-04",
                   "--min-sample", "3", "--out-md", str(md)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "可判=3" in out and "判定=成立" in out

    text = md.read_text(encoding="utf-8")
    assert "**成立**" in text
    assert "不可与 cost_grid 27.2bp/单位换手相加" in text
    assert "| 开盘滑点 中位 | 10.0 bp |" in text
    assert "浦发银行" in text


def test_cli_end_to_end_missing_next_bars_is_insufficient(tmp_path, capsys):
    data = _make_data_dir(tmp_path, PICKS, include_next=False)
    cli = _load_cli()
    md = tmp_path / "slip.md"
    rc = cli.main(["--data-dir", str(data), "--date", "2026-12-04",
                   "--min-sample", "3", "--out-md", str(md)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "可判=0" in out and "判定=样本不足" in out
    text = md.read_text(encoding="utf-8")
    assert "次一交易日无行情" in text


def test_cli_dry_run_does_not_write(tmp_path, capsys):
    data = _make_data_dir(tmp_path, PICKS)
    cli = _load_cli()
    md = tmp_path / "slip.md"
    rc = cli.main(["--data-dir", str(data), "--out-md", str(md), "--dry-run"])
    assert rc == 0
    assert not md.exists()
    assert "dry-run" in capsys.readouterr().out


def test_cli_returns_2_without_ledger(tmp_path, capsys):
    cli = _load_cli()
    rc = cli.main(["--data-dir", str(tmp_path / "none"), "--out-md", str(tmp_path / "m.md")])
    assert rc == 2
    assert "NOT_FOUND" in capsys.readouterr().out


def test_cli_returns_2_when_date_not_in_ledger(tmp_path, capsys):
    data = _make_data_dir(tmp_path, PICKS)   # 台账只有 2026-12-04
    cli = _load_cli()
    rc = cli.main(["--data-dir", str(data), "--date", "2026-12-07",
                   "--out-md", str(tmp_path / "m.md")])
    assert rc == 2
    assert "NOT_FOUND" in capsys.readouterr().out
    assert not (tmp_path / "m.md").exists()
