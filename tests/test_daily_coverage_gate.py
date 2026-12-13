"""tests/test_daily_coverage_gate.py — q-694 独立日线覆盖率门禁

覆盖验收口径的每一根钉子：
  1) 90% 边界（=0.90 PASS / 0.899 FAIL），分子分母写清楚；
  2) 23/5192=0.44% 这种极低覆盖判 FAIL 且能列出缺失；
  3) 坏样本回归：NaN 价、非正价、high<low、OHLC 越界、负量、列缺失、重复行冲突、空文件、坏表头；
  4) 分母口径：不可解析文件计入 total，不计入 parseable；
  5) 乱序/升序文件仍能找到目标日；扫窗耗尽有明确 reason；
  6) 非交易日 rc=2（需 --allow-nontrading 才继续）；
  7) 默认日期 = 最近已收盘交易日（零点后不许拿「今天」当目标）；
  8) --json 结构稳定，b-555 可直接复用 coverage_report()。
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime, timedelta

import pytest

import scripts.daily_coverage_gate as gate

HEADER = ["date", "open", "high", "low", "close", "volume", "amount", "turnover", "market_cap"]


def _bar(day: str, o="10.00", h="10.20", l="9.90", c="10.10", v="1000",
         amount="5000", turnover="1.0", market_cap="100000") -> list[str]:
    return [day, o, h, l, c, v, amount, turnover, market_cap]


def _write(root, code: str, rows: list[list[str]], *, header=HEADER, prefix="00", raw=None):
    folder = root / prefix
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.csv"
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
        return path
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _report(root, day="2026-12-07", **kwargs):
    return gate.coverage_report(root, date.fromisoformat(day), **kwargs)


# ------------------------------------------------------------------ 90% 边界

def test_exactly_90_percent_passes(tmp_path, capsys):
    for i in range(9):
        _write(tmp_path, f"60000{i}", [_bar("2026-12-07")])
    _write(tmp_path, "600009", [_bar("2026-12-04")])  # 1 只缺失 → 9/10 = 90.0%
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "total=10" in out and "with_bar=9" in out
    assert "ratio=90.00%" in out and "PASS" in out


def test_below_90_percent_fails(tmp_path, capsys):
    for i in range(8):
        _write(tmp_path, f"60000{i}", [_bar("2026-12-07")])
    for i in range(8, 10):
        _write(tmp_path, f"60000{i}", [_bar("2026-12-04")])
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "ratio=80.00%" in out and "FAIL" in out
    assert "600008" in out and "600009" in out


def test_low_coverage_like_230_of_5192(tmp_path, capsys):
    """23/5192≈0.44% 的形态：用 23/5192 太慢，改 23/52=44.2%，仍必须 FAIL 并报分母。"""
    for i in range(23):
        _write(tmp_path, f"6000{i:02d}", [_bar("2026-12-07")], prefix="60")
    for i in range(23, 52):
        _write(tmp_path, f"0000{i:02d}", [_bar("2026-12-04")], prefix="00")
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "total=52" in out and "with_bar=23" in out
    assert "ratio=44.23%" in out


# ------------------------------------------------------------------ 缺失清单

def test_missing_list_sorted_stalest_first_and_truncated(tmp_path, capsys):
    _write(tmp_path, "600001", [_bar("2026-12-07")])
    _write(tmp_path, "600002", [_bar("2026-11-01")])
    _write(tmp_path, "600003", [_bar("2026-10-01")])
    _write(tmp_path, "600004", [_bar("2026-09-01")])
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path), "--missing", "2"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "缺失前 2（共 3）" in out
    lines = [line for line in out.splitlines() if line.startswith("  60000")]
    assert [line.split()[0] for line in lines] == ["600004", "600003"]


# ------------------------------------------------------------------ 坏样本回归

def test_nan_close_is_bad_and_not_counted(tmp_path, capsys):
    _write(tmp_path, "600001", [_bar("2026-12-07", c="nan")])
    _write(tmp_path, "600002", [_bar("2026-12-07")])
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "with_bar=1" in out
    assert "BAD 600001" in out and "price_not_finite" in out


@pytest.mark.parametrize("row,reason", [
    (_bar("2026-12-07", c="-1.0"), "price_non_positive"),
    (_bar("2026-12-07", h="9.00", l="9.90"), "high_lt_low"),
    (_bar("2026-12-07", c="11.00"), "ohlc_out_of_range"),
    (_bar("2026-12-07", v="-5"), "negative_volume"),
    (_bar("2026-12-07", amount="abc"), "non_numeric:amount"),
])
def test_bad_bar_variants(tmp_path, row, reason):
    _write(tmp_path, "600001", [row])
    report = _report(tmp_path)
    assert report["with_bar"] == 0
    assert report["bad"][0]["code"] == "600001"
    assert reason in report["bad"][0]["reason"]


def test_short_row_is_bad(tmp_path):
    _write(tmp_path, "600001", [["2026-12-07", "10", "10.2", "9.9"]])
    report = _report(tmp_path)
    assert report["bad"][0]["reason"].startswith("short_row")


def test_duplicate_identical_rows_flagged(tmp_path):
    _write(tmp_path, "600001", [_bar("2026-12-07"), _bar("2026-12-07")])
    report = _report(tmp_path)
    assert report["with_bar"] == 0
    assert report["bad"][0]["reason"] == "duplicate_row"


def test_duplicate_conflicting_rows_flagged(tmp_path):
    _write(tmp_path, "600001", [_bar("2026-12-07"), _bar("2026-12-07", c="10.50")])
    report = _report(tmp_path)
    assert report["bad"][0]["reason"] == "duplicate_conflict"


def test_degraded_amount_zero_still_counts(tmp_path, capsys):
    """12-07 那 23 根当日 bar 全是 amount=0：算覆盖，但要标降级。"""
    _write(tmp_path, "600001", [_bar("2026-12-07", amount="0")])
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    report = _report(tmp_path)
    assert rc == 0
    assert report["with_bar"] == 1
    assert report["degraded"][0]["flags"] == ["amount<=0"]
    assert "降级样本：600001(amount<=0)" in out


# ------------------------------------------------------------------ 分母口径

def test_unreadable_files_count_in_total_not_parseable(tmp_path, capsys):
    _write(tmp_path, "600001", [_bar("2026-12-07")])
    _write(tmp_path, "600002", [[], []], header=["dt", "o", "h", "l", "c", "v"])
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    report = _report(tmp_path)
    assert rc == 1
    assert report["total"] == 2 and report["parseable"] == 1
    assert report["ratio"] == 0.5 and report["ratio_of_parseable"] == 1.0
    assert report["unreadable"][0]["reason"].startswith("header_missing")


def test_empty_file_is_unreadable(tmp_path):
    _write(tmp_path, "600001", [], raw="")
    report = _report(tmp_path)
    assert report["total"] == 1
    assert report["unreadable"][0]["reason"] == "empty_file"
    assert report["with_bar"] == 0


def test_no_csv_files_is_error(tmp_path, capsys):
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "no_csv_files" in out


# ------------------------------------------------------------------ 顺序与扫窗

def test_ascending_file_still_finds_target(tmp_path):
    rows = [_bar((date(2026, 1, 1) + timedelta(days=i)).isoformat()) for i in range(30)]
    rows.append(_bar("2026-12-07"))
    _write(tmp_path, "600001", rows)
    report = _report(tmp_path)
    assert report["with_bar"] == 1


def test_descending_file_breaks_early_but_finds_head(tmp_path):
    rows = [_bar("2026-12-07")] + [_bar((date(2026, 12, 4) - timedelta(days=i)).isoformat())
                                   for i in range(10)]
    _write(tmp_path, "600001", rows)
    report = _report(tmp_path, scan_lines=2)  # 即便窗口很小，倒序文件第 1 行就命中
    assert report["with_bar"] == 1


def test_scan_window_exhausted_reason(tmp_path):
    rows = [_bar((date(2026, 12, 7) + timedelta(days=i)).isoformat()) for i in range(1, 100)]
    rows.sort(reverse=True)
    _write(tmp_path, "600001", rows)
    report = _report(tmp_path, scan_lines=10)
    assert report["with_bar"] == 0
    assert report["missing"][0]["reason"] == "scan_window_exhausted(10)"


# ------------------------------------------------------------------ 日期与退出码

def test_nontrading_date_is_error_unless_allowed(tmp_path, capsys):
    _write(tmp_path, "600001", [_bar("2026-12-04")])
    rc = gate.main(["--date", "2026-12-05", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "nontrading_date:2026-12-05" in out

    rc = gate.main(["--date", "2026-12-05", "--data-dir", str(tmp_path), "--allow-nontrading"])
    assert rc == 1  # 允许跑，但覆盖率 0/1


def test_bad_date_exit_2(capsys):
    assert gate.main(["--date", "12-07"]) == 2
    assert "bad_date" in capsys.readouterr().out


def test_default_target_is_last_completed_trading_day(monkeypatch):
    monkeypatch.setattr(gate, "shanghai_now", lambda: datetime(2026, 12, 8, 0, 11, tzinfo=gate.SHANGHAI))
    assert gate.default_target_date() == date(2026, 12, 7)


# ------------------------------------------------------------------ 结构与复用

def test_json_output_contract(tmp_path, capsys):
    _write(tmp_path, "600001", [_bar("2026-12-07")])
    _write(tmp_path, "600002", [_bar("2026-12-04")])
    rc = gate.main(["--date", "2026-12-07", "--data-dir", str(tmp_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    for key in ("date", "total", "parseable", "with_bar", "ratio", "ratio_of_parseable",
                "threshold", "verdict", "missing_count", "missing", "bad", "unreadable",
                "degraded", "latest_counts"):
        assert key in payload
    assert payload["date"] == "2026-12-07"
    assert payload["missing_count"] == 1


def test_prefix_filter_excludes_other_dirs(tmp_path):
    _write(tmp_path, "600001", [_bar("2026-12-07")], prefix="60")
    _write(tmp_path, "000001", [_bar("2026-12-07")], prefix="00")
    assert _report(tmp_path, prefixes=["00"])["total"] == 1
    assert _report(tmp_path)["total"] == 2


def test_non_prefix_dirs_are_ignored(tmp_path):
    _write(tmp_path, "600001", [_bar("2026-12-07")])
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "junk.csv").write_text(HEADER[0] + "\n2026-12-07\n", encoding="utf-8")
    assert _report(tmp_path)["total"] == 1
