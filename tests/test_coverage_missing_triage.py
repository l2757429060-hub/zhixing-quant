"""tests/test_coverage_missing_triage.py — q-700 覆盖率缺失分流（只读）

验收口径逐条钉：
  1) 三类判定各自的正例/反例，顺序不乱（零量 > 低价 > 同价）；
  2) 「整池停更」单独标 pool_wide_stale，且**不进白名单**；
  3) 证据只看本地：最后 5 行、名称有无、尾部零量/同价天数；
  4) 升序文件仍能取到最新尾部；
  5) 白名单建议不动 90% 阈值 / 不改 gate 代码，只出建议与分母影响；
  6) CLI --codes / --json / 坏日期退出码；脚本只读（不碰数据文件）。
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import pytest

import scripts.coverage_missing_triage as triage

HEADER = ["date", "open", "high", "low", "close", "volume", "amount", "turnover", "market_cap"]


def _bar(day: str, close: str = "10.00", volume: str = "1000", amount: str = "500") -> list[str]:
    return [day, close, close, close, close, volume, amount, "1.0", "100000"]


def _write(root: Path, code: str, rows: list[list[str]], *, header=HEADER, raw: str | None = None, prefix: str | None = None) -> Path:
    folder = root / (prefix or code[:2])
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


def _names(root: Path, mapping: dict[str, str]) -> Path:
    path = root / "stock_names.json"
    path.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    return path


def _evidence(root: Path, code: str, names: dict[str, str], target="2026-12-07") -> dict:
    return triage.stock_evidence(root, code, date.fromisoformat(target), names)


# ------------------------------------------------------------------ 三类正例

def test_never_had_bar_no_file(tmp_path):
    ev = _evidence(tmp_path, "000004", {}, target="2026-12-07")
    assert ev["classification"] == "never_had_bar"
    assert ev["reason"] == "no_file"
    assert ev["exists"] is False


def test_never_had_bar_empty_and_bad_header(tmp_path):
    _write(tmp_path, "600000", [], raw="")
    ev = _evidence(tmp_path, "600000", {}, target="2026-12-07")
    assert (ev["classification"], ev["reason"]) == ("never_had_bar", "unreadable:empty_file")

    _write(tmp_path, "600001", [], raw="foo,bar\n1,2\n")
    ev = _evidence(tmp_path, "600001", {}, target="2026-12-07")
    assert ev["classification"] == "never_had_bar"
    assert ev["reason"].startswith("unreadable:header_missing:")


def test_zero_volume_tail_wins_over_low_price(tmp_path):
    _write(tmp_path, "688496", [
        _bar("2026-09-10", close="0.58", volume="0"),
        _bar("2026-09-09", close="0.58", volume="0"),
        _bar("2026-09-08", close="0.73", volume="5000"),
    ])
    ev = _evidence(tmp_path, "688496", {"688496": "*ST清越"}, target="2026-12-07")
    assert (ev["classification"], ev["reason"]) == ("stale_suspended", "zero_volume_tail")
    assert ev["zero_volume_tail"] == 2


def test_st_name_low_price_is_suspended(tmp_path):
    _write(tmp_path, "002717", [
        _bar("2026-10-12", close="0.45", volume="4808100"),
        _bar("2026-10-09", close="0.50", volume="2933900"),
    ])
    ev = _evidence(tmp_path, "002717", {"002717": "*ST岭南"}, target="2026-12-07")
    assert (ev["classification"], ev["reason"]) == ("stale_suspended", "st_name_low_price")


def test_name_missing_low_price_is_delisted(tmp_path):
    _write(tmp_path, "000004", [
        _bar("2026-07-13", close="0.51", volume="3488600"),
        _bar("2026-07-10", close="0.46", volume="3630600"),
    ])
    ev = _evidence(tmp_path, "000004", {}, target="2026-12-07")
    assert (ev["classification"], ev["reason"]) == ("stale_suspended", "delisted_low_price")


def test_flat_close_tail_is_suspended(tmp_path):
    _write(tmp_path, "000016", [_bar(d, close="2.46", volume="191728500") for d in
                                ("2026-09-03", "2026-09-02", "2026-09-01", "2026-08-31")] +
           [_bar("2026-08-28", close="2.50", volume="1000")])
    ev = _evidence(tmp_path, "000016", {}, target="2026-12-07")
    assert (ev["classification"], ev["reason"]) == ("stale_suspended", "flat_close_tail")
    assert ev["flat_close_tail"] == 4


def test_normal_but_stale_is_unknown(tmp_path):
    _write(tmp_path, "688059", [
        _bar("2026-11-30", close="90.55", volume="7650520", amount="681828439"),
        _bar("2026-11-27", close="89.33", volume="8379214", amount="706159239"),
    ])
    ev = _evidence(tmp_path, "688059", {"688059": "华锐精密"}, target="2026-12-07")
    assert (ev["classification"], ev["reason"]) == ("stale_unknown", "stale_no_local_signal")
    assert ev["age_days"] == 7


def test_single_day_gap_is_not_suspended(tmp_path):
    """目标日 12-03 缺，但 12-04 有正常成交：只是单日缺，不许被低价规则误判停牌。"""
    _write(tmp_path, "600180", [
        _bar("2026-12-04", close="0.89", volume="50921787", amount="44137310"),
        _bar("2026-11-30", close="0.81", volume="103042056"),
    ])
    ev = _evidence(tmp_path, "600180", {"600180": "*ST瑞茂"}, target="2026-12-03")
    assert ev["age_days"] == -1
    assert (ev["classification"], ev["reason"]) == ("stale_unknown", "single_day_gap")


# ------------------------------------------------------------------ 整池停更

def test_pool_wide_stale_is_not_whitelisted(tmp_path):
    names = {f"6000{i:02d}": f"样本{i}" for i in range(11)}
    missing = []
    for i in range(11):
        code = f"6000{i:02d}"
        _write(tmp_path, code, [_bar("2026-12-04", close="10.00"), _bar("2026-12-03", close="9.90")])
        missing.append({"code": code, "latest": "2026-12-04", "status": "missing", "reason": "no_bar_for_date"})
    # 一只 11-30 停更的正常价样本
    _write(tmp_path, "688059", [_bar("2026-11-30", close="90.55"), _bar("2026-11-27", close="89.33")])
    missing.append({"code": "688059", "latest": "2026-11-30", "status": "missing", "reason": "no_bar_for_date"})
    names["688059"] = "华锐精密"

    result = triage.triage(missing, tmp_path, names, target=date(2026, 12, 7))
    assert result["pool_wide_latest"] == "2026-12-04"
    assert result["pool_wide_share"] == pytest.approx(11 / 12, rel=1e-6)
    pool_rows = [item for item in result["stocks"] if item["reason"] == "pool_wide_stale"]
    assert len(pool_rows) == 11
    assert all(item["classification"] == "stale_unknown" for item in pool_rows)
    advice = triage.whitelist_advice(result, total_universe=5192, with_bar=23)
    assert advice["needed"] is False
    assert advice["candidate_codes"] == []
    assert advice["must_not_whitelist"]["count"] == 11
    assert advice["threshold_unchanged"] == 0.90


def test_small_code_list_is_not_pool_wide(tmp_path):
    """--codes 小样本（<10）不该被当成整池停更。"""
    _write(tmp_path, "600000", [_bar("2026-12-04")])
    _write(tmp_path, "600001", [_bar("2026-12-04")])
    result = triage.triage(
        [{"code": "600000", "latest": "2026-12-04"}, {"code": "600001", "latest": "2026-12-04"}],
        tmp_path,
        {"600000": "浦发银行", "600001": "邯郸钢铁"},
        target=date(2026, 12, 7),
    )
    assert result["pool_wide_latest"] == ""
    assert all(item["reason"] != "pool_wide_stale" for item in result["stocks"])


# ------------------------------------------------------------------ 证据细节

def test_tail_is_newest_first_and_capped(tmp_path):
    rows = [_bar(f"2026-12-{d:02d}", close=str(10 + d)) for d in range(1, 10)]
    _write(tmp_path, "600000", rows)
    ev = _evidence(tmp_path, "600000", {"600000": "浦发银行"})
    assert [bar["date"] for bar in ev["tail"]] == [
        "2026-12-09", "2026-12-08", "2026-12-07", "2026-12-06", "2026-12-05"
    ]
    assert ev["tail"][0]["close"] == "19"
    assert ev["latest"] == "2026-12-09"
    assert ev["age_days"] == -2


def test_ascending_file_tail_is_still_newest(tmp_path):
    rows = [_bar(f"2026-12-0{d}", close=str(10 + d)) for d in range(1, 6)]  # 最旧在前
    _write(tmp_path, "600000", rows)
    ev = _evidence(tmp_path, "600000", {"600000": "浦发银行"})
    assert ev["latest"] == "2026-12-05"
    assert ev["tail"][0]["date"] == "2026-12-05"
    assert ev["flat_close_tail"] == 1


def test_limit_is_respected(tmp_path):
    rows = [_bar(f"2026-11-{d:02d}") for d in range(29, 0, -1)]  # 倒序（最新在前）
    _write(tmp_path, "600000", rows)
    ev = triage.stock_evidence(tmp_path, "600000", date(2026, 12, 7), {}, limit=10)
    assert ev["rows_read"] == 10


# ------------------------------------------------------------------ 建议与汇总

def test_whitelist_advice_numbers_and_scope(tmp_path):
    names = {"688496": "*ST清越", "688059": "华锐精密"}
    for code, close in (("688496", "0.58"), ("688059", "90.55")):
        _write(tmp_path, code, [_bar("2026-09-10" if code == "688496" else "2026-11-30", close=close)])
    missing = [
        {"code": "688496", "latest": "2026-09-10", "status": "missing", "reason": "no_bar_for_date"},
        {"code": "688059", "latest": "2026-11-30", "status": "missing", "reason": "no_bar_for_date"},
    ]
    result = triage.triage(missing, tmp_path, names, target=date(2026, 12, 7))
    advice = triage.whitelist_advice(result, total_universe=5192, with_bar=23)
    assert advice["needed"] is True
    assert advice["candidate_codes"] == ["688496"]
    assert advice["needs_external_confirmation"] == ["688059"]
    assert advice["gate_impact_numbers"]["total_after"] == 5191
    assert advice["gate_impact_numbers"]["ratio_after"] == round(23 / 5191, 6)
    assert advice["gate_code_unchanged"] is True


def test_summary_counts(tmp_path):
    _write(tmp_path, "600000", [_bar("2026-12-04")])
    _write(tmp_path, "688496", [_bar("2026-09-10", close="0.58")])  # 停牌
    missing = [
        {"code": "600000", "latest": "2026-12-04"},
        {"code": "688496", "latest": "2026-09-10"},
        {"code": "000404", "latest": ""},
    ]
    result = triage.triage(missing, tmp_path, {"688496": "*ST清越"}, target=date(2026, 12, 7))
    assert result["summary"] == {"stale_unknown": 1, "stale_suspended": 1, "never_had_bar": 1}
    assert result["missing_count"] == 3
    assert result["reason_counts"]["stale_no_local_signal"] == 1


# ------------------------------------------------------------------ CLI

def test_cli_codes_json_and_text(tmp_path, capsys):
    _write(tmp_path, "688496", [_bar("2026-09-10", close="0.58")])
    names_path = _names(tmp_path, {"688496": "*ST清越"})
    rc = triage.main(["--codes", "688496", "--date", "2026-12-07", "--data-dir", str(tmp_path),
                      "--names", str(names_path), "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert rc == 0
    assert payload["stocks"][0]["classification"] == "stale_suspended"
    assert payload["whitelist"]["needed"] is True
    assert payload["universe"]["total"] is None

    rc = triage.main(["--codes", "688496", "--date", "2026-12-07", "--data-dir", str(tmp_path),
                      "--names", str(names_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "stale_suspended=1" in out
    assert "白名单建议：需要" in out
    assert "90% 阈值与 gate 代码均不动" in out


def test_cli_bad_date_and_empty_dir(tmp_path):
    assert triage.main(["--codes", "600000", "--date", "2026-13-01", "--data-dir", str(tmp_path)]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    rc = triage.main(["--date", "2026-12-07", "--data-dir", str(empty)])
    assert rc == 2


def test_cli_json_out_is_only_write(tmp_path):
    _write(tmp_path, "600000", [_bar("2026-12-04")])
    out_path = tmp_path / "out" / "tri.json"
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "00").glob("*.csv")}
    rc = triage.main(["--codes", "600000", "--date", "2026-12-07", "--data-dir", str(tmp_path),
                      "--names", str(_names(tmp_path, {})), "--json", "--json-out", str(out_path)])
    after = {p: p.stat().st_mtime_ns for p in (tmp_path / "00").glob("*.csv")}
    assert rc == 0
    assert before == after
    assert json.loads(out_path.read_text(encoding="utf-8"))["missing_count"] == 1
