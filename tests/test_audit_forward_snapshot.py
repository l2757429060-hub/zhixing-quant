"""q-685 独立重算审计器的单测（不跑真实行情、不联网）。

覆盖：
- compare_picks 的 PASS / 分数超差 / 顺序错位 / 缺票 / 台账不足 top_n；
- daily_coverage 在临时目录上的覆盖率与门禁判定；
- main 在「当日无记录 / 数据不全」时返回 3，绝不把空比对说成通过。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_forward_snapshot as afs  # noqa: E402


def _picks(scores):
    return [{"rank": i + 1, "code": code, "name": name, "score": score}
            for i, (code, name, score) in enumerate(scores)]


BASE = [("300014", "亿纬锂能", 0.7952), ("688192", "迪哲医药", 0.7548),
        ("301031", "中熔电气", 0.7390), ("601838", "成都银行", 0.7212)]


def test_compare_pass_bitwise_equal():
    res = afs.compare_picks(_picks(BASE), _picks(BASE), top_n=4)
    assert res["status"] == "PASS"
    assert res["full_top_n"] is True
    assert res["overlap"] == 4
    assert not res["score_issues"] and not res["order_issues"]


def test_compare_score_beyond_tolerance_fails():
    other = list(BASE)
    other[2] = ("301031", "中熔电气", 0.7391)  # 相对差 ~1.35e-4 > 1e-6
    res = afs.compare_picks(_picks(BASE), _picks(other), top_n=4)
    assert res["status"] == "FAIL"
    assert res["score_issues"] and "301031" in res["score_issues"][0]


def test_compare_tiny_diff_within_tolerance_passes():
    other = list(BASE)
    other[2] = ("301031", "中熔电气", 0.7390001)
    res = afs.compare_picks(_picks(BASE), _picks(other), top_n=4)
    assert res["status"] == "PASS"


def test_compare_order_swap_fails():
    swapped = [BASE[0], BASE[2], BASE[1], BASE[3]]
    res = afs.compare_picks(_picks(BASE), _picks(swapped), top_n=4)
    assert res["status"] == "FAIL"
    assert res["order_issues"]


def test_compare_missing_name_fails():
    res = afs.compare_picks(_picks(BASE),
                            _picks(BASE[:3] + [("600000", "浦发银行", 0.6)]), top_n=4)
    assert res["status"] == "FAIL"
    assert res["missing"] and res["extra"]


def test_compare_short_ledger_is_fail_not_pass():
    res = afs.compare_picks(_picks(BASE[:2]), _picks(BASE), top_n=4)
    assert res["status"] == "FAIL"
    assert "不足" in res["reason"]


def test_compare_duplicate_codes_flagged():
    dup = BASE + [BASE[0]]
    res = afs.compare_picks(_picks(dup), _picks(dup), top_n=5)
    assert res["status"] == "FAIL"
    assert res["duplicates"]


def _write_csv(path: Path, dates):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["date,open,high,low,close,volume,amount,turnover,market_cap"]
    lines += [f"{d},10,10,10,10,1,1,1,1" for d in dates]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_daily_coverage_gate(tmp_path):
    for i in range(10):
        dates = ["2026-12-04", "2026-12-03"] if i < 9 else ["2026-12-03"]
        _write_csv(tmp_path / "00" / f"00000{i}.csv", dates)
    cov = afs.daily_coverage(tmp_path, "2026-12-04")
    assert cov["total"] == 10 and cov["with_bar"] == 9
    assert cov["ratio"] == pytest.approx(0.9) and cov["pass"] is True


def test_daily_coverage_below_threshold_blocks(tmp_path):
    for i in range(10):
        dates = ["2026-12-04"] if i < 2 else ["2026-12-03"]
        _write_csv(tmp_path / "30" / f"30000{i}.csv", dates)
    cov = afs.daily_coverage(tmp_path, "2026-12-04")
    assert cov["pass"] is False and cov["with_bar"] == 2


def test_main_returns_3_when_data_coverage_insufficient(tmp_path):
    _write_csv(tmp_path / "00" / "000001.csv", ["2026-12-01"])
    ledger = tmp_path / "paper.json"
    ledger.write_text(json.dumps({"records": []}), encoding="utf-8")
    rc = afs.main(["--date", "2026-12-07", "--data-dir", str(tmp_path),
                   "--paper-ledger", str(ledger),
                   "--forward-ledger", str(tmp_path / "nope.json"), "--json"])
    assert rc == 3


def test_main_returns_3_when_paper_record_absent(tmp_path):
    for i in range(5):
        _write_csv(tmp_path / "00" / f"00000{i}.csv", ["2026-12-07", "2026-12-04"])
    ledger = tmp_path / "paper.json"
    ledger.write_text(json.dumps({"records": [{"signal_date": "2026-12-04"}]}), encoding="utf-8")
    rc = afs.main(["--date", "2026-12-07", "--data-dir", str(tmp_path),
                   "--paper-ledger", str(ledger),
                   "--forward-ledger", str(tmp_path / "nope.json"), "--json"])
    assert rc == 3


def test_load_paper_and_forward_record(tmp_path):
    ledger = tmp_path / "paper.json"
    ledger.write_text(json.dumps({"records": [{"signal_date": "2026-12-04", "picks": []}]}),
                      encoding="utf-8")
    assert afs.load_paper_record(ledger, "2026-12-04")["signal_date"] == "2026-12-04"
    assert afs.load_paper_record(ledger, "2026-12-07") is None
    fwd = tmp_path / "fwd.json"
    fwd.write_text(json.dumps({"records": [{"trade_date": "2026-12-04", "backfill": 1}]}),
                   encoding="utf-8")
    assert afs.load_forward_record(fwd, "2026-12-04")["backfill"] == 1
    assert afs.load_forward_record(fwd, "2026-12-05") is None
