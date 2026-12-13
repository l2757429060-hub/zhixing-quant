"""q-661 冲突诊断脚本的单测：口径分类、窄字段/台阶/停更检测、源码机制、只读性。

守六件事：
1. 比值分类把「元 / 复权因子 / 量纲×100 / ×0.01 / 偏离 / 无读数」分清；
2. `amount/(volume×close)` 自洽基线与合成样本一致；
3. 窄字段为 0 的行能被列出，并给出 volume×close 推算额；
4. 价格台阶区分「相邻交易日」与「数据空洞」；
5. 连续收盘相同且成交量变化才算停更；
6. 生产源码里的「窄字段写 0 + 合并只看 OHLCV」确实存在；脚本对 data/ 只读（跑完 mtime 不变）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import tdx_ohlcv_conflict_probe as mod  # noqa: E402


@pytest.fixture(scope="module")
def payload():
    return mod.build_payload()


def row(date, close, volume=1_000_000, amount=None, turnover=1.0, market_cap=1e9, open_=None, high=None):
    return {
        "date": date,
        "open": open_ if open_ is not None else close,
        "high": high if high is not None else close,
        "low": close,
        "close": close,
        "volume": volume,
        "amount": (volume * close) if amount is None else amount,
        "turnover": turnover,
        "market_cap": market_cap,
    }


def test_classify_ratio_buckets():
    assert mod.classify_ratio(1.0) == "元(自洽)"
    assert mod.classify_ratio(100.0) == "量纲×100"
    assert mod.classify_ratio(0.01) == "量纲×0.01"
    assert mod.classify_ratio(1.4) == "复权因子"
    assert mod.classify_ratio(5.0) == "偏离"
    assert mod.classify_ratio(None) == "unknown"


def test_amount_ratio_self_consistent():
    rows = [row(f"2026-12-0{i}", 10.0) for i in range(1, 6)]
    assert mod.amount_ratio(rows) == pytest.approx(1.0)
    rows = [row("2026-12-01", 10.0, amount=1_000_000 * 10 * 100)]  # 万元当元
    assert mod.classify_ratio(mod.amount_ratio(rows)) == "量纲×100"


def test_narrow_field_gaps_lists_zero_rows_with_implied_amount():
    rows = [row("2026-12-07", 5.0, volume=2_000_000, amount=0, turnover=0, market_cap=0),
            row("2026-12-04", 5.0)]
    gaps = mod.narrow_field_gaps(rows)
    assert len(gaps) == 1
    g = gaps[0]
    assert g["date"] == "2026-12-07"
    assert set(g["zeros"]) == {"amount", "turnover", "market_cap"}
    assert g["implied_amount"] == pytest.approx(10_000_000)


def test_price_steps_separate_adjacent_from_holes():
    adjacent = [row("2026-09-18", 57.64, open_=14.97, high=82.4), row("2026-09-17", 20.75)]
    steps = mod.price_steps(adjacent)
    assert len(steps) == 1 and steps[0]["adjacent"] is True
    assert steps[0]["ratio"] == pytest.approx(2.7778, abs=1e-4)

    hole = [row("2026-06-23", 0.31), row("2026-04-27", 2.76)]
    steps = mod.price_steps(hole)
    assert len(steps) == 1 and steps[0]["adjacent"] is False
    assert steps[0]["calendar_gap_days"] >= 10


def test_stale_runs_need_volume_change():
    same = [row(f"2026-09-0{i}", 2.46, volume=1e6 + i * 1e5) for i in (5, 4, 3, 2, 1)]
    assert len(mod.stale_runs(same)) == 1
    frozen = [row(f"2026-09-0{i}", 2.46, volume=0) for i in (5, 4, 3, 2, 1)]
    assert mod.stale_runs(frozen) == []  # 成交量也冻住，不算「量价不再自洽」
    short = same[:4]
    assert mod.stale_runs(short) == []


def test_root_cause_evidence_reads_production_source():
    ev = mod.root_cause_evidence()
    assert all(ev["checks"].values()), ev
    assert ev["files"] == ["utils/tdx_fetcher.py", "utils/kline_schema.py"]


def test_probe_is_read_only(payload):
    assert payload["files_scanned"] > 5000
    sampled = [ROOT / f["path"] for f in payload["conflicts"][:3]]
    before = {p: p.stat().st_mtime_ns for p in sampled}
    for code, path in mod.iter_csvs():
        if path in sampled:
            mod.read_rows(path)
    after = {p: p.stat().st_mtime_ns for p in sampled}
    assert before == after


def test_report_keeps_three_stocks_five_days(payload):
    assert len(payload["top_conflicts"]) == 3
    for tc in payload["top_conflicts"]:
        assert len(tc["days"]) == 5, tc["code"]
    text = mod.render(payload)
    assert "三只冲突股 × 五个冲突日" in text
    assert "处置选项" in text
