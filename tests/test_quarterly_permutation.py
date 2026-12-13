"""research/quarterly_permutation_test.py 的单测：调仓日历、净值逐位对账、行业对齐抽样。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import quarterly_permutation_test as qp
from scripts import hold_band as hb


def _panel(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "code", "close", "factor"])


def _day(ts: str) -> pd.Timestamp:
    return pd.Timestamp(ts)


# 1) 季度调仓日必须与 nav_with_band(period=3) 的调仓日一致
def test_quarterly_indices_match_production_schedule():
    dates = [_day(x) for x in ("2026-01-05", "2026-02-02", "2026-03-02",
                               "2026-04-01", "2026-05-04", "2026-06-01",
                               "2026-07-01", "2026-08-03", "2026-09-01")]
    rows = [(d, c, 100.0, f) for d in dates for c, f in (("A", 3.0), ("B", 2.0), ("C", 1.0))]
    mkt = hb.Market.from_panel(_panel(rows))

    counts: dict[str, int] = {}
    hb.nav_with_band(mkt, top_n=2, period=3, stats_out=counts)

    qidx = qp.quarterly_indices(mkt, period=3)
    assert [mkt.dates[i].strftime("%Y-%m-%d") for i in qidx] == ["2026-01-05", "2026-04-01", "2026-07-01"]
    assert counts["scheduled"] == len(qidx)


# 2) 自建 NAV 在实际名单下必须与 nav_with_band(period=3) 逐位相同
def test_nav_from_picks_matches_nav_with_band_bitwise():
    dates = [_day(x) for x in ("2026-01-05", "2026-02-02", "2026-03-02",
                               "2026-04-01", "2026-05-04", "2026-06-01")]
    factors = [
        {"A": 3.0, "B": 2.0, "C": 1.0},
        {"A": 3.0, "B": 2.0, "C": 1.0},
        {"B": 3.0, "C": 2.0, "A": 1.0},
        {"B": 3.0, "C": 2.0, "A": 1.0},
        {"C": 3.0, "B": 2.0, "A": 1.0},
        {"C": 3.0, "A": 2.0, "B": 1.0},
    ]
    prices = {  # 让 MTM 真的发生：价格按日变化
        "A": [100, 101, 102, 103, 99, 98],
        "B": [100, 99, 98, 97, 101, 103],
        "C": [100, 102, 101, 100, 104, 105],
    }
    rows = []
    for k, d in enumerate(dates):
        for c, val in factors[k].items():
            rows.append((d, c, float(prices[c][k]), val))
    mkt = hb.Market.from_panel(_panel(rows))

    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=2, period=3, unit_cost=0.0016, turns_out=turns_ref)
    picks = {mkt.dates[i]: qp.picks_at(mkt, i, top_n=2) for i in qp.quarterly_indices(mkt)}
    curve_new, turns_new = qp.nav_from_picks(mkt, picks, unit_cost=0.0016)

    assert len(curve_ref) == len(curve_new)
    assert max(abs(a - b) for a, b in zip(curve_ref, curve_new)) < 1e-12
    assert max(abs(a - b) for a, b in zip(turns_ref, turns_new)) < 1e-12
    assert qp.parity_check(mkt, picks, unit_cost=0.0016, top_n=2)["ok"] is True


# 3) 行业对齐抽样：每个行业抽到的只数与目标一致、不重复、总数恰好 30
def test_sample_aligned_keeps_industry_counts():
    pool = {
        "半导体": [f"S{i}" for i in range(6)],
        "银行": [f"B{i}" for i in range(6)],
        "医药": [f"M{i}" for i in range(6)],
    }
    universe = [c for v in pool.values() for c in v]
    target = Counter({"半导体": 5, "银行": 4, "医药": 3})
    rng = np.random.default_rng(7)
    picks = qp.sample_aligned(pool, target, universe, rng, size=sum(target.values()))
    assert len(picks) == len(set(picks)) == 5 + 4 + 3
    got = Counter(c[0] for c in picks)
    assert got == Counter({"S": 5, "B": 4, "M": 3})

    # 目标 30 只但池子只有 18 只：补到池子容量为止，不许重复/造票
    target30 = Counter({"半导体": 10, "银行": 12, "医药": 8})
    picks30 = qp.sample_aligned(pool, target30, universe, rng)
    assert len(picks30) == len(set(picks30)) == len(universe)


# 4) 组内票数不足：整组收下，空位从剩余池补齐，不凭空造票
def test_sample_aligned_falls_back_when_group_short():
    pool = {"独苗": ["X1"], "大行业": [f"A{i}" for i in range(40)]}
    universe = [c for v in pool.values() for c in v]
    rng = np.random.default_rng(11)
    picks = qp.sample_aligned(pool, Counter({"独苗": 3}), universe, rng)
    assert "X1" in picks
    assert len(picks) == len(set(picks)) == qp.TOP_N


# 5) p 值只取上尾：「真实值比随机差」不许算成显著
def test_dist_summary_uses_upper_tail_only():
    values = list(range(10))                     # 0..9，均值 4.5
    worse = qp.dist_summary(values, actual=0.0)   # 比全部随机都差
    assert worse["p_one_sided"] == pytest.approx(1.0, abs=0.02)
    best = qp.dist_summary(values, actual=9.5)    # 比全部随机都好
    assert best["p_one_sided"] == pytest.approx(0.1, abs=0.02)


# 6) 通达信行业文件解析：取 5 位 T 码、名字来自 tdxzs，缺码不猜
def test_load_tdx_industry_parses_fixtures(tmp_path: Path):
    (tmp_path / "tdxzs.cfg").write_text(
        "银行|880471|2|1|1|T1001\n半导体|880491|2|1|1|T1102\n"
        "建筑工程|880477|2|1|0|T110101\n", encoding="gbk")
    (tmp_path / "tdxhy.cfg").write_text(
        "0|000001|T1001|||X500102\n"   # 银行
        "0|000002|T110201|||X530101\n"  # 半导体（三级码收敛到 5 位）
        "0|000003|T9999|||X9999\n",     # 名字缺失 → 不收录
        encoding="gbk")
    imap, meta = qp.load_tdx_industry(tmp_path)
    assert imap == {"000001": "银行", "000002": "半导体"}
    assert meta["source"] == "tdx" and meta["codes"] == 2 and meta["groups"] == 2


# 7) 通达信文件缺失时退化为板块标签，并在 meta 里标出来源（不能装作有行业）
def test_load_industry_falls_back_to_board_map(tmp_path: Path):
    imap, meta = qp.load_industry(tmp_path / "missing")
    assert meta["source"] == "board_fallback"
    assert meta["error"].startswith("RuntimeError")
    assert all(isinstance(v, str) for v in imap.values())
    assert len(imap) == len(json.loads(
        (qp.PROJECT_ROOT / "data" / "industry_map.json").read_text(encoding="utf-8")))
