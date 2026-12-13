"""research/sold_names.py 的单测：分档边界、期级统计、被卖/新买识别、结论门槛。

不加载真实数据（那是 main 的事）；用 3 个调仓日、4 只票的合成面板钉住口径。
"""
from __future__ import annotations

import pandas as pd
import pytest

from research import sold_names as sn
from scripts import hold_band as hb


def _panel(prices: list[list[float]], factors: list[list[float]]) -> pd.DataFrame:
    dates = ["2025-01-31", "2025-02-28", "2025-03-31"]
    codes = ["A", "B", "C", "D"]
    rows = []
    for d, p, f in zip(dates, prices, factors):
        for c, px, fx in zip(codes, p, f):
            rows.append({"date": pd.Timestamp(d), "code": c, "close": float(px),
                         "factor": float(fx)})
    return pd.DataFrame(rows)


def _mkt() -> hb.Market:
    # 第 1 期持仓 A/B；第 2 期排名翻转成 C/D → A/B 被卖、C/D 新买；
    # 第 3 期又翻回 A/B → C/D 被卖。
    prices = [[100, 100, 100, 100],
              [110, 90, 100, 100],
              [100, 100, 120, 90]]
    factors = [[4, 3, 2, 1],
               [2, 1, 4, 3],
               [4, 3, 2, 1]]
    return hb.Market.from_panel(_panel(prices, factors))


def test_bucket_of_boundaries():
    assert sn.bucket_of(None) is None
    assert sn.bucket_of(29) == "≤30"          # 第 30 名：被卖却是前 30，属异常哨兵
    assert sn.bucket_of(30) == "31-60"        # 第 31 名
    assert sn.bucket_of(59) == "31-60"        # 第 60 名
    assert sn.bucket_of(60) == "61-100"       # 第 61 名
    assert sn.bucket_of(99) == "61-100"       # 第 100 名
    assert sn.bucket_of(100) == ">100"        # 第 101 名


def test_rebalance_indices_are_month_starts():
    dates = [pd.Timestamp("2025-01-31"), pd.Timestamp("2025-02-03"),
             pd.Timestamp("2025-02-28"), pd.Timestamp("2025-03-03")]
    assert sn.rebalance_indices(dates) == [0, 1, 3]


def test_price_and_pool_return():
    mkt = _mkt()
    assert sn.price_return(mkt, 0, 1, "A") == pytest.approx(0.10)
    assert sn.price_return(mkt, 0, 1, "B") == pytest.approx(-0.10)
    assert sn.pool_return(mkt, 0, 1) == pytest.approx(0.0)   # (+10-10+0+0)/4


def test_summarize_period_and_name_stats():
    s = sn.summarize([0.01, 0.02, 0.03], [0.01, -0.01, 0.02, 0.03])
    assert s["n_periods"] == 3 and s["n_names"] == 4
    assert s["mean_period"] == pytest.approx(0.02)
    # 样本 sd=0.01 → t = 0.02 / (0.01/√3) = 3.4641
    assert s["t_period"] == pytest.approx(3.4641, abs=1e-3)
    assert s["win_rate_period"] == pytest.approx(1.0)
    assert s["mean_name"] == pytest.approx(0.0125)
    assert s["win_rate_name"] == pytest.approx(0.75)
    assert sn.summarize([], [])["t_period"] is None


def test_analyze_identifies_sold_and_bought():
    mkt = _mkt()
    reb = sn.rebalance_indices(mkt.dates)
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, unit_cost=0.0, buffer=0.0, min_hold_days=0,
                     entries_out=entries)
    assert len(entries) == len(reb) == 3
    rows = sn.analyze(mkt, entries, reb, top_n=2)

    # 建仓日（01-31）没有上期持仓、最后一个调仓日（03-31）没有下一期 → 只剩 1 个可观测期
    assert len(rows) == 1
    first = rows[0]
    assert first.date == "2025-02-28" and first.next_date == "2025-03-31"
    assert first.n_sold == 2 and first.n_bought == 2
    assert first.n_no_rank == 0 and first.n_anomaly == 0
    assert len(first.by_bucket["31-60"]) == 2      # A 第 3 名、B 第 4 名都在 31-60
    assert len(first.by_bucket["61-100"]) == 0
    assert len(first.sold_all) == 2 and len(first.bought) == 2


def test_analyze_drops_names_without_rank():
    mkt = _mkt()
    reb = [0, 1, 2]
    held = [["A", "B", "C"], ["A", "D"], ["A", "D"]]   # 第二天卖 B、C
    rankings = dict(mkt.rankings)
    rankings[mkt.dates[1]] = [c for c in rankings[mkt.dates[1]] if c != "C"]
    mkt2 = hb.Market(dates=mkt.dates, codes=mkt.codes, price=mkt.price,
                     rankings=rankings, cidx=mkt.cidx)
    rows = sn.analyze(mkt2, held, reb, top_n=2)
    assert len(rows) == 1
    assert rows[0].n_no_rank == 1               # C 当日无排名，不进分档
    assert len(rows[0].sold_all) == 2           # 但价格还在，合计仍算它
    assert len(rows[0].by_bucket["31-60"]) == 1  # B 当日第 4 名
    assert sum(len(v) for v in rows[0].by_bucket.values()) == 1


def _fake_stats(t_period, mean_period=0.01):
    base = {"n_periods": 17, "n_names": 300, "mean_period": mean_period,
            "t_period": t_period, "win_rate_period": 0.5,
            "mean_name": mean_period, "win_rate_name": 0.5}
    return {b: dict(base) for b in sn.BUCKETS} | {"sold_all": dict(base), "bought": dict(base)}


def test_conclude_gate_requires_196():
    assert sn.conclude(_fake_stats(1.95, 0.02), 300, 5)[0] == "不可区分"
    assert sn.conclude(_fake_stats(None, 0.02), 300, 5)[0] == "不可区分"
    assert sn.conclude(_fake_stats(2.01, 0.02), 300, 5)[0] == "卖错了"
    assert sn.conclude(_fake_stats(-2.01, -0.02), 300, 5)[0] == "卖对了"


def test_render_marks_in_sample_and_verdict():
    mkt = _mkt()
    reb = sn.rebalance_indices(mkt.dates)
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, unit_cost=0.0, buffer=0.0, min_hold_days=0,
                     entries_out=entries)
    rows = sn.analyze(mkt, entries, reb, top_n=2)
    payload = sn.build_payload(rows, turns_sum=33.4192, top_n=2, n_codes=4)
    md = sn.render(payload)
    assert "promotion_allowed=false" in md
    assert "样本内" in md
    assert f"结论：**{payload['verdict']}**" in md
    assert "31-60" in md and "61-100" in md and ">100" in md
