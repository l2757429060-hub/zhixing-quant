"""hold_quality 的纯函数：名次口径、随机基线、前向超额、篮子回溯。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import hold_quality as hq
from scripts import hold_band as hb


def _market(dates, codes, price, rankings):
    return hb.Market(dates=[pd.Timestamp(d) for d in dates], codes=codes,
                     price=np.asarray(price, dtype=float), rankings=rankings,
                     cidx={c: i for i, c in enumerate(codes)})


def test_rank_map_is_one_based_and_descending():
    assert hq.rank_map(["a", "b", "c"]) == {"a": 1, "b": 2, "c": 3}


def test_quality_reports_median_and_top_share_and_missing():
    rmap = {c: i + 1 for i, c in enumerate("abcdefghij")}   # a=1 … j=10
    q = hq.quality(["a", "b", "z"], rmap, top_n=3)
    assert q["median"] == pytest.approx(1.5)                # 名次 1,2 的中位；缺失被跳过
    assert q["top30"] == pytest.approx(1.0)
    assert q["missing"] == 1


def test_random_baselines():
    assert hq.random_mean_rank(300) == pytest.approx(150.5)
    assert hq.random_top_share(300, 30) == pytest.approx(0.1)
    assert hq.random_top_share(20, 30) == pytest.approx(1.0)   # 池子比 top_n 还小


def test_forward_excess_is_held_minus_pool():
    mkt = _market(["2025-07-01", "2025-07-31"], ["A", "B", "C"],
                  [[10.0, 10.0, 10.0], [11.0, 10.0, 9.0]],
                  {pd.Timestamp("2025-07-01"): ["A", "B", "C"]})
    # 持有 A/B：+10% 与 0%；全池：+10%、0%、-10% → 5% - 0% = +5%
    assert hq.forward_excess(mkt, ["A", "B"], 0, 1) == pytest.approx(0.05)


def test_forward_excess_skips_missing_price():
    mkt = _market(["2025-07-01", "2025-07-31"], ["A", "B"],
                  [[10.0, np.nan], [11.0, 10.0]],
                  {pd.Timestamp("2025-07-01"): ["A", "B"]})
    # B 缺价格被剔除，只剩 A：持有与全池都是 +10% → 0
    assert hq.forward_excess(mkt, ["A", "B"], 0, 1) == pytest.approx(0.0)


def test_basket_at_uses_last_rebalance_before_day():
    entries = [["a"], ["b"], ["c"]]
    rebal = [0, 10, 20]
    assert hq.basket_at(entries, rebal, 5) == ["a"]
    assert hq.basket_at(entries, rebal, 10) == ["b"]
    assert hq.basket_at(entries, rebal, 25) == ["c"]


def test_rebalance_indices_monthly_and_quarterly():
    dates = [pd.Timestamp(x) for x in
             ("2025-07-01", "2025-07-02", "2025-08-01", "2025-09-01",
              "2025-10-01", "2025-10-02", "2026-01-05")]
    monthly = hq.rebalance_indices(dates, 1)
    assert [dates[i].date().isoformat() for i in monthly] == [
        "2025-07-01", "2025-08-01", "2025-09-01", "2025-10-01", "2026-01-05"]
    quarterly = hq.rebalance_indices(dates, 3)
    # month_idx 相对起点：0,0,1,2,3,3,6 → 只有 0(首日)/3/6 调仓
    assert [dates[i].date().isoformat() for i in quarterly] == [
        "2025-07-01", "2025-10-01", "2026-01-05"]
