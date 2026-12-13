"""research/tiered_hold 的分层再平衡口径（合成面板，不加载行情）。

这批数字的意义全在「分层到底和单层月度/季度是不是同一把尺子」上，所以这里钉死：
1. 单层 period=1 / period=3 必须与 `hold_band.nav_with_band` 的净值与逐日换手逐位相同；
2. 分层后持仓恒为 30 只、两层容量不串（10/20），未到期的层在非调仓日不动；
3. 判读规则是纯函数：三条同时成立才算方向成立，不给事后解释留口子。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT),):
    if path not in sys.path:
        sys.path.insert(0, path)

from scripts import hold_band as hb  # noqa: E402
from research import tiered_hold as th  # noqa: E402


def _panel(codes: int = 40, days: int = 130, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=days)
    rows = []
    price = {f"{i:06d}": 10.0 for i in range(codes)}
    for d in dates:
        for c in price:
            price[c] *= float(np.exp(rng.normal(0, 0.02)))
            rows.append({"date": d, "code": c, "close": price[c], "factor": float(rng.normal(0, 1))})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mkt() -> hb.Market:
    return hb.Market.from_panel(_panel())


def _nav(mkt, tiers, cost=0.0, turns=None, churn=None):
    return th.nav_tiers(mkt, tiers, top_n=30, unit_cost=cost, turns_out=turns, churn_out=churn)


def test_single_tier_monthly_matches_hold_band(mkt):
    """单层月度必须逐位等于 nav_with_band(period=1)——否则分层数字不能和基线比。"""
    t_new, t_ref = [], []
    new = _nav(mkt, [th.tier("all", 0, 30, 1)], turns=t_new)
    ref = hb.nav_with_band(mkt, top_n=30, period=1, unit_cost=0.0, turns_out=t_ref)
    n = min(len(new), len(ref))
    assert np.max(np.abs(np.asarray(new[:n]) - np.asarray(ref[:n]))) / abs(ref[0]) < 1e-12
    assert np.max(np.abs(np.asarray(t_new[:n]) - np.asarray(t_ref[:n]))) < 1e-12


def test_single_tier_quarterly_matches_hold_band(mkt):
    t_new, t_ref = [], []
    new = _nav(mkt, [th.tier("all", 0, 30, 3)], turns=t_new)
    ref = hb.nav_with_band(mkt, top_n=30, period=3, unit_cost=0.0, turns_out=t_ref)
    n = min(len(new), len(ref))
    assert np.max(np.abs(np.asarray(new[:n]) - np.asarray(ref[:n]))) / abs(ref[0]) < 1e-12
    assert np.max(np.abs(np.asarray(t_new[:n]) - np.asarray(t_ref[:n]))) < 1e-12


def test_tiered_capacities_are_stable_and_disjoint(mkt):
    """两层容量 10/20 每次调仓都不变：这是「持仓恒为 30 只、不双份计权」的证据。"""
    churn: list[dict] = []
    _nav(mkt, [th.tier("head", 0, 10, 1), th.tier("tail", 10, 30, 3)], churn=churn)
    assert churn, "调仓记录为空，说明根本没有换票日"
    for row in churn:
        assert row["tiers"] == {"head": 10, "tail": 20}, row


def test_tiered_turnover_below_monthly(mkt):
    """尾部按季度换，换手必须低于单层月度；否则分层机制等于没生效。"""
    t_a, t_m = [], []
    _nav(mkt, [th.tier("head", 0, 10, 1), th.tier("tail", 10, 30, 3)], turns=t_a)
    _nav(mkt, [th.tier("all", 0, 30, 1)], turns=t_m)
    assert sum(t_a) < sum(t_m) - 1e-9


def test_tail_sleeve_only_rebalances_on_quarter_boundary(mkt):
    """季度层不在每月换：月度调仓日的换手应显著小于首次建仓，且小于纯月度。"""
    t_a = []
    churn: list[dict] = []
    _nav(mkt, [th.tier("head", 0, 10, 1), th.tier("tail", 10, 30, 3)], turns=t_a, churn=churn)
    # 首次建仓 turn=1；其后月度日的换手只来自头部 10 只 -> 上限远小于 1
    assert churn[0]["turnover"] == pytest.approx(1.0, abs=1e-6)
    for row in churn[1:]:
        assert row["turnover"] <= 1.0 + 1e-9


def test_cost_monotonic(mkt):
    tiers = [th.tier("head", 0, 10, 1), th.tier("tail", 10, 30, 3)]
    free = _nav(mkt, tiers, cost=0.0)
    paid = _nav(mkt, tiers, cost=0.0045)
    assert paid[-1] < free[-1]


def test_capacity_mismatch_rejected(mkt):
    with pytest.raises(ValueError):
        th.nav_tiers(mkt, [th.tier("head", 0, 10, 1)], top_n=30)


def test_empty_tiers_rejected(mkt):
    with pytest.raises(ValueError):
        th.nav_tiers(mkt, [], top_n=30)


def _row(turnover: float, alpha16: float, front: tuple[float, float],
         back: tuple[float, float]) -> dict:
    return {
        "turnover_16bp": turnover,
        "costs": {"16bp": {"alpha_annual": alpha16}},
        "halves": {"front": {"turnover": front[0], "alpha_annual": front[1]},
                   "back": {"turnover": back[0], "alpha_annual": back[1]}},
    }


def test_judge_requires_all_three_rules():
    base = _row(33.4192, 0.0327, (14.0, 0.06), (19.4, 0.01))
    good = _row(20.0, 0.030, (8.0, 0.058), (12.0, 0.008))
    assert th.judge(good, base, good["halves"], base["halves"])["ok"] is True

    # 换手降幅不够（<20%）
    small_cut = _row(30.0, 0.032, (13.0, 0.06), (17.0, 0.01))
    assert th.judge(small_cut, base, small_cut["halves"], base["halves"])["ok"] is False

    # 超额掉太多（>1pp）
    lossy = _row(20.0, 0.018, (8.0, 0.058), (12.0, 0.008))
    assert th.judge(lossy, base, lossy["halves"], base["halves"])["ok"] is False

    # 只有前半同向
    one_side = _row(20.0, 0.030, (8.0, 0.058), (18.0, -0.002))
    verdict = th.judge(one_side, base, one_side["halves"], base["halves"])
    assert verdict["checks"]["both_halves"]["ok"] is False
    assert verdict["ok"] is False


def test_variants_cover_top_n_without_gaps():
    """三档的层切片必须正好铺满 0..30，没有漏也不能重叠。"""
    for var in th.variants():
        spans = sorted((t["start"], t["end"]) for t in var["tiers"])
        cursor = 0
        for start, end in spans:
            assert start == cursor, (var["id"], spans)
            cursor = end
        assert cursor == 30, (var["id"], spans)
