"""strategy_lab/topn_sensitivity.py 的单测（q-409）。

钉死五件事：
1. N 大于当日可用股票数时按实际可用数等权，不补票、不重复、不除零；
2. 每档 N 的净值与 `hold_band.nav_with_band(top_n=N, period=1)` 逐位相同（含 N>池子）；
3. 成本抬高只压净值，不改变名单与换手结构；
4. 集中度两指标口径固定（等权单票权重 = 1/n_actual；贡献占比 ∈ [0,1]）；
5. 衰减形状判定与判据是事先写死的，不随数据反推。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import quarterly_permutation_test as qp
from scripts import hold_band as hb
from strategy_lab import topn_sensitivity as ts

DAYS = ([f"2021-01-{d:02d}" for d in range(4, 9)]
        + [f"2021-02-{d:02d}" for d in range(1, 6)]
        + [f"2021-03-{d:02d}" for d in range(1, 6)])


def make_market(n_codes: int = 5, drift: float = 0.001, dates=DAYS) -> hb.Market:
    dates = [pd.Timestamp(d) for d in dates]
    n_days = len(dates)
    base = 10.0 + np.arange(n_codes)[None, :] * 0.5
    price = base * (1.0 + drift * np.arange(n_days)[:, None])
    codes = [f"{i:06d}" for i in range(n_codes)]
    rankings = {d: [f"{i:06d}" for i in range(n_codes)] for d in dates}
    return hb.Market(dates=dates, codes=codes, price=price, rankings=rankings,
                     cidx={c: i for i, c in enumerate(codes)})


def fake_row(alpha_16=0.02, alpha_0=0.05, alpha_cur=0.03, t16=0.5, ir=0.4,
             dd=-0.2, turn_year=20.0, breakeven=30.0, n_avg=30, wmax=0.0333,
             share_avg=0.12, share_max=0.2, top_avg=0.01, n_periods=12) -> dict:
    def block(a, t):
        return {"cost_bp": None, "alpha_annual": a, "t_stat": t, "info_ratio": ir,
                "hit_rate": 0.5, "n_months": 12, "annualized_return": 0.2, "max_dd": dd,
                "sharpe": 0.8, "turnover_sum": 30.0, "turnover_per_year": turn_year,
                "breakeven_bp": breakeven}
    return {
        "0.0": block(alpha_0, 0.9),
        "13.615": block(alpha_cur, t16),
        "16.0": block(alpha_16, t16),
        "weights": {"n_avg": n_avg, "n_min": int(n_avg), "n_max": int(n_avg),
                    "w_max_avg": round(1.0 / n_avg, 4), "eff_n_avg": float(n_avg),
                    "periods": 12},
        "contribution": {"share_avg": share_avg, "share_max": share_max,
                         "top_contrib_avg": top_avg, "n_periods": n_periods},
    }


# ---------------------------------------------------------------- 名单 / 退化
def test_picks_capped_when_n_exceeds_pool():
    mkt = make_market(n_codes=5)
    indices = ts.rebalance_indices(mkt, 0)
    picks = ts.picks_by_n(mkt, indices, 10)
    assert [str(d.date()) for d in picks] == ["2021-01-04", "2021-02-01", "2021-03-01"]
    for picked in picks.values():
        assert len(picked) == 5                      # 只有 5 只可用 → 给 5 只
        assert len(set(picked)) == 5                 # 不重复
        assert all(c in mkt.cidx for c in picked)


def test_picks_exact_n_when_enough_codes():
    mkt = make_market(n_codes=8)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 3)
    assert all(len(p) == 3 for p in picks.values())


def test_weight_concentration_beyond_pool_uses_actual_count():
    mkt = make_market(n_codes=4)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 10)
    c = ts.weight_concentration(picks)
    assert c["n_avg"] == 4 and c["n_min"] == 4 and c["n_max"] == 4
    assert c["w_max_avg"] == pytest.approx(0.25)
    assert c["eff_n_avg"] == pytest.approx(4.0)


def test_weight_concentration_empty_is_none_not_zero():
    c = ts.weight_concentration({})
    assert c["n_avg"] is None and c["periods"] == 0


def test_rebalance_indices_are_month_firsts():
    mkt = make_market()
    idx = ts.rebalance_indices(mkt, 0)
    assert idx == [0, 5, 10]


# ---------------------------------------------------------------- 净值对账
@pytest.mark.parametrize("n", [2, 5, 10])
def test_nav_matches_nav_with_band_including_n_gt_pool(n):
    mkt = make_market(n_codes=5, drift=0.002)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), n)
    cut = ts.cut_market(mkt, 0)
    mine, turns_mine = qp.nav_from_picks(cut, picks, ts.PRIMARY_COST / 1e4)
    turns_ref: list[float] = []
    ref = hb.nav_with_band(cut, top_n=n, unit_cost=ts.PRIMARY_COST / 1e4,
                           period=1, turns_out=turns_ref)
    assert np.max(np.abs(np.asarray(mine) - np.asarray(ref))) < 1e-12
    assert np.max(np.abs(np.asarray(turns_mine) - np.asarray(turns_ref))) < 1e-12


def test_gate_parity_reports_ok_for_n_gt_pool():
    mkt = make_market(n_codes=4)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 10)
    gate = ts.gate_parity(ts.cut_market(mkt, 0), picks, 10)
    assert gate["ok"] and gate["curve_max_abs_diff"] == 0.0
    assert gate["turnover_sum_mine"] == gate["turnover_sum_ref"]


def test_cost_only_shifts_nav_not_picks():
    mkt = make_market(n_codes=6, drift=0.003)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 3)
    cut = ts.cut_market(mkt, 0)
    bench = {c: hb.nav_with_band(cut, top_n=len(mkt.codes), unit_cost=0.0, period=1)
             for c in ts.COSTS_BP}
    gross = ts.evaluate(cut, picks, bench, 0.0)
    net = ts.evaluate(cut, picks, bench, 16.0)
    assert gross["turnover_sum"] == net["turnover_sum"]
    assert gross["alpha_annual"] >= net["alpha_annual"] > -1.0
    assert net["max_dd"] <= 0.0


# ---------------------------------------------------------------- 贡献集中度
def test_contribution_share_in_unit_interval():
    mkt = make_market(n_codes=5, drift=0.004)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 3)
    c = ts.contribution_concentration(mkt, picks, 0)
    assert 0.0 < c["share_avg"] <= 1.0
    assert c["share_max"] <= 1.0
    assert c["n_periods"] >= 1


def test_contribution_none_when_no_positive_contributions():
    dates = ([f"2021-01-{d:02d}" for d in range(4, 9)] + [f"2021-02-{d:02d}" for d in range(1, 6)])
    mkt = make_market(n_codes=3, drift=-0.02, dates=dates)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 2)
    c = ts.contribution_concentration(mkt, picks, 0)
    assert c["share_avg"] is None and c["share_max"] is None
    assert c["top_contrib_avg"] is not None    # 最大贡献仍可记录（是个负数）


def test_breakeven_uses_gross_alpha_not_net():
    mkt = make_market(n_codes=4, drift=0.002)
    picks = ts.picks_by_n(mkt, ts.rebalance_indices(mkt, 0), 3)
    cut = ts.cut_market(mkt, 0)
    bench = {c: hb.nav_with_band(cut, top_n=len(mkt.codes), unit_cost=0.0, period=1)
             for c in ts.COSTS_BP}
    block = ts.entry(cut, picks, bench, 3)
    gross = block["0.0"]["alpha_annual"]
    expect = round(float(gross) / block["0.0"]["turnover_per_year"] * 1e4, 2)
    assert block["16.0"]["breakeven_bp"] == expect
    assert block["13.615"]["breakeven_bp"] == expect   # 打平点与成本档无关（毛口径）


# ---------------------------------------------------------------- 判据
def test_decay_shape_monotone_and_non_monotone():
    assert ts.decay_shape({10: fake_row(alpha_16=0.01), 20: fake_row(alpha_16=0.02),
                           30: fake_row(alpha_16=0.03), 50: fake_row(alpha_16=0.04)}) == "monotone_up"
    assert ts.decay_shape({10: fake_row(alpha_16=0.04), 20: fake_row(alpha_16=0.03),
                           30: fake_row(alpha_16=0.02), 50: fake_row(alpha_16=0.01)}) == "monotone_down"
    assert ts.decay_shape({10: fake_row(alpha_16=0.01), 20: fake_row(alpha_16=0.05),
                           30: fake_row(alpha_16=0.02), 50: fake_row(alpha_16=0.03)}) == "non_monotone"
    assert ts.decay_shape({10: fake_row(alpha_16=None), 30: fake_row(alpha_16=0.02)}) == "unknown"


def test_verdict_concentration_premium_requires_both_alpha_and_t():
    rows = {10: fake_row(alpha_16=0.05, t16=0.9, n_avg=10),
            30: fake_row(alpha_16=0.02, t16=0.5, n_avg=30)}
    v = ts.verdict(rows)
    assert v["code"] == "concentration_premium" and "拍板" in v["text"]
    rows_bad = {10: fake_row(alpha_16=0.05, t16=0.4, n_avg=10),
                30: fake_row(alpha_16=0.02, t16=0.5, n_avg=30)}
    assert ts.verdict(rows_bad)["code"] == "no_change"


def test_verdict_no_change_when_spread_small():
    rows = {10: fake_row(alpha_16=0.02), 20: fake_row(alpha_16=0.019),
            30: fake_row(alpha_16=0.02), 50: fake_row(alpha_16=0.021)}
    v = ts.verdict(rows)
    assert v["code"] == "no_change" and v["shape"] == "non_monotone"


# ---------------------------------------------------------------- 渲染
def test_render_contains_tables_and_curves():
    rows = {10: fake_row(n_avg=10, wmax=0.1), 20: fake_row(n_avg=20, wmax=0.05),
            30: fake_row(n_avg=30), 50: fake_row(n_avg=50, wmax=0.02)}
    payload = {
        "meta": {"generated_at": "2026-12-07T10:00:00+08:00", "command": "x",
                 "window": ["2021-12-01", "2026-12-04"], "ref_window": ["2025-07-01", "2026-12-04"],
                 "universe_n": 300, "codes_loaded": 300, "codes_usable": 300, "n_codes": 300,
                 "ns": [10, 20, 30, 50], "base_n": 30, "period": 1, "rebalances": 60,
                 "warmup_days": 240, "costs_bp": [0.0, 13.615, 16.0], "promotion_allowed": False},
        "gate_reference": {"window": ["2025-07-01", "2026-12-04"], "passed": True,
                           "checks": {"a": True}, "got": {"turnover": 33.4192,
                                                            "alpha_16": 0.032696, "t_16": 0.309},
                           "expected": {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309},
                           "n_months": 17},
        "gate_parity": {str(n): {"n": n, "curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0,
                                  "turnover_sum_ref": 30.0, "turnover_sum_mine": 30.0, "ok": True}
                         for n in (10, 20, 30, 50)},
        "coverage": {"codes_requested": 300}, "coverage_thin_n": 0,
        "rows": {str(k): v for k, v in rows.items()},
        "verdict": ts.verdict(rows),
    }
    md = ts.render(payload)
    assert "## 二、主表" in md and "## 三、超额随 N 的衰减曲线" in md
    assert "| 10 |" in md and "| 50 |" in md
    assert "单票收益贡献" in md and "## 五、结论" in md


def test_render_blocks_when_gate_fails():
    payload = {
        "meta": {"generated_at": "x", "window": ["a", "b"], "rebalances": 1, "n_codes": 1},
        "gate_reference": {"window": ["a", "b"], "passed": False, "got": {},
                           "expected": {"turnover": 1.0, "alpha_16": 0.0, "t_16": 0.0}},
        "gate_parity": {"10": {"n": 10, "curve_max_abs_diff": 1.0, "turnover_max_abs_diff": 0.0,
                               "turnover_sum_ref": 1.0, "turnover_sum_mine": 2.0, "ok": False}},
        "rows": {"10": fake_row()}, "coverage_thin_n": 0, "verdict": {"shape": "unknown", "text": "x"},
    }
    md = ts.render(payload)
    assert "BLOCKED" in md and "## 二、主表" not in md
