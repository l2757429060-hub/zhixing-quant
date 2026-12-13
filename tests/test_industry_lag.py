"""tests/test_industry_lag.py — 滞后一季度行业配比的名额来源与判决（q-222）。

守四件事：

1. 「当期池内占比」= 全池行业只数（q-162 口径），不能偷偷换成 as-of 池；
2. 「滞后一期池内占比」必须取**上一个调仓日**的池子行业只数，不是当天池子；
   首期没有上一季度时退回当期并把退化标记写出来；
3. 「滞后一期实际配比」的名额来自上一季度真实名单的行业只数；
4. 判决两档分开写：B1 落「不可外推」档、B2 落「有待验证的行业动量」档时，
   必须同时写清、并保留「不得当 alpha」的措辞。
"""
from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("industry_lag_under_test",
                                               ROOT / "research" / "industry_lag.py")
lag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lag)


def _market(dates, codes, rankings):
    """价格恒为 1 的合成 Market：只关心名额/名单逻辑，不关心净值。"""
    dates = [pd.Timestamp(d) for d in dates]
    rows = len(dates)
    price = np.ones((rows, len(codes)), dtype=float)
    return lag.hb.Market(
        dates=dates, codes=list(codes), price=price,
        rankings={pd.Timestamp(d): list(rankings[d]) for d in rankings},
        cidx={c: i for i, c in enumerate(codes)})


A_CODES = ["a1", "a2", "a3", "a4"]
B_CODES = ["b1", "b2", "b3", "b4"]
IMAP = {**{c: "A" for c in A_CODES}, **{c: "B" for c in B_CODES}}


def test_current_pool_quota_is_global_not_asof():
    """A 组必须用全池行业只数：某天排名缺票不能改变名额（否则复现不了 q-162）。"""
    mkt = _market(["2025-01-02", "2025-04-01"], A_CODES + B_CODES,
                  {"2025-01-02": A_CODES, "2025-04-01": B_CODES})
    sched = lag.build_schedule(mkt, [0, 1], IMAP, "current_pool", top_n=4)
    assert sched["quotas"] == [{"A": 2, "B": 2}, {"A": 2, "B": 2}]


def test_lag_pool_uses_previous_quarter_pool_and_marks_first_degenerate():
    mkt = _market(["2025-01-02", "2025-04-01", "2025-07-01"],
                  A_CODES + B_CODES,
                  {"2025-01-02": A_CODES, "2025-04-01": B_CODES,
                   "2025-07-01": A_CODES + B_CODES})
    sched = lag.build_schedule(mkt, [0, 1, 2], IMAP, "lag_pool", top_n=4)
    # 首期退化 → 用全池；第二期用 01-02 的池子（全 A）；第三期用 04-01 的池子（全 B）
    assert sched["quotas"] == [{"A": 2, "B": 2}, {"A": 4}, {"B": 4}]
    assert sched["degraded_first"] == [True, False, False]
    # 第二期池子里没有 A 票 → 4 个名额全部靠全局排名补齐，并如实计数
    assert sched["fills"][1] == 4
    assert sched["picks"][pd.Timestamp("2025-04-01")] == B_CODES


def test_lag_picks_quota_comes_from_previous_actual_list():
    mkt = _market(["2025-01-02", "2025-04-01", "2025-07-01"],
                  A_CODES + B_CODES,
                  {"2025-01-02": A_CODES, "2025-04-01": B_CODES,
                   "2025-07-01": A_CODES + B_CODES})
    sched = lag.build_schedule(mkt, [0, 1, 2], IMAP, "lag_picks", top_n=4)
    assert sched["quotas"] == [{"A": 2, "B": 2}, {"A": 4}, {"B": 4}]
    assert sched["degraded_first"] == [True, False, False]


def test_quota_distance_counts_seats_moved_once():
    d = lag.quota_distance({"A": 2, "B": 2}, {"A": 3, "B": 1})
    assert d["l1_seats"] == 2 and d["seats_moved"] == 1 and d["max_abs"] == 1
    assert d["changed_industries"] == ["A", "B"]

    same = lag.quota_distance({"A": 2}, {"A": 2})
    assert same["l1_seats"] == 0 and same["changed_industries"] == []


def test_segment_excess_is_zero_when_curve_matches_bench():
    mkt = _market(["2025-01-02", "2025-04-01", "2025-07-01", "2025-10-01"],
                  A_CODES, {"2025-01-02": A_CODES, "2025-04-01": A_CODES,
                            "2025-07-01": A_CODES, "2025-10-01": A_CODES})
    picks = {d: A_CODES for d in mkt.dates}
    bench = [1.0] * len(mkt.dates)
    seg = lag.segment_excess(mkt, picks, bench, [0, 2], 0.0)
    assert len(seg) == 2
    assert all(abs(v) < 1e-12 for v in seg)


def test_verdict_keeps_required_sentence_and_separates_two_branches():
    split = lag.verdict(-0.0172, -0.208, 0.1040, 1.048)
    assert split["code"] == "split_pool_vs_picks"
    assert "行业配比不可外推" in split["text"]
    assert "q-086 的 +3.23% 是样本内行业运气" in split["text"]
    assert "有待验证的行业动量" in split["text"]
    assert "不得当 alpha" in split["text"]

    both_fail = lag.verdict(-0.0172, -0.208, 0.0010, 0.10)
    assert both_fail["code"] == "not_extrapolable"
    assert "行业配比不可外推" in both_fail["text"]

    momentum = lag.verdict(0.031, 0.80, 0.010, 0.20)
    assert momentum["code"] == "weak_momentum"
    assert "不得当 alpha" in momentum["text"]

    unclear = lag.verdict(0.010, 0.60, 0.010, 0.20)
    assert unclear["code"] == "unclear" and "只记账" in unclear["text"]


def test_check_a_reproduced_requires_all_three_numbers():
    good = {"16.0": {"alpha_annual": -0.011626, "t_stat": -0.144, "turnover_sum": 10.1177}}
    assert lag.check_a_reproduced(good)["passed"] is True
    for key, bad in (("alpha_annual", -0.0130), ("t_stat", -0.150), ("turnover_sum", 10.20)):
        broken = {"16.0": {"alpha_annual": -0.011626, "t_stat": -0.144, "turnover_sum": 10.1177}}
        broken["16.0"][key] = bad
        assert lag.check_a_reproduced(broken)["passed"] is False, key


def _block(a0, a13, a16, t16, a25, a27, ret, turn):
    return {
        "0.0": {"alpha_annual": a0, "t_stat": t16, "annualized_return": ret,
                "turnover_sum": turn, "n_months": 17},
        "13.615": {"alpha_annual": a13, "t_stat": t16, "annualized_return": ret,
                   "turnover_sum": turn, "n_months": 17},
        "16.0": {"alpha_annual": a16, "t_stat": t16, "annualized_return": ret,
                 "turnover_sum": turn, "n_months": 17},
        "25.8": {"alpha_annual": a25, "t_stat": t16, "annualized_return": ret,
                 "turnover_sum": turn, "n_months": 17},
        "27.2": {"alpha_annual": a27, "t_stat": t16, "annualized_return": ret,
                 "turnover_sum": turn, "n_months": 17},
    }


def _payload(*, parity=True, reproduced=True):
    dates = ["2025-07-01", "2025-10-09", "2026-01-05"]
    modes = lag.MODES
    structure = {
        m: {"overlap_actual": [17, 18, 16], "overlap_prev_quarter": [3, 2],
            "dev_pool": [0.4, 0.4, 0.4],
            "quota_vs_current": [lag.quota_distance({"A": 2, "B": 1}, {"A": 2, "B": 1})] * 3}
        for m in modes}
    schedules = {
        m: {"quotas": [{"A": 2, "B": 1}] * 3, "fills": [0, 0, 0],
            "degraded_first": [m != "current_pool", False, False], "sum_quota": [3, 3, 3]}
        for m in modes}
    seg = {"current_pool": [0.01, -0.02, 0.03], "lag_pool": [0.01, -0.03, 0.02],
           "lag_picks": [0.01, 0.15, 0.02], "actual": [0.02, 0.01, 0.03]}
    return {
        "meta": {"generated_at": "2026-12-07T03:10:00+08:00",
                 "window": ["2025-07-01", "2026-12-04"], "n_codes": 300,
                 "top_n": 30, "period": 3, "costs_bp": list(lag.COSTS_BP),
                 "primary_cost": 16.0, "secondary_cost": 27.2,
                 "industry": {"source": "tdx", "groups": 56, "codes": 5592},
                 "promotion_allowed": False, "modes": list(modes)},
        "gate": {"parity": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0,
                            "ok": parity},
                 "a_reproduced_q162": {"passed": reproduced,
                                       "checks": {"alpha_16": reproduced, "t_16": reproduced,
                                                  "turnover_16": reproduced}}},
        "quarter_dates": dates,
        "schedules": schedules,
        "actual": _block(0.0659, 0.0586, 0.0573, 0.661, 0.0520, 0.0512, 0.1088, 10.4273),
        "paths": {
            "current_pool": _block(-0.0034, -0.0104, -0.0116, -0.144, -0.0167, -0.0174,
                                   0.0367, 10.1177),
            "lag_pool": _block(-0.0090, -0.0160, -0.0172, -0.208, -0.0222, -0.0229,
                               0.0314, 10.1166),
            "lag_picks": _block(0.1125, 0.1052, 0.1040, 1.048, 0.0987, 0.0980,
                                0.1582, 10.4034),
        },
        "structure": structure,
        "segments": seg,
        "verdict": lag.verdict(-0.0172, -0.208, 0.1040, 1.048),
    }


def test_render_reports_both_branches_and_no_promotion():
    text = lag.render(_payload())
    assert "| A 当期池内占比（q-162） | -0.34% | -1.04% | -1.16% | -0.144 |" in text
    assert "| B1 滞后一期池内占比 | -0.90% | -1.60% | -1.72% | -0.208 |" in text
    assert "行业配比不可外推" in text
    assert "有待验证的行业动量" in text
    assert "promotion_allowed=false" in text


def test_render_blocks_when_gate_fails():
    for kw in ({"parity": False}, {"reproduced": False}):
        text = lag.render(_payload(**kw))
        assert "BLOCKED" in text
        assert "| 口径 |" not in text
        assert "行业配比不可外推" not in text
