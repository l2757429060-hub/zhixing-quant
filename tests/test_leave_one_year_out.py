"""tests/test_leave_one_year_out.py — q-435 留一年法的纯函数覆盖。

覆盖口径按任务 accept 要求：五组剔一年的净超额/t/换手能算出来、「剔掉 2024 就转负」的
核验必须能被证伪、剩余换手是「总换手 − 该年换手」、以及预注册判据四档分流。
另外覆盖两处容易写错的地方：跨年被剔时的分段（不能把单日段当月收益）与「剩余月数之和不等于
整窗月数」这个方法自带的行为。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import leave_one_year_out as lo  # noqa: E402


def _dates(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, end))


def _slices(years_days: list[tuple[int, int]]) -> list[dict]:
    """按 (year, n_days) 造 year_slices 形状的数据。"""
    out, lo_ = [], 0
    for y, n in years_days:
        out.append({"year": y, "lo": lo_, "hi": lo_ + n, "n_days": n})
        lo_ += n
    return out


# ---------------------------------------------------------------- keep_segments
def test_keep_segments_removes_middle_year_into_two_segments():
    sl = _slices([(2021, 5), (2022, 10), (2023, 10), (2024, 10)])
    segs = lo.keep_segments(sl, [2022])
    assert segs == [(0, 5), (15, 35)]


def test_keep_segments_removes_head_and_tail():
    sl = _slices([(2021, 5), (2022, 10), (2023, 10)])
    assert lo.keep_segments(sl, [2021]) == [(5, 25)]
    assert lo.keep_segments(sl, [2023]) == [(0, 15)]


def test_keep_segments_drops_single_day_stub():
    sl = _slices([(2021, 1), (2022, 10), (2023, 10)])
    # 剔 2022 后剩下 [0,1) 与 [11,21)：前者只有 1 天，算不出月收益，必须丢掉
    assert lo.keep_segments(sl, [2022]) == [(11, 21)]


def test_keep_segments_merges_adjacent_kept_years():
    sl = _slices([(2021, 5), (2022, 10), (2023, 10), (2024, 10)])
    assert lo.keep_segments(sl, [2024]) == [(0, 25)]


def test_keep_segments_removing_everything_is_empty():
    sl = _slices([(2022, 10), (2023, 10)])
    assert lo.keep_segments(sl, [2022, 2023]) == []


# ---------------------------------------------------------------- 月度拼接
def test_segment_pairs_loses_one_boundary_month_per_cut():
    dates = _dates("2022-01-03", "2022-12-30")
    port = [1.0 + 0.001 * i for i in range(len(dates))]
    bench = [1.0] * len(dates)
    full = lo.segment_pairs(port, bench, dates, [(0, len(dates))])
    assert len(full) == 11          # 12 个月末 → 11 个月收益
    cut = lo.segment_pairs(port, bench, dates, [(0, 60), (60, len(dates))])
    assert len(cut) <= len(full)    # 切开只会少月份，不会多出来


def test_group_stats_turnover_is_total_minus_removed_year():
    sl = _slices([(2021, 5), (2022, 10), (2023, 10)])
    dates = _dates("2021-12-01", "2021-12-07")  # 只用于长度校验，取 5 天
    dates = list(pd.bdate_range("2021-12-01", periods=25))
    port = [1.0 + 0.002 * i for i in range(25)]
    bench = [1.0] * 25
    turns = [0.0] * 5 + [1.0] * 10 + [2.0] * 10
    g = lo.group_stats(port, bench, dates, turns, sl, [2022])
    assert g["turnover"] == pytest.approx(20.0)          # 剔掉 10 天×1.0，剩 5×0 + 10×2
    assert g["n_days"] == 15
    assert g["turnover_annual"] == pytest.approx(20.0 * lo.DAYS_PER_YEAR / 15, rel=1e-3)


def test_group_stats_reports_direction_of_removed_year():
    sl = [{"year": 2022, "lo": 0, "hi": 10, "excess_pp": 5.0},
          {"year": 2023, "lo": 10, "hi": 20, "excess_pp": -3.0}]
    assert lo._direction([2022], sl) == "正年"
    assert lo._direction([2023], sl) == "负年"
    assert lo._direction([2022, 2023], sl) == "正负混合"
    assert lo._direction([2024], sl) == "未知"


# ---------------------------------------------------------------- 2024 说法核验
def test_claim_2024_flip_refuted_when_still_positive():
    v = lo.claim_2024_flip(0.041)
    assert v["holds"] is False and "不成立" in v["text"]


def test_claim_2024_flip_holds_when_negative():
    v = lo.claim_2024_flip(-0.012)
    assert v["holds"] is True


def test_claim_2024_flip_unknown_when_none():
    assert lo.claim_2024_flip(None)["holds"] is None


# ---------------------------------------------------------------- 预注册判据
def _rows(alphas: list[float], t: float = 0.9) -> list[dict]:
    years = [2022, 2023, 2024, 2025, 2026][:len(alphas)]
    return [{"removed": [y], "alpha_annual": a, "t_stat": t} for y, a in zip(years, alphas)]


def test_judge_flags_single_year_sign_flip():
    v = lo.judge(_rows([0.04, 0.13, -0.01, 0.10, 0.06]), 0.077)
    assert v["code"] == "sign_flip" and "2024" in v["text"]


def test_judge_flags_single_year_only_stable_when_pair_flips():
    mf = {"found": True, "min_size": 2,
          "subsets": [{"removed": [2022, 2024], "alpha_annual": -0.0145, "t_stat": -0.24}]}
    v = lo.judge(_rows([0.047, 0.131, 0.041, 0.103, 0.064]), 0.077, mf)
    assert v["code"] == "single_year_only_stable"
    assert "2022,2024" in v["text"] and "证据不足" in v["text"]


def test_judge_flags_concentrated_when_margin_below_half():
    v = lo.judge(_rows([0.01, 0.02, 0.03, 0.04, 0.05]), 0.10, {"found": False})
    assert v["code"] == "concentrated_but_positive"


def test_judge_flags_robust_when_all_above_half_and_no_flip():
    v = lo.judge(_rows([0.06, 0.07, 0.08, 0.09, 0.10]), 0.10, {"found": False})
    assert v["code"] == "sign_robust"
    assert v["margin_ratio"] == pytest.approx(0.6)


def test_judge_unclear_without_alpha():
    assert lo.judge([], 0.077)["code"] == "unclear"


# ---------------------------------------------------------------- 最小翻转集合
def _combo(removed: list[int], alpha: float, t: float = 0.0) -> dict:
    return {"removed": removed, "alpha_annual": alpha, "t_stat": t,
            "n_months": 40, "turnover": 90.0}


def test_minimal_flip_picks_smallest_size():
    combos = [_combo([2022], 0.05), _combo([2022, 2024], -0.0145, -0.24),
              _combo([2022, 2024, 2026], -0.09, -1.99)]
    mf = lo.minimal_flip(combos)
    assert mf["found"] is True and mf["min_size"] == 2
    assert mf["subsets"][0]["removed"] == [2022, 2024]


def test_minimal_flip_reports_lowest_when_nothing_flips():
    mf = lo.minimal_flip([_combo([2022], 0.05), _combo([2024], 0.01)])
    assert mf["found"] is False and "没有转负" in mf["text"]


# ---------------------------------------------------------------- 显著性提醒
def test_spec_rows_only_keeps_abs_t_at_or_above_threshold():
    rows = _rows([0.05, 0.13], t=2.50)
    rows.append({"removed": [2024], "alpha_annual": 0.04, "t_stat": 0.82})
    sig = lo.spec_rows(rows)
    assert len(sig) == 2 and all(abs(r["t_stat"]) >= lo.OOS_T for r in sig)


def test_landed_gate_values_are_the_upstream_ones():
    # 守门数字必须与 q-411/`yearly_stability.py` 同源，不能各自写一份
    from strategy_lab import yearly_stability as ys
    assert lo.LANDED == ys.LANDED
    assert lo.PRIMARY_COST == ys.PRIMARY_COST and lo.WINDOW == ys.WINDOW
