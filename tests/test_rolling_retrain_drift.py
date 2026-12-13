"""tests/test_rolling_retrain_drift.py — q-415 滚动重训漂移观测的单测

覆盖点：
- 滚窗生成：训练 3 年 / 测试 1 年、年份去重、零/负训练长度拒绝；
- 窗口与数据范围的重叠判定：完全在外面、训练段不足、单段窗口；
- rank IC：符号、样本不足、零方差（NaN 而非 0）；
- IC 统计：n<3 全 None、t 与 icir 同源、正比例；
- 因子筛选：双门槛、按 |t| 排序、不足时回落、全空；
- 权重：IC 归一化、全零退化等权、等权模式、非法模式；
- 漂移指标：Jaccard（含双空 None）、权重 L1（并集、缺失按 0）；
- 合成打分：方向取反、缺失按可用权重归一、全缺失返回 NaN；
- 前向收益矩阵：horizon 边界不越界、缺价 NaN；
- 月度采样：每月首个交易日，不重叠；
- 区间收益：跨年不留缝、区间非法返回 None。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab import rolling_retrain_drift as rr  # noqa: E402


# ---------------------------------------------------------------- 滚窗
def test_plan_windows_three_train_one_test():
    w = rr.plan_windows([2024, 2025])
    assert [x["test_year"] for x in w] == [2024, 2025]
    assert w[0]["train_start"] == "2021-01-01"
    assert w[0]["train_end"] == "2023-12-31"
    assert w[0]["test_start"] == "2024-01-01"
    assert w[0]["test_end"] == "2024-12-31"


def test_plan_windows_dedup_and_sort():
    w = rr.plan_windows([2026, 2023, 2026])
    assert [x["test_year"] for x in w] == [2023, 2026]


def test_plan_windows_rejects_bad_train_length():
    with pytest.raises(ValueError):
        rr.plan_windows([2024], train_years=0)


def test_plan_windows_empty():
    assert rr.plan_windows([]) == []


def test_window_gap_ok():
    win = rr.plan_windows([2024])[0]
    gap = rr.window_gap(win, "2020-03-03", "2026-12-04")
    assert gap["ok"] is True
    assert gap["train_effective"] == ("2021-01-01", "2023-12-31")
    assert gap["train_days"] > 365 * 2


def test_window_gap_outside_data():
    win = rr.plan_windows([2030])[0]
    gap = rr.window_gap(win, "2020-03-03", "2026-12-04")
    assert gap["ok"] is False
    assert gap["train_effective"] is None and gap["test_effective"] is None


def test_window_gap_short_train_flag():
    """训练段只有半年 → ok 但 train_short=True（不静默当成 3 年）。"""
    win = rr.plan_windows([2024])[0]
    gap = rr.window_gap(win, "2023-06-01", "2026-12-04")
    assert gap["ok"] is True
    assert gap["train_days"] < 365 * 2
    assert gap["train_short"] is True


def test_overlaps_oos():
    assert rr.overlaps_oos(2023) is False
    assert rr.overlaps_oos(2024) is False
    assert rr.overlaps_oos(2025) is True
    assert rr.overlaps_oos(2026) is True


# ---------------------------------------------------------------- rank IC
def test_rank_ic_positive_when_monotone():
    f = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    r = pd.Series({"a": 0.01, "b": 0.02, "c": 0.03, "d": 0.04})
    assert rr.rank_ic_one(f, r, min_names=3) == pytest.approx(1.0)


def test_rank_ic_negative_when_reversed():
    f = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    r = pd.Series({"a": 0.04, "b": 0.03, "c": 0.02, "d": 0.01})
    assert rr.rank_ic_one(f, r, min_names=3) == pytest.approx(-1.0)


def test_rank_ic_insufficient_is_nan():
    f = pd.Series({"a": 1.0, "b": 2.0})
    r = pd.Series({"a": 0.1, "b": 0.2})
    assert math.isnan(rr.rank_ic_one(f, r, min_names=3))


def test_rank_ic_zero_variance_is_nan():
    f = pd.Series({"a": 1.0, "b": 1.0, "c": 1.0})
    r = pd.Series({"a": 0.1, "b": 0.2, "c": 0.3})
    assert math.isnan(rr.rank_ic_one(f, r, min_names=3))


def test_rank_ic_drops_nan_pairs():
    f = pd.Series({"a": 1.0, "b": np.nan, "c": 3.0, "d": 4.0, "e": 5.0})
    r = pd.Series({"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4, "e": 0.5})
    assert rr.rank_ic_one(f, r, min_names=3) == pytest.approx(1.0)


# ---------------------------------------------------------------- IC 统计
def test_ic_stats_basic():
    s = rr.ic_stats([0.1, 0.2, 0.3])
    assert s["n"] == 3
    assert s["mean"] == pytest.approx(0.2)
    assert s["t"] == pytest.approx(0.2 / 0.1 * math.sqrt(3), rel=1e-3)
    assert s["icir"] == s["t"]
    assert s["positive_ratio"] == 1.0


def test_ic_stats_too_few_samples():
    s = rr.ic_stats([0.1, 0.2])
    assert s["n"] == 2
    assert s["mean"] is None and s["t"] is None and s["icir"] is None


def test_ic_stats_ignores_nan():
    s = rr.ic_stats([0.1, float("nan"), 0.3, 0.2])
    assert s["n"] == 3


# ---------------------------------------------------------------- 筛选 / 权重
def _stats(**kw):
    return {k: {"mean": v[0], "t": v[1], "n": 36} for k, v in kw.items()}


def test_select_factors_thresholds():
    st = _stats(a=(0.05, 2.0), b=(0.01, 3.0), c=(0.04, 0.5), d=(-0.06, -2.5))
    sel = rr.select_factors(st, min_abs_ic=0.02, min_t=1.0, max_n=8, min_n=2)
    ids = [f["id"] for f in sel["factors"]]
    assert ids == ["d", "a"]          # b 的 IC 不够、c 的 t 不够
    assert sel["fallback"] is False
    assert sel["n_passed"] == 2


def test_select_factors_direction_from_sign():
    sel = rr.select_factors(_stats(x=(-0.05, -2.0), y=(0.05, 2.0)), max_n=8, min_n=1)
    dirs = {f["id"]: f["direction"] for f in sel["factors"]}
    assert dirs == {"y": 1, "x": -1}


def test_select_factors_fallback_when_too_few():
    sel = rr.select_factors(_stats(a=(0.001, 0.6), b=(0.002, 1.2), c=(0.003, -0.9)),
                            min_abs_ic=0.02, min_t=1.0, min_n=3)
    assert sel["fallback"] is True
    assert len(sel["factors"]) == 3
    assert [f["id"] for f in sel["factors"]][0] == "b"      # 按 |t| 取前 3


def test_select_factors_caps_max_n():
    st = _stats(**{f"f{i}": (0.05, 2.0 + i / 10) for i in range(10)})
    sel = rr.select_factors(st, max_n=4, min_n=1)
    assert len(sel["factors"]) == 4
    assert sel["factors"][0]["id"] == "f9"


def test_select_factors_empty():
    sel = rr.select_factors({}, min_n=1)
    assert sel["factors"] == []
    assert sel["fallback"] is True


def test_ic_weights_normalized():
    w = rr.ic_weights([{"id": "a", "mean_ic": 0.02}, {"id": "b", "mean_ic": 0.06}])
    assert w == pytest.approx({"a": 0.25, "b": 0.75})


def test_ic_weights_zero_degenerates_to_equal():
    w = rr.ic_weights([{"id": "a", "mean_ic": 0.0}, {"id": "b", "mean_ic": 0.0}])
    assert w == pytest.approx({"a": 0.5, "b": 0.5})


def test_ic_weights_equal_mode_and_unknown():
    assert rr.ic_weights([{"id": "a", "mean_ic": 0.1}, {"id": "b", "mean_ic": 0.2}],
                         mode="equal") == pytest.approx({"a": 0.5, "b": 0.5})
    with pytest.raises(ValueError):
        rr.ic_weights([{"id": "a", "mean_ic": 0.1}], mode="cap")


# ---------------------------------------------------------------- 漂移
def test_jaccard_partial_and_identical():
    assert rr.jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3, rel=1e-3)
    assert rr.jaccard(["a"], ["a"]) == 1.0


def test_jaccard_both_empty_is_none():
    assert rr.jaccard([], []) is None


def test_weight_l1_union():
    assert rr.weight_l1({"a": 0.5, "b": 0.5}, {"a": 0.8, "c": 0.2}) == pytest.approx(1.0)


def test_weight_l1_both_empty_is_none():
    assert rr.weight_l1({}, {}) is None


# ---------------------------------------------------------------- 合成打分
def test_composite_scores_direction_flips():
    idx = pd.MultiIndex.from_product([["a", "b", "c"], [pd.Timestamp("2024-01-02")]],
                                     names=["code", "date"])
    f = pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=idx)
    pos = rr.composite_scores(f, {"f1": 1.0}, {"f1": 1})
    neg = rr.composite_scores(f, {"f1": 1.0}, {"f1": -1})
    assert pos.loc[("c", pd.Timestamp("2024-01-02"))] == pytest.approx(1.0)
    assert neg.loc[("c", pd.Timestamp("2024-01-02"))] == pytest.approx(-1.0)


def test_composite_scores_missing_renormalized():
    """一只票缺 f2 时，分数只按 f1 的可用权重算，不当 0 拉低。"""
    d = pd.Timestamp("2024-01-02")
    idx = pd.MultiIndex.from_product([["a", "b"], [d]], names=["code", "date"])
    f = pd.DataFrame({"f1": [1.0, 2.0], "f2": [1.0, np.nan]}, index=idx)
    s = rr.composite_scores(f, {"f1": 0.5, "f2": 0.5}, {"f1": 1, "f2": 1})
    # b 只有 f1 可用 → 退化为 f1 的百分位 1.0
    assert s.loc[("b", d)] == pytest.approx(1.0)


def test_composite_scores_all_missing_is_nan():
    d = pd.Timestamp("2024-01-02")
    idx = pd.MultiIndex.from_product([["a"], [d]], names=["code", "date"])
    f = pd.DataFrame({"f1": [np.nan]}, index=idx)
    s = rr.composite_scores(f, {"f1": 1.0}, {"f1": 1})
    assert math.isnan(float(s.loc[("a", d)]))


def test_composite_scores_empty_weights():
    idx = pd.MultiIndex.from_product([["a"], [pd.Timestamp("2024-01-02")]],
                                     names=["code", "date"])
    f = pd.DataFrame({"f1": [1.0]}, index=idx)
    assert rr.composite_scores(f, {}, {}).empty


# ---------------------------------------------------------------- 前向收益
def test_forward_return_matrix_values_and_tail_nan():
    idx = [pd.Timestamp(f"2024-01-{i:02d}") for i in range(1, 6)]
    close = pd.DataFrame({"a": [10, 11, 12, 13, 14], "b": [1, 2, 3, 4, 5]},
                         index=idx, dtype=float)
    fwd = rr.forward_return_matrix(close, horizon=2)
    assert fwd.loc[idx[0], "a"] == pytest.approx(12 / 10 - 1)
    assert math.isnan(fwd.loc[idx[3], "a"])
    assert math.isnan(fwd.loc[idx[4], "a"])


def test_forward_return_matrix_bad_horizon():
    with pytest.raises(ValueError):
        rr.forward_return_matrix(pd.DataFrame({"a": [1.0]}), horizon=0)


# ---------------------------------------------------------------- 采样 / 区间
def test_monthly_ic_dates_takes_first_day():
    dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"),
             pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-02")]
    got = rr.monthly_ic_dates(dates)
    assert got == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-02-01")]


def test_segment_return_no_gap_across_years():
    curve = [1.0, 1.1, 1.2]
    assert rr.segment_return(curve, 1, 3) == pytest.approx(1.2 / 1.0 - 1)


def test_segment_return_invalid():
    curve = [1.0, 1.1]
    assert rr.segment_return(curve, 1, 1) is None
    assert rr.segment_return(curve, 0, 3) is None
    assert rr.segment_return([0.0, 1.0], 0, 2) is None


def test_index_helpers_skip_non_trading_days():
    """年末 12-31 不是交易日（周末/假期）时，端点仍要落到相邻交易日，不许 KeyError。"""
    dates = [pd.Timestamp("2022-12-29"), pd.Timestamp("2022-12-30"),
             pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-04")]
    assert rr.index_at_or_after(dates, "2023-01-01") == 2
    assert rr.index_after(dates, "2022-12-31") == 2      # 12-30 之后一位
    assert rr.index_after(dates, "2023-12-31") == 4      # 越界给 len

