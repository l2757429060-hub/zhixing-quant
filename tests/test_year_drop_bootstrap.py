"""tests/test_year_drop_bootstrap.py — q-481 分年份 bootstrap 的纯函数与判据覆盖。

覆盖口径按任务 accept 要求：逐年剔除（2022~2026 各剔一次）能算、
年度重采样 2000 次可复现（同种子逐位一致）、月度块 bootstrap 的 alpha/t 分布键齐全、
随机性只来自种子；另外盯三处容易写错的地方：
① 环形块下标必须落在 [0, n) 且长度恰为 n；
② 单年占比要在「正贡献年份之和」上归一，且剔除该年后剩余序列保持原顺序；
③ 预注册判据三个维度（符号/显著性/幅度）与集中度各自的分流。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import year_drop_bootstrap as yd  # noqa: E402


def _pairs(values: list[float], start_year: int = 2022) -> list[tuple[str, float]]:
    """把一串月度值按 12 个月一年铺成 (label, value)。"""
    out = []
    for i, v in enumerate(values):
        y = start_year + i // 12
        m = i % 12 + 1
        out.append((f"{y}-{m:02d}", float(v)))
    return out


# ---------------------------------------------------------------- 基础口径
def test_month_year_parses_label():
    assert yd.month_year("2024-05") == 2024
    assert yd.month_year("2026-12") == 2026


def test_group_by_year_keeps_month_order():
    pairs = _pairs([0.01] * 12 + [0.02] * 12)
    g = yd.group_by_year(pairs)
    assert sorted(g) == [2022, 2023]
    assert g[2022][0] == 0.01 and g[2023][-1] == 0.02


def test_loo_filter_drops_only_that_year():
    pairs = _pairs([float(i) for i in range(36)])
    keep = yd.loo_filter(pairs, 2023)
    assert len(keep) == 24
    assert all(yd.month_year(k) != 2023 for k, _ in keep)
    assert keep[0][0] == "2022-01" and keep[-1][0] == "2024-12"


def test_annualized_is_twelve_times_mean():
    vals = [0.001, 0.002, 0.003]
    assert yd.annualized(vals) == pytest.approx(0.002 * 12)


def test_t_stat_matches_manual_formula():
    vals = [0.01, 0.02, 0.03, 0.04]
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    assert yd.t_stat(vals) == pytest.approx(m / (sd / math.sqrt(n)))


def test_t_stat_guard_on_short_or_constant():
    assert math.isnan(yd.t_stat([0.01]))
    assert math.isnan(yd.t_stat([0.01, 0.01, 0.01]))


def test_stats_of_empty_returns_none_fields():
    s = yd.stats_of([])
    assert s["n"] == 0 and s["alpha_annual"] is None and s["t_stat"] is None


# ---------------------------------------------------------------- 块采样
def test_circ_block_indices_length_and_range():
    rng = np.random.default_rng(7)
    idx = yd.circ_block_indices(60, 3, rng)
    assert idx.size == 60
    assert idx.min() >= 0 and idx.max() < 60


def test_circ_block_indices_keeps_contiguity_within_block():
    rng = np.random.default_rng(7)
    idx = yd.circ_block_indices(12, 3, rng)
    # 每个块内部必须相邻（模 12 加 1），否则就不是「块」bootstrap
    for j in range(1, 12):
        if j % 3:
            assert idx[j] == (idx[j - 1] + 1) % 12


def test_circ_block_indices_same_seed_is_reproducible():
    a = yd.circ_block_indices(60, 3, np.random.default_rng(20261207))
    b = yd.circ_block_indices(60, 3, np.random.default_rng(20261207))
    assert np.array_equal(a, b)


def test_block_sample_returns_requested_length():
    vals = np.arange(24, dtype=float)
    out = yd.block_sample(vals, 1, np.random.default_rng(3))
    assert out.size == 24
    assert set(np.unique(out)) <= set(vals)


# ---------------------------------------------------------------- 单年占比
def test_max_year_share_normalizes_on_positive_years():
    assert yd.max_year_share({2022: 0.16, 2023: -0.13, 2024: 0.22}) == pytest.approx(0.22 / 0.38)


def test_max_year_share_none_when_no_positive_year():
    assert yd.max_year_share({2022: -0.1, 2023: -0.2}) is None


def test_max_year_share_single_positive_year_is_one():
    # 只有一年正贡献时，占比必然是 100%
    assert yd.max_year_share({2022: -0.1, 2023: 0.1}) == pytest.approx(1.0)


# ---------------------------------------------------------------- 分位与摘要
def test_pct_matches_numpy_percentile():
    arr = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert yd.pct(arr, 50) == pytest.approx(float(np.percentile(arr, 50)))
    assert yd.pct([], 50) is None


def test_weighted_quantile_handles_weights():
    assert yd.weighted_quantile([1.0, 2.0], [0.9, 0.1], 50) == pytest.approx(1.0)
    assert yd.weighted_quantile([], [], 50) is None


def test_summarize_reports_rates_not_p_values():
    alphas = [0.05, 0.08, -0.02, 0.1]
    ts = [1.2, 2.3, -0.5, 2.5]
    s = yd.summarize(alphas, ts, len(alphas), 3)
    assert s["rate_alpha_le_0"] == pytest.approx(0.25)
    assert s["rate_t_ge_196"] == pytest.approx(0.5)
    assert s["alpha_ci95"][0] is not None and s["alpha_ci95"][1] is not None
    assert s["block"] == 3


def test_share_p_value_weighted_and_unweighted():
    shares = [0.2, 0.4, 0.6]
    assert yd.share_p_value(0.5, shares) == pytest.approx(1 / 3)
    assert yd.share_p_value(0.5, shares, [1.0, 1.0, 4.0]) == pytest.approx(4 / 6)
    assert yd.share_p_value(None, shares) is None


# ---------------------------------------------------------------- 年度精确枚举
def test_exact_year_enum_weights_sum_to_one():
    pairs = _pairs([0.01, -0.02, 0.03, 0.0, -0.01] * 12, start_year=2022)
    rows, shares, weights = yd.exact_year_enum(pairs, (2022, 2023, 2024, 2025, 2026))
    # 5 年、每样 5 个 → C(9,4)=126 种多重集，概率权重合计 1
    assert rows["n_combos"] == 126
    assert sum(weights) == pytest.approx(1.0)
    assert len(shares) == len(weights)


def test_exact_year_enum_is_deterministic():
    pairs = _pairs([0.01, -0.02, 0.03, 0.0, -0.01] * 12, start_year=2022)
    a, sa, _ = yd.exact_year_enum(pairs, (2022, 2023, 2024, 2025, 2026))
    b, sb, _ = yd.exact_year_enum(pairs, (2022, 2023, 2024, 2025, 2026))
    assert a == b and sa == sb


# ---------------------------------------------------------------- bootstrap 复现
def test_boot_month_reproducible_with_same_seed():
    pairs = _pairs([0.01, -0.006, 0.012, -0.004] * 6)
    a = yd.boot_month(pairs, n_boot=50, seed=42, block=3)
    b = yd.boot_month(pairs, n_boot=50, seed=42, block=3)
    assert a == b
    c = yd.boot_month(pairs, n_boot=50, seed=43, block=3)
    assert a["alpha_mean"] != c["alpha_mean"]


def test_boot_loo_covers_each_year_and_keeps_point_estimates():
    pairs = _pairs([0.01, -0.006, 0.012, -0.004] * 15)   # 60 个月、5 个自然年
    rows = yd.boot_loo(pairs, (2022, 2023, 2024, 2025, 2026), n_boot=30, seed=5, block=2)
    assert [r["year"] for r in rows] == [2022, 2023, 2024, 2025, 2026]
    for r in rows:
        assert r["n_months"] == len(pairs) - 12
        assert r["alpha_point"] == pytest.approx(
            yd.annualized([v for k, v in pairs if yd.month_year(k) != r["year"]]))


def test_boot_drop_delta_point_and_ci_ordering():
    pairs = _pairs([0.01, -0.006, 0.012, -0.004] * 6)
    r = yd.boot_drop_delta(pairs, 2023, n_boot=30, seed=9, block=2)
    assert r["year"] == 2023
    assert r["delta_ci95"][0] <= r["delta_ci95"][1]
    assert 0.0 <= r["rate_keep_alpha_le_0"] <= 1.0


# ---------------------------------------------------------------- 判据分流
def _loo(year: int, alpha: float, t: float, excess_pp: float = 0.0) -> dict:
    return {"year": year, "alpha_point": alpha, "t_point": t, "year_excess_pp": excess_pp}


def _delta(year: int, p50: float, lo: float, hi: float) -> dict:
    return {"year": year, "delta_p50": p50, "delta_ci95": [lo, hi],
            "rate_keep_alpha_le_0": 0.0}


def _mb(rate: float = 0.4) -> dict:
    return {"rate_t_ge_196": rate}


def test_verdict_sign_flip_wins():
    v = yd.verdict([_loo(2024, -0.01, -0.2), _loo(2023, 0.1, 2.4, -0.1)], _mb(),
                   [_delta(2024, 0.03, 0.01, 0.06)], 0.077, 0.45, 0.9)
    assert v["sign"] == "sign_flip_on_single_drop"
    assert "2024" in v["text"]


def test_verdict_significant_only_by_dropping_loser():
    loo = [_loo(2022, 0.05, 0.9), _loo(2023, 0.13, 2.5, -0.13), _loo(2024, 0.04, 0.8)]
    v = yd.verdict(loo, _mb(), [_delta(2024, 0.037, -0.01, 0.10)], 0.077, 0.45, 0.87)
    assert v["significance"] == "significant_only_by_dropping_loser"
    assert v["sign"] == "sign_holds_all_drops_positive"
    assert v["magnitude"] == "magnitude_unresolvable"


def test_verdict_no_drop_reaches_196():
    loo = [_loo(2022, 0.05, 0.9), _loo(2024, 0.04, 0.8)]
    v = yd.verdict(loo, _mb(), [_delta(2024, 0.02, 0.005, 0.05)], 0.077, 0.45, 0.9)
    assert v["significance"] == "no_drop_reaches_196"


def test_verdict_magnitude_load_bearing_when_ci_lower_above_half():
    loo = [_loo(2024, 0.03, 0.6)]
    v = yd.verdict(loo, _mb(), [_delta(2024, 0.05, 0.045, 0.08)], 0.077, 0.45, 0.9)
    assert v["magnitude"] == "magnitude_load_bearing"


def test_verdict_magnitude_not_load_bearing_when_ci_upper_below_quarter():
    loo = [_loo(2024, 0.06, 1.2)]
    v = yd.verdict(loo, _mb(), [_delta(2024, 0.01, 0.0, 0.015)], 0.077, 0.45, 0.9)
    assert v["magnitude"] == "magnitude_not_load_bearing"


def test_verdict_concentration_branches():
    loo = [_loo(2024, 0.06, 1.2)]
    d = [_delta(2024, 0.01, 0.0, 0.015)]
    v1 = yd.verdict(loo, _mb(), d, 0.077, 0.45, 0.02)
    v2 = yd.verdict(loo, _mb(), d, 0.077, 0.45, 0.9)
    assert v1["concentration"] == "concentrated_beyond_noise"
    assert v2["concentration"] == "share_within_noise"


def test_verdict_without_any_loo_point_is_undetermined():
    v = yd.verdict([], _mb(), [], 0.077, None, None)
    assert v["sign"] == "undetermined"
    assert v["concentration"] == "share_unavailable"
