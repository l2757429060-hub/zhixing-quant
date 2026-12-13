"""research/bootstrap_diff 的单测（纯序列，不加载行情）。

钉死的是「配对」这一件事的性质，而不是具体数字：
1. 两条完全相同的序列，差值在每个重采样下都必须是 0；
2. 全零差、常数正差必须塌到确定值（区间无宽度），P(差>0) 分别为 0 / 1；
3. 同一种子可复现，换种子区间必须变；
4. 块长超过序列长度按 n 截断，且此时重采样退化成轮转、区间塌到点估计；
5. 两条序列长度/月份不一致必须抛错，不许静默截断（配对失去意义）；
6. 配对的关键性质：两条序列共享同一段波动、只差一个常数时，差值不随重采样变化——
   如果两次独立抽下标，这个性质就会破掉。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import bootstrap_diff as bd  # noqa: E402


def _series(n: int = 17, seed: int = 3) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(x) for x in rng.normal(0.003, 0.03, n)]


def test_identical_series_self_diff_is_exactly_zero():
    vals = _series()
    r = bd.paired_block_bootstrap(vals, vals, n_boot=300, block=3, seed=11)
    assert r["diff_annual"] == 0.0
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0
    assert r["p_diff_positive"] == 0.0
    assert r["quarterly_annual"] == r["monthly_annual"]


def test_all_zero_diff_collapses_to_zero():
    r = bd.paired_block_bootstrap([0.0] * 17, [0.0] * 17, n_boot=200, block=3, seed=7)
    assert r["diff_annual"] == 0.0
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0
    assert r["p_diff_positive"] == 0.0
    assert r["n_obs"] == 17 and r["block"] == 3


def test_pairing_cancels_shared_volatility():
    """q = 共同波动 + 常数、m = 共同波动：无论怎么重采样，差值恒等于常数。"""
    common = _series(seed=21)
    q = [x + 0.01 for x in common]
    m = list(common)
    r = bd.paired_block_bootstrap(q, m, n_boot=300, block=1, seed=5)
    assert r["diff_annual"] == pytest.approx(0.12, abs=1e-12)
    assert r["ci_low"] == pytest.approx(0.12, abs=1e-12)
    assert r["ci_high"] == pytest.approx(0.12, abs=1e-12)
    assert r["p_diff_positive"] == 1.0


def test_same_seed_is_reproducible_and_seed_changes_interval():
    q = _series(seed=8)
    m = _series(seed=9)
    a = bd.paired_block_bootstrap(q, m, n_boot=300, block=3, seed=123)
    b = bd.paired_block_bootstrap(q, m, n_boot=300, block=3, seed=123)
    assert a == b
    c = bd.paired_block_bootstrap(q, m, n_boot=300, block=3, seed=321)
    assert (a["ci_low"], a["ci_high"]) != (c["ci_low"], c["ci_high"])


def test_block_longer_than_series_is_clamped_and_degenerate():
    q = _series(n=6)
    m = _series(n=6, seed=4)
    r = bd.paired_block_bootstrap(q, m, n_boot=100, block=99, seed=5)
    assert r["block"] == 6
    point = float((np.mean(q) - np.mean(m)) * 12.0)
    assert r["ci_low"] == pytest.approx(point, abs=1e-12)
    assert r["ci_high"] == pytest.approx(point, abs=1e-12)


def test_block_equal_to_n_is_rotation_of_full_series():
    q = _series(n=9)
    m = _series(n=9, seed=6)
    r = bd.paired_block_bootstrap(q, m, n_boot=50, block=9, seed=5)
    assert r["ci_low"] == pytest.approx(r["diff_annual"], abs=1e-12)
    assert r["ci_high"] == pytest.approx(r["diff_annual"], abs=1e-12)


def test_interval_ordering_and_probability_bounds():
    q = _series(seed=12)
    m = _series(seed=13)
    r = bd.paired_block_bootstrap(q, m, n_boot=500, block=3, seed=11)
    assert r["ci_low"] <= r["median_annual"] <= r["ci_high"]
    assert 0.0 <= r["p_diff_positive"] <= 1.0
    assert r["boot_std_annual"] > 0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        bd.paired_block_bootstrap([0.01] * 10, [0.01] * 9, n_boot=10, block=3, seed=1)


def test_empty_or_nan_series_raises():
    with pytest.raises(ValueError):
        bd.paired_block_bootstrap([], [], n_boot=100, block=3, seed=1)
    with pytest.raises(ValueError):
        bd.paired_block_bootstrap([0.01, float("nan")], [0.01, 0.02], n_boot=100, block=3, seed=1)
    with pytest.raises(ValueError):
        bd.paired_block_bootstrap([0.01], [0.02], n_boot=0, block=3, seed=1)


def test_align_excess_rejects_month_mismatch():
    q = [("2025-07", 0.01), ("2025-08", 0.02)]
    m = [("2025-08", 0.01), ("2025-09", 0.02)]
    with pytest.raises(ValueError):
        bd.align_excess(q, m)
    months, qv, mv = bd.align_excess(q, [("2025-07", -0.01), ("2025-08", -0.02)])
    assert months == ["2025-07", "2025-08"]
    assert qv == [0.01, 0.02] and mv == [-0.01, -0.02]


def test_cost_tiers_use_bilateral_unit_and_keep_legacy():
    """q-239：现状档是双边 13.615bp/单位 Σ|Δw|（=27.2bp/轮买卖），27.2 只作旧乘子对照。"""
    assert bd.BASELINE_BP == 16.0
    assert bd.CURRENT_BP == 13.615
    assert bd.LEGACY_BP == 27.2
    assert set(bd.COSTS_BP) == {0.0, 16.0, 13.615, 27.2}


def test_paired_stats_matches_naive_definition():
    q = [0.01, 0.03, -0.01]
    m = [0.00, 0.01, -0.02]
    s = bd.paired_stats(q, m)
    diffs = np.array(q) - np.array(m)
    assert s["n_obs"] == 3
    assert s["mean_monthly_diff"] == pytest.approx(diffs.mean(), abs=1e-12)
    assert s["diff_annual"] == pytest.approx(diffs.mean() * 12.0, abs=1e-12)
    assert 0.0 <= s["hit_rate"] <= 1.0
    with pytest.raises(ValueError):
        bd.paired_stats([0.01], [0.01, 0.02])
