"""research.factor_delta_common 的口径测试：共同冲击 vs 各自抖。"""

from __future__ import annotations

import numpy as np

from research import factor_delta_common as m


def _cube(common_weight: float, seed: int = 0, t: int = 40, n: int = 30, d: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shock = rng.normal(size=(t, 1))
    return np.stack([shock * common_weight + rng.normal(size=(t, n)) for _ in range(d)], axis=2)


def test_common_shock_shows_in_raw_not_demean():
    """同一日对所有股票一起平移：raw 的 PC1 高，减掉日级均值后应掉下来。"""
    res = m.analyse(_cube(1.5), [f"f{i}" for i in range(8)])
    assert res["raw"]["pc1"] > 0.55
    assert res["demean"]["pc1"] < 0.3
    assert res["n_rows"] == 40 * 30


def test_independent_shocks_stay_low():
    res = m.analyse(_cube(0.0), [f"f{i}" for i in range(8)])
    assert res["raw"]["pc1"] < 0.25
    assert res["demean"]["pc1"] < 0.25


def test_max_abs_pair_ignores_diagonal():
    import math

    corr = [[1.0, 0.2, -0.4], [0.2, 1.0, 0.1], [-0.4, 0.1, 1.0]]
    assert m.max_abs_pair(corr) == 0.4
    assert math.isnan(m.max_abs_pair([[None]]))


def test_day_shift_share_counts_common_drift():
    cube = _cube(2.0)  # 日级位移远大于个股噪声
    shares = m.day_shift_share(cube)
    assert np.all(shares > 0.5)


def test_top30_mask_marks_union_rows():
    t, n = 5, 12
    levels = np.tile(np.arange(n, dtype=float), (t, 1))
    cube = np.zeros((t - 1, n, 1))
    dates = list(range(t))
    codes = [f"c{i}" for i in range(n)]
    mask = m.top30_mask(cube, levels, dates, codes, top_n=3)
    assert mask.shape == (t - 1, n)
    assert mask.sum(axis=1).tolist() == [3, 3, 3, 3]  # 排名不变时并集就是 top3
