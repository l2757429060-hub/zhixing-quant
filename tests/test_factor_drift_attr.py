"""research/factor_drift_attr.py 的单测：合成分变体、入选变化归因、组合口径。

不读真实行情、不联网：用合成的小矩阵驱动 weighted_composite / attribute_membership /
long_panel / evaluate / render。真实面板的基线对账（33.4192）在报告与脚本运行时完成。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import factor_drift_attr as fda


def _mats(n_codes: int = 40, days: int = 5, patterns: dict[str, float] | None = None) -> dict[str, pd.DataFrame]:
    """构造 date×code 的因子矩阵；patterns 给「某因子在某只票上」的特异值。"""
    dates = pd.bdate_range("2025-07-01", periods=days)
    codes = [f"{i:06d}" for i in range(n_codes)]
    mats: dict[str, pd.DataFrame] = {}
    for name, shape in (("f0", 0.5), ("f1", 0.5), ("f2", 0.5)):
        mats[name] = pd.DataFrame(shape, index=dates, columns=codes)
    for key, value in (patterns or {}).items():
        name, idx, day = key.split("/")
        mats[name].iloc[int(day), int(idx)] = value
    return mats


def test_weighted_composite_is_mean_when_all_weights_equal():
    mats = _mats()
    comp = fda.weighted_composite(mats)
    assert np.allclose(comp, 0.5)


def test_weighted_composite_ignores_nan_and_normalises_weights():
    mats = _mats()
    mats["f1"].iloc[0, 0] = np.nan
    comp = fda.weighted_composite(mats)
    assert comp[0, 0] == pytest.approx(0.5)


def test_drop_weight_removes_factor_from_average():
    mats = _mats(patterns={"f0/39/0": 1.0, "f0/39/1": 0.5})
    full = fda.weighted_composite(mats)
    without = fda.composite_without(mats, "f0")
    assert full[0, 39] > without[0, 39]
    assert without[0, 39] == pytest.approx(0.5)


def test_rebalance_positions_is_first_day_plus_month_changes():
    dates = [pd.Timestamp(d) for d in ("2025-07-01", "2025-07-30", "2025-07-31", "2025-08-01", "2025-09-01")]
    assert fda.rebalance_positions(dates) == [0, 3, 4]


def test_attribute_blames_the_factor_that_alone_kept_the_stock_in():
    # 第 39 只票只靠 f0 的 1.0 分挤进 top5（其余因子都是 0.5，与别人并列、按稳定排序排最后）；
    # 次日 f0 掉回 0.5 → 该票退出，归因只能落在 f0，且是「独占」。
    mats = _mats(patterns={"f0/39/0": 1.0, "f0/39/1": 0.5})
    comp = fda.weighted_composite(mats)
    alt = {name: fda.composite_without(mats, name) for name in mats}
    attr = fda.attribute_membership(comp, alt, list(mats), [0, 1], top_n=5)
    assert attr["total_events"] >= 1
    assert attr["events"]["f0"]["exit"] >= 1
    assert attr["events"]["f0"]["unique"] >= 1
    assert attr["events"]["f1"]["total"] == 0
    assert abs(attr["attributed"] + attr["joint"] - attr["total_events"]) < 1e-9


def test_long_panel_shapes_and_evaluate_matches_turns():
    n_codes, days = 60, 90
    dates = list(pd.bdate_range("2025-07-01", periods=days))
    codes = [f"{i:06d}" for i in range(n_codes)]
    rng = np.random.default_rng(0)
    comp = rng.uniform(0, 1, size=(days, n_codes))
    prices = pd.DataFrame(10.0 * np.cumprod(1.0 + rng.normal(0, 0.01, size=(days, n_codes)), axis=0),
                          index=dates, columns=codes)
    panel = fda.long_panel(comp, dates, codes, prices)
    assert {"date", "code", "factor", "close"} <= set(panel.columns)
    assert len(panel) == days * n_codes

    from scripts import combo_cohort as cc

    turns: list[float] = []
    curve = cc.buyhold_nav(panel, top_n=30, unit_cost=fda.UNIT_COST, mode="buyhold", turns_out=turns)
    bench = cc.buyhold_nav(panel, top_n=n_codes, unit_cost=fda.UNIT_COST, mode="buyhold")
    row = fda.evaluate(comp, dates, codes, prices, bench)
    assert row["turnover_sum"] == pytest.approx(round(float(sum(turns)), 4))
    assert row["n_months"] and row["n_months"] >= 1
    assert len(bench) == len(curve) == days


def test_share_formatter_never_prints_plus_sign():
    assert fda._share(0.094) == "9.40%"
    assert fda._pct(0.094) == "+9.40%"
