"""月末信号平均化的纯逻辑：调仓日判定、滚动均值、只改调仓日、基线对账。

这批数字的结论是「平滑把信号抹薄」，所以先锁死三件事：
调仓日与 nav 完全同一套判定、滚动均值的最小观测门槛、非调仓日绝不被改。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "strategy_lab" / "hl_weight"), str(ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

import month_end_smooth as mes  # noqa: E402


def _dates() -> list[pd.Timestamp]:
    return list(pd.to_datetime([
        "2026-01-28", "2026-01-29", "2026-01-30",
        "2026-02-02", "2026-02-03", "2026-02-27",
        "2026-03-02", "2026-03-31", "2026-04-01",
    ]))


def test_rebalance_positions_first_day_and_month_changes():
    dates = _dates()
    pos = mes.rebalance_positions(dates)
    assert pos[0] == 0
    assert [dates[i].date().isoformat() for i in pos] == [
        "2026-01-28", "2026-02-02", "2026-03-02", "2026-04-01"]


def test_rebalance_positions_respects_period_step():
    dates = _dates()
    pos = mes.rebalance_positions(dates, period=3)
    assert [dates[i].date().isoformat() for i in pos] == ["2026-01-28", "2026-04-01"]


def test_smoothed_scores_window_one_is_identity():
    dates = _dates()
    scores = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]}, index=dates)
    pd.testing.assert_frame_equal(mes.smoothed_scores(scores, 1), scores)


def test_smoothed_scores_needs_ceil_half_window_observations():
    dates = _dates()
    scores = pd.DataFrame({"A": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0, 9.0]}, index=dates)
    out = mes.smoothed_scores(scores, 5)             # min_periods = 3
    assert np.isnan(out["A"].iloc[2])                # 只有 2 个有效观测（1,3）→ 不出分
    assert abs(out["A"].iloc[3] - 8.0 / 3.0) < 1e-12    # 3 个有效观测（1,3,4）→ 均值 8/3


def test_smoothed_scores_keeps_all_nan_stock_nan():
    dates = _dates()
    scores = pd.DataFrame({"A": [1.0] * len(dates), "B": [np.nan] * len(dates)}, index=dates)
    out = mes.smoothed_scores(scores, 5)
    assert out["B"].isna().all()


def _panel(scores: pd.DataFrame) -> pd.DataFrame:
    rows = [{"code": c, "date": d, "close": 10.0, "factor": v}
            for d in scores.index for c in scores.columns for v in [scores.at[d, c]]]
    return pd.DataFrame(rows)


def test_apply_smoothing_only_touches_rebalance_dates():
    dates = _dates()
    scores = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                           "B": [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]}, index=dates)
    panel = _panel(scores)
    out = mes.apply_smoothing(panel, scores, 3)
    reb = {dates[i] for i in mes.rebalance_positions(dates)}
    merged = out.merge(panel, on=["code", "date"], suffixes=("", "_raw"))
    non_reb = merged[~merged["date"].isin(reb)]
    # 非调仓日必须逐位等于原始合成分
    assert np.allclose(non_reb["factor"], non_reb["factor_raw"])
    # 调仓日（除首日）应等于窗口内均值
    smoothed = mes.smoothed_scores(scores, 3)
    checked = 0
    for d in reb:
        if d == dates[0]:
            continue
        for c in scores.columns:
            val = merged[(merged["date"] == d) & (merged["code"] == c)]["factor"].iloc[0]
            assert abs(val - smoothed.at[d, c]) < 1e-12
            checked += 1
    assert checked > 0


def test_check_baseline_accepts_landed_numbers():
    stat = {"nav_turnover_sum": 33.4192,
            "grid": {"16.0": {"alpha_annual": 0.032696, "t_stat": 0.309},
                     "27.2": {"alpha_annual": 0.008254, "t_stat": 0.078}}}
    probe = mes.check_baseline(stat)
    assert probe["passed"] is True


def test_check_baseline_rejects_turnover_drift():
    stat = {"nav_turnover_sum": 33.5000,
            "grid": {"16.0": {"alpha_annual": 0.032696, "t_stat": 0.309},
                     "27.2": {"alpha_annual": 0.008254, "t_stat": 0.078}}}
    probe = mes.check_baseline(stat)
    assert probe["passed"] is False
    assert probe["checks"]["turnover"] is False
