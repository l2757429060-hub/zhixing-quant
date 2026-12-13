"""tests/test_yearly_stability.py — q-411 分年份稳定性的纯函数覆盖。

覆盖口径按任务 accept 要求：**不足 3 年窗口**必须给出「凑不出滚动窗」而不是硬算半个窗口；
另外覆盖跨年切分、算术超额、逐日收益（分母 0 不产生 inf）、换基准剔除。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab import yearly_stability as ys  # noqa: E402


def _dates(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, end))


def _nav(rets: list[float]) -> list[float]:
    out = [1.0]
    for r in rets:
        out.append(out[-1] * (1.0 + r))
    return out


# ---------------------------------------------------------------- 年份切分
def test_year_slices_cross_year_boundaries():
    dates = _dates("2023-12-01", "2024-01-31")
    rows = ys.year_slices(dates)
    assert [r["year"] for r in rows] == [2023, 2024]
    assert [(r["lo"], r["hi"]) for r in rows] == [(0, 21), (21, len(dates))]
    assert sum(r["n_days"] for r in rows) == len(dates)


def test_year_slices_empty():
    assert ys.year_slices([]) == []


def test_segment_return_uses_previous_year_close():
    curve = [1.0, 1.1, 1.21, 1.331]          # 每天 +10%
    rows = ys.year_slices(_dates("2023-12-29", "2024-01-02"))  # 2023:1 天，2024: 剩余
    first = rows[0]
    second = rows[1]
    assert ys.segment_return(curve, 0, first["hi"]) == pytest.approx(0.0)   # 首格=基准，无收益
    # 2024 段从 2023 收盘(1.0)算到该段末格 curve[2]=1.21
    assert ys.segment_return(curve, second["lo"], second["hi"]) == pytest.approx(0.21)


def test_segment_return_guards():
    assert ys.segment_return([1.0, 2.0], 0, 0) is None
    assert ys.segment_return([1.0, 2.0], 5, 9) is None
    assert ys.segment_return([0.0, 2.0], 1, 2) is None   # 分母 ≤0 不出数


# ---------------------------------------------------------------- 滚动窗口（accept 硬要求）
def test_rolling_windows_insufficient_span_returns_empty():
    """不足 3 年 → 空表，不造半个窗口（accept 明确要求覆盖）。"""
    dates = _dates("2025-01-01", "2026-12-31")     # 约 1.9 年
    assert ys.rolling_windows(dates, years=3) == []


@pytest.mark.parametrize("n_dates", [0, 1, 250])
def test_rolling_windows_tiny_inputs(n_dates):
    dates = _dates("2026-01-01", "2026-12-31")[:n_dates]
    assert ys.rolling_windows(dates, years=3) == [] or n_dates >= 3


def test_rolling_windows_three_over_five_years():
    dates = _dates("2021-12-01", "2026-12-04")
    wins = ys.rolling_windows(dates, years=3, step_months=12)
    assert len(wins) == 3                      # 2021-12~2024-12 / 2022-12~2025-12 / 2023-12~2026-12
    assert wins[0]["lo"] == 0
    # 末窗结束点是「首个锚点 + 36 个月」落在数据内，不必等于最后一天
    assert wins[-1]["hi"] <= len(dates)
    assert dates[wins[-1]["hi"] - 1].year == 2026
    for w in wins:
        assert w["hi"] - w["lo"] >= 2
        assert w["label"].count("~") == 1


def test_rolling_windows_rejects_bad_params():
    with pytest.raises(ValueError):
        ys.rolling_windows(_dates("2021-01-01", "2026-01-01"), years=0)
    with pytest.raises(ValueError):
        ys.rolling_windows(_dates("2021-01-01", "2026-01-01"), years=3, step_months=0)


# ---------------------------------------------------------------- 逐日收益 / 换基准
def test_daily_returns_no_inf_on_zero_base():
    r = ys.daily_returns([0.0, 1.0, 0.5, 1.0])
    assert np.all(np.isfinite(r))
    assert r[0] == 0.0            # 分母 0 → 记 0，不产生 inf
    assert r[1] == pytest.approx(-0.5)
    assert ys.daily_returns([1.0]).size == 0


def test_hybrid_curve_full_year_equals_bench():
    dates = _dates("2024-01-01", "2024-12-31")
    bench = _nav([0.01] * (len(dates) - 1))
    port = _nav([-0.02] * (len(dates) - 1))
    hy = ys.hybrid_curve(port, bench, dates, 2024)
    assert len(hy) == len(bench)
    assert all(abs(a - b) < 1e-12 for a, b in zip(hy, bench))


def test_hybrid_curve_missing_year_equals_port():
    dates = _dates("2024-01-01", "2024-12-31")
    bench = _nav([0.01] * (len(dates) - 1))
    port = _nav([-0.02] * (len(dates) - 1))
    hy = ys.hybrid_curve(port, bench, dates, 2019)
    assert all(abs(a - b) < 1e-12 for a, b in zip(hy, port))


def test_hybrid_curve_len_mismatch_uses_common_prefix():
    dates = _dates("2024-01-01", "2024-12-31")
    port = _nav([0.0] * (len(dates) - 2))
    hy = ys.hybrid_curve(port, port[: len(port) - 1], dates, 2024)
    assert len(hy) == len(port) - 1


# ---------------------------------------------------------------- 窗口超额
def test_window_alpha_needs_two_points():
    dates = _dates("2024-01-01", "2024-12-31")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    assert ys.window_alpha(port, bench, dates, 0, 1)["n_months"] == 0
    s = ys.window_alpha(port, bench, dates, 0, len(dates))
    assert s["n_months"] >= 10
    assert (s["alpha_annual"] or 0) > 0


# ---------------------------------------------------------------- 归属 / 结论
@pytest.mark.parametrize("first,last,expect", [
    ("2023-01-01", "2023-12-31", "样本内"),
    ("2026-01-01", "2026-12-31", "样本外"),
    ("2025-01-01", "2025-12-31", "跨段"),
])
def test_segment_tag(first, last, expect):
    oos = "2025-07-01"
    assert ys._segment_tag(pd.Timestamp(first), pd.Timestamp(last), oos) == expect
    assert ys._segment_tag(pd.Timestamp(first), pd.Timestamp(last), None) == "未知"


def test_yearly_rows_columns_and_cost_drag():
    dates = _dates("2023-01-02", "2024-12-31")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    turns = [0.0] * len(dates)
    rows = ys.yearly_rows(port, bench, dates, turns, 16.0, oos_start="2025-07-01")
    assert [r["year"] for r in rows] == [2023, 2024]
    assert all(r["excess_pp"] is not None for r in rows)
    assert all(r["cost_drag_pp"] == 0.0 for r in rows)


def test_verdict_insufficient_years():
    full = {"alpha_annual": 0.07, "t_stat": 1.0}
    assert ys.verdict(full, [], [], years_available=2)["code"] == "insufficient"


def test_verdict_carried_by_one_year():
    full = {"alpha_annual": 0.0769, "t_stat": 1.71}
    swap = [{"year": 2024, "alpha_after": 0.0322}, {"year": 2022, "alpha_after": 0.0401}]
    roll = [{"label": "x", "alpha_annual": 0.05, "t_stat": 0.9}]
    v = ys.verdict(full, swap, roll, years_available=5)
    assert v["code"] == "carried_by_one_year"
    assert "2024" in v["text"]


def test_verdict_diffuse_when_ablation_holds():
    full = {"alpha_annual": 0.0769, "t_stat": 1.71}
    swap = [{"year": 2024, "alpha_after": 0.0700}]
    v = ys.verdict(full, swap, [{"label": "x", "alpha_annual": 0.05, "t_stat": 0.9}],
                   years_available=5)
    assert v["code"] == "diffuse_not_significant"


def test_verdict_significant_when_t_passes():
    full = {"alpha_annual": 0.0769, "t_stat": 2.5}
    swap = [{"year": 2024, "alpha_after": 0.0700}]
    v = ys.verdict(full, swap, [{"label": "x", "alpha_annual": 0.05, "t_stat": 2.1}],
                   years_available=5)
    assert v["code"] == "significant"


def test_landed_constants_present():
    """守门常量必须与 q-402 落盘一致，改口径时先改这里再改报告。"""
    assert ys.LANDED["turnover"] == pytest.approx(113.7548, abs=1e-4)
    assert ys.LANDED["alpha_16"] == pytest.approx(0.076921, abs=1e-6)
