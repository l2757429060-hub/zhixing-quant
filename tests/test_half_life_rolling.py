"""research/half_life_rolling.py 的单测：滚窗切分、分位、未定窗与两种极端排名行为。

不读真实面板（那是 main 的事），只用合成 frame 守住四件事：
  1 窗口只取完整窗，起点 0/20/40…；
  2 ``summarize`` 的分位数与「≤5 日占比」算对，``None`` 显式计数；
  3 排名完全不变 → 半衰期未定（不是 0，也不是丢掉）；
  4 截面太小 → 每个 h 都记 missing，窗内可用 h 不足 2 个也记未定。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import half_life_rolling as hr  # noqa: E402


def _frame(n_dates: int, n_codes: int, rows: np.ndarray) -> pd.DataFrame:
    dates = pd.bdate_range("2025-07-01", periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    return pd.DataFrame(rows, index=dates, columns=codes)


def test_window_starts_only_full_windows():
    assert hr.window_starts(140, 60, 20) == [0, 20, 40, 60, 80]
    assert hr.window_starts(120, 60, 20) == [0, 20, 40, 60]
    assert hr.window_starts(59, 60, 20) == []
    with pytest.raises(ValueError):
        hr.window_starts(100, 0, 20)


def test_summarize_quantiles_and_short_share():
    out = hr.summarize([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, None], level=3.0)
    assert out["n"] == 6 and out["n_unresolved"] == 1
    assert out["min"] == 1.0 and out["max"] == 6.0
    assert out["q"]["50"] == 3.5
    assert out["q"]["5"] == 1.25
    assert out["q"]["95"] == 5.75
    assert out["share_le_level"] == pytest.approx(0.5)


def test_unchanged_ranking_is_unresolved_not_zero():
    rows = np.tile(np.arange(40, dtype=float), (80, 1))
    frame = _frame(80, 40, rows)
    result = hr.evaluate(frame)
    assert result["n_windows"] == 2          # 80 日 → 起点 0、20
    assert all(w["unresolved"] for w in result["windows"])
    assert result["summary"]["n"] == 0
    assert result["summary"]["n_unresolved"] == 2
    assert result["full_window"]["half_life_days"] is None


def test_random_ranking_half_life_is_one_day():
    rng = np.random.default_rng(7)
    frame = _frame(80, 40, rng.random((80, 40)))
    result = hr.evaluate(frame)
    hs = [w["half_life_days"] for w in result["windows"]]
    assert all(h == 1.0 for h in hs), hs
    assert result["summary"]["share_le_level"] == 1.0


def test_tiny_cross_section_marks_every_horizon_missing():
    rng = np.random.default_rng(11)
    frame = _frame(80, 5, rng.random((80, 5)))   # < ov.MIN_CROSS_SECTION(20)
    row = hr.window_half_life(frame, 0)
    assert row["unresolved"] is True
    assert len(row["missing_h"]) == hr.UPTO
    assert all(v == 0 for v in row["pairs"].values())



# ---- q-416 分段稳健性：年度切段、段间极差 ------------------------------------

def _frame_from(start: str, n_dates: int, n_codes: int, rows: np.ndarray) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    return pd.DataFrame(rows, index=dates, columns=codes)


def test_year_bounds_split_by_calendar_year():
    frame = _frame_from("2025-11-03", 120, 30, np.random.default_rng(3).random((120, 30)))
    bounds = hr.year_bounds(frame.index)
    assert [b["label"] for b in bounds] == ["2025", "2026"]
    assert bounds[0]["start"] == 0
    assert bounds[0]["end"] == bounds[1]["start"]
    assert bounds[1]["end"] == len(frame)
    # 两段拼起来不重叠、不遗漏
    assert bounds[0]["end"] - bounds[0]["start"] + bounds[1]["end"] - bounds[1]["start"] == len(frame)


def test_range_of_median_min_max_and_unresolved():
    out = hr.range_of([3.5, 3.6, None, 3.9, 3.2])
    assert out["n"] == 4 and out["n_unresolved"] == 1
    assert out["median"] == pytest.approx(3.55)
    assert out["min"] == 3.2 and out["max"] == 3.9
    assert out["range"] == pytest.approx(0.7)
    empty = hr.range_of([None, None])
    assert empty["n"] == 0 and empty["median"] is None and empty["range"] is None


def test_evaluate_segments_counts_and_rolling_windows():
    rng = np.random.default_rng(5)
    frame = _frame_from("2025-01-02", 300, 40, rng.random((300, 40)))
    result = hr.evaluate_segments(frame, seg_window=250, seg_step=20)
    assert len(result["years"]) == 2                 # 300 交易日跨 2025/2026 两年
    assert len(result["rolling"]) == 3               # 起点 0/20/40（300-250+1=51）
    for row in result["rolling"]:
        assert row["n_dates"] == 250
    assert result["range_years"]["n"] == 2
    assert result["range_rolling"]["range"] == pytest.approx(0.0)  # 随机排名恒为 1.0 日
    assert result["full_window"]["half_life_days"] == 1.0


def test_segment_constant_ranking_is_unresolved_not_zero():
    rows = np.tile(np.arange(40, dtype=float), (80, 1))
    frame = _frame_from("2025-06-02", 80, 40, rows)
    row = hr.segment_row(frame, 0, 80, label="all")
    assert row["unresolved"] is True
    assert row["half_life_days"] is None
    assert row["n_dates"] == 80

