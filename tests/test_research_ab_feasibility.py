"""scripts/research_ab_feasibility.py 单测：两条准备路径等价性、外推算术、避免除零。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from research_ab_feasibility import arm_minutes, prep_mask, prep_slice, project  # noqa: E402


def _frame(n=80):
    dates = pd.date_range("2026-01-01", periods=n, freq="B")
    return pd.DataFrame({"date": dates, "close": np.arange(n, dtype=float)})


def test_mask_and_slice_same_rows_and_head():
    """候选路径必须给出和现有路径一样的行数、一样的最新一行。"""
    df = _frame()
    dates = np.asarray(df["date"].values)
    today = df["date"].iloc[50]
    a = prep_mask(df, today)
    b = prep_slice(df, dates, today)
    assert len(a) == len(b) == 51
    assert a.iloc[0]["close"] == b.iloc[0]["close"] == 50.0
    assert a.iloc[-1]["close"] == b.iloc[-1]["close"] == 0.0


def test_mask_filters_future_rows():
    df = _frame()
    dates = np.asarray(df["date"].values)
    today = df["date"].iloc[10]
    assert len(prep_mask(df, today)) == 11
    assert (prep_slice(df, dates, today)["date"] <= today).all()


def test_slice_before_first_day_is_empty():
    df = _frame()
    dates = np.asarray(df["date"].values)
    assert len(prep_slice(df, dates, pd.Timestamp("2025-01-01"))) == 0


def test_project_scales_with_stocks_and_days():
    assert project(10.0, 300, 1000) == pytest.approx(0.05)   # 10us×30 万次
    assert project(10.0, 600, 1000) == pytest.approx(0.1)
    assert project(0.0, 300, 1000) == 0.0


def test_arm_minutes_counts_strategies():
    assert arm_minutes(100.0, 100, 100, 2) == pytest.approx(project(100.0, 100, 100) * 2)
