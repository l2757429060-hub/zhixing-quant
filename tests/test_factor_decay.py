"""factor_decay 的纯函数测试（不读真实行情，全部合成数据）。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from scripts import factor_decay as fd


def test_month_end_dates_takes_last_trading_day_of_each_month():
    dates = ["2023-01-05", "2023-01-31", "2023-02-27", "2023-02-28", "2023-03-31"]
    got = [str(d.date()) for d in fd.month_end_dates(dates)]
    assert got == ["2023-01-31", "2023-02-28", "2023-03-31"]


def test_month_end_dates_empty():
    assert fd.month_end_dates([]) == []


def test_spearman_rank_ic_perfect_orders():
    idx = [f"S{i:03d}" for i in range(30)]
    f = pd.Series(range(30), index=idx, dtype=float)
    ic, n = fd.spearman_rank_ic(f, f * 2 + 5)
    assert n == 30 and ic == pytest.approx(1.0)
    ic, n = fd.spearman_rank_ic(f, -f)
    assert ic == pytest.approx(-1.0)


def test_spearman_rank_ic_needs_min_cross_section():
    idx = [f"S{i}" for i in range(5)]
    f = pd.Series(range(5), index=idx, dtype=float)
    ic, n = fd.spearman_rank_ic(f, -f)
    assert n == 5 and math.isnan(ic)


def test_spearman_rank_ic_drops_nan_rows():
    idx = [f"S{i:03d}" for i in range(25)]
    f = pd.Series(range(25), index=idx, dtype=float)
    r = pd.Series(range(25), index=idx, dtype=float)
    r.iloc[:6] = float("nan")          # 有效只剩 19 只，低于阈值 20
    ic, n = fd.spearman_rank_ic(f, r)
    assert n == 19 and math.isnan(ic)


def test_rolling_t_shape_and_short_window():
    assert fd.rolling_t([0.1, 0.2]) == [None, None]
    out = fd.rolling_t([0.1] * 5)
    assert len(out) == 5 and out[-1] is None        # 标准差为 0 → 不给 t


def test_rolling_t_positive_for_stable_positive_ic():
    vals = [0.05, 0.06, 0.04, 0.05, 0.07, 0.05]
    out = fd.rolling_t(vals)
    assert out[-1] is not None and out[-1] > 2


def test_flag_reason_thresholds():
    assert fd.flag_reason(-0.001) == "近6月 IC≤0"
    assert fd.flag_reason(0.0) == "近6月 IC≤0"
    assert fd.flag_reason(0.01) == ""
    assert fd.flag_reason(None) == "样本不足"


def test_mean_or_none_ignores_none_and_nan():
    assert fd.mean_or_none([0.2, None, float("nan"), 0.4]) == pytest.approx(0.3)
    assert fd.mean_or_none([None, None]) is None


def test_load_passed_factors_only_returns_passed(tmp_path: Path):
    payload = {"results": [
        {"id": "a", "name": "f_pass", "expression": "close", "verdict": {"passed": True}},
        {"id": "b", "name": "f_fail", "expression": "close", "verdict": {"passed": False, "cause": "decay"}},
    ]}
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    got = fd.load_passed_factors(path)
    assert [g["name"] for g in got] == ["f_pass"]


def test_render_markdown_marks_flagged_and_carries_caveat():
    payload = {
        "meta": {"run_at": "2026-12-06T18:20:00+08:00", "data_dir": "data",
                 "data_overall_range": ["2022-06-01", "2026-12-04"], "universe_codes": 300,
                 "decay_start": "2023-01-01", "n_factors": 2,
                 "month_ends": ["2023-01-31", "2023-02-28"]},
        "results": [
            {"name": "f_good", "id": "a", "expression": "close", "n_months": 2,
             "months": [{"month": "2023-01", "date": "2023-01-31", "n": 200, "ic": 0.05, "t12": None},
                        {"month": "2023-02", "date": "2023-02-28", "n": 200, "ic": 0.03, "t12": 1.5}],
             "year_mean": {"2023": 0.04}, "mean_all": 0.04, "mean_last6": 0.03,
             "t_last": 1.5, "flag": ""},
            {"name": "f_dead", "id": "b", "expression": "close", "n_months": 2,
             "months": [{"month": "2023-01", "date": "2023-01-31", "n": 200, "ic": -0.01, "t12": None},
                        {"month": "2023-02", "date": "2023-02-28", "n": 200, "ic": -0.02, "t12": -0.5}],
             "year_mean": {"2023": -0.015}, "mean_all": -0.015, "mean_last6": -0.02,
             "t_last": -0.5, "flag": "近6月 IC≤0"},
        ],
    }
    md = fd.render_markdown(payload)
    assert "逐月 rank IC 衰减表" in md
    assert "f_dead" in md and "近6月 IC≤0" in md
    assert "这不是收益" in md
    assert "| 2023-02 | 200 | +0.030 |" in md

def test_drop_incomplete_months_skips_partial_month():
    dates = [f"2026-11-{d:02d}" for d in range(2, 31, 2)]   # 11 月 15 个交易日 → 完整月
    dates += [f"2026-12-{d:02d}" for d in (1, 2, 3, 4)]
    ends = fd.month_end_dates(dates)
    kept = fd.drop_incomplete_months(ends, dates)
    assert [str(d.date()) for d in kept] == ["2026-11-30"]


def test_drop_incomplete_months_counts_days_not_stock_rows():
    dates = ["2026-11-02", "2026-11-30"] * 300          # 同一批交易日重复 300 只股票
    ends = fd.month_end_dates(dates)
    kept = fd.drop_incomplete_months(ends, dates)
    assert kept == []                                    # 只有 2 个交易日 → 不算完整月
