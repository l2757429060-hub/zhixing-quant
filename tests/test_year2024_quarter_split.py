"""tests/test_year2024_quarter_split.py — q-594 年→季度切分的纯函数覆盖。

覆盖 accept 要求：季度切分（含窗首/窗末不完整季度必须被标出来）、算术超额、换基准/剔月份两种
剔除、集中度口径（最好季度占该年正季度之和）与事先写死的判据。全部离线纯函数，不读行情数据。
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

from research import year2024_quarter_split as yq  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402


def _dates(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, end))


def _nav(rets: list[float]) -> list[float]:
    out = [1.0]
    for r in rets:
        out.append(out[-1] * (1.0 + r))
    return out


# ---------------------------------------------------------------- 季度键与边界
@pytest.mark.parametrize("ts,expect", [
    ("2024-01-02", "2024Q1"), ("2024-03-29", "2024Q1"),
    ("2024-04-01", "2024Q2"), ("2024-07-01", "2024Q3"),
    ("2024-12-31", "2024Q4"), ("2023-11-30", "2023Q4"),
])
def test_quarter_key(ts, expect):
    assert yq.quarter_key(pd.Timestamp(ts)) == expect


def test_quarter_bounds():
    assert yq.quarter_bounds(2024, 1) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-31"))
    assert yq.quarter_bounds(2024, 4) == (pd.Timestamp("2024-10-01"), pd.Timestamp("2024-12-31"))
    with pytest.raises(ValueError):
        yq.quarter_bounds(2024, 5)


# ---------------------------------------------------------------- 季度切分
def test_quarter_slices_four_full_quarters():
    dates = _dates("2024-01-01", "2024-12-31")
    rows = yq.quarter_slices(dates)
    assert [r["key"] for r in rows] == ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
    assert [r["quarter"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["lo"] == 0 and rows[-1]["hi"] == len(dates)
    assert sum(r["n_days"] for r in rows) == len(dates)
    assert all(r["note"] == "" for r in rows)


def test_quarter_slices_marks_window_truncation():
    """窗口 2021-12-01~2026-12-04：Q4 2021 窗首截断、Q4 2026 窗末截断，中间不打标。"""
    dates = _dates("2021-12-01", "2026-12-04")
    rows = yq.quarter_slices(dates, window=("2021-12-01", "2026-12-04"))
    keys = [r["key"] for r in rows]
    assert keys[0] == "2021Q4" and rows[0]["note"] == "窗首截断"
    assert keys[-1] == "2026Q4" and rows[-1]["note"] == "窗末截断"
    notes = {r["key"]: r["note"] for r in rows}
    assert notes["2024Q1"] == "" and notes["2024Q4"] == ""
    assert notes["2022Q2"] == "" and notes["2026Q3"] == ""


def test_quarter_slices_month_gap_without_window():
    dates = _dates("2024-01-01", "2024-05-31")     # Q2 只有 4、5 两个月
    rows = yq.quarter_slices(dates)
    assert [r["key"] for r in rows] == ["2024Q1", "2024Q2"]
    assert rows[1]["note"] == "月缺失"


def test_quarter_slices_empty():
    assert yq.quarter_slices([]) == []


# ---------------------------------------------------------------- 季度行
def test_quarter_rows_arithmetic_excess_and_cost():
    dates = _dates("2024-01-01", "2024-12-31")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    turns = [1.0] * len(dates)
    rows = yq.quarter_rows(port, bench, dates, turns, 16.0, year=2024, window=None)
    assert [r["key"] for r in rows] == ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
    assert all(r["excess_pp"] > 0 for r in rows)
    assert all(r["turnover"] == pytest.approx(r["n_days"]) for r in rows)
    assert all(r["cost_drag_pp"] == pytest.approx(r["n_days"] * 16.0 / 1e4 * 100) for r in rows)


def test_quarter_rows_year_filter():
    dates = _dates("2023-10-02", "2024-03-29")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    rows = yq.quarter_rows(port, bench, dates, [0.0] * len(dates), 16.0, year=2024)
    assert [r["key"] for r in rows] == ["2024Q1"]


def test_quarter_rows_months_listed():
    dates = _dates("2024-01-01", "2024-03-29")
    port = _nav([0.0] * (len(dates) - 1))
    rows = yq.quarter_rows(port, port, dates, [0.0] * len(dates), 16.0, year=2024)
    assert rows[0]["months"] == ["2024-01", "2024-02", "2024-03"]
    assert rows[0]["excess_pp"] == pytest.approx(0.0)


# ---------------------------------------------------------------- 季度 alpha / 剔除
def test_quarter_alpha_no_months_has_no_t():
    dates = _dates("2024-01-02", "2024-01-31")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    pairs = yq.monthly_excess_pairs(port, bench, dates)
    s = yq.quarter_alpha(pairs, ["2024-01"])
    assert s["n_months"] == 0 and s["alpha_annual"] is None and s["t_stat"] is None


def test_quarter_alpha_filters_only_quarter_months():
    """整段序列过滤：Q1 三个月份都在，不因切片首月丢掉 2024-01。"""
    dates = _dates("2023-12-01", "2024-12-31")      # 多给一个月，2024-01 才有前月可比
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    pairs = yq.monthly_excess_pairs(port, bench, dates)
    s = yq.quarter_alpha(pairs, ["2024-01", "2024-02", "2024-03"])
    assert s["n_months"] == 3
    assert (s["alpha_annual"] or 0) > 0
    s_q2 = yq.quarter_alpha(pairs, ["2024-04", "2024-05", "2024-06"])
    assert s_q2["n_months"] == 3


def test_quarter_hybrid_curve_replaces_only_that_quarter():
    dates = _dates("2024-01-01", "2024-12-31")
    rp = [0.01] * (len(dates) - 1)
    rb = [-0.01] * (len(dates) - 1)
    port, bench = _nav(rp), _nav(rb)
    hy = yq.quarter_hybrid_curve(port, bench, dates, 2024, 1)
    # Q1 换成基准（-1%/日），其余仍是组合（+1%/日）
    r = np.asarray(hy[1:]) / np.asarray(hy[:-1]) - 1.0
    q1 = [i for i, d in enumerate(dates[1:]) if yq.quarter_key(d) == "2024Q1"]
    others = [i for i, d in enumerate(dates[1:]) if yq.quarter_key(d) != "2024Q1"]
    assert all(abs(r[i] - (-0.01)) < 1e-12 for i in q1)
    assert all(abs(r[i] - 0.01) < 1e-12 for i in others)


def test_quarter_hybrid_curve_missing_quarter_keeps_port():
    dates = _dates("2024-01-01", "2024-12-31")
    port = _nav([0.01] * (len(dates) - 1))
    hy = yq.quarter_hybrid_curve(port, port, dates, 2019, 2)
    assert all(abs(a - b) < 1e-12 for a, b in zip(hy, port))


def test_quarter_hybrid_curve_short_input():
    assert yq.quarter_hybrid_curve([1.0], [1.0], [pd.Timestamp("2024-01-01")], 2024, 1) == [1.0]


def test_drop_quarter_alpha_removes_months():
    dates = _dates("2024-01-01", "2024-12-31")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    rows = yq.quarter_slices(dates)
    q1 = rows[0]
    s = yq.drop_quarter_alpha(port, bench, dates, q1["lo"], q1["hi"])
    # 切片法：12 个月压成 11 个收益；剔掉 Q1 的三格后剩 8 个（与 q-411 剔年份同口径）
    assert s["n_months"] == 8
    assert (s["alpha_annual"] or 0) > 0


def test_drop_quarter_alpha_everything_removed():
    dates = _dates("2024-01-01", "2024-03-29")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    s = yq.drop_quarter_alpha(port, bench, dates, 0, len(dates))
    assert s["n_months"] == 0 and s["alpha_annual"] is None


# ---------------------------------------------------------------- 逐月 / 集中度
def test_monthly_excess_cumulates():
    dates = _dates("2024-01-01", "2024-12-31")
    port = _nav([0.001] * (len(dates) - 1))
    bench = _nav([0.0] * (len(dates) - 1))
    rows = yq.monthly_excess(port, bench, dates, 2024)
    # 切片法少一格首月收益：2024-02 ~ 2024-12 共 11 行（与 q-411 window_alpha 同口径）
    assert len(rows) == 11
    # 逐行都是三位小数落盘，累计与逐行求和只到 0.01pp 精度上对得上
    assert rows[-1]["cum_excess_pct"] == pytest.approx(sum(r["excess_pct"] for r in rows), abs=0.01)
    assert [r["month"] for r in rows][0] == "2024-02"


def test_dates_share_2024_rows():
    """份额口径：最好季度占「该年正季度之和」，不是占四季合计。"""
    rows = [
        {"key": "2024Q1", "excess_pp": 12.0},
        {"key": "2024Q2", "excess_pp": -3.0},
        {"key": "2024Q3", "excess_pp": 2.0},
        {"key": "2024Q4", "excess_pp": -1.0},
    ]
    c = yq.concentration(rows)
    assert c["n_pos"] == 2 and c["n_neg"] == 2
    assert c["sum_pos_pp"] == pytest.approx(14.0)
    assert c["sum_all_pp"] == pytest.approx(10.0)          # 四季算术合计 ≠ 正季度之和
    assert c["best"]["key"] == "2024Q1"
    assert c["best_share_of_positive"] == pytest.approx(12.0 / 14.0, abs=1e-4)


def test_concentration_all_negative_has_no_share():
    rows = [{"key": "2024Q1", "excess_pp": -1.0}, {"key": "2024Q2", "excess_pp": -2.0}]
    c = yq.concentration(rows)
    assert c["sum_pos_pp"] == 0.0 and c["best_share_of_positive"] is None
    assert c["best"]["key"] == "2024Q1"      # 最大（最不亏）


def test_concentration_ignores_missing_excess():
    rows = [{"key": "2024Q1", "excess_pp": None}, {"key": "2024Q2", "excess_pp": 5.0}]
    c = yq.concentration(rows)
    assert c["n_quarter"] == 1


def test_year_best_quarter_groups_by_year():
    rows = [
        {"key": "2023Q1", "year": 2023, "excess_pp": 1.0, "note": ""},
        {"key": "2023Q4", "year": 2023, "excess_pp": 6.0, "note": ""},
        {"key": "2024Q2", "year": 2024, "excess_pp": 9.0, "note": "窗末截断"},
    ]
    out = yq.year_best_quarter(rows)
    assert [o["year"] for o in out] == [2023, 2024]
    assert out[0]["best"]["key"] == "2023Q4" and out[0]["sum_all_pp"] == pytest.approx(7.0)
    assert out[1]["partial"] == ["2024Q2"]


# ---------------------------------------------------------------- 判据（事先写死）
def test_verdict_unclear_without_excess():
    f = {"alpha_annual": 0.0769, "t_stat": 1.71}
    v = yq.verdict(f, {"best": {"key": None, "excess_pp": None}, "best_share_of_positive": None},
                   None, None)
    assert v["code"] == "unclear"


def test_verdict_carried_by_one_quarter():
    f = {"alpha_annual": 0.0769, "t_stat": 1.71}
    c = {"best": {"key": "2024Q2", "excess_pp": 15.0}, "best_share_of_positive": 0.7}
    swap = {"alpha_after": 0.0400}
    v = yq.verdict(f, c, swap, None)
    assert v["code"] == "carried_by_one_quarter"
    assert "2024Q2" in v["text"] and "15.00pp" in v["text"]


def test_verdict_concentrated_but_window_holds():
    f = {"alpha_annual": 0.0769, "t_stat": 1.71}
    c = {"best": {"key": "2024Q2", "excess_pp": 15.0}, "best_share_of_positive": 0.7}
    swap = {"alpha_after": 0.0700}          # 只掉 0.69pp，远小于 30%
    v = yq.verdict(f, c, swap, None)
    assert v["code"] == "quarter_concentrated_year_diffuse"


def test_verdict_diffuse_when_best_is_small():
    f = {"alpha_annual": 0.0769, "t_stat": 1.71}
    c = {"best": {"key": "2024Q1", "excess_pp": 4.0}, "best_share_of_positive": 0.35}
    v = yq.verdict(f, c, {"alpha_after": 0.06}, None)
    assert v["code"] == "diffuse_within_year"
    assert "4.00pp" in v["text"]


def test_verdict_thresholds_are_pinned():
    """判据阈值是事先写死的，改阈值必须先改这段测试（防止事后找理由）。"""
    assert yq.MONO_SHARE == pytest.approx(0.50)
    assert yq.MONO_MIN_PP == pytest.approx(5.0)
    assert yq.ABLATE_DROP == pytest.approx(0.30)


def test_landed_gate_matches_q411():
    """守门常量必须与 q-411 的 yearly_stability 一致，不许各写一份。"""
    assert yq.LANDED == ys.LANDED
    assert yq.WINDOW == ys.WINDOW
    assert yq.FOCUS_YEAR == 2024
    assert yq.LANDED_2024_EXCESS_PP == pytest.approx(22.65)
