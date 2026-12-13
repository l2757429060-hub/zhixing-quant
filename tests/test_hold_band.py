"""scripts/hold_band.py 的单测：缓冲带边界、持有期未到不换手、对照组逐位对账。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import combo_cohort as cc
from scripts import hold_band as hb


def _panel(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "code", "close", "factor"])


def _rows(days, factors, close=100.0) -> list[tuple]:
    """每个交易日给一份 {code: factor}，价格全平（换手只由名次变化驱动）。"""
    out = []
    for d, f in zip(days, factors):
        for code, val in f.items():
            out.append((d, code, close, val))
    return out


def _day(ts: str) -> pd.Timestamp:
    return pd.Timestamp(ts)


# 1) 对照：buffer=0 / hold=0 必须与 buyhold_nav 逐位相同（净值与逐日换手都不许差）
def test_neutral_matches_buyhold_nav_bitwise():
    dates = list(pd.bdate_range("2026-01-05", periods=18)) + list(pd.bdate_range("2026-02-02", periods=10))
    jan = {"A": 1.0, "B": 0.9, "C": 0.8, "D": 0.7, "E": 0.6}
    feb = {"C": 1.0, "A": 0.95, "B": 0.9, "D": 0.7, "E": 0.6}
    panel = _panel(_rows(dates, [jan if d.month == 1 else feb for d in dates]))

    turns_ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=2, turns_out=turns_ref)
    turns_new: list[float] = []
    curve_new = hb.nav_with_band(hb.Market.from_panel(panel), top_n=2, turns_out=turns_new)

    assert len(curve_ref) == len(curve_new)
    assert max(abs(a - b) for a, b in zip(curve_ref, curve_new)) < 1e-12
    assert max(abs(a - b) for a, b in zip(turns_ref, turns_new)) < 1e-12


# 2) 缓冲带折算名次：30 只、10% → 多留 3 个位置；非法输入直接拒
def test_buffer_slots_rounding_and_guard():
    assert hb.buffer_slots(30, 0.0) == 0
    assert hb.buffer_slots(30, 0.10) == 3
    assert hb.buffer_slots(30, 0.20) == 6
    assert hb.buffer_slots(30, 1.00) == 30
    with pytest.raises(ValueError):
        hb.buffer_slots(30, -0.1)


# 3) 缓冲带内（名次 = top_n+1）必须留下：buffer=0 会卖，buffer=50% 不卖
def test_buffer_keeps_name_just_outside_top_n():
    days = [_day("2026-01-05"), _day("2026-01-06"), _day("2026-02-01"), _day("2026-02-02")]
    jan = {"A": 1.0, "B": 0.9, "C": 0.8, "D": 0.7}
    feb = {"B": 1.0, "C": 0.9, "A": 0.8, "D": 0.7}      # A 掉到第 3（top_n=2 之外，缓冲带 3 之内）
    panel = _panel(_rows(days, [jan, jan, feb, feb]))
    mkt = hb.Market.from_panel(panel)

    t0: list[float] = []
    e0: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, buffer=0.0, turns_out=t0, entries_out=e0)
    t1: list[float] = []
    e1: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, buffer=0.5, turns_out=t1, entries_out=e1)

    assert sorted(e0[-1]) == ["B", "C"]                 # 无缓冲带：A 被换掉
    assert sorted(e1[-1]) == ["A", "B"]                 # 有缓冲带：A 留下
    assert t0[2] == pytest.approx(1.0)                  # 调仓日：卖 0.5 + 买 0.5
    assert t1[2] == pytest.approx(0.0)                  # 名字没动、价格全平 → 不换手


# 4) 跌出缓冲带就卖：名次 = top_n+2 超过 keep_limit=top_n+1
def test_buffer_drops_name_beyond_band():
    days = [_day("2026-01-05"), _day("2026-01-06"), _day("2026-02-01"), _day("2026-02-02")]
    jan = {"A": 1.0, "B": 0.9, "C": 0.8, "D": 0.7}
    feb = {"C": 1.0, "B": 0.9, "D": 0.8, "A": 0.7}       # A 掉到第 4，超出 keep_limit=3
    panel = _panel(_rows(days, [jan, jan, feb, feb]))
    mkt = hb.Market.from_panel(panel)

    stats: dict[str, int] = {}
    turns: list[float] = []
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, buffer=0.5, turns_out=turns, entries_out=entries,
                     stats_out=stats)
    assert sorted(entries[-1]) == ["B", "C"]
    assert turns[2] == pytest.approx(1.0)
    assert stats["buffer_kept"] == 0                    # 名次超出带宽，缓冲带没救下任何人


# 5) 持有期边界：间隔正好 5 个交易日时，hold=5 允许卖、hold=6 拦住
def test_min_hold_boundary_blocks_exit_exactly():
    days = [_day("2026-01-05"), _day("2026-01-06"), _day("2026-01-07"),
            _day("2026-01-08"), _day("2026-01-09"), _day("2026-02-01")]
    jan = {"A": 1.0, "B": 0.9, "C": 0.8, "D": 0.7}
    feb = {"C": 1.0, "B": 0.9, "A": 0.8, "D": 0.7}       # A 掉到第 3
    panel = _panel(_rows(days, [jan] * 5 + [feb]))
    mkt = hb.Market.from_panel(panel)

    turns5: list[float] = []
    e5: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, min_hold_days=5, turns_out=turns5, entries_out=e5)
    st5: dict[str, int] = {}
    turns6: list[float] = []
    e6: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=2, min_hold_days=6, turns_out=turns6, entries_out=e6, stats_out=st5)

    assert sorted(e5[-1]) == ["B", "C"]                 # 满 5 天 → 允许换
    assert turns5[-1] == pytest.approx(1.0)
    assert sorted(e6[-1]) == ["A", "B"]                 # 差一天 → 拦住
    assert turns6[-1] == pytest.approx(0.0)
    assert st5["hold_blocked"] == 1
    assert st5["scheduled"] == 2 and st5["traded"] == 1


# 6) 持有期 0 = 不设限：换手与只开缓冲带完全一致
def test_min_hold_zero_is_noop():
    days = [_day("2026-01-05"), _day("2026-01-06"), _day("2026-02-01"), _day("2026-02-02")]
    jan = {"A": 1.0, "B": 0.9, "C": 0.8}
    feb = {"C": 1.0, "B": 0.9, "A": 0.8}
    panel = _panel(_rows(days, [jan, jan, feb, feb]))
    mkt = hb.Market.from_panel(panel)
    t_a: list[float] = []
    t_b: list[float] = []
    hb.nav_with_band(mkt, top_n=2, min_hold_days=0, turns_out=t_a)
    hb.nav_with_band(mkt, top_n=2, min_hold_days=0, buffer=0.0, turns_out=t_b)
    assert t_a == t_b


# 7) 负参数必须拒，不能悄悄当成 0
def test_negative_params_raise():
    days = [_day("2026-01-05"), _day("2026-02-01")]
    panel = _panel(_rows(days, [{"A": 1.0, "B": 0.5}, {"A": 0.5, "B": 1.0}]))
    mkt = hb.Market.from_panel(panel)
    with pytest.raises(ValueError):
        hb.nav_with_band(mkt, top_n=1, min_hold_days=-1)


# 8) 成本越高净值越低；unit_cost=0 的净值应等于未扣费口径
def test_cost_monotonic_nav():
    days = list(pd.bdate_range("2026-01-05", periods=20)) + list(pd.bdate_range("2026-02-02", periods=5))
    jan = {"A": 1.0, "B": 0.9, "C": 0.8}
    feb = {"C": 1.0, "B": 0.9, "A": 0.8}
    panel = _panel(_rows(days, [jan if d.month == 1 else feb for d in days]))
    mkt = hb.Market.from_panel(panel)
    nav0 = hb.nav_with_band(mkt, top_n=2, unit_cost=0.0)
    nav16 = hb.nav_with_band(mkt, top_n=2, unit_cost=0.0016)
    nav27 = hb.nav_with_band(mkt, top_n=2, unit_cost=0.00272)
    assert nav0[-1] > nav16[-1] > nav27[-1]
    assert nav0[-1] == pytest.approx(1.0)               # 价格全平 + 零成本 → 净值不动


# 9) 带宽越宽换手越低（同一天多条名次抖动，缓冲带必须逐级生效）
def test_turnover_non_increasing_in_buffer():
    days = list(pd.bdate_range("2026-01-05", periods=10)) + list(pd.bdate_range("2026-02-02", periods=5))
    base = {"A": 1.0, "B": 0.95, "C": 0.9, "D": 0.85, "E": 0.8, "F": 0.75}
    shake = {"A": 1.0, "C": 0.99, "D": 0.97, "B": 0.95, "E": 0.8, "F": 0.75}  # B 掉到第 4
    panel = _panel(_rows(days, [base] * 10 + [shake] * 5))
    mkt = hb.Market.from_panel(panel)
    t = {}
    for buffer in (0.0, 0.5, 1.0):
        turns: list[float] = []
        hb.nav_with_band(mkt, top_n=2, buffer=buffer, turns_out=turns)
        t[buffer] = sum(turns)
    assert t[0.0] >= t[0.5] >= t[1.0]
    assert t[0.0] == pytest.approx(2.0)                # 首次建仓 1.0 + 二月换掉 B 1.0
    assert t[1.0] == pytest.approx(1.0)                # 只剩首次建仓，名次抖动被带宽吃掉


# 10) 同向判定是纯函数：两段都要「换手更低 + 超额不明显更差」才算「是」
def test_same_direction_requires_both_segments():
    base = {"turnover_sum": 10.0,
            "seg_front": {"turnover": 5.0, "alpha_annual": 0.0},
            "seg_back": {"turnover": 5.0, "alpha_annual": 0.0}}
    both = {"turnover_sum": 9.0, "_base": base,
            "seg_front": {"turnover": 4.5, "alpha_annual": 0.001},
            "seg_back": {"turnover": 4.5, "alpha_annual": 0.0}}
    one = {"turnover_sum": 9.5, "_base": base,
           "seg_front": {"turnover": 4.5, "alpha_annual": 0.02},
           "seg_back": {"turnover": 5.0, "alpha_annual": -0.005}}
    worse = {"turnover_sum": 9.5, "_base": base,
             "seg_front": {"turnover": 4.5, "alpha_annual": -0.05},
             "seg_back": {"turnover": 4.5, "alpha_annual": -0.05}}
    assert hb._same_direction(both) == "是"
    assert hb._same_direction(one) == "仅一段"
    assert hb._same_direction(worse) == "否"
    assert hb._same_direction({"seg_front": base["seg_front"]}) == "—"


# 11) 对账没通过时结论必须自曝作废，不许继续写数字
def test_conclusions_refuse_when_control_fails():
    out = hb._conclusions([], [], {"turnover_sum": 33.4}, {"ok": False})
    assert len(out) == 1 and "作废" in out[0]


# 12) 报告行渲染：换手、净超额、有效/应调仓三列都要在（13.6bp 双边列 + 旧 27.2bp 列并存）
def test_grid_row_render_contains_key_columns():
    row = {
        "buffer": 0.2, "min_hold": 20, "keep_rank_limit": 36, "turnover_sum": 26.4,
        "turnover_per_year": 18.5, "alpha_gross_0bp": 0.0999, "alpha_annual_16bp": 0.0727,
        "t_stat_16bp": 0.747, "net_alpha_annual_13_6bp": 0.0786, "t_stat_13_6bp": 0.80,
        "net_alpha_annual_27_2bp": 0.0537, "t_stat_27_2bp": 0.55,
        "cost_drag_16_to_13_6bp": 0.019, "breakeven_bp": 43.6,
        "max_dd_13_6bp": -0.2828, "rebalance_traded": 18, "rebalance_scheduled": 18,
    }
    line = hb._grid_row(row)
    assert "26.40" in line and "+7.86%" in line and "+5.37%" in line and "18/18" in line
    assert line.count("|") == 16
