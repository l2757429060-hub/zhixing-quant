"""q-336 的口径守门：滑点换算、月聚合、成本序列折算、调仓日规则、闸门判定。

不跑回测：全部用合成曲线验证机制；真实数字由 `research/slippage_tick_drift.py` 落盘，
本文件只保证「同一批输入 → 同一套口径」，不锁死会随数据变化的具体值。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import slippage_tick_drift as sd  # noqa: E402


def test_slip_bp_is_inverse_price():
    assert sd.slip_bp(9.4216) == pytest.approx(10.615, abs=2e-3)
    assert sd.slip_bp(10.0) == pytest.approx(10.0)
    assert sd.slip_bp(5.0) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        sd.slip_bp(0.0)


def test_harmonic_price_penalises_expensive_names():
    prices = [5.0, 5.0, 100.0]
    assert sd.arithmetic_price(prices) == pytest.approx(36.6667, abs=1e-3)
    # 等权持仓的交易成本 = 0.01 × mean(1/p)，等价均价必须走调和，不能被 100 元那只摊薄
    assert sd.harmonic_price(prices) == pytest.approx(1.0 / ((2 / 5.0 + 1 / 100.0) / 3))
    assert sd.slip_bp(sd.harmonic_price(prices)) > sd.slip_bp(sd.arithmetic_price(prices)) * 5
    assert sd.harmonic_price([8.0, 8.0]) == pytest.approx(8.0)


def test_monthly_series_groups_by_calendar_month():
    dates = pd.to_datetime(["2026-01-05", "2026-01-20", "2026-02-03"])
    prices = [10.0, 10.0, 20.0]
    got = sd.monthly_price_series(dates, prices)
    assert list(got) == ["2026-01", "2026-02"]
    assert got["2026-01"]["price"] == pytest.approx(10.0)
    assert got["2026-01"]["slip_bp"] == pytest.approx(10.0)
    assert got["2026-01"]["n_days"] == 2
    assert got["2026-02"]["slip_bp"] == pytest.approx(5.0)


def test_daily_aggregate_modes_differ_on_same_rows():
    # 同一天同一批票：调和 vs 算术等价均价（逐日聚合在调用方完成）
    prices = [5.0, 5.0, 100.0]
    h = sd.harmonic_price(prices)
    a = sd.arithmetic_price(prices)
    assert a > h * 3
    assert sd.slip_bp(a) < sd.slip_bp(h) / 3


def test_rebuild_nav_multiplies_cost_on_rebalance_days():
    gross = [1.0, 1.1, 1.2]
    dates = pd.to_datetime(["2026-01-05", "2026-02-02", "2026-03-02"])
    turns = [1.0, 0.0, 0.5]
    net = sd.rebuild_nav(gross, dates, turns, lambda d: 100.0)   # 100bp = 1%
    assert net[0] == pytest.approx(0.99)
    assert net[1] == pytest.approx(1.1 * 0.99)
    assert net[2] == pytest.approx(1.2 * 0.99 * 0.995)


def test_rebuild_nav_accepts_variable_schedule_by_date():
    gross = [1.0, 1.0, 1.0]
    dates = pd.to_datetime(["2026-01-05", "2026-02-02", "2026-03-02"])
    turns = [1.0, 1.0, 0.0]
    costs = {"2026-01": 100.0, "2026-02": 200.0}

    def fn(d):
        return costs[sd.month_key(d)]

    net = sd.rebuild_nav(gross, dates, turns, fn)
    assert net[0] == pytest.approx(0.99)
    assert net[1] == pytest.approx(0.99 * 0.98)
    assert net[2] == pytest.approx(0.99 * 0.98)


def test_rebuild_nav_ignores_zero_turn_days_and_checks_length():
    gross = [1.0, 1.0]
    dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
    turns = [0.0, 0.0]
    assert sd.rebuild_nav(gross, dates, turns, lambda d: 500.0) == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        sd.rebuild_nav([1.0], dates, turns, lambda d: 1.0)


def test_rebalance_dates_first_day_and_every_n_months():
    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-02-02", "2026-03-02", "2026-04-01"])
    monthly = sd.rebalance_dates(dates, 1)
    assert [str(d.date()) for d in monthly] == ["2026-01-05", "2026-02-02", "2026-03-02", "2026-04-01"]
    quarterly = sd.rebalance_dates(dates, 3)
    assert [str(d.date()) for d in quarterly] == ["2026-01-05", "2026-04-01"]


def test_drift_summary_reports_range_and_worst_month():
    months = {"2026-01": {"price": 10.0, "slip_bp": 10.0, "n_days": 20},
              "2026-02": {"price": 8.0, "slip_bp": 12.5, "n_days": 18},
              "2026-03": {"price": 12.0, "slip_bp": 8.333333, "n_days": 21}}
    got = sd.drift_summary(months)
    assert got["n_months"] == 3
    assert got["slip_min"] == pytest.approx(8.3333, abs=1e-3)
    assert got["slip_max"] == pytest.approx(12.5)
    assert got["max_dev_month"] == "2026-03"       # |8.33 - 10.615| = 2.28 最大
    assert got["first"] == "2026-01" and got["last"] == "2026-03"


class _FakeMarket:
    def __init__(self, dates, daily):
        self.dates = dates
        self._daily = daily


def test_snapshot_slip_uses_tail_window_only():
    dates = pd.to_datetime(pd.date_range("2026-01-01", periods=30, freq="B"))
    daily = [10.0] * 25 + [5.0] * 5
    got = sd.snapshot_slip(_FakeMarket(dates, daily), daily)
    assert got["n_days"] == sd.SNAPSHOT_TAIL_DAYS
    assert got["price"] == pytest.approx(8.75)     # 尾部 20 天 = 15×10 + 5×5
    assert got["slip_bp"] == pytest.approx(100.0 / 8.75, abs=1e-3)   # 落盘保留 4 位
    assert got["last_date"] == str(dates[-1].date())


def test_control_flags_rebuild_and_anchor_mismatch():
    good = {str(p): {"gates": {"alpha_base": a, "turnover": t, "rebuild_max_rel_diff": 1e-16,
                              "turn_max_rel_diff": 1e-16}}
            for p, (a, t) in ((1, (0.0379, 33.4192)), (3, (0.0586, 10.4273)))}
    assert sd.control(good)["ok"] is True
    bad = {str(p): {"gates": dict(v["gates"])} for p, v in good.items()}
    bad["1"]["gates"]["rebuild_max_rel_diff"] = 1e-6
    assert sd.control(bad)["ok"] is False


def test_missing_price_input_raises():
    with pytest.raises(ValueError):
        sd.harmonic_price([float("nan"), -1.0, 0.0])
    with pytest.raises(ValueError):
        sd.monthly_price_series([pd.Timestamp("2026-01-05")], [10.0, 11.0])
