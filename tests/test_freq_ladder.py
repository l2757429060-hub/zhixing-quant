"""周度频率档的口径守门（q-203）。

不跑真实数据：只验证
1. 月度/季度档必须与 `hold_band.nav_with_band(period=1|3)` 的净值与逐日换手逐位相同
   （对不上就说明「交易日步长」的改造把既有的月份步长改坏了，整份报告作废）；
2. 周度档 = 每 5 个交易日调仓，首日建仓计一次，调仓次数 = ceil(交易日/5)；
3. 排名持续漂移时，换手随降频单调下降（周度 > 月度 > 季度）——这是报告里「阶梯单调」的机理；
4. 两种频率参数不能同时给（给了要报错，而不是悄悄用其中一个）；
5. 落盘锚点对不上时守门失败、结论拒绝。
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

from research import freq_ladder as fl  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _rotating_panel(days: int = 70, codes: tuple[str, ...] = ("A", "B", "C"),
                    price: float = 10.0) -> pd.DataFrame:
    """分档名次每天轮换：factor 只有领先者 1.0、其余 0.5，价格恒定（换手只由排名驱动）。"""
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


def _mkt(panel: pd.DataFrame) -> "hb.Market":
    return hb.Market.from_panel(panel)


@pytest.mark.parametrize("period", [1, 3])
def test_monthly_and_quarterly_match_hold_band_bitwise(period: int):
    mkt = _mkt(_rotating_panel())
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=1, unit_cost=0.0, period=period,
                                turns_out=turns_ref)
    turns_new: list[float] = []
    curve_new = fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, period_months=period,
                                 turns_out=turns_new)
    n = min(len(curve_ref), len(curve_new))
    assert n == len(mkt.dates)
    assert float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n]))) / curve_ref[0]) < 1e-12
    assert float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))) if n else 0.0) < 1e-12


@pytest.mark.parametrize("days", [70, 71, 5, 1])
def test_weekly_rebalances_every_five_trading_days(days: int):
    mkt = _mkt(_rotating_panel(days=days))
    stats: dict[str, int] = {}
    fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, every_days=fl.WEEKLY_DAYS, stats_out=stats)
    assert stats["scheduled"] == (days + fl.WEEKLY_DAYS - 1) // fl.WEEKLY_DAYS


def test_weekly_sits_between_hold_band_month_start(monkeypatch):
    """周度档确实快于月度：同样 70 天，周度调仓次数明显多于月度。"""
    mkt = _mkt(_rotating_panel())
    w: dict[str, int] = {}
    m: dict[str, int] = {}
    fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, every_days=5, stats_out=w)
    fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, period_months=1, stats_out=m)
    assert w["scheduled"] > m["scheduled"]


def test_turnover_monotone_down_the_ladder():
    mkt = _mkt(_rotating_panel(days=200))
    sums = {}
    for key, param in (("weekly", 5), ("monthly", 1), ("quarterly", 3)):
        turns: list[float] = []
        kwargs = {"every_days": param} if key == "weekly" else {"period_months": param}
        fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, turns_out=turns, **kwargs)
        sums[key] = float(sum(turns))
    assert sums["weekly"] > sums["monthly"] > sums["quarterly"] > 0


def test_turnover_independent_of_cost_but_nav_is_not():
    mkt = _mkt(_rotating_panel())
    t_free: list[float] = []
    t_paid: list[float] = []
    nav_free = fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, every_days=5, turns_out=t_free)
    nav_paid = fl.nav_with_freq(mkt, top_n=1, unit_cost=0.01, every_days=5, turns_out=t_paid)
    assert abs(sum(t_free) - sum(t_paid)) < 1e-12        # 换手只由排名决定
    assert nav_paid[-1] < nav_free[-1]                  # 成本确实扣了


def test_freq_params_are_mutually_exclusive():
    mkt = _mkt(_rotating_panel(days=40))
    with pytest.raises(ValueError):
        fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, every_days=5, period_months=3)


def test_breakeven_uses_gross_over_turnover():
    mkt = _mkt(_rotating_panel(days=120))
    benches = {k: [1.0] * len(mkt.dates) for k in ("gross", "16bp", "27.2bp")}
    c = fl.cell(mkt, benches, 1, "weekly", "周度", 5)
    assert c["breakeven_bp"] == pytest.approx(
        c["alpha_gross_0bp"] / c["turnover_sum"] * 10000, abs=0.1)
    assert c["turnover_per_rebalance"] > 0


def test_gate_fails_on_wrong_anchor_but_curve_matches():
    mkt = _mkt(_rotating_panel())
    g = fl.gate_window(mkt, top_n=1, period_months=1, bench16=[1.0] * len(mkt.dates),
                       anchor_turnover=99.0, anchor_alpha=0.5)
    assert g["ok"] is False and g["turnover_diff"] > 1
    assert g["curve_rel_diff"] < 1e-12      # 与 hold_band 仍逐位相同：错的是锚点


def test_conclude_refuses_failed_gate():
    out = fl.conclude({"gate": [{"window": "参照窗 2025", "period": 1, "ok": False}]})
    assert len(out) == 1 and "守门未通过" in out[0] and "作废" in out[0]


def _cell(freq: str, label: str, turnover: float, gross: float, a16: float, t16: float,
          a27: float, t27: float, be: float) -> dict:
    return {"freq": freq, "label": label, "param": 5 if freq == "weekly" else 1,
            "rebalance_scheduled": 70, "rebalance_traded": 70,
            "turnover_sum": turnover, "turnover_per_rebalance": 1.55,
            "turnover_per_year": turnover / 1.4, "alpha_gross_0bp": gross,
            "alpha_16bp": a16, "t16": t16, "alpha_27_2bp": a27, "t27": t27,
            "breakeven_bp": be, "max_dd_27_2bp": -0.28, "sharpe_27_2bp": -0.2,
            "n_months": 17}


def _payload() -> dict:
    gate = [
        {"window": "参照窗 2025-07-01~2026-12-04", "period": 1, "turnover": 33.4192,
         "turnover_anchor": 33.4192, "turnover_diff": 0.0, "alpha16": 0.032696,
         "alpha_anchor": 0.032696, "alpha_diff": 0.0, "curve_rel_diff": 0.0,
         "turn_diff": 0.0, "ok": True},
        {"window": "独立窗 2024-07-01~2025-06-30", "period": 1, "turnover": 21.1192,
         "turnover_anchor": 21.1192, "turnover_diff": 0.0, "alpha16": 0.232549,
         "alpha_anchor": 0.232549, "alpha_diff": 0.0, "curve_rel_diff": 0.0,
         "turn_diff": 0.0, "ok": True},
    ]
    grid = {
        "reference": [
            _cell("weekly", "周度（每 5 个交易日）", 108.79, 0.0594, -0.0543, -0.99, -0.0374, -0.68, 5.5),
            _cell("monthly", "月度", 33.4192, 0.0676, 0.0327, 0.31, 0.0379, 0.36, 20.2),
            _cell("quarterly", "季度", 10.4273, 0.0659, 0.0573, 0.66, 0.0586, 0.68, 63.2),
        ],
        "under_test": [
            _cell("weekly", "周度（每 5 个交易日）", 77.55, 0.2589, 0.1307, 0.88, 0.1498, 1.00, 33.4),
            _cell("monthly", "月度", 21.1192, 0.2681, 0.2325, 3.06, 0.2379, 3.13, 127.0),
            _cell("quarterly", "季度", 6.4955, 0.0540, 0.0458, 0.67, 0.0470, 0.68, 83.1),
        ],
    }
    p = {
        "meta": {"run_at": "2026-12-07T02:43+08:00", "top_n": 30, "n_factors": 8,
                 "limitations": ["样本内"]},
        "gate": gate,
        "windows": {"reference": {"n_codes": 300, "n_days": 349},
                    "under_test": {"n_codes": 293, "n_days": 242}},
        "grid": grid,
        "deltas": {k: fl.ladder_deltas(v) for k, v in grid.items()},
        "conclusion": [],
    }
    p["conclusion"] = fl.conclude(p)
    assert len(p["conclusion"]) >= 6
    return p


def test_conclusion_names_the_monthly_rung_as_the_only_stable_point():
    text = " ".join(fl.conclude(_payload()))
    assert "月度" in text and "单次换手" in text
    assert "周度" in text and "季度" in text
    assert "失效" in text


def test_render_has_gate_table_and_both_windows():
    text = fl.render(_payload())
    assert "守门" in text and "参照窗" in text and "独立窗" in text
    assert "promotion_allowed=false" in text
    assert "13.615" in text
