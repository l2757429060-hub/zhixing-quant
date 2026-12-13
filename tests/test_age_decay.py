"""持有年龄减分的口径守门（q-186）。

不跑真实数据：只验证
1. 扣分 0 档必须与 `hold_band.nav_with_band` 曲线/换手逐位相同（否则整套网格作废）；
2. 老仓扣分后确实会被挤出名单（扣分方向正确、年龄按「跨过几个调仓周期」算）；
3. 统一扣分不改变老仓之间的相对次序（这是报告里「换手只增不减」的机理）；
4. 落盘锚点对不上时守门失败、结论拒绝。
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

from research import age_decay as ad  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(days: int = 70, specs: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """specs: code -> (factor, 日涨幅)。factor 固定，排名不漂移。"""
    specs = specs or {"A": (1.0, 0.01), "B": (0.98, 0.02), "C": (0.50, -0.01)}
    dates = list(pd.bdate_range("2025-01-01", periods=days))
    rows = []
    for code, (factor, rate) in specs.items():
        price = 10.0 * (1.0 + rate) ** np.arange(days)
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code, "factor": factor, "close": float(price[i])})
    return pd.DataFrame(rows)


def _mkt(specs=None, days: int = 70):
    panel = _panel(days, specs)
    return hb.Market.from_panel(panel), ad.score_map(panel)


def test_zero_penalty_matches_hold_band_bitwise():
    mkt, scores = _mkt()
    for period in (1, 3):
        turns_ref: list[float] = []
        curve_ref = hb.nav_with_band(mkt, top_n=1, unit_cost=0.0, period=period,
                                    turns_out=turns_ref)
        turns_new: list[float] = []
        curve_new = ad.nav_with_age(mkt, scores, top_n=1, penalty=0.0, unit_cost=0.0,
                                   period=period, turns_out=turns_new)
        n = min(len(curve_ref), len(curve_new))
        assert float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n]))) / curve_ref[0]) < 1e-12
        assert float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))) if n else 0.0) < 1e-12


def test_old_holding_gets_demoted_and_replaced():
    """top_n=1、A 分 1.00 但每月 +1%，B 分 0.98 每月 +2%：A 被扣 10% 后掉到 0.90，B 进场。"""
    mkt, scores = _mkt({"A": (1.0, 0.01), "B": (0.98, 0.02), "C": (0.5, -0.01)})
    entries: list[list[str]] = []
    turns: list[float] = []
    stats: dict[str, int] = {}
    ad.nav_with_age(mkt, scores, top_n=1, penalty=0.10, unit_cost=0.0, period=1,
                    turns_out=turns, entries_out=entries, stats_out=stats)
    assert entries[0] == ["A"]                      # 建仓日：还没「持满一个周期」，不扣分
    assert entries[1] == ["B"]                      # 第二期 A 被扣分 → B 顶上来
    assert stats["demoted"] >= 1 and stats["dropped_old"] >= 1


def test_zero_penalty_keeps_the_original_name():
    mkt, scores = _mkt({"A": (1.0, 0.01), "B": (0.98, 0.02), "C": (0.5, -0.01)})
    entries: list[list[str]] = []
    ad.nav_with_age(mkt, scores, top_n=1, penalty=0.0, unit_cost=0.0, period=1,
                    entries_out=entries)
    assert all(e == ["A"] for e in entries)


def test_uniform_penalty_preserves_relative_order_among_held():
    """同一批老仓统一扣分，它们之间的先后不变——报告里「换手只增不减」的机理就靠这条。"""
    mkt, scores = _mkt()
    date = mkt.dates[1]
    held = ["A", "B"]
    rank_all, _ = ad.adjusted_ranking(mkt, date, scores[date], held, cycle=2,
                                      entry_cycle={"A": 1, "B": 1}, penalty=0.2)
    rank_none, _ = ad.adjusted_ranking(mkt, date, scores[date], held, cycle=2,
                                       entry_cycle={"A": 2, "B": 2}, penalty=0.2)
    both_pen = [c for c in rank_all if c in ("A", "B")]
    both_none = [c for c in rank_none if c in ("A", "B")]
    assert both_pen == both_none == ["A", "B"]


def test_gate_fails_on_wrong_anchor():
    mkt, scores = _mkt()
    bench16 = [1.0] * len(mkt.dates)
    g = ad.gate_window(mkt, scores, top_n=1, period=1, bench16=bench16,
                       anchor_turnover=99.0, anchor_alpha=0.5)
    assert g["ok"] is False and g["turnover_diff"] > 1
    assert g["curve_rel_diff"] < 1e-12              # 曲线与 hold_band 仍逐位相同：错的是锚点


def test_conclude_refuses_failed_gate():
    out = ad.conclude({"gate": [{"window": "参照窗", "period": 1, "ok": False}]})
    assert len(out) == 1 and "守门未通过" in out[0] and "作废" in out[0]


def _cell(period: int, penalty: float, turnover: float, a16: float, n27: float, t27: float) -> dict:
    return {"period": period, "penalty": penalty, "turnover_sum": turnover,
            "turnover_per_year": turnover / 1.5, "alpha_gross_0bp": a16 + 0.01,
            "alpha_annual_16bp": a16, "t_stat_16bp": 0.3,
            "net_alpha_annual_13_6bp": a16 + 0.005, "t_stat_13_6bp": 0.36,
            "net_alpha_annual_27_2bp": n27,
            "t_stat_27_2bp": t27, "breakeven_bp": 20.0, "n_months": 17,
            "rebalance_scheduled": 18, "rebalance_traded": 17, "demoted": 100, "dropped_old": 90}


def _payload() -> dict:
    gate = [{"window": "参照窗 2025-07-01~2026-12-04", "period": 1, "turnover": 33.4192,
             "turnover_anchor": 33.4192, "turnover_diff": 0.0, "alpha16": 0.032696,
             "alpha_anchor": 0.032696, "alpha_diff": 0.0, "curve_rel_diff": 0.0,
             "turn_diff": 0.0, "ok": True}]
    grid = {
        "reference": [_cell(1, 0.0, 33.4192, 0.032696, 0.0083, 0.08),
                      _cell(1, 0.20, 35.00, 0.0194, -0.0063, -0.06),
                      _cell(3, 0.0, 10.4273, 0.057277, 0.0512, 0.59),
                      _cell(3, 0.05, 10.62, 0.1549, 0.1487, 1.42)],
        "under_test": [_cell(1, 0.0, 21.1192, 0.232549, 0.2076, 2.76),
                        _cell(1, 0.20, 22.87, 0.2784, 0.2511, 3.10),
                        _cell(3, 0.0, 6.4955, 0.045789, 0.0401, 0.60),
                        _cell(3, 0.20, 7.00, 0.0696, 0.0632, 0.87)],
    }
    p = {"meta": {"run_at": "2026-12-07T02:35+08:00", "top_n": 30, "n_factors": 3,
                  "limitations": ["样本内"]},
         "gate": gate,
         "windows": {"reference": {"n_codes": 300}, "under_test": {"n_codes": 293}},
         "grid": grid, "conclusion": []}
    p["conclusion"] = ad.conclude(p)
    assert len(p["conclusion"]) >= 4
    return p


def test_conclusion_states_turnover_goes_up_uniformly():
    text = " ".join(ad.conclude(_payload()))
    assert "扣分没有一次降换手" in text and "全部上升" in text
    assert "统一" in text                                  # 机理必须写出来
    assert "没有跨窗一致的结论" in text


def test_render_has_both_windows_and_gate_table():
    text = ad.render(_payload())
    assert "守门" in text and "参照窗" in text and "独立窗" in text
    assert "promotion_allowed=false" in text
    assert "可盈利" not in " ".join(ad.conclude(_payload()))
