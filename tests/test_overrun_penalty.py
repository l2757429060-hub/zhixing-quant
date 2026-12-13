"""老仓「涨过头」惩罚的口径守门（q-189）。

不跑真实数据：只验证
1. 扣分 0 档必须与 `hold_band.nav_with_band` 曲线/换手/持仓名单逐位相同（否则整套网格作废）；
2. 「前 1/3」按 20 日涨幅选，且只看持满 1 期的老仓；缺价票不参与、不扣分；
3. 被点名的老仓确实被压到新候选下面、被换出（扣分方向正确）；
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

from research import overrun_penalty as ovp  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(days: int = 70, specs: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """specs: code -> (factor, 日涨幅)。factor 固定，排名不漂移；涨幅只用来选「涨过头」的票。"""
    specs = specs or {"A": (1.0, 0.03), "B": (0.98, 0.02), "D": (0.85, 0.01), "C": (0.50, -0.01)}
    dates = list(pd.bdate_range("2025-01-01", periods=days))
    rows = []
    for code, (factor, rate) in specs.items():
        price = 10.0 * (1.0 + rate) ** np.arange(days)
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code, "factor": factor, "close": float(price[i])})
    return pd.DataFrame(rows)


def _mkt(specs=None, days: int = 70):
    panel = _panel(days, specs)
    return hb.Market.from_panel(panel), ovp.score_map(panel)


def test_zero_penalty_matches_hold_band_bitwise_including_entries():
    mkt, scores = _mkt()
    for period in (1, 3):
        turns_ref: list[float] = []
        entries_ref: list[list[str]] = []
        curve_ref = hb.nav_with_band(mkt, top_n=2, unit_cost=0.0, period=period,
                                     turns_out=turns_ref, entries_out=entries_ref)
        turns_new: list[float] = []
        entries_new: list[list[str]] = []
        curve_new = ovp.nav_with_overrun(mkt, scores, top_n=2, penalty=0.0, unit_cost=0.0,
                                         period=period, turns_out=turns_new, entries_out=entries_new)
        n = min(len(curve_ref), len(curve_new))
        assert float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n]))) / curve_ref[0]) < 1e-12
        assert float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))) if n else 0.0) < 1e-12
        assert entries_new == entries_ref


def test_leaders_are_top_third_of_old_by_20d_return():
    mkt, _ = _mkt()
    old = ["A", "B"]
    leaders, missing = ovp.overrun_leaders(mkt, date_pos=40, old=old)
    assert leaders == ["A"] and missing == 0            # A 日涨 3% 快于 B 的 2%，前 1/3 = 1 只
    reverse, _ = ovp.overrun_leaders(mkt, date_pos=40, old=["B", "A"])
    assert reverse == ["A"]                             # 结果与传入顺序无关（按涨幅排）


def test_leaders_skip_names_without_price_window():
    mkt, _ = _mkt()
    mkt.price = mkt.price.copy()
    mkt.price[40 - ovp.LOOKBACK, mkt.cidx["B"]] = np.nan   # 20 日涨幅的起点缺价 → 算不出
    leaders, missing = ovp.overrun_leaders(mkt, date_pos=40, old=["A", "B"])
    assert leaders == ["A"] and missing == 1


def test_leaders_empty_when_history_too_short():
    mkt, _ = _mkt(days=15)
    leaders, missing = ovp.overrun_leaders(mkt, date_pos=5, old=["A", "B"])
    assert leaders == [] and missing == 2


def test_old_names_require_one_full_cycle():
    entry = {"A": 1, "B": 2}
    assert ovp.old_names_at(["A", "B"], cycle=2, entry_cycle=entry) == ["A"]
    assert ovp.old_names_at(["A", "B"], cycle=1, entry_cycle=entry) == []


def test_penalised_leader_is_pushed_out_and_replaced():
    """top_n=2、A 分 1.00 但 20 日涨幅最快：扣 20% 后 0.80 掉到 D（0.85）下面，D 顶上来。"""
    mkt, scores = _mkt()
    entries: list[list[str]] = []
    leaders_log: list[list[str]] = []
    stats: dict[str, int] = {}
    ovp.nav_with_overrun(mkt, scores, top_n=2, penalty=0.20, unit_cost=0.0, period=1,
                         entries_out=entries, leaders_out=leaders_log, stats_out=stats)
    assert entries[0] == ["A", "B"]                     # 建仓日：还没持满一期，不扣分
    assert entries[1] == ["B", "D"]                     # 第二期 A 被扣分 → D 顶上来
    assert leaders_log[0] == [] and leaders_log[1] == ["A"]
    assert stats["demoted"] >= 1 and stats["demoted_dropped"] >= 1


def test_non_leader_keeps_score_and_order():
    """B 不是 leader，就不该被扣：它仍排在 D 前面。"""
    mkt, scores = _mkt()
    date = mkt.dates[1]
    ranked = ovp.adjusted_ranking(mkt, date, scores[date], leaders=["A"], penalty=0.20)
    assert ranked.index("B") < ranked.index("D")
    unpenalised = ovp.adjusted_ranking(mkt, date, scores[date], leaders=[], penalty=0.20)
    assert unpenalised == mkt.rankings[date]            # 没有点名票 → 原样返回


def test_gate_fails_on_wrong_anchor():
    mkt, scores = _mkt()
    bench16 = [1.0] * len(mkt.dates)
    g = ovp.gate_window(mkt, scores, top_n=2, period=1, bench16=bench16,
                        anchor_turnover=99.0, anchor_alpha=0.5)
    assert g["ok"] is False and g["turnover_diff"] > 1
    assert g["curve_rel_diff"] < 1e-12 and g["entries_identical"] is True


def test_conclude_refuses_failed_gate():
    out = ovp.conclude({"gate": [{"window": "参照窗", "period": 1, "ok": False}]})
    assert len(out) == 1 and "守门未通过" in out[0] and "作废" in out[0]


def _cell(period: int, penalty: float, turnover: float, a16: float, n27: float, t27: float) -> dict:
    return {"period": period, "penalty": penalty, "turnover_sum": turnover,
            "turnover_per_year": turnover / 1.5, "alpha_gross_0bp": a16 + 0.01,
            "alpha_annual_16bp": a16, "t_stat_16bp": 0.3, "net_alpha_27_2_norm": n27,
            "t_stat_27_2_norm": t27, "net_alpha_27_2_legacy": n27 - 0.01,
            "t_stat_27_2_legacy": t27, "breakeven_bp_per_unit": 20.0,
            "breakeven_bp_per_round": 40.0, "demoted_dropped": 40,
            "n_months": 17, "rebalance_scheduled": 18, "rebalance_traded": 17, "demoted": 100,
            "dropped_old": 90, "unranked": 2}


def _payload() -> dict:
    gate = [{"window": "参照窗 2025-07-01~2026-12-04", "period": 1, "turnover": 33.4192,
             "turnover_anchor": 33.4192, "turnover_diff": 0.0, "alpha16": 0.032696,
             "alpha_anchor": 0.032696, "alpha_diff": 0.0, "curve_rel_diff": 0.0,
             "turn_diff": 0.0, "entries_identical": True, "entries_count": 18, "ok": True}]
    grid = {
        "reference": [_cell(1, 0.0, 33.4192, 0.032696, 0.0083, 0.08),
                      _cell(1, 0.20, 35.00, 0.0194, -0.0063, -0.06),
                      _cell(3, 0.0, 10.4273, 0.057277, 0.0512, 0.59),
                      _cell(3, 0.20, 10.62, 0.0549, 0.0487, 0.56)],
        "under_test": [_cell(1, 0.0, 21.1192, 0.232549, 0.2076, 2.76),
                       _cell(1, 0.20, 22.87, 0.2184, 0.1911, 2.61),
                       _cell(3, 0.0, 6.4955, 0.045789, 0.0401, 0.60),
                       _cell(3, 0.20, 7.00, 0.0396, 0.0332, 0.47)],
    }
    p = {"meta": {"run_at": "2026-12-07T02:55+08:00", "top_n": 30, "n_factors": 3,
                  "lookback": 20, "leader_frac": 1 / 3, "limitations": ["样本内"]},
         "gate": gate,
         "windows": {"reference": {"n_codes": 300}, "under_test": {"n_codes": 293}},
         "grid": grid, "conclusion": []}
    p["conclusion"] = ovp.conclude(p)
    assert len(p["conclusion"]) >= 5
    return p


def test_conclusion_states_no_turnover_reduction():
    text = " ".join(ovp.conclude(_payload()))
    assert "没有一个格子降换手" in text and "真的动了" in text
    assert "机理" in text                                   # 「押在名单边缘」必须写出来
    assert "1.96" in text                                   # 显著性判断不能省


def test_conclusion_flags_tier_collapse():
    """10% 与 20% 给出同一组数字时，报告必须写「这条旋钮是开/关，不是梯度」。"""
    grid = {"reference": [_cell(1, 0.0, 33.4192, 0.032696, 0.0083, 0.08),
                          _cell(1, 0.10, 35.00, 0.0244, 0.0012, 0.01),
                          _cell(1, 0.20, 35.00, 0.0244, 0.0012, 0.01)],
            "under_test": []}
    p = {"meta": {}, "gate": [{"window": "参照窗", "period": 1, "ok": True,
                               "entries_count": 18, "entries_identical": True}],
         "grid": grid, "conclusion": []}
    text = " ".join(ovp.conclude(p))
    assert "判读（档位）" in text and "完全相同" in text and "开/关" in text


def test_render_has_both_windows_and_gate_table():
    text = ovp.render(_payload())
    assert "守门" in text and "参照窗" in text and "独立窗" in text
    assert "逐次相同" in text                              # 持仓名单守门这一列必须出现
    assert "promotion_allowed=false" in text
    assert "27.2bp 归一" in text and "旧双计" in text       # 成本口径两列都要在
