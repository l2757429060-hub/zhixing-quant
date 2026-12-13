"""tests/test_sell_stress.py — 卖端事件压力表的口径守卫（q-229 / b-186）。

守六件事：① 「第一个可卖开盘」的搜索与停牌/跌停判定；② 事件枚举只扫持有期内
非卖出日、且计数与 ``exec_sellability.event_base_stats`` 同口径；③ 单次代价的
仓位层/组合层换算（含 carry 反向为负的情形）；④ 外推（次数/年、期望 bp/年、
换手成本分母）的算术；⑤ 判读分支（minor / material / blocked / no_data）；
⑥ 报告必须写 ``promotion_allowed=false``，守门不过整份作废。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import exec_sellability as es  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "sell_stress_under_test", ROOT / "research" / "sell_stress.py")
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


DATES = ["2024-06-27", "2024-06-28", "2024-07-01", "2024-07-02",
         "2024-07-03", "2024-07-04", "2024-07-05", "2024-07-08"]
CODES = ["a", "b", "c", "d"]


def _panel(open_a_at: dict[int, float] | None = None,
           close_a_at: dict[int, float] | None = None,
           high_a_at: dict[int, float] | None = None,
           rotating_factors: bool = False) -> pd.DataFrame:
    """8 个交易日、4 只票的合成面板；只改 a 的开盘/收盘/最高价，其余按收盘价平价。

    ``rotating_factors=True``：a,b 在前两天排前面、c,d 从 7/1 起排前面，
    让 ``nav_with_band`` 真的在第二期换名单（用于守门/报告联调）。
    """
    open_a_at = open_a_at or {}
    close_a_at = close_a_at or {}
    high_a_at = high_a_at or {}
    rows = []
    for i, d in enumerate(DATES):
        for c in CODES:
            px = 10.0
            if c == "a" and i in close_a_at:
                px = close_a_at[i]
            open_px = open_a_at.get(i, px) if c == "a" else px
            high_px = high_a_at.get(i, max(open_px, px)) if c == "a" else max(open_px, px)
            factor = 1.0
            if rotating_factors:
                first = c in ("a", "b")
                factor = (2.0 if (first and i < 2) else 0.0 if first else
                          2.0 if i >= 2 else 0.0)
            rows.append({"date": pd.Timestamp(d), "code": c, "factor": factor,
                         "close": px, "open": open_px,
                         "high": high_px, "low": min(open_px, px),
                         "volume": 100.0})
    return pd.DataFrame(rows)


def _fixture():
    """7/1（决策后的非执行日）a 开盘跌停 9.00，最高 9.2 打开过，7/2 开盘 8.50 可卖。

    决策日 [0, 2]：6/27 建仓 a,b；7/1 换 c,d（执行日 7/2 索引 3）。
    7/1 落在第一期持有期内、不是卖出日——正是 b-186 要抓的「持有期内跌停」。
    """
    panel = _panel(open_a_at={2: 9.0, 3: 8.5}, close_a_at={2: 9.0, 3: 8.5},
                   high_a_at={2: 9.2})
    mkt = es.hb.Market.from_panel(panel)
    mats = es.price_matrices(panel, mkt)
    decisions = [0, 2]
    picks = {0: ["a", "b"], 2: ["c", "d"]}
    return panel, mkt, mats, picks, decisions


def test_base_matrices_counts_match_definition():
    _, mkt, mats, _, _ = _fixture()
    bm = ss.base_matrices(mats, mkt)
    c = bm["counts"]
    assert c["cells"] == 8 * 4           # 全部上市、全部有收盘
    assert c["open_limit"] == 1          # 只有 7/1 的 a
    assert c["one_word"] == 0            # 最高价 9.2 打开过
    assert c["suspended"] == 0


def test_first_sellable_open_finds_next_day_and_price():
    _, mkt, mats, _, _ = _fixture()
    got = ss.first_sellable_open(mkt, mats, 2, mkt.cidx["a"], "600000")
    assert got["date"] == "2024-07-02"
    assert got["lag"] == 1
    assert got["price"] == pytest.approx(8.5)
    assert got["source"] == "open"


def test_first_sellable_open_none_when_chained_limit_down():
    # 每天再跌 10%：9.00 → 8.10 → 7.29 → 6.561，始终在跌停位
    panel = _panel(open_a_at={2: 9.0, 3: 8.1, 4: 7.29, 5: 6.561},
                   close_a_at={2: 9.0, 3: 8.1, 4: 7.29, 5: 6.561})
    mkt = es.hb.Market.from_panel(panel)
    mats = es.price_matrices(panel, mkt)
    assert ss.first_sellable_open(mkt, mats, 2, mkt.cidx["a"], "600000", max_lag=3) is None


def test_held_events_only_scan_non_exec_days_in_holding():
    _, mkt, mats, picks, decisions = _fixture()
    raw = ss.held_limit_events(mkt, mats, picks, decisions)
    assert len(raw["events"]) == 1
    ev = raw["events"][0]
    assert ev["date"] == "2024-07-01" and ev["code"] == "a"
    assert ev["carry_lag"] == 1 and ev["carry_fill"] == pytest.approx(8.5)
    assert ev["close_ok"] is False          # 当日收盘也在跌停位
    # 只有 a,b 在 7/1 这一天被计入暴露（7/2 是执行日，跳过）
    assert raw["held_cells"] == 2


def test_event_costs_position_and_portfolio_bp():
    _, mkt, mats, picks, decisions = _fixture()
    raw = ss.held_limit_events(mkt, mats, picks, decisions)
    ev = dict(raw["events"][0])
    ev["next_decision_index"] = decisions[ev["period"]]
    apex, _ = es.open_matrix_fallback(mats, mkt)
    got = ss.event_costs(ev, mkt, apex, picks, top_n=2)
    # (9.00 − 8.50)/9.00 = +555.6bp，组合层 = 1/2
    assert got["position_bp"] == pytest.approx(555.5556, rel=1e-4)
    assert got["portfolio_bp"] == pytest.approx(277.7778, rel=1e-4)
    assert got["sell_relevant"] is True
    # 新名单 c,d 同期不涨，carry 的机会成本反向为负
    assert got["redeploy_bp"] < 0


def test_event_costs_ignores_stock_still_in_next_picks():
    _, mkt, mats, picks, decisions = _fixture()
    raw = ss.held_limit_events(mkt, mats, picks, decisions)
    ev = dict(raw["events"][0])
    ev["next_decision_index"] = decisions[ev["period"]]
    ev["still_in_next_picks"] = True
    apex, _ = es.open_matrix_fallback(mats, mkt)
    got = ss.event_costs(ev, mkt, apex, picks, top_n=2)
    assert got["sell_relevant"] is False
    assert got["redeploy_bp"] is None


def test_stress_summary_and_annualize_arithmetic():
    events = [
        {"position_bp": 555.5556, "portfolio_bp": 277.7778, "redeploy_bp": -277.7778,
         "close_ok": False, "sell_relevant": True, "carry_lag": 1, "code": "a"},
        {"position_bp": -400.0, "portfolio_bp": -200.0, "redeploy_bp": 100.0,
         "close_ok": True, "sell_relevant": True, "carry_lag": 2, "code": "b"},
        {"position_bp": 100.0, "portfolio_bp": 50.0, "redeploy_bp": None,
         "close_ok": False, "sell_relevant": False, "carry_lag": None, "code": "b"},
    ]
    s = ss.stress_summary(events)
    assert s["n_events"] == 3 and s["n_sell_relevant"] == 2
    assert s["close_ok_n"] == 1 and s["distinct_codes"] == 2
    assert s["portfolio_bp"]["median"] == pytest.approx(38.8889, rel=1e-3)
    assert s["portfolio_bp"]["max"] == pytest.approx(277.7778, rel=1e-4)
    assert s["portfolio_bp"]["positive"] == 1 and s["portfolio_bp"]["negative"] == 1
    assert s["lag"]["max"] == 2

    an = ss.annualize(sells=300, periods=12, cells=1000, open_limit_cells=2,
                      held_cells=500, n_events=2, summary=s, turnover_sum=20.0)
    assert an["sells_per_period"] == 25.0
    assert an["sells_per_year"] == 300.0
    assert an["sell_day_open_limit_rate"] == pytest.approx(0.002)
    assert an["held_exposure_rate"] == pytest.approx(0.004)
    assert an["hits_per_year"] == pytest.approx(0.6)
    assert an["hits_per_year_exposure"] == pytest.approx(1.2)
    assert an["expected_bp_per_year_mean"] == pytest.approx(0.6 * s["portfolio_bp"]["mean"], abs=0.01)
    assert an["expected_bp_per_year_worst"] == pytest.approx(0.6 * s["portfolio_bp"]["max"], abs=0.01)
    assert an["years_to_one_hit"] == pytest.approx(1.67)
    assert an["rebalance_cost_bp"] == pytest.approx(20.0 / 11 * 13.615, abs=0.01)


def _payload_for_verdict(**over) -> dict:
    agg = {"n_events": 2, "n_sell_relevant": 2, "close_ok_n": 0,
           "distinct_codes": 2,
           "portfolio_bp": {"n": 2, "mean": 13.6, "median": 13.9,
                            "min": -13.6, "max": 37.2}}
    an = {"sells_per_year": 313.6, "sell_day_open_limit_rate": 0.000667,
          "years_to_one_hit": 4.78, "expected_bp_per_year_mean": 2.85,
          "expected_bp_per_year_worst": 7.78, "rebalance_cost_bp": 25.6}
    payload = {"gates_ok": True, "aggregate": agg, "annual": an}
    payload.update(over)
    return payload


def test_verdict_branches():
    assert ss.verdict({"gates_ok": False, "aggregate": {}, "annual": {}})["code"] == "blocked"
    p = _payload_for_verdict()
    assert ss.verdict(p)["code"] == "minor"
    p2 = _payload_for_verdict()
    p2["annual"] = dict(p2["annual"], expected_bp_per_year_mean=12.0)
    assert ss.verdict(p2)["code"] == "material"
    p3 = _payload_for_verdict()
    p3["aggregate"] = dict(p3["aggregate"], portfolio_bp={"n": 0, "mean": None})
    assert ss.verdict(p3)["code"] == "no_data"


def test_render_carries_promotion_flag_and_blocked_banner():
    panel = _panel(open_a_at={2: 9.0, 3: 8.5}, close_a_at={2: 9.0, 3: 8.5},
                   rotating_factors=True)
    mkt = es.hb.Market.from_panel(panel)
    fake = {"event_base": {"cells": 0, "open_limit": 0, "one_word": 0, "suspended": 0,
                           "held_open_limit_non_exec": 0},
            "blocked": {"sells": 0}, "close": {"turnover_sum": 0.0}}
    anchors = {"windows": {"reference": fake, "under_test": fake}}
    w = ss.run_window("reference", panel, mkt, top_n=2, anchors=anchors)
    assert w["checks"]["cells"] is False and w["checks"]["events"] is False
    assert w["checks"]["sells"] is False and w["checks"]["open_limit"] is False
    assert w["checks"]["picks"] is True        # 名单同源这一项本来就该过
    # suspended 在合成数据里是 0，与假锚点 0 相同——只证明它按锚点比，不证明通过
    assert w["checks"]["suspended"] is True
    merged = ss.stress_summary(w["events"])
    an = ss.annualize(sells=w["sells"], periods=w["periods"], cells=w["counts"]["cells"],
                      open_limit_cells=w["counts"]["open_limit"],
                      held_cells=w["held_cells"], n_events=len(w["events"]),
                      summary=merged, turnover_sum=0.0)
    payload = {
        "meta": {"run_at": "x", "top_n": 2, "n_factors": 1, "windows": {
            "reference": w["window"], "under_test": w["window"]}},
        "gates_ok": False, "anchors": anchors,
        "windows": {"reference": w, "under_test": w},
        "aggregate": merged, "annual": an,
    }
    payload["verdict"] = ss.verdict(payload)
    md = ss.render(payload)
    assert "promotion_allowed=false" in md
    assert "BLOCKED：守门未过" in md
    assert "收盘也可卖" in md
    assert "bp/年" in md
    assert "carry 是唯一可执行替代" in md
