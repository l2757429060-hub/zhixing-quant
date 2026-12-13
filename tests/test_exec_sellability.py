"""tests/test_exec_sellability.py — 卖出端可执行性的口径守卫（q-211）。

守六件事：① 板块涨跌停幅度与「停牌/跌停开盘/一字」判定；② 无卖出约束时 base 引擎
与 ``exec_open.nav_with_open_exec`` 逐位一致（引擎先自证）；③ 开盘被挡后 ``carry``
真的把仓位留到下一个可卖日、``defer_close`` 真的改用当日收盘价；④ 两窗收盘锚点
任一项对不上就判 BLOCKED；⑤ 事件基数能数出跌停/缺价格子；⑥ 报告尾注
``promotion_allowed=false``，守门不过整份作废。
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "exec_sellability_under_test", ROOT / "research" / "exec_sellability.py")
es = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(es)


def _mkt(dates: list[pd.Timestamp], codes: list[str], price: np.ndarray) -> hb.Market:
    return hb.Market(dates=list(dates), codes=codes, price=np.asarray(price, dtype=float),
                     rankings={d: list(codes) for d in dates},
                     cidx={c: i for i, c in enumerate(codes)})


def _mats(dates: list[pd.Timestamp], codes: list[str], close: np.ndarray,
          open_: np.ndarray | None = None, high: np.ndarray | None = None,
          volume: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n, k = len(dates), len(codes)
    open_ = np.full((n, k), 10.0) if open_ is None else np.asarray(open_, dtype=float)
    high = open_.copy() if high is None else np.asarray(high, dtype=float)
    low = open_.copy()
    volume = np.full((n, k), 100.0) if volume is None else np.asarray(volume, dtype=float)
    return {"open": open_, "high": high, "low": low,
            "close": np.asarray(close, dtype=float), "volume": volume}


def _fixture():
    """两期调仓：6/27 建仓 a,b；7/1 换 c,d，执行日 7/3/a 跌停。"""
    dates = [pd.Timestamp(x) for x in
             ("2024-06-27", "2024-06-28", "2024-07-01", "2024-07-02", "2024-07-03")]
    codes = ["a", "b", "c", "d"]
    close = np.full((5, 4), 10.0)
    close[3, 0] = 9.0           # a 执行日收在跌停（一字）
    open_ = np.full((5, 4), 10.0)
    # 7/3 是第二期的执行日（决策 7/1 的次日，按 xo.decision_indices 的 +1 执行）
    open_[3, 0] = 9.0          # a 开盘跌停（-10%）
    high = open_.copy()
    high[3, 0] = 9.0           # 最高价也在跌停位 → 一字
    volume = np.full((5, 4), 100.0)
    mkt = _mkt(dates, codes, close)
    picks = {0: ["a", "b"], 2: ["c", "d"]}
    mats = _mats(dates, codes, close, open_, high, volume)
    return mkt, picks, mats


def test_limit_pct_by_board():
    assert es.limit_pct("600000") == 0.10
    assert es.limit_pct("002743") == 0.10
    assert es.limit_pct("300750") == 0.20
    assert es.limit_pct("688826") == 0.20
    assert es.limit_pct("830799") == 0.30
    assert es.limit_pct("920001") == 0.30
    assert es.limit_pct("600000") == es.limit_pct("000001")


@pytest.mark.parametrize("open_,high,close,vol,expect", [
    (10.0, 10.2, 10.1, 100.0, {"open_ok": True, "close_ok": True, "one_word": False, "suspended": False}),
    (9.0, 9.0, 9.0, 100.0, {"open_ok": False, "close_ok": False, "one_word": True, "suspended": False}),
    (9.0, 9.5, 9.4, 100.0, {"open_ok": False, "close_ok": True, "one_word": False, "suspended": False}),
    (9.4, 9.5, 9.0, 100.0, {"open_ok": True, "close_ok": False, "one_word": False, "suspended": False}),
    (9.0, 9.0, 9.0, 0.0, {"open_ok": False, "close_ok": False, "one_word": False, "suspended": True}),
])
def test_sell_flags_main_board(open_, high, close, vol, expect):
    codes = ["a"]
    mats = _mats([pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02")], codes,
                 np.array([[10.0], [close]]), np.array([[10.0], [open_]]),
                 np.array([[10.0], [high]]), np.array([[100.0], [vol]]))
    got = es.sell_flags(mats, 1, 0, "600000", preclose=10.0)
    for k, v in expect.items():
        assert got[k] is v or got[k] == v, (k, got)


def test_sell_flags_chinext_uses_20pct():
    codes = ["a"]
    mats = _mats([pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02")], codes,
                 np.array([[10.0], [8.5]]), np.array([[10.0], [8.0]]),
                 np.array([[10.0], [8.6]]), np.array([[100.0], [100.0]]))
    got = es.sell_flags(mats, 1, 0, "300750", preclose=10.0)
    assert got["open_ok"] is False and got["close_ok"] is True  # -20% 开盘、收盘 -15%
    # 同一个价格在主板就是 -20%（超出 10% 跌停），仍判「开盘跌停」
    assert es.sell_flags(mats, 1, 0, "600000", preclose=10.0)["open_ok"] is False


def test_base_engine_parity_with_open_exec():
    mkt, picks, mats = _fixture()
    apex, _ = es.open_matrix_fallback(mats, mkt)
    base = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="base")
    xo_curve, xo_turns, _ = es.xo.nav_with_open_exec(mkt, picks, apex, 0.0016)
    assert len(base["curve"]) == len(xo_curve)
    assert base["curve"][-1] == pytest.approx(xo_curve[-1], abs=1e-12)
    assert sum(base["turns"]) == pytest.approx(sum(xo_turns), abs=1e-12)


def test_carry_keeps_blocked_sell_until_next_day():
    mkt, picks, mats = _fixture()
    base = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="base")
    carry = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="carry")
    rec = carry["records"][1]
    assert rec["n_sells"] == 2 and rec["blocked_n"] == 1
    assert rec["categories"]["一字跌停"] == 1
    assert rec["close_blocked_n"] == 1
    # a 在 7/4（执行日次日）开盘 10 卖出，比 base 在 9 卖多收回 1/9
    assert [c["code"] for c in carry["clears"]] == ["a"]
    assert carry["clears"][0]["lag"] == 1
    assert carry["curve"][-1] > base["curve"][-1]
    assert sum(carry["turns"]) >= sum(base["turns"])


def test_defer_close_sells_at_close_when_open_blocked():
    mkt, picks, mats = _fixture()
    # a 开盘 9（跌停）但收盘 9.4（打开）→ 顺延收盘能卖
    mats["close"][3, 0] = 9.4
    mats["high"][3, 0] = 9.5
    defer = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="defer_close")
    rec = defer["records"][1]
    assert rec["blocked_n"] == 1 and rec["close_ok_n"] == 1
    assert rec["carried_after_close"] == 0
    assert defer["clears"] == []
    # 收盘 9.4 卖 < 次日开盘 10 卖 → defer 净值低于 carry
    carry = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="carry")
    assert defer["curve"][-1] < carry["curve"][-1]


def test_event_base_counts_limit_and_missing():
    dates = [pd.Timestamp(x) for x in ("2024-07-01", "2024-07-02", "2024-07-03")]
    codes = ["a", "b"]
    close = np.array([[10.0, 10.0], [9.0, 10.0], [9.0, np.nan]])
    open_ = np.array([[10.0, 10.0], [9.0, 10.0], [9.0, np.nan]])
    high = np.array([[10.0, 10.0], [9.0, 10.0], [9.0, np.nan]])
    vol = np.array([[100.0, 100.0], [100.0, 100.0], [100.0, np.nan]])
    mkt = _mkt(dates, codes, close)
    mats = _mats(dates, codes, close, open_, high, vol)
    picks = {0: ["a", "b"]}
    e = es.event_base_stats(mats, mkt, picks, [0])
    assert e["open_limit"] == 1 and e["one_word"] == 1
    assert e["missing_after_listing"] == 1     # b 在 7/3 缺价
    assert e["cells"] == 5                     # 3 天 × 2 只 − 1 个缺价
    assert e["held_open_limit_non_exec"] >= 0


def test_control_vs_anchor_blocks_on_any_mismatch():
    guard = {"ok": True, "periods": 18, "mismatch": []}
    good = {"turnover_sum": 33.4192, "alpha_annual_16bp": 0.032696, "n_months": 17}
    ok = es.control_vs_anchor("reference", good, guard, 18, list(range(18)))
    assert ok["ok"] is True
    for field, value in (("turnover_sum", 33.5), ("alpha_annual_16bp", 0.04),
                         ("n_months", 16)):
        bad = dict(good, **{field: value})
        got = es.control_vs_anchor("reference", bad, guard, 18, list(range(18)))
        assert got["ok"] is False, field
    got = es.control_vs_anchor("reference", good, {"ok": False}, 17, list(range(18)))
    assert got["ok"] is False


def test_verdict_branches():
    base = {"blocked": {"value_rate": 0.0, "blocked_n": 0, "sells": 100},
            "diff_vs_base": {"carry": {"alpha_16bp": 0.0}}}
    base["verdict"] = es.verdict(base)
    assert base["verdict"]["code"] == "negligible"
    heavy = {"blocked": {"value_rate": 0.02, "blocked_n": 2, "sells": 100},
             "diff_vs_base": {"carry": {"alpha_16bp": -0.03}}}
    heavy["verdict"] = es.verdict(heavy)
    assert heavy["verdict"]["code"] == "degraded"
    middle = {"blocked": {"value_rate": 0.02, "blocked_n": 2, "sells": 100},
              "diff_vs_base": {"carry": {"alpha_16bp": -0.005}}}
    assert es.verdict(middle)["code"] == "material"
    assert es.overall_verdict({"reference": base, "under_test": base})["code"] == "robust"
    assert es.overall_verdict({"reference": base, "under_test": heavy})["code"] == "not_robust"


def test_render_marks_promotion_false_and_gate_blocked(tmp_path):
    mkt, picks, mats = _fixture()
    panel = pd.DataFrame({
        "date": [d for d in mkt.dates for _ in mkt.codes],
        "code": [c for _ in mkt.dates for c in mkt.codes],
        "factor": [1.0] * (len(mkt.dates) * len(mkt.codes)),
        "close": mats["close"].reshape(-1),
        "open": mats["open"].reshape(-1),
        "high": mats["high"].reshape(-1),
        "low": mats["low"].reshape(-1),
        "volume": mats["volume"].reshape(-1),
    })
    mkt2 = hb.Market.from_panel(panel)
    bench = {es.BASELINE_COST: [1.0] * len(mkt2.dates),
             es.CURRENT_COST: [1.0] * len(mkt2.dates)}
    w = es.run_window("reference", panel, mkt2, bench, top_n=2)
    assert w["control"]["ok"] is False           # 合成窗口不可能对上 33.4192
    payload = {"meta": {"run_at": "x", "top_n": 2, "n_factors": 1,
                        "windows": {"reference": ["2024-06-27", "2024-07-03"],
                                    "under_test": ["2024-06-27", "2024-07-03"]}},
               "windows": {"reference": w, "under_test": w},
               "overall": {"text": "BLOCKED 测试"},
               "gates_ok": False,
               "anchor_files": {"available": True, "consistent": False,
                                "rows": {"reference": {"turnover": 33.4192}}}}
    md = es.render(payload)
    assert "promotion_allowed=false" in md
    assert "BLOCKED：守门未过" in md
    assert "事件基数" in md
    # 27.2bp 必须按「每轮」写，不能写回旧列口径
    assert "27.2bp/轮后" in md
    assert "27.2bp 后" not in md


def test_base_force_sells_when_exec_price_missing():
    """执行日旧仓缺价（真实里卖不掉）时，base 口径仍按 xo 强制换仓，否则引擎自证对不上。

    q-228 在季度档上撞到的就是这种格子：决策日是 10-09，执行日 10-10 有票缺开盘价，
    base 若不强制清仓就会留成 pending，后面几天继续小额换手，和 exec_open 逐位不一致。
    """
    mkt, picks, mats = _fixture()
    for k in ("open", "high", "close", "volume"):
        mats[k][3, 0] = np.nan
    apex, _ = es.open_matrix_fallback(mats, mkt)
    base = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="base")
    xo_curve, _t, _s = es.xo.nav_with_open_exec(mkt, picks, apex, 0.0016)
    assert base["curve"][-1] == pytest.approx(xo_curve[-1], abs=1e-12)
    assert sum(base["turns"]) == pytest.approx(sum(_t), abs=1e-12)
    assert base["records"][1]["carried_after_close"] == 1   # 只记录「本来会卡住」
    carry = es.nav_with_sell_constraints(mkt, picks, mats, 0.0016, mode="carry")
    # 次日仍用「前收」判跌停，前收也缺 → 继续判卖不掉，只能留到窗末（真实现金流就是这样）
    assert [x["code"] for x in carry["never_cleared"]] == ["a"]


def test_lag_and_blocked_summary_helpers():
    recs = [{"n_sells": 2, "blocked_n": 1, "sell_value": 0.5, "blocked_value": 0.2,
             "categories": {"停牌": 0, "一字跌停": 1, "跌停开盘": 0, "可卖": 1},
             "close_blocked_n": 1, "close_ok_n": 0}]
    b = es.blocked_summary(recs)
    assert b["name_rate"] == pytest.approx(0.5) and b["value_rate"] == pytest.approx(0.4)
    assert b["categories"]["一字跌停"] == 1
    lags = es.lag_summary([{"lag": 1}, {"lag": 3}], [{"lag": None}])
    assert lags["cleared"] == 2 and lags["never"] == 1
    assert lags["max_lag"] == 3 and lags["next_day"] == 1


# ── 季度档（q-228）──────────────────────────────────────────────────────────
def test_quarterly_anchors_registered():
    q = es.ANCHORS_BY_PERIOD[3]
    assert q["reference"]["turnover"] == pytest.approx(10.4273)
    assert q["reference"]["alpha16"] == pytest.approx(0.057277)
    assert q["reference"]["periods"] == 6 and q["reference"]["n_months"] == 17
    assert q["under_test"]["turnover"] == pytest.approx(6.4955)
    assert q["under_test"]["alpha16"] == pytest.approx(0.045789)
    assert q["under_test"]["periods"] == 4 and q["under_test"]["n_months"] == 11
    # 月度锚点不受影响（旧的 q-211 口径仍然可查）
    assert es.ANCHORS_BY_PERIOD[1]["reference"]["turnover"] == pytest.approx(33.4192)


def test_control_vs_anchor_quarterly_gate():
    good = {"turnover_sum": 10.4273, "alpha_annual_16bp": 0.057277, "n_months": 17}
    guard = {"ok": True, "periods": 6, "mismatch": []}
    ok = es.control_vs_anchor("reference", good, guard, 6, list(range(6)), period=3)
    assert ok["ok"] is True and ok["periods_expected"] == 6
    # 期数按季度算：6 期过，5 期不过（不能拿月度 18 期来对季度锚点）
    assert es.control_vs_anchor("reference", good, guard, 18, list(range(18)),
                                period=3)["ok"] is False
    bad = dict(good, turnover_sum=6.4955)
    assert es.control_vs_anchor("reference", bad, guard, 6, list(range(6)),
                                period=3)["ok"] is False
    assert es.control_vs_anchor("under_test", {"turnover_sum": 6.4955,
                                               "alpha_annual_16bp": 0.045789,
                                               "n_months": 11},
                                {"ok": True, "periods": 4, "mismatch": []}, 4,
                                list(range(4)), period=3)["ok"] is True


def _long_panel() -> tuple[pd.DataFrame, hb.Market]:
    dates = list(pd.bdate_range("2024-01-01", "2024-07-31"))
    codes = ["a", "b", "c"]
    rows = []
    for d in dates:
        for k, c in enumerate(codes):
            rows.append({"date": d, "code": c, "factor": float(3 - k), "close": 10.0,
                         "open": 10.0, "high": 10.2, "low": 9.8, "volume": 100.0})
    panel = pd.DataFrame(rows)
    return panel, hb.Market.from_panel(panel)


def test_run_window_period_three_uses_every_third_month():
    panel, mkt = _long_panel()
    bench = {es.BASELINE_COST: [1.0] * len(mkt.dates),
             es.CURRENT_COST: [1.0] * len(mkt.dates)}
    w = es.run_window("reference", panel, mkt, bench, top_n=2, period=3)
    assert w["period"] == 3 and w["freq"] == "季度"
    assert w["periods"] == 3                      # 1/4/7 月各一次
    months = [m for m in w["months"]]
    assert months == ["2024-01", "2024-04", "2024-07"]
    assert w["control"]["periods_expected"] == 6  # 对的是季度锚点
    assert w["control"]["ok"] is False            # 合成窗口不可能对上 10.4273
    # 季度档只有 3 次调仓，卖出票·次上限远小于月度档的 18 期
    assert sum(r["n_sells"] for r in w["per_period"]) <= 3 * 2


def test_render_quarterly_wording():
    panel, mkt = _long_panel()
    bench = {es.BASELINE_COST: [1.0] * len(mkt.dates),
             es.CURRENT_COST: [1.0] * len(mkt.dates)}
    w = es.run_window("reference", panel, mkt, bench, top_n=2, period=3)
    payload = {"meta": {"run_at": "x", "top_n": 2, "n_factors": 1, "period": 3,
                        "freq": "季度", "rebalances": "3/3", "n_months_pairs": "7/7",
                        "windows": {"reference": ["2024-01-01", "2024-07-31"],
                                    "under_test": ["2024-01-01", "2024-07-31"]}},
               "windows": {"reference": w, "under_test": w},
               "overall": {"text": "BLOCKED 测试"}, "gates_ok": False,
               "anchor_files": {"available": True, "consistent": False, "rows": {}}}
    md = es.render(payload)
    assert "季度档" in md and "季度调仓" in md
    assert "promotion_allowed=false" in md
    assert "--period 3" in md                     # 重跑命令带周期
    assert "27.2bp/轮后" in md
