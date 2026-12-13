"""卖出端可执行性：调仓卖出被跌停/一字/停牌挡住的比例与替代代价（q-211）。

为什么单独跑这一份：``exec_open_2026.md`` / ``exec_open_2024.md`` 只量了**买入端**
（同一名单改成交时点），默认卖出永远成交。实盘调仓的另一半是卖出——手里要清的票
如果当天一字跌停或停牌，卖不掉就只能顺延收盘或继续拿着，新名单的仓位跟着缩水。
本脚本只给卖出腿加约束，不动选票、持有期、成本公式与窗口，回答两件事：

1. 两窗每次调仓的**卖出单**里，开盘被跌停（含一字）/停牌挡住的比例（按票·次与
   按卖出金额两条口径）；
2. 两种替代处置的代价：``carry``（继续持有，直到某个交易日开盘能卖，卖出后把
   回款补进当期名单）与 ``defer_close``（当天开盘卖不掉就顺延到当日收盘卖，收盘
   仍跌停才 carry），重算 16bp/27.2bp 净超额，与「卖出永远成交」的 base 口径对比。

做法（复用既有实现，不另造数据口径）：
- 窗口与面板：参照窗走 ``hold_band.load_panel``（与 ``exec_open_2026.json`` 同一条
  路径），独立窗走 ``research.quarterly_window_2024.build_window``（与
  ``exec_open_2024.json`` 同一条路径）；
- 收盘口径：``hold_band.nav_with_band(period=1)``，逐位复现两窗落盘锚点；
- 卖出可卖性：``volume<=0`` 或当日价格缺失 → 停牌；开盘价距前收跌幅达到该板块
  涨停板幅度（主板 10%、创业板/科创板 20%、北交所 30%，容差 0.2pp）→ 开盘跌停；
  收盘同样判定；``high`` 也在跌停价 → 一字（全天无打开）。
- 卖出被挡时不做「假装成交」：挡住的仓位按原权重留在组合里（继续持有），当期
  其余名单按剩余预算等权，后续交易日开盘再试；``defer_close`` 多给一次收盘机会。

守门（任一不过，下面的数字都不许读）：
1. 两窗收盘口径逐位复现 ``exec_open_2026.json`` / ``exec_open_2024.json``：
   参照窗 换手 33.4192、16bp 后 +3.2696%、n_months=17（18 期调仓）；
   独立窗 21.1192、+23.2549%、11（12 期）；换手容差 1e-4、超额容差 1e-6；
2. base 引擎（卖出永远成交）与 ``exec_open.nav_with_open_exec`` 的次日开盘曲线
   逐位一致——引擎先自证，再拿来跑 carry/defer；
3. 逐期名单 30/30 一致（与 `hold_band` 同源）。

判读：卖出被挡金额占比 <1% 且 carry 后 16bp 年化超额较 base 差 ≤2pp 才写「卖端
约束可忽略」；超过就明写代价，不拿「反正金额小」糊过去。

``--period``（2026-12-07，q-228）：同一套卖出腿约束套到季度档（period=3）。月度档的
换手压不动（``reports/hold_band_2026.md``），降频是唯一剩下的杠杆，所以卖端约束要在
季度档上单独量一次——季度换仓次数只有 6/4 次，被挡一次的影响权重比月度大得多。
守门锚点换成 ``reports/quarterly_cost_grid_2026.json``（10.4273 / +5.7277%，6 次调仓）
与 ``reports/bootstrap_diff_indep_2026.json``（6.4955 / +4.5789%，4 次调仓）；
决策日取每月首个交易日再按 ``[::period]`` 抽样，与 ``nav_with_band`` 的
``month_idx % step == 0`` 同一组调仓月。

两窗都是**样本内 / 非前瞻**；``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import exec_open as xo  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_sellability_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "exec_sellability_2026.json"
DEFAULT_MD_Q = PROJECT_ROOT / "reports" / "exec_sellability_quarterly_2026.md"
DEFAULT_JSON_Q = PROJECT_ROOT / "reports" / "exec_sellability_quarterly_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
ANCHOR_JSON = {
    "reference": PROJECT_ROOT / "reports" / "exec_open_2026.json",
    "under_test": PROJECT_ROOT / "reports" / "exec_open_2024.json",
}
QUARTERLY_ANCHOR_JSON = {
    "reference": PROJECT_ROOT / "reports" / "quarterly_cost_grid_2026.json",
    "under_test": PROJECT_ROOT / "reports" / "bootstrap_diff_indep_2026.json",
}

PERIOD = 1
BASELINE_COST = hb.BASELINE_COST          # 16bp
CURRENT_COST = hb.CURRENT_COST            # 27.2bp
TURN_TOL = 1e-4
ALPHA_TOL = 1e-6
LIM_TOL = 0.002                            # 跌停判定容差（0.2pp，吸收复权/取整误差）
BLOCK_TOL = 0.01                           # 卖出被挡金额占比 <1% 才算「小」
GAP_TOL = 0.02                             # carry 后 16bp 差 >2pp 才算「翻结论」
ENGINE_TOL = 1e-9                          # base 引擎 vs nav_with_open_exec 的逐位容差

# 两窗收盘锚点，取自 exec_open_2026.json / exec_open_2024.json（模式与季度窗一致）
ANCHORS: dict[str, dict[str, Any]] = {
    "reference": {"window": ("2025-07-01", "2026-12-04"), "turnover": 33.4192,
                  "alpha16": 0.032696, "n_months": 17, "periods": 18},
    "under_test": {"window": ("2024-07-01", "2025-06-30"), "turnover": 21.1192,
                   "alpha16": 0.232549, "n_months": 11, "periods": 12},
}
# 季度档（period=3）锚点：quarterly_cost_grid_2026.json 的 period=3 行与
# bootstrap_diff_indep_2026.json 的 control.quarterly，均为「16bp、收盘成交」口径。
ANCHORS_Q: dict[str, dict[str, Any]] = {
    "reference": {"window": ("2025-07-01", "2026-12-04"), "turnover": 10.4273,
                  "alpha16": 0.057277, "n_months": 17, "periods": 6},
    "under_test": {"window": ("2024-07-01", "2025-06-30"), "turnover": 6.4955,
                   "alpha16": 0.045789, "n_months": 11, "periods": 4},
}
ANCHORS_BY_PERIOD: dict[int, dict[str, dict[str, Any]]] = {1: ANCHORS, 3: ANCHORS_Q}
WINDOW_LABELS = {"reference": "参照窗", "under_test": "独立窗"}
MODES = (("base", "卖出永远成交"), ("carry", "继续持有到可卖"),
         ("defer_close", "顺延当日收盘再卖"))


def freq_label(period: int) -> str:
    return {1: "月度", 3: "季度"}.get(int(period), f"{int(period)} 月")


# ── 板块涨跌停幅度 ──────────────────────────────────────────────────────────
def limit_pct(code: str) -> float:
    """按代码前缀取跌停幅度：创业板/科创板 20%、北交所 30%、其余主板 10%。

    ST 票的真实幅度是 5%，但面板里没有 ST 标记；一律按 10% 处理会把「ST 一字跌停」
    漏判成可卖，这是本报告的已知下偏（见限制段），不在这里猜标记。
    """
    c = str(code).zfill(6)
    if c.startswith(("300", "301", "688", "689")):
        return 0.20
    if c[0] in ("4", "8") or c.startswith("920"):
        return 0.30
    return 0.10


# ── 价格矩阵 ────────────────────────────────────────────────────────────────
def price_matrices(panel: pd.DataFrame, mkt: hb.Market) -> dict[str, np.ndarray]:
    """open/high/low/close/volume 五张矩阵，行列与 `mkt.price` 严格对齐。"""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    mats: dict[str, np.ndarray] = {}
    for col in ("open", "high", "low", "close", "volume"):
        if col not in frame.columns:
            mats[col] = np.full((len(mkt.dates), len(mkt.codes)), np.nan)
            continue
        pivot = frame.pivot_table(index="date", columns="code", values=col, aggfunc="last")
        pivot = pivot.reindex(index=mkt.dates, columns=mkt.codes)
        mats[col] = pivot.to_numpy(dtype=float)
    return mats


def open_matrix_fallback(mats: dict[str, np.ndarray], mkt: hb.Market) -> tuple[np.ndarray, int]:
    """开盘价缺失按当日收盘近似并计数——与 `exec_open.open_matrix` 同一套容错。"""
    arr = np.asarray(mats["open"], dtype=float).copy()
    bad = ~np.isfinite(arr) | (arr <= 0)
    fallback = np.isfinite(mkt.price) & (mkt.price > 0)
    use = bad & fallback
    arr[use] = mkt.price[use]
    return arr, int(bad.sum())


# ── 可卖性 ──────────────────────────────────────────────────────────────────
def sell_flags(mats: dict[str, np.ndarray], i: int, j: int, code: str,
               preclose: float) -> dict[str, bool]:
    """交易日 i 对股票 j 的卖出可卖性。

    ``open_ok``：开盘能卖（非停牌、开盘价不在跌停位）；
    ``close_ok``：收盘能卖（非停牌、收盘价不在跌停位）；
    ``one_word``：开盘即跌停且全天最高价也在跌停位（一字，全天没有打开过）。
    缺价/无量一律按卖不掉处理——不能拿收盘价假装成交。
    """
    vol = mats["volume"][i, j]
    o, h, c = mats["open"][i, j], mats["high"][i, j], mats["close"][i, j]
    if not (np.isfinite(preclose) and preclose > 0) or \
            not (np.isfinite(vol) and vol > 0) or \
            not all(np.isfinite(x) and x > 0 for x in (o, h, c)):
        return {"suspended": True, "open_ok": False, "close_ok": False,
                "open_limit": False, "one_word": False}
    lim = limit_pct(code)
    r_open, r_high, r_close = o / preclose - 1.0, h / preclose - 1.0, c / preclose - 1.0
    open_limit = r_open <= -(lim - LIM_TOL)
    close_limit = r_close <= -(lim - LIM_TOL)
    one_word = bool(open_limit and r_high <= -(lim - LIM_TOL))
    return {"suspended": False, "open_ok": bool(not open_limit),
            "close_ok": bool(not close_limit), "open_limit": bool(open_limit),
            "one_word": one_word}


def blocked_category(flags: dict[str, bool]) -> str:
    if flags["suspended"]:
        return "停牌"
    if flags["one_word"]:
        return "一字跌停"
    if flags["open_limit"]:
        return "跌停开盘"
    return "可卖"


# ── 引擎 ────────────────────────────────────────────────────────────────────
def _mark(vals: np.ndarray, held: Sequence[str], cidx: dict[str, int],
          p0: np.ndarray, p1: np.ndarray) -> None:
    """持仓从 p0 盯到 p1；无效价跳过（与 buyhold_nav / nav_with_open_exec 同一套容错）。"""
    for c in held:
        j = cidx[c]
        a, b = p0[j], p1[j]
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            vals[j] *= b / a


def _rebalance(vals: np.ndarray, held: list[str], cash_box: list[float],
               picks: Sequence[str], price_vec: np.ndarray,
               sell_ok: Callable[[str], bool], cidx: dict[str, int],
               unit_cost: float, force: bool = False) -> tuple[float, float]:
    """把组合拉向 picks 等权：先卖非目标且可卖的票，再按「总资产−卡住的仓位」等权。

    ``force=True``（base 口径）时不论价格是否有效一律清掉非目标仓——`nav_with_open_exec`
    就是这么做的（当日买价缺失也照样换仓），引擎自证必须逐位复刻这条。

    返回 (当日换手 Σ|Δw|, 成本金额)。卖不掉的仓位原值留下（继续持有），
    所以剩余名单只分到扣除卡住仓位后的预算——不是「先卖后买」的理想账。
    """
    total0 = float(vals.sum() + cash_box[0])
    turn = 0.0
    for c in list(held):
        if c in picks:
            continue
        j = cidx[c]
        if force or (sell_ok(c) and np.isfinite(price_vec[j]) and price_vec[j] > 0):
            turn += vals[j]
            cash_box[0] += vals[j]
            vals[j] = 0.0
            held.remove(c)
    stuck = float(sum(vals[cidx[c]] for c in held if c not in picks))
    budget = max(total0 - stuck, 0.0)
    if not picks or budget <= 0:
        return (turn / total0 if total0 > 0 else 0.0), 0.0
    target = budget / len(picks)
    turn += float(sum(abs(target - vals[cidx[c]]) for c in picks))
    for c in picks:
        if c not in held:
            held.append(c)
    cost = unit_cost * turn
    budget2 = max(total0 - cost - stuck, 0.0)
    target2 = budget2 / len(picks)
    for c in picks:
        vals[cidx[c]] = target2
    cash_box[0] = max(total0 - cost - stuck - budget2, 0.0)
    return (turn / total0 if total0 > 0 else 0.0), cost


def nav_with_sell_constraints(mkt: hb.Market, picks_by_decision: dict[int, list[str]],
                              mats: dict[str, np.ndarray], unit_cost: float,
                              mode: str = "base") -> dict[str, Any]:
    """带卖出约束的 NAV。mode=base 时卖出永远成交（与 nav_with_open_exec 同路径）。

    返回净值曲线、逐日换手、逐期卖出记录与「卡住→卖出」的时滞。
    """
    if mode not in ("base", "carry", "defer_close"):
        raise ValueError(f"未知 mode: {mode}")
    n, nc = len(mkt.dates), len(mkt.codes)
    cidx = mkt.cidx
    apex, open_missing = open_matrix_fallback(mats, mkt)
    picks_by_decision = {d: [c for c in p if c in cidx] for d, p in picks_by_decision.items()}
    exec_at = {d + 1: (d, picks) for d, picks in picks_by_decision.items()
               if d + 1 < n and picks}

    vals = np.zeros(nc)
    cash_box = [1.0]                       # 首期是现金，与 nav_with_open_exec 同起点
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    records: list[dict[str, Any]] = []
    clears: list[dict[str, Any]] = []
    pending: dict[str, int] = {}          # code -> 被挡住的 exec 日索引
    current_picks: list[str] = []

    for i in range(n):
        exec_here = i in exec_at
        if i > 0 and held:
            end = apex[i] if (exec_here or pending) else mkt.price[i]
            _mark(vals, held, cidx, mkt.price[i - 1], end)

        if exec_here:
            dec, picks = exec_at[i]
            total0 = float(vals.sum() + cash_box[0])
            sells = [c for c in held if c not in picks]
            flags = {c: sell_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]])
                     for c in sells}
            cats = {"停牌": 0, "一字跌停": 0, "跌停开盘": 0, "可卖": 0}
            blocked_value = 0.0
            sell_value = 0.0
            for c in sells:
                j = cidx[c]
                sell_value += float(vals[j])
                cats[blocked_category(flags[c])] += 1
                if not flags[c]["open_ok"]:
                    blocked_value += float(vals[j])
            rec = {
                "decision": str(pd.Timestamp(mkt.dates[dec]).date()),
                "exec": str(pd.Timestamp(mkt.dates[i]).date()),
                "n_sells": len(sells),
                "sell_value": round(sell_value / total0, 6) if total0 > 0 else 0.0,
                "blocked_n": sum(1 for c in sells if not flags[c]["open_ok"]),
                "blocked_value": round(blocked_value / total0, 6) if total0 > 0 else 0.0,
                "blocked_share": round(blocked_value / sell_value, 6) if sell_value > 0 else 0.0,
                "categories": cats,
                "close_ok_n": sum(1 for c in sells
                                  if not flags[c]["open_ok"] and flags[c]["close_ok"]),
                "close_blocked_n": sum(1 for c in sells
                                       if not flags[c]["open_ok"] and not flags[c]["close_ok"]),
                "open_missing_cells": 0,
            }
            if mode == "base":
                t1, _ = _rebalance(vals, held, cash_box, picks, apex[i],
                                   lambda c: True, cidx, unit_cost, force=True)
            else:
                t1, _ = _rebalance(vals, held, cash_box, picks, apex[i],
                                   lambda c: flags[c]["open_ok"], cidx, unit_cost)
            turn_day = t1
            if mode == "defer_close":
                _mark(vals, held, cidx, apex[i], mkt.price[i])
                if any(not flags[c]["open_ok"] for c in sells):
                    close_flags = {c: sell_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]])
                                   for c in held if c not in picks}
                    t2, _ = _rebalance(vals, held, cash_box, picks, mkt.price[i],
                                       lambda c: close_flags.get(c, {}).get("close_ok", False),
                                       cidx, unit_cost)
                    turn_day += t2
                rec["carried_after_close"] = sum(1 for c in held if c not in picks)
            else:
                rec["carried_after_close"] = sum(1 for c in held
                                                 if c not in picks and mode != "base")
                _mark(vals, held, cidx, apex[i], mkt.price[i])
            # base 模式不真卡仓位，但记录「本来会卡住」的金额占比
            if mode == "base":
                rec["carried_after_close"] = rec["blocked_n"]
            records.append(rec)
            current_picks = list(picks)
            pending = {c: i for c in held if c not in picks}
        elif pending and current_picks:
            flags = {c: sell_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]])
                     for c in pending}
            t, _ = _rebalance(vals, held, cash_box, current_picks, apex[i],
                              lambda c: flags[c]["open_ok"], cidx, unit_cost)
            _mark(vals, held, cidx, apex[i], mkt.price[i])
            for c in list(pending):
                if c not in held:
                    clears.append({"code": c, "exec_i": pending[c],
                                   "clear_i": i, "lag": i - pending[c]})
                    del pending[c]
            turns.append(t)
            curve.append(float(vals.sum() + cash_box[0]))
            continue

        turns.append(float(turn_day) if exec_here else 0.0)
        curve.append(float(vals.sum() + cash_box[0]))

    left = [{"code": c, "exec_i": i, "clear_i": None, "lag": None}
            for c, i in pending.items()]
    return {"curve": curve, "turns": turns, "records": records,
            "clears": clears, "never_cleared": left, "open_missing": open_missing}


# ── 统计 ────────────────────────────────────────────────────────────────────
def curve_stats(curve16: Sequence[float], turns16: Sequence[float],
                curve27: Sequence[float], bench16: Sequence[float],
                bench27: Sequence[float], dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    s16 = xo.alpha_of(curve16, bench16, dates)
    s27 = xo.alpha_of(curve27, bench27, dates)
    turnover_sum = float(sum(turns16))
    be = ap.breakeven_unit_cost(s16.get("alpha_annual"), turnover_sum,
                                current_cost=BASELINE_COST)
    m = cc.nav_metrics(list(curve16))
    return {
        "n_months": s16.get("n_months"),
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "alpha_annual_27_2bp": s27.get("alpha_annual"),
        "t_stat_27_2bp": s27.get("t_stat"),
        "turnover_sum": round(turnover_sum, 4),
        "breakeven_bp": round(be * 10000.0, 1) if be else None,
        "max_dd": m.get("max_dd"),
        "annualized": m.get("annual"),
    }


def blocked_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    sells = sum(r["n_sells"] for r in records)
    blocked = sum(r["blocked_n"] for r in records)
    sell_val = sum(r["sell_value"] for r in records)
    blocked_val = sum(r["blocked_value"] for r in records)
    cats = {"停牌": 0, "一字跌停": 0, "跌停开盘": 0, "可卖": 0}
    for r in records:
        for k, v in r["categories"].items():
            cats[k] += int(v)
    close_blocked = sum(r["close_blocked_n"] for r in records)
    close_ok = sum(r["close_ok_n"] for r in records)
    return {
        "periods": len(records),
        "sells": sells,
        "blocked_n": blocked,
        "name_rate": round(blocked / sells, 6) if sells else 0.0,
        "sell_value": round(sell_val, 6),
        "blocked_value": round(blocked_val, 6),
        "value_rate": round(blocked_val / sell_val, 6) if sell_val else 0.0,
        "categories": cats,
        "close_blocked_n": close_blocked,
        "close_rescuable_n": close_ok,
    }


def lag_summary(clears: Sequence[dict[str, Any]], left: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lags = [c["lag"] for c in clears if c.get("lag") is not None]
    return {"cleared": len(lags), "never": len(left),
            "max_lag": max(lags) if lags else None,
            "mean_lag": round(float(np.mean(lags)), 3) if lags else None,
            "next_day": sum(1 for x in lags if x == 1)}


def event_base_stats(mats: dict[str, np.ndarray], mkt: hb.Market,
                     picks: dict[int, list[str]], decisions: Sequence[int]) -> dict[str, Any]:
    """全窗事件基数：证明「零被挡」是样本里真没撞上，不是检测器没开。

    只统计股票上市之后（首个有效收盘之后）的格子，避免把「还没上市」当成停牌。
    另算持有期内（非卖出日）的盘中跌停次数，说明这类事件在池子里确实发生。
    """
    n, nc = len(mkt.dates), len(mkt.codes)
    finite = np.isfinite(mats["close"])
    first = np.where(finite.any(axis=0), finite.argmax(axis=0), n)
    listed = finite & (np.arange(n)[:, None] >= first[None, :])
    pre = np.vstack([np.full((1, nc), np.nan), mats["close"][:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        r_open = mats["open"] / pre - 1.0
        r_high = mats["high"] / pre - 1.0
    lim = np.asarray([limit_pct(c) for c in mkt.codes])[None, :]
    open_limit = listed & np.isfinite(r_open) & (r_open <= -(lim - LIM_TOL))
    one_word = open_limit & np.isfinite(r_high) & (r_high <= -(lim - LIM_TOL))
    vol = mats["volume"]
    suspended = listed & (~np.isfinite(vol) | (vol <= 0))
    missing_after = int((~finite & (np.arange(n)[:, None] >= first[None, :])).sum())
    cells = int(listed.sum())

    held_limit = 0
    held_one_word = 0
    exec_set = {d + 1 for d in picks if d + 1 < n}
    for k in range(1, len(decisions)):
        prev, cur = decisions[k - 1] + 1, decisions[k] + 1
        held = picks.get(decisions[k - 1], [])
        for i in range(prev + 1, min(cur + 1, n)):
            if i in exec_set:
                continue
            for c in held:
                j = mkt.cidx.get(c)
                if j is not None:
                    held_limit += int(open_limit[i, j])
                    held_one_word += int(one_word[i, j])
    return {
        "cells": cells,
        "open_limit": int(open_limit.sum()),
        "one_word": int(one_word.sum()),
        "suspended": int(suspended.sum()) + missing_after,
        "missing_after_listing": missing_after,
        "open_limit_rate": round(float(open_limit.sum()) / cells, 6) if cells else 0.0,
        "one_word_rate": round(float(one_word.sum()) / cells, 6) if cells else 0.0,
        "suspended_rate": round(float(suspended.sum() + missing_after) / cells, 6) if cells else 0.0,
        "held_open_limit_non_exec": int(held_limit),
        "held_one_word_non_exec": int(held_one_word),
    }


def control_vs_anchor(tag: str, close: dict[str, Any], picks_guard: dict[str, Any],
                      periods: int, months: Sequence[str],
                      period: int = PERIOD) -> dict[str, Any]:
    a = ANCHORS_BY_PERIOD[int(period)][tag]
    got_t = float(close.get("turnover_sum") or 0.0)
    got_a = close.get("alpha_annual_16bp")
    turn_diff = abs(got_t - float(a["turnover"]))
    alpha_diff = abs(float(got_a) - float(a["alpha16"])) if got_a is not None else math.inf
    checks = {
        "turnover": turn_diff < TURN_TOL,
        "alpha_16bp": alpha_diff < ALPHA_TOL,
        "n_months": close.get("n_months") == a["n_months"],
        "periods": int(periods) == int(a["periods"]),
        "picks": bool(picks_guard.get("ok")),
        "months": len(months) == int(a["periods"]),
    }
    return {"tag": tag, "turnover_got": round(got_t, 6), "turnover_expected": a["turnover"],
            "turnover_diff": round(turn_diff, 8), "alpha_got": got_a,
            "alpha_expected": a["alpha16"], "alpha_diff": alpha_diff,
            "n_months_got": close.get("n_months"), "n_months_expected": a["n_months"],
            "periods_got": int(periods), "periods_expected": int(a["periods"]),
            "checks": checks, "ok": all(checks.values())}


def anchor_files_view(period: int = PERIOD) -> dict[str, Any]:
    """只读两窗落盘的锚点文件：确认锚点没有过期（被重跑过就对不上）。

    period=1 读 ``exec_open_2026.json`` / ``exec_open_2024.json`` 的 ``close``；
    period=3 读 ``quarterly_cost_grid_2026.json`` 的 period=3 行与
    ``bootstrap_diff_indep_2026.json`` 的 ``control.quarterly``。
    """
    out: dict[str, Any] = {"available": True, "consistent": True, "rows": {}}
    for tag, path in (ANCHOR_JSON if period == 1 else QUARTERLY_ANCHOR_JSON).items():
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            out["available"] = False
            out["consistent"] = False
            out["rows"][tag] = None
            continue
        if period == 1:
            row = {"turnover": float(payload["close"]["turnover_sum"]),
                   "alpha16": payload["close"]["alpha_annual_16bp"],
                   "n_months": payload["close"]["n_months"]}
        elif tag == "reference":
            entry = next(p for p in payload["periods"] if int(p["period"]) == 3)
            row = {"turnover": float(entry["turnover_16bp"]),
                   "alpha16": entry["alpha_16bp"],
                   "n_months": entry["rows"][0]["n_months"]}
        else:
            row = {"turnover": float(payload["control"]["quarterly"]["turnover_got"]),
                   "alpha16": payload["control"]["quarterly"]["alpha_got"],
                   "n_months": payload["meta"]["n_months"]}
        a = ANCHORS_BY_PERIOD[int(period)][tag]
        same = (abs(row["turnover"] - a["turnover"]) < TURN_TOL
                and row["alpha16"] is not None
                and abs(float(row["alpha16"]) - a["alpha16"]) < ALPHA_TOL
                and row["n_months"] == a["n_months"])
        out["rows"][tag] = row
        out["consistent"] = bool(out["consistent"] and same)
    return out


# ── 判读 ────────────────────────────────────────────────────────────────────
def verdict(window: dict[str, Any]) -> dict[str, str]:
    b = window["blocked"]
    gap = window["diff_vs_base"]["carry"]["alpha_16bp"]
    if b["value_rate"] < BLOCK_TOL and (gap is None or abs(gap) <= GAP_TOL):
        return {"code": "negligible",
                "text": (f"这两窗样本内卖出被挡金额占 {b['value_rate']:.2%}"
                         f"（{b['blocked_n']}/{b['sells']} 票·次），"
                         f"carry 后 16bp 年化超额较 base 差 {_pct(gap)}，在 {BLOCK_TOL:.0%} / "
                         f"±{GAP_TOL:.0%} 以内：卖端约束在这两窗上可忽略（不等于机制上永远可忽略）。")}
    if gap is not None and gap <= -GAP_TOL:
        return {"code": "degraded",
                "text": (f"卖出被挡金额占 {b['value_rate']:.2%}，carry 后 16bp 年化超额低 "
                         f"{abs(gap):.2%}（超过 {GAP_TOL:.0%}）：卖端约束会把结论压低，"
                         "原口径高估。")}
    return {"code": "material",
            "text": (f"卖出被挡金额占 {b['value_rate']:.2%}（{b['blocked_n']}/{b['sells']} 票·次），"
                     f"carry 后 16bp 差 {_pct(gap)}：比例不算小，但还不足以翻结论；"
                     "要按含卖端约束的口径读成本。")}


def overall_verdict(windows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    codes = {t: w["verdict"]["code"] for t, w in windows.items()}
    if any(c in ("degraded", "no_data") for c in codes.values()):
        return {"code": "not_robust",
                "text": ("**两窗不一致**：至少一窗卖端约束把 16bp 超额压低超过 "
                         f"{GAP_TOL:.0%}，不能沿用「卖出永远成交」的成本结论。")}
    if all(c == "negligible" for c in codes.values()):
        return {"code": "robust",
                "text": ("两窗合计 "
                         f"{sum(w['blocked']['sells'] for w in windows.values())} 票·次卖出里，"
                         f"开盘被挡 {sum(w['blocked']['blocked_n'] for w in windows.values())} 次"
                         f"（金额占比最高 {max(w['blocked']['value_rate'] for w in windows.values()):.2%}）、"
                         f"carry 后 16bp 差都在 ±{GAP_TOL:.0%} 以内：卖端约束（跌停/一字/停牌）"
                         "在这两窗上不改变成本结论。")}
    return {"code": "material_but_bounded",
            "text": (f"两窗卖出被挡金额有一窗 ≥{BLOCK_TOL:.0%}，但 carry 后 16bp 差都没超过 "
                     f"{GAP_TOL:.0%}：代价真实存在、量级有限，报告里按 carry 口径给成本。")}


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.2f}"


def _num(v: Any) -> str:
    return "—" if v is None else f"{v}"


# ── 单窗 ────────────────────────────────────────────────────────────────────
def run_window(tag: str, panel: pd.DataFrame, mkt: hb.Market,
               bench: dict[float, Sequence[float]], top_n: int,
               period: int = PERIOD) -> dict[str, Any]:
    period = max(1, int(period))
    decisions = xo.decision_indices(mkt.dates)[::period]
    turns16: list[float] = []
    entries: list[list[str]] = []
    close16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, buffer=0.0,
                               min_hold_days=0, period=period,
                               turns_out=turns16, entries_out=entries)
    turns27: list[float] = []
    close27 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_COST, buffer=0.0,
                               min_hold_days=0, period=period, turns_out=turns27)
    picks = {d: list(p) for d, p in zip(decisions, entries)}
    mats = price_matrices(panel, mkt)
    apex, _ = open_matrix_fallback(mats, mkt)

    guard = xo.guard_picks(mkt, decisions, entries, top_n)
    if len(entries) != len(decisions):
        guard = {**guard, "ok": False,
                 "mismatch": [f"名单期数 {len(entries)}≠调仓日 {len(decisions)}"] + guard["mismatch"]}

    xo_curve16, xo_turns16, _ = xo.nav_with_open_exec(mkt, picks, apex, BASELINE_COST)
    xo_curve27, _, _ = xo.nav_with_open_exec(mkt, picks, apex, CURRENT_COST)

    stats: dict[str, dict[str, Any]] = {}
    runs: dict[str, dict[str, Any]] = {}
    for mode, _label in MODES:
        r16 = nav_with_sell_constraints(mkt, picks, mats, BASELINE_COST, mode=mode)
        r27 = nav_with_sell_constraints(mkt, picks, mats, CURRENT_COST, mode=mode)
        runs[mode] = r16
        stats[mode] = curve_stats(r16["curve"], r16["turns"], r27["curve"],
                                  bench[BASELINE_COST], bench[CURRENT_COST], mkt.dates)
    # 引擎自证：base 必须逐位复现 exec_open 的次日开盘曲线
    engine_ok = bool(len(xo_curve16) == len(runs["base"]["curve"])
                     and max(abs(a - b) for a, b in zip(xo_curve16, runs["base"]["curve"]))
                     <= ENGINE_TOL * max(1.0, abs(xo_curve16[0])))

    close = curve_stats(close16, turns16, close27, bench[BASELINE_COST],
                        bench[CURRENT_COST], mkt.dates)
    control = control_vs_anchor(tag, close, guard, len(decisions), decisions, period=period)

    diffs = {mode: {
        "alpha_16bp": (stats[mode]["alpha_annual_16bp"] - stats["base"]["alpha_annual_16bp"]
                       if stats[mode]["alpha_annual_16bp"] is not None
                       and stats["base"]["alpha_annual_16bp"] is not None else None),
        "alpha_27_2bp": (stats[mode]["alpha_annual_27_2bp"] - stats["base"]["alpha_annual_27_2bp"]
                         if stats[mode]["alpha_annual_27_2bp"] is not None
                         and stats["base"]["alpha_annual_27_2bp"] is not None else None),
        "vs_close_16bp": (stats[mode]["alpha_annual_16bp"] - close["alpha_annual_16bp"]
                          if stats[mode]["alpha_annual_16bp"] is not None
                          and close["alpha_annual_16bp"] is not None else None),
    } for mode, _ in MODES}

    blocked = blocked_summary(runs["base"]["records"])
    event_base = event_base_stats(mats, mkt, picks, decisions)
    lags = lag_summary(runs["carry"]["clears"], runs["carry"]["never_cleared"])
    per_period = []
    for rec, carry_rec in zip(runs["base"]["records"], runs["carry"]["records"]):
        per_period.append({**rec,
                           "carried": carry_rec.get("carried_after_close", rec["blocked_n"]),
                           "lag_avail": len(runs["carry"]["clears"]) > 0})
    window = {
        "tag": tag, "label": WINDOW_LABELS[tag],
        "period": period, "freq": freq_label(period),
        "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
        "n_days": len(mkt.dates),
        "n_codes": len(mkt.codes),
        "periods": len(decisions),
        "months": [f"{pd.Timestamp(mkt.dates[i]).year}-{pd.Timestamp(mkt.dates[i]).month:02d}"
                   for i in decisions],
        "picks_guard": guard,
        "control": control,
        "engine_ok": engine_ok,
        "close": close,
        "stats": stats,
        "diff_vs_base": diffs,
        "blocked": blocked,
        "event_base": event_base,
        "lags": lags,
        "per_period": per_period,
        "xo_open": {"turnover_sum": round(float(sum(xo_turns16)), 4),
                    "alpha_16bp": xo.alpha_of(xo_curve16, bench[BASELINE_COST],
                                              mkt.dates).get("alpha_annual")},
    }
    window["verdict"] = verdict(window)
    print(f"[{tag}/{freq_label(period)}] {len(decisions)} 期｜卖出被挡 {blocked['blocked_n']}/{blocked['sells']}"
          f"（金额 {blocked['value_rate']:.2%}）｜carry 16bp 差 "
          f"{_pct(diffs['carry']['alpha_16bp'])}｜defer {_pct(diffs['defer_close']['alpha_16bp'])}"
          f"｜守门 {control['ok']}/引擎 {engine_ok}", flush=True)
    return window


# ── 报告 ────────────────────────────────────────────────────────────────────
def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ov_ = payload["overall"]
    w_ref, w_und = payload["windows"]["reference"], payload["windows"]["under_test"]
    freq = freq_label(meta.get("period", 1))
    lines = [
        f"# 卖出端可执行性：跌停/一字/停牌挡住的比例与替代代价（{freq}档，2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_sellability.py"
        + ("" if meta.get("period", 1) == 1 else f" --period {meta['period']}") + "`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、{freq}调仓、买入持有｜"
        f"参与因子 {meta['n_factors']} 个",
        f"> 参照窗 {meta['windows']['reference'][0]} ~ {meta['windows']['reference'][1]}｜"
        f"独立窗 {meta['windows']['under_test'][0]} ~ {meta['windows']['under_test'][1]}"
        "（**样本内**）",
        "> `promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
        f"- {ov_['text']}",
        f"- 参照窗：卖出 {w_ref['blocked']['sells']} 票·次，开盘被挡 "
        f"{w_ref['blocked']['blocked_n']}（{w_ref['blocked']['value_rate']:.2%} 金额），"
        f"carry 后 16bp {_pct(w_ref['stats']['carry']['alpha_annual_16bp'])}"
        f"（较 base {_pct(w_ref['diff_vs_base']['carry']['alpha_16bp'])}）；"
        f"收盘顺延还能救回 {w_ref['blocked']['close_rescuable_n']} 票。",
        f"- 独立窗：卖出 {w_und['blocked']['sells']} 票·次，开盘被挡 "
        f"{w_und['blocked']['blocked_n']}（{w_und['blocked']['value_rate']:.2%} 金额），"
        f"carry 后 16bp {_pct(w_und['stats']['carry']['alpha_annual_16bp'])}"
        f"（较 base {_pct(w_und['diff_vs_base']['carry']['alpha_16bp'])}）；"
        f"收盘顺延还能救回 {w_und['blocked']['close_rescuable_n']} 票。",
        f"- 被挡的构成（两窗合计）：停牌 "
        f"{w_ref['blocked']['categories']['停牌'] + w_und['blocked']['categories']['停牌']}、"
        f"一字跌停 {w_ref['blocked']['categories']['一字跌停'] + w_und['blocked']['categories']['一字跌停']}、"
        f"跌停开盘 {w_ref['blocked']['categories']['跌停开盘'] + w_und['blocked']['categories']['跌停开盘']} 票·次。",
        (f"- **样本里 {sum(w['blocked']['sells'] for w in payload['windows'].values())} 票·次卖出一次都没撞上**"
         f"（全窗开盘跌停率 "
         f"{w_ref['event_base']['open_limit_rate']:.3%} / {w_und['event_base']['open_limit_rate']:.3%}，"
         f"卖出只发生在 {w_ref['periods']}/{w_und['periods']} 个调仓日）："
         "结论是「这两窗上卖端约束可忽略」，"
         "不是「机制上永远可忽略」——事件底频低但非零，撞上一次的代价就是本脚本量出来的那条。"
         if (w_ref['blocked']['blocked_n'] + w_und['blocked']['blocked_n']) == 0 else
         "- 有实挡事件：按三口径/替代代价两表读，不要用「金额占比小」一句带过。"),
    ]
    # 逐条实挡明细：只在真被挡时列，别让读者自己去逐期表里翻
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        for r in w["per_period"]:
            if r["blocked_n"]:
                cats = "/".join(k for k, v in r["categories"].items() if k != "可卖" and v)
                lag = w["lags"].get("mean_lag")
                lines.append(
                    f"- 实挡明细：{w['label']} {r['decision']}→{r['exec']} 卖出 {r['n_sells']} 票·次，"
                    f"开盘被挡 {r['blocked_n']}（{cats or '—'}），占当期卖出金额 "
                    f"{r['blocked_share']:.2%}；carry 口径 {_num(lag)} 个交易日后清掉。")
    lines += [
        "",
        "## 守门（任一不过，下面的数字都不许读）",
        "",
        "| 窗口 | 项目 | 本脚本 | 落盘锚点 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        ctl, g = w["control"], w["picks_guard"]
        lines += [
            f"| {w['label']} | 收盘口径 双边换手 | {ctl['turnover_got']:.4f} | "
            f"{ctl['turnover_expected']:.4f} | {ctl['turnover_diff']:.6f} | "
            f"{'PASS' if ctl['checks']['turnover'] else 'BLOCKED'} |",
            f"| {w['label']} | 收盘口径 16bp 后年化超额 | {_pct(ctl['alpha_got'])} | "
            f"{_pct(ctl['alpha_expected'])} | {ctl['alpha_diff']:.2e} | "
            f"{'PASS' if ctl['checks']['alpha_16bp'] else 'BLOCKED'} |",
            f"| {w['label']} | n_months / 调仓期数 | {ctl['n_months_got']} / {ctl['periods_got']} | "
            f"{ctl['n_months_expected']} / {ctl['periods_expected']} | "
            f"{'0' if ctl['checks']['n_months'] and ctl['checks']['periods'] else '不一致'} | "
            f"{'PASS' if ctl['checks']['n_months'] and ctl['checks']['periods'] else 'BLOCKED'} |",
            f"| {w['label']} | 逐期名单 30/30 一致 | {g['periods']} 期"
            f"{('；' + '、'.join(g['mismatch'][:2])) if g['mismatch'] else ''} | — | — | "
            f"{'PASS' if g['ok'] else 'BLOCKED'} |",
            f"| {w['label']} | base 引擎逐位复现 exec_open 开盘曲线 | "
            f"{'一致' if w['engine_ok'] else '不一致'} | — | — | "
            f"{'PASS' if w['engine_ok'] else 'BLOCKED'} |",
        ]
    bj = payload["anchor_files"]
    if bj.get("available"):
        names = ("`exec_open_2026.json` / `exec_open_2024.json`" if meta.get("period", 1) == 1
                 else "`quarterly_cost_grid_2026.json`(p=3) / `bootstrap_diff_indep_2026.json`(quarterly)")
        lines += ["", f"- 落盘 {names} "
                  f"{'仍与锚点一致' if bj['consistent'] else '**已与锚点不一致**（报告被重跑过，锚点需复核）'}。"]
    lines += [
        "",
        "## 卖出被挡的比例（base 口径下的「本应卖出」清单，按开盘判定）",
        "",
        "| 窗口 | 卖出票·次 | 开盘被挡 | 票·次占比 | 被挡金额占比 | 停牌 | 一字跌停 | 跌停开盘 | 收盘仍卖不掉 | 收盘可救回 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        b = w["blocked"]
        lines.append(
            f"| {w['label']} | {b['sells']} | {b['blocked_n']} | {b['name_rate']:.2%} | "
            f"{b['value_rate']:.2%} | {b['categories']['停牌']} | "
            f"{b['categories']['一字跌停']} | {b['categories']['跌停开盘']} | "
            f"{b['close_blocked_n']} | {b['close_rescuable_n']} |")
    lines += [
        "",
        "「金额占比」= 被挡卖出金额 / 当期全部卖出金额，按开盘市值加权；票·次占比按只数，"
        "两只口径分开报，避免用「票数少」掩盖大仓位被卡。",
        "",
        "## 事件基数（证明「零被挡」是样本没撞上，不是检测器没开）",
        "",
        "| 窗口 | 上市后格子 | 开盘跌停 | 一字跌停 | 上市后缺价(停牌) | 开盘跌停率 | 停牌率 | 持有期内非卖出日跌停 | 卖出日被挡 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        e = w["event_base"]
        lines.append(
            f"| {w['label']} | {e['cells']} | {e['open_limit']} | {e['one_word']} | "
            f"{e['suspended']} | {e['open_limit_rate']:.3%} | {e['suspended_rate']:.3%} | "
            f"{e['held_open_limit_non_exec']}（一字 {e['held_one_word_non_exec']}） | "
            f"{w['blocked']['blocked_n']} |")
    lines += [
        "",
        "读法：开盘跌停率是「任意股票×任意交易日」的底频；卖出只有 "
        f"{sum(w['blocked']['sells'] for w in payload['windows'].values())} 票·次、"
        f"又集中在{freq}调仓的首个交易日，撞上的期望次数本来就不到 1 次。持有期内（非卖出日）"
        "确实出现过跌停，但那天没有卖出指令，不构成「卖不掉」。",
    ]
    lines += [
        "",
        "## 三口径对比（同名单、同成本公式，只改卖出腿）",
        "",
        "| 窗口 | 口径 | 双边换手 | 16bp 后 | t | 27.2bp/轮后 | t | 打平点 bp | 最大回撤(16bp) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    mode_labels = dict(MODES)
    mode_labels["close"] = "收盘成交（守门）"
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        rows = [("close", w["close"])] + [(m, w["stats"][m]) for m, _ in MODES]
        for mode, st in rows:
            lines.append(
                f"| {w['label']} | {mode_labels[mode]} | {st['turnover_sum']:.4f} | "
                f"{_pct(st['alpha_annual_16bp'])} | {_tn(st['t_stat_16bp'])} | "
                f"{_pct(st['alpha_annual_27_2bp'])} | {_tn(st['t_stat_27_2bp'])} | "
                f"{st['breakeven_bp']} | {_pct(st['max_dd'])} |")
    lines += [
        "",
        "> 口径注记（q-226）：本表 27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|（0.0013615，q-190 现状口径）；"
        "「27.2bp 差」是按同一单位算的差值，不是旧乘子列。",
        "",
        "## 替代代价（相对 base「卖出永远成交」）",
        "",
        "| 窗口 | 口径 | 16bp 差 | 27.2bp 差 | 相对收盘口径 16bp 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        for mode in ("carry", "defer_close"):
            d = w["diff_vs_base"][mode]
            lines.append(f"| {w['label']} | {mode_labels[mode]} | {_pct(d['alpha_16bp'])} | "
                         f"{_pct(d['alpha_27_2bp'])} | {_pct(d['vs_close_16bp'])} | "
                         f"{w['verdict']['text'] if mode == 'carry' else '—'} |")
    lines += [
        "",
        "## 卡住仓位的清仓时滞（carry 口径）",
        "",
        "| 窗口 | 被挡票·次 | 次日卖掉 | 窗口内清完 | 到窗末仍未清 | 平均时滞(交易日) | 最长时滞 |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        lg = w["lags"]
        lines.append(f"| {w['label']} | {w['blocked']['blocked_n']} | {lg['next_day']} | "
                     f"{lg['cleared']} | {lg['never']} | {_num(lg['mean_lag'])} | "
                     f"{_num(lg['max_lag'])} |")
    lines += [
        "",
        "到窗末仍未清的仓位按最后市值留在组合里（真实现金流里就是卖不掉），"
        "不是脚本丢数据；这些票的后续涨跌会一直计在净值上。",
        "",
        "## 逐期卖出明细",
        "",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        lines += [
            f"### {w['label']}",
            "",
            "| 决策日 | 执行日 | 卖出票数 | 被挡(开盘) | 被挡金额占比 | 停牌/一字/跌停开盘 | 收盘仍挡 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in w["per_period"]:
            cats = r["categories"]
            lines.append(
                f"| {r['decision']} | {r['exec']} | {r['n_sells']} | {r['blocked_n']} | "
                f"{r['blocked_share']:.2%} | {cats['停牌']}/{cats['一字跌停']}/{cats['跌停开盘']} | "
                f"{r['close_blocked_n']} |")
        lines.append("")
    lines += [
        "## 口径与限制",
        "",
        "- 只给**卖出腿**加约束：选票、持有期、成本公式、基准、窗口都没动；买入价仍是"
        "「决策日收盘 → 次一交易日开盘」的 T+1 路径。",
        "- 跌停判定用「当日价 / 前收 − 1 ≤ −(板块幅度 − 0.2pp)」，吸收复权与两位小数取整；"
        "一字要求最高价也在跌停位（全天没打开）。",
        "- 成本两档：16bp/单位（旧假设）与 13.615bp/单位（q-190 归一后现状 = 27.2bp/轮买卖）；"
        "表里写「27.2bp/轮后」，不是旧列那种把轮买卖当每单位的写法。",
        "- 首期建仓没有卖出（sells=0），票·次自然比调仓期数少一期的量；停牌按「上市后缺价」计。",
        "- **ST 票漏判**：面板没有 ST 标记，ST 的 5% 跌停会被当成「没跌停、可卖」，"
        "被挡比例因此偏低；新股上市初期无涨跌幅限制也按板块幅度处理，同样偏保守。",
        "- 停牌判定用 `volume<=0` 或当日缺价；长期停牌票在收盘口径里本来就被价格矩阵跳过，"
        "两套口径的差别只在「当期卖出」这一腿。",
        "- 卖出被挡时没有假设「打折卖给别人」：仓位原值留着，后续交易日开盘再试；"
        "这比真实更乐观（真实里还有排队、部分成交、冲击成本）。",
        "- 两窗都是**样本内 / 非前瞻**；"
        f"{freq}档 n_months={meta.get('n_months_pairs', '—')}、"
        f"实际调仓 {meta.get('rebalances', '—')} 次、t 远低于 1.96，差异只能当工程"
        "口径读，不能当 alpha 读。**`promotion_allowed=false`。**",
        "",
    ]
    if not payload["gates_ok"]:
        lines += ["> BLOCKED：守门未过（收盘口径或引擎对账失败），以上对比作废。", ""]
    return "\n".join(lines)


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str = "data", top_n: int = ov.TOP_N, period: int = PERIOD) -> dict[str, Any]:
    period = max(1, int(period))
    panel_ref, n_codes_ref = hb.load_panel(data_dir, top_n)
    mkt_ref = hb.Market.from_panel(panel_ref)
    raw = ov.load_raw_panel(ov.load_universe(ov.UNIVERSE_N, data_dir), data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")
    built = qw.build_window(raw, items, *qw.WINDOW_UNDER_TEST, top_n)
    windows_panel = {"reference": (panel_ref, mkt_ref, n_codes_ref),
                     "under_test": (built["panel"], built["mkt"], built["n_codes"])}

    windows: dict[str, dict[str, Any]] = {}
    for tag, (panel, mkt, n_codes) in windows_panel.items():
        # 基准固定月度再平衡（池内等权买入持有）：quarterly_cost_grid 的 bench_at 同口径，
        # 换成季度会把「策略降频」和「基准降频」混在一起，超额就不再是可比的。
        bench = {c: cc.buyhold_nav(panel, top_n=n_codes, unit_cost=c, period=1)
                 for c in (BASELINE_COST, CURRENT_COST)}
        w = run_window(tag, panel, mkt, bench, top_n, period=period)
        w["n_codes"] = n_codes
        windows[tag] = w

    gates_ok = all(w["control"]["ok"] and w["engine_ok"] for w in windows.values())
    overall = overall_verdict(windows) if gates_ok else {
        "code": "blocked", "text": "守门未过（收盘口径或引擎对账失败），不出结论。"}
    payload_rebalances = "/".join(str(w["periods"]) for w in windows.values())
    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/exec_sellability.py",
            "top_n": top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "period": period,
            "freq": freq_label(period),
            "rebalances": payload_rebalances,
            "n_months_pairs": "/".join(str(w["close"]["n_months"]) for w in windows.values()),
            "windows": {tag: list(w["window"]) for tag, w in windows.items()},
            "costs_bp": [BASELINE_COST * 10000, round(CURRENT_COST * 1e4, 3)],
            "cost_note": "16bp/单位对照旧假设；13.615bp/单位 = 27.2bp/轮买卖（q-190 归一后现状口径）",
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limit_tol": LIM_TOL,
            "limitations": [
                "两窗都是样本内：参照窗是既有 OOS 验证段但因子已被看过，独立窗正是因子被挑出来时用的区间。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "ST 的 5% 跌停没有标记、按主板 10% 处理，被挡比例偏低。",
                "卖出被挡时只模型「继续持有/顺延收盘」，不含排队与部分成交，仍偏乐观。",
                "成本是线性「每单位换手 × bp」，不含大单冲击。",
                f"{freq_label(period)}档实际调仓 {payload_rebalances} 次：换仓次数少，"
                "单次被挡对区间净值的影响权重更大，读差值时别把 1~2 次事件当稳定规律。"
                if period != 1 else "月度档每月调仓，单次卖出被挡只影响当期一个月。",
                "promotion_allowed=false；不得作为晋升或实盘依据。",
            ],
        },
        "gates_ok": gates_ok,
        "windows": windows,
        "overall": overall,
        "anchor_files": anchor_files_view(period),
    }
    payload["conclusion"] = [
        overall["text"],
        " | ".join(f"{w['label']}：被挡 {w['blocked']['blocked_n']}/{w['blocked']['sells']}"
                   f"（{w['blocked']['value_rate']:.2%} 金额），carry 16bp 差 "
                   f"{_pct(w['diff_vs_base']['carry']['alpha_16bp'])}" for w in windows.values()),
        "样本内、非前瞻，promotion_allowed=false。",
    ]
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="卖出端可执行性：跌停/一字/停牌与替代代价")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--period", type=int, default=PERIOD, choices=(1, 3),
                        help="调仓间隔（月）：1=月度（默认），3=季度")
    parser.add_argument("--md-out", default=None,
                        help="缺省按 period 选：月度 exec_sellability_2026.md，季度 *_quarterly_2026.md")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)
    period = max(1, int(args.period))
    md_out = Path(args.md_out) if args.md_out else (DEFAULT_MD if period == 1 else DEFAULT_MD_Q)
    json_out = Path(args.json_out) if args.json_out else (
        DEFAULT_JSON if period == 1 else DEFAULT_JSON_Q)

    payload = run(args.data_dir, args.top_n, period=period)
    md_out.write_text(render(payload), encoding="utf-8")
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"总判定：{'PASS' if payload['gates_ok'] else 'BLOCKED'}｜{payload['overall']['code']}｜"
          f"{payload['overall']['text']}", flush=True)
    print(f"写入 {md_out} / {json_out}", flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
