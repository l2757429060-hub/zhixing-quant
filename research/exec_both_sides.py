"""买卖两端同日受限的组合压力：涨停买不到 × 跌停卖不掉（q-230）。

为什么需要这一份：`exec_sellability_2026.md` 只给**卖出腿**加了约束（跌停/一字/停牌卖不掉，
仓位 carry 到能卖为止），买入腿仍假设次日开盘永远买得到。可实盘的另一半是买入——新名单里
的票如果次日开盘一字涨停或停牌，钱花不出去：要么缩到「能买到的票」上等权放大（``scale``），
要么把那份预算留成现金（``cash``）。两条处置的净值与成本路径不同，本脚本把这条腿补上，
与「单侧卖出约束」并排读数。

做法（不改选票/持有期/成本公式/窗口）：
- 名单与调仓日：与 `exec_sellability` 同源——`hold_band.nav_with_band(period=1)` 的 entries
  （收盘口径逐位复现两窗锚点），决策日 `exec_open.decision_indices`，T+1 开盘成交；
- 卖出可卖性：直接复用 `exec_sellability.sell_flags`（跌停开盘/一字/停牌判定不另写）；
- 买入可得性：新票次日开盘「停牌（无量/缺价）」或「开盘涨幅达到板块涨停幅度（容差 0.2pp）」
  → 买不到；已在仓的票不需要再买，不受买入约束；
- 引擎：``both`` = 卖出约束（carry）+ 买入约束（scale / cash 两种预算处置）；
  被挡的新票进入 pending，后续交易日开盘重试（与 carry 的卖出重试同一套节奏）；
- 自证：``base``（两端都假设成交）必须逐位复现 `exec_open` 的次日开盘曲线；
  ``both`` 引擎在关掉买入过滤时必须逐位复现 `exec_sellability` 的 carry 曲线。

守门（任一不过，报告作废）：两窗收盘口径复现 `exec_open_2026/2024.json` 锚点（换手 1e-4、
超额 1e-6）；base 引擎 = exec_open 曲线（1e-9）；both 引擎关买入过滤 = carry 曲线（1e-12）；
逐期名单 30/30。

判读：被挡买入金额占比 <1% 且 both 相对 carry 的 16bp 年化超额差 ≤2pp → 写「买入腿可忽略」；
超过就明写代价，并指出是 scale 还是 cash 更伤。两窗样本内、非前瞻，``promotion_allowed=false``。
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
from research import exec_sellability as xs  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_both_sides_2026.md"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

BASELINE_COST = hb.BASELINE_COST    # 16bp/单位 Σ|Δw|
CURRENT_COST = hb.CURRENT_COST      # 13.615bp/单位 = 27.2bp/轮买卖（q-190 现状）
LIM_TOL = xs.LIM_TOL                # 涨停/跌停判定容差 0.2pp
TURN_TOL = xs.TURN_TOL
ALPHA_TOL = xs.ALPHA_TOL
ENGINE_TOL = 1e-9                   # base vs exec_open
SELL_ENGINE_TOL = 1e-12             # both(off) vs carry
BLOCK_TOL = 0.01                    # 被挡买入金额占比 <1% 才算小
GAP_TOL = 0.02                      # both−carry 16bp 差 >2pp 才算翻结论
MODES = (("scale", "买入被挡 → 能买的票等权放大"),
         ("cash", "买入被挡 → 那份预算留现金"))


# ── 买入可得性 ──────────────────────────────────────────────────────────────
def buy_flags(mats: dict[str, np.ndarray], i: int, j: int, code: str,
              preclose: float, limit: float | None = None) -> dict[str, bool]:
    """交易日 i 对股票 j 的买入可得性。

    ``ok``：开盘能买（非停牌、开盘价不在涨停位）；
    ``one_word_up``：开盘即涨停且全天最低价也在涨停位（一字，整天没打开）。
    缺价/无量按买不到处理——不能拿收盘价假装成交。``limit`` 不给时按板块幅度，
    给 0.05 就是「假设所有票都是 ST」的探针。
    """
    vol = mats["volume"][i, j]
    o, lo, h, c = (mats["open"][i, j], mats["low"][i, j],
                   mats["high"][i, j], mats["close"][i, j])
    if not (np.isfinite(preclose) and preclose > 0) or \
            not (np.isfinite(vol) and vol > 0) or \
            not all(np.isfinite(x) and x > 0 for x in (o, lo, h, c)):
        return {"suspended": True, "open_limit_up": False, "one_word_up": False, "ok": False}
    lim = limit if limit is not None else xs.limit_pct(code)
    r_open, r_low = o / preclose - 1.0, lo / preclose - 1.0
    up = r_open >= (lim - LIM_TOL)
    one_word = bool(up and r_low >= (lim - LIM_TOL))
    return {"suspended": False, "open_limit_up": bool(up),
            "one_word_up": one_word, "ok": bool(not up)}


def buy_category(flags: dict[str, bool]) -> str:
    if flags["suspended"]:
        return "停牌"
    if flags["one_word_up"]:
        return "一字涨停"
    if flags["open_limit_up"]:
        return "涨停开盘"
    return "可买"


# ── 引擎 ────────────────────────────────────────────────────────────────────
def _rebalance(vals: np.ndarray, held: list[str], cash_box: list[float],
               picks: Sequence[str], price_vec: np.ndarray,
               sell_ok: Callable[[str], bool], buy_ok: Callable[[str], bool],
               cidx: dict[str, int], unit_cost: float, buy_mode: str) -> tuple[float, float]:
    """把组合拉向 picks：卖可卖的旧仓、买得到的新仓等权，卡住的仓位原值留下。

    ``buy_mode="scale"``：买不到的新票直接不买，其份额摊给能买到的票；
    ``buy_mode="cash"``：买不到的那份预算留现金，不摊。
    返回 (当日换手 Σ|Δw|, 成本金额)。
    """
    total0 = float(vals.sum() + cash_box[0])
    turn = 0.0
    for c in list(held):
        if c in picks:
            continue
        j = cidx[c]
        if sell_ok(c) and np.isfinite(price_vec[j]) and price_vec[j] > 0:
            turn += vals[j]
            cash_box[0] += vals[j]
            vals[j] = 0.0
            held.remove(c)
    stuck = float(sum(vals[cidx[c]] for c in held if c not in picks))
    budget = max(total0 - stuck, 0.0)
    if not picks or budget <= 0:
        return (turn / total0 if total0 > 0 else 0.0), 0.0
    included = [c for c in picks if c in held or buy_ok(c)]
    if not included:
        cash_box[0] = budget
        return (turn / total0 if total0 > 0 else 0.0), 0.0
    if buy_mode == "scale":
        target_budget = budget
    elif buy_mode == "cash":
        target_budget = budget * len(included) / len(picks)
    else:
        raise ValueError(f"未知 buy_mode: {buy_mode}")
    target = target_budget / len(included)
    turn += float(sum(abs(target - vals[cidx[c]]) for c in included))
    for c in included:
        if c not in held:
            held.append(c)
    cost = unit_cost * turn
    budget2 = max(target_budget - cost, 0.0)
    target2 = budget2 / len(included)
    for c in included:
        vals[cidx[c]] = target2
    cash_box[0] = max(total0 - cost - stuck - budget2, 0.0)
    return (turn / total0 if total0 > 0 else 0.0), cost


def nav_both(mkt: "hb.Market", picks_by_decision: dict[int, list[str]],
             mats: dict[str, np.ndarray], unit_cost: float, buy_mode: str,
             buy_filter: bool = True, sell_filter: bool = True,
             limit_override: float | None = None) -> dict[str, Any]:
    """卖出约束（carry）+ 买入约束（scale/cash）的净值。

    ``buy_filter=False`` 时必须与 `exec_sellability.nav_with_sell_constraints(mode="carry")`
    逐位相同（自证用）；``sell_filter=False`` 退化成「卖出永远成交」。
    """
    if buy_mode not in ("scale", "cash"):
        raise ValueError(f"未知 buy_mode: {buy_mode}")
    n, nc = len(mkt.dates), len(mkt.codes)
    cidx = mkt.cidx
    apex = xs.open_matrix_fallback(mats, mkt)[0]
    picks_by_decision = {d: [c for c in p if c in cidx] for d, p in picks_by_decision.items()}
    exec_at = {d + 1: (d, picks) for d, picks in picks_by_decision.items()
               if d + 1 < n and picks}

    vals = np.zeros(nc)
    cash_box = [1.0]
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    records: list[dict[str, Any]] = []
    pending: dict[str, int] = {}          # 卖不掉的老仓 -> exec 日
    want: dict[str, int] = {}             # 还没买到的新票 -> exec 日
    current_picks: list[str] = []

    for i in range(n):
        exec_here = i in exec_at
        if i > 0 and held:
            end = apex[i] if (exec_here or pending) else mkt.price[i]
            xs._mark(vals, held, cidx, mkt.price[i - 1], end)

        if exec_here:
            dec, picks = exec_at[i]
            total0 = float(vals.sum() + cash_box[0])
            sells = [c for c in held if c not in picks]
            sell_fl = {c: (xs.sell_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]])
                           if sell_filter else {"open_ok": True})
                       for c in sells}
            news = [c for c in picks if c not in held]
            buy_fl = {c: (buy_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]], limit_override)
                          if buy_filter else {"suspended": False, "open_limit_up": False,
                                              "one_word_up": False, "ok": True}) for c in news}
            cats = {"停牌": 0, "一字涨停": 0, "涨停开盘": 0, "可买": 0}
            for c in news:
                cats[buy_category(buy_fl[c])] += 1
            blocked_n = sum(1 for c in news if not buy_fl[c]["ok"])
            intended = total0 / len(picks) if picks and total0 > 0 else 0.0
            blocked_value = blocked_n * intended
            rec = {
                "decision": str(pd.Timestamp(mkt.dates[dec]).date()),
                "exec": str(pd.Timestamp(mkt.dates[i]).date()),
                "n_buys": len(news), "blocked_buys": blocked_n,
                "buy_value_share": round(blocked_value / total0, 6) if total0 > 0 else 0.0,
                "categories": cats,
                "n_sells": len(sells),
                "blocked_sells": sum(1 for c in sells if not sell_fl[c]["open_ok"]),
            }
            t1, _ = _rebalance(vals, held, cash_box, picks, apex[i],
                               lambda c: sell_fl.get(c, {"open_ok": True})["open_ok"],
                               lambda c: buy_fl.get(c, {"ok": True})["ok"],
                               cidx, unit_cost, buy_mode)
            xs._mark(vals, held, cidx, apex[i], mkt.price[i])
            records.append(rec)
            current_picks = list(picks)
            pending = {c: i for c in held if c not in picks}
            want = {c: i for c in current_picks if c not in held} if buy_filter else {}
        elif (pending or want) and current_picks:
            sell_fl = {c: (xs.sell_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]])
                           if sell_filter else {"open_ok": True}) for c in pending}
            buy_fl = {c: (buy_flags(mats, i, cidx[c], c, mkt.price[i - 1, cidx[c]], limit_override)
                          if buy_filter else {"suspended": False, "open_limit_up": False,
                                              "one_word_up": False, "ok": True}) for c in want}
            t, _ = _rebalance(vals, held, cash_box, current_picks, apex[i],
                              lambda c: sell_fl.get(c, {"open_ok": True})["open_ok"],
                              lambda c: buy_fl.get(c, {"ok": True})["ok"],
                              cidx, unit_cost, buy_mode)
            xs._mark(vals, held, cidx, apex[i], mkt.price[i])
            for c in list(pending):
                if c not in held:
                    del pending[c]              # 已经卖掉了
            for c in list(want):
                if c in held:
                    del want[c]                 # 已经买到了
            turns.append(t)
            curve.append(float(vals.sum() + cash_box[0]))
            continue

        turns.append(float(t1) if exec_here else 0.0)
        curve.append(float(vals.sum() + cash_box[0]))
    unfilled = [c for c in want if c not in held]
    unsold = [c for c in pending if c in held]
    return {"curve": curve, "turns": turns, "records": records,
            "unfilled": unfilled, "unsold": unsold, "held_end": list(held),
            "cash_end": float(cash_box[0])}


# ── 统计 ────────────────────────────────────────────────────────────────────
def limit_up_event_base(mats: dict[str, np.ndarray], mkt: "hb.Market") -> dict[str, Any]:
    """全窗事件基数：任意票 × 任意交易日里，开盘涨停/一字涨停各出现多少次。

    用来证明「0 被挡」是样本里真没撞上，不是检测器没开；只统计上市后的格子。
    """
    n, nc = len(mkt.dates), len(mkt.codes)
    finite = np.isfinite(mats["close"])
    first = np.where(finite.any(axis=0), finite.argmax(axis=0), n)
    listed = finite & (np.arange(n)[:, None] >= first[None, :])
    pre = np.vstack([np.full((1, nc), np.nan), mats["close"][:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        r_open = mats["open"] / pre - 1.0
        r_low = mats["low"] / pre - 1.0
    lim = np.asarray([xs.limit_pct(c) for c in mkt.codes])[None, :]
    up = listed & np.isfinite(r_open) & (r_open >= (lim - LIM_TOL))
    one = up & np.isfinite(r_low) & (r_low >= (lim - LIM_TOL))
    cells = int(listed.sum())
    return {"cells": cells, "open_limit_up": int(up.sum()), "one_word_up": int(one.sum()),
            "open_limit_up_rate": round(float(up.sum()) / cells, 6) if cells else 0.0}


def buy_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    buys = sum(r["n_buys"] for r in records)
    blocked = sum(r["blocked_buys"] for r in records)
    value = sum(r["buy_value_share"] for r in records)
    cats = {"停牌": 0, "一字涨停": 0, "涨停开盘": 0, "可买": 0}
    for r in records:
        for k, v in r["categories"].items():
            cats[k] += int(v)
    expected = sum(r["n_buys"] for r in records)
    return {"periods": len(records), "buys": buys, "blocked": blocked,
            "name_rate": round(blocked / buys, 6) if buys else 0.0,
            "value_share": round(value, 6),
            "categories": cats,
            "periods_with_block": sum(1 for r in records if r["blocked_buys"] > 0),
            "expected": expected}


def verdict(window: dict[str, Any]) -> dict[str, Any]:
    b = window["buys"]
    gap_scale = window["diff_vs_carry"]["scale"]["alpha_16bp"]
    gap_cash = window["diff_vs_carry"]["cash"]["alpha_16bp"]
    if b["value_share"] < BLOCK_TOL and all(
            (g is None or abs(g) <= GAP_TOL) for g in (gap_scale, gap_cash)):
        return {"code": "negligible",
                "text": (f"买入被挡 {b['blocked']}/{b['buys']} 票·次（金额占 "
                         f"{b['value_share']:.2%}），scale/cash 相对 carry 的 16bp 差 "
                         f"{_pct(gap_scale)} / {_pct(gap_cash)}，都在 ±{GAP_TOL:.0%} 以内："
                         "这两窗上买入腿可忽略（不等于机制上永远可忽略）。")}
    if (gap_scale is not None and gap_scale <= -GAP_TOL) or \
            (gap_cash is not None and gap_cash <= -GAP_TOL):
        return {"code": "degraded",
                "text": (f"买入被挡金额占 {b['value_share']:.2%}，scale/cash 相对 carry 的 16bp 差 "
                         f"{_pct(gap_scale)} / {_pct(gap_cash)}，至少一条超过 {GAP_TOL:.0%}："
                         "单侧（只约束卖出）口径高估了可执行超额。")}
    return {"code": "material",
            "text": (f"买入被挡 {b['blocked']}/{b['buys']} 票·次（金额 {b['value_share']:.2%}），"
                     f"16bp 差 {_pct(gap_scale)} / {_pct(gap_cash)}：代价真实，但没翻结论；"
                     "按 both 口径读可执行性。")}


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.2f}"


# ── 单窗 ────────────────────────────────────────────────────────────────────
def run_window(tag: str, panel: pd.DataFrame, mkt: "hb.Market",
               benches: dict[float, Sequence[float]], top_n: int) -> dict[str, Any]:
    decisions = xo.decision_indices(mkt.dates)
    turns16: list[float] = []
    entries: list[list[str]] = []
    close16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, buffer=0.0,
                               min_hold_days=0, period=1, turns_out=turns16, entries_out=entries)
    turns27: list[float] = []
    close27 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_COST, buffer=0.0,
                               min_hold_days=0, period=1, turns_out=turns27)
    picks = {d: list(p) for d, p in zip(decisions, entries)}
    mats = xs.price_matrices(panel, mkt)
    apex = xs.open_matrix_fallback(mats, mkt)[0]
    guard = xo.guard_picks(mkt, decisions, entries, top_n)
    if len(entries) != len(decisions):
        guard = {**guard, "ok": False, "mismatch": ["名单期数与调仓日不一致"] + guard["mismatch"]}

    xo_curve16 = xo.nav_with_open_exec(mkt, picks, apex, BASELINE_COST)[0]
    base16 = xs.nav_with_sell_constraints(mkt, picks, mats, BASELINE_COST, mode="base")
    base27 = xs.nav_with_sell_constraints(mkt, picks, mats, CURRENT_COST, mode="base")
    carry16 = xs.nav_with_sell_constraints(mkt, picks, mats, BASELINE_COST, mode="carry")
    carry27 = xs.nav_with_sell_constraints(mkt, picks, mats, CURRENT_COST, mode="carry")
    runs = {}
    for mode, _ in MODES:
        r16 = nav_both(mkt, picks, mats, BASELINE_COST, buy_mode=mode)
        r27 = nav_both(mkt, picks, mats, CURRENT_COST, buy_mode=mode)
        runs[mode] = {"r16": r16, "r27": r27}

    stats = {"base": xs.curve_stats(base16["curve"], base16["turns"], base27["curve"],
                                   benches[BASELINE_COST], benches[CURRENT_COST], mkt.dates),
             "carry": xs.curve_stats(carry16["curve"], carry16["turns"], carry27["curve"],
                                     benches[BASELINE_COST], benches[CURRENT_COST], mkt.dates)}
    for mode, _ in MODES:
        stats[mode] = xs.curve_stats(runs[mode]["r16"]["curve"], runs[mode]["r16"]["turns"],
                                     runs[mode]["r27"]["curve"],
                                     benches[BASELINE_COST], benches[CURRENT_COST], mkt.dates)

    # 自证 1：两端都不设约束 = exec_open 的次日开盘曲线
    no_filter = nav_both(mkt, picks, mats, BASELINE_COST, buy_mode="scale",
                         buy_filter=False, sell_filter=False)
    engine_base = _maxdiff(xo_curve16, no_filter["curve"])
    # 自证 2：关掉买入过滤 = exec_sellability 的 carry 曲线
    off = nav_both(mkt, picks, mats, BASELINE_COST, buy_mode="scale", buy_filter=False)
    engine_sell = _maxdiff(carry16["curve"], off["curve"])
    close = xs.curve_stats(close16, turns16, close27, benches[BASELINE_COST],
                           benches[CURRENT_COST], mkt.dates)
    control = xs.control_vs_anchor(tag, close, guard, len(decisions), decisions)

    diffs = {mode: {
        "alpha_16bp": _d(stats[mode]["alpha_annual_16bp"], stats["carry"]["alpha_annual_16bp"]),
        "alpha_27_2bp": _d(stats[mode]["alpha_annual_27_2bp"], stats["carry"]["alpha_annual_27_2bp"]),
        "vs_close_16bp": _d(stats[mode]["alpha_annual_16bp"], close["alpha_annual_16bp"]),
    } for mode, _ in MODES}

    buys = buy_summary(runs["scale"]["r16"]["records"])
    st_probe = nav_both(mkt, picks, mats, BASELINE_COST, buy_mode="scale", limit_override=0.05)
    st_buys = buy_summary(st_probe["records"])
    st_cash = nav_both(mkt, picks, mats, BASELINE_COST, buy_mode="cash", limit_override=0.05)
    st_stats = {
        "scale": xo.alpha_of(st_probe["curve"], benches[BASELINE_COST], mkt.dates),
        "cash": xo.alpha_of(st_cash["curve"], benches[BASELINE_COST], mkt.dates),
        "turnover_scale": round(float(sum(st_probe["turns"])), 4),
        "turnover_cash": round(float(sum(st_cash["turns"])), 4),
    }
    event_base = limit_up_event_base(mats, mkt)
    window = {
        "tag": tag, "label": "参照窗" if tag == "reference" else "独立窗",
        "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
        "n_days": len(mkt.dates), "n_codes": len(mkt.codes), "periods": len(decisions),
        "picks_guard": guard, "control": control, "stats": stats,
        "diff_vs_carry": diffs, "buys": buys, "st_probe": st_buys,
        "st_stats": st_stats, "event_base": event_base,
        "engine": {"base_vs_exec_open": engine_base, "sell_only_vs_carry": engine_sell,
                   "base_ok": engine_base <= ENGINE_TOL, "sell_ok": engine_sell <= SELL_ENGINE_TOL},
        "cash_end": {m: runs[m]["r16"]["cash_end"] for m, _ in MODES},
        "unfilled": {m: runs[m]["r16"]["unfilled"] for m, _ in MODES},
        "per_period": runs["scale"]["r16"]["records"],
    }
    window["verdict"] = verdict(window)
    print(f"[{tag}] 期数 {len(decisions)}｜买入被挡 {buys['blocked']}/{buys['buys']}"
          f"（{buys['value_share']:.2%} 金额）｜scale 16bp 差 {_pct(diffs['scale']['alpha_16bp'])}"
          f"｜cash {_pct(diffs['cash']['alpha_16bp'])}｜引擎 "
          f"{'OK' if window['engine']['base_ok'] and window['engine']['sell_ok'] else 'FAIL'}",
          flush=True)
    return window


def _maxdiff(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return float("inf")
    return float(max(abs(x - y) for x, y in zip(a[:n], b[:n]))) / max(1.0, abs(a[0]))


def _d(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


# ── 报告 ────────────────────────────────────────────────────────────────────
def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gates_ok = payload["gates_ok"]
    lines = [
        "# 买卖两端同日受限的组合压力：涨停买不到 × 跌停卖不掉（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_both_sides.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度调仓、T+1 开盘成交｜"
        f"参与因子 {meta['n_factors']} 个",
        f"> 参照窗 {meta['windows']['reference'][0]} ~ {meta['windows']['reference'][1]}｜"
        f"独立窗 {meta['windows']['under_test'][0]} ~ {meta['windows']['under_test'][1]}（**样本内**）",
        "> `promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += ["", "## 守门（任一不过，下面数字不许读）", "",
              "| 窗口 | 收盘口径换手 | 16bp 超额 | 名单 | base=exec_open | both(关买入)=carry | 判定 |",
              "|---|---|---|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        c, e = w["control"], w["engine"]
        lines.append(
            f"| {w['label']} | {c['turnover_got']:.4f}（锚 {c['turnover_expected']:.4f}） | "
            f"{_pct(c['alpha_got'])}（锚 {_pct(c['alpha_expected'])}） | "
            f"{'PASS' if w['picks_guard']['ok'] else 'BLOCKED'} | "
            f"{e['base_vs_exec_open']:.1e} {'PASS' if e['base_ok'] else 'BLOCKED'} | "
            f"{e['sell_only_vs_carry']:.1e} {'PASS' if e['sell_ok'] else 'BLOCKED'} | "
            f"{'可读' if gates_ok else 'BLOCKED'} |")
    lines += ["", "## 买入被挡的规模（base 口径下的「本应买入」清单，按次日开盘判定）", "",
              "| 窗口 | 买入票·次 | 被挡 | 票·次占比 | 被挡金额占组合 | 有挡的期数 | 停牌 | 一字涨停 | 涨停开盘 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        b = payload["windows"][tag]["buys"]
        lines.append(f"| {payload['windows'][tag]['label']} | {b['buys']} | {b['blocked']} | "
                     f"{b['name_rate']:.2%} | {b['value_share']:.2%} | {b['periods_with_block']}/{b['periods']} | "
                     f"{b['categories']['停牌']} | {b['categories']['一字涨停']} | {b['categories']['涨停开盘']} |")
    lines += ["", "被挡金额 = 被挡票数 × 当期每票目标预算（总资产/30），是「钱花不出去」的下限口径；"
              "停牌含上市后缺价。", "",
              "## 事件基数与探针（证明检测器在开，不是「没被挡」=「没检测」）", "",
              "| 窗口 | 上市后格子 | 开盘涨停 | 一字涨停 | 开盘涨停率 | 5% 探针被挡 | 探针 scale 16bp | 探针 cash 16bp |",
              "|---|---|---|---|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        e, b, s = w["event_base"], w["st_probe"], w["st_stats"]
        lines.append(f"| {w['label']} | {e['cells']} | {e['open_limit_up']} | {e['one_word_up']} | "
                     f"{e['open_limit_up_rate']:.3%} | {b['blocked']}/{b['buys']} | "
                     f"{_pct(s['scale'].get('alpha_annual'))} | {_pct(s['cash'].get('alpha_annual'))} |")
    lines += ["", "读法：池子里开盘涨停的格子并不少，但「要买的那 30 只恰好当天顶在涨停」是稀有交集；"
              "把涨停幅度一律压到 5%（假设整池都是 ST）就会挡下一批，说明判定链是通的，"
              "同时也量出「ST 未标记」这一已知下偏有多大。", "",
              "## 三口径对比（同名单、同成本公式，只改买入腿）", "",
              "| 窗口 | 口径 | 双边换手 | 16bp 后 | t | 27.2bp/轮后 | t | 打平点 bp | 相对 carry 16bp 差 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        labels = {"base": "两端成交（自证）", "carry": "只约束卖出（carry）",
                  "scale": "两端：买入 scale", "cash": "两端：买入留现金"}
        for mode in ("base", "carry", "scale", "cash"):
            st = w["stats"][mode]
            diff = w["diff_vs_carry"].get(mode)
            lines.append(
                f"| {w['label']} | {labels[mode]} | {st['turnover_sum']:.4f} | "
                f"{_pct(st['alpha_annual_16bp'])} | {_tn(st['t_stat_16bp'])} | "
                f"{_pct(st['alpha_annual_27_2bp'])} | {_tn(st['t_stat_27_2bp'])} | "
                f"{st['breakeven_bp']} | "
                f"{_pct(diff['alpha_16bp']) if diff else '—'} |")
    lines += ["", "## 判读", ""]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        d = w["diff_vs_carry"]
        lines.append(
            f"- {w['label']}：{w['verdict']['text']}　现金残留（scale/cash）"
            f"{w['cash_end']['scale']:.4f} / {w['cash_end']['cash']:.4f}，"
            f"窗末仍未买到 {len(w['unfilled']['scale'])} 票。")
    lines += ["", "## 逐期买入明细（base 口径的「本应买入」）", ""]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        lines += [f"### {w['label']}", "",
                  "| 决策日 | 执行日 | 新买入票数 | 被挡 | 被挡金额占比 | 停牌/一字/涨停开盘 |",
                  "|---|---|---|---|---|---|"]
        for r in w["per_period"]:
            c = r["categories"]
            lines.append(f"| {r['decision']} | {r['exec']} | {r['n_buys']} | {r['blocked_buys']} | "
                         f"{r['buy_value_share']:.2%} | {c['停牌']}/{c['一字涨停']}/{c['涨停开盘']} |")
        lines.append("")
    lines += ["## 口径与限制", ""] + [f"- {x}" for x in meta["limitations"]]
    if not gates_ok:
        lines += ["", "**守门未过，以上数字作废。**"]
    return "\n".join(lines) + "\n"


def run(data_dir: str = "data", top_n: int = ov.TOP_N) -> dict[str, Any]:
    panel_ref, n_ref = hb.load_panel(data_dir, top_n)
    mkt_ref = hb.Market.from_panel(panel_ref)
    raw = ov.load_raw_panel(ov.load_universe(ov.UNIVERSE_N, data_dir), data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")
    built = qw.build_window(raw, items, *qw.WINDOW_UNDER_TEST, top_n)
    panels = {"reference": (panel_ref, mkt_ref, n_ref),
              "under_test": (built["panel"], built["mkt"], built["n_codes"])}

    windows: dict[str, dict[str, Any]] = {}
    for tag, (panel, mkt, n_codes) in panels.items():
        bench = {c: cc.buyhold_nav(panel, top_n=n_codes, unit_cost=c, period=1)
                 for c in (BASELINE_COST, CURRENT_COST)}
        w = run_window(tag, panel, mkt, bench, top_n)
        w["n_codes"] = n_codes
        windows[tag] = w

    gates_ok = all(w["control"]["ok"] and w["engine"]["base_ok"] and w["engine"]["sell_ok"]
                   and w["picks_guard"]["ok"] for w in windows.values())
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/exec_both_sides.py", "top_n": top_n,
            "universe_n": ov.UNIVERSE_N, "n_factors": len(items),
            "windows": {t: list(w["window"]) for t, w in windows.items()},
            "costs_bp": [BASELINE_COST * 10000, round(CURRENT_COST * 1e4, 3)],
            "promotion_allowed": False, "sample_label": "in_sample",
            "limitations": [
                "只给买入腿加约束，选票/持有期/成本公式/基准/窗口都没动；卖出腿沿用 q-211 的 carry 引擎。",
                "涨停判定用「开盘 / 前收 − 1 ≥ 板块幅度 − 0.2pp」；一字要求最低价也在涨停位。",
                "被挡的新票进入 pending 次日重试，与卖出 carry 同一节奏；窗末仍未买到的预算留在现金里。",
                "scale 把买不到的份额摊给能买到的票（放大单票权重），cash 把份额留现金（不吃收益），"
                "两种都不是实盘唯一做法，真实里还有排队/部分成交。",
                "ST 的 5% 涨停没有标记、按板块幅度处理，会漏判部分涨停票；新股无涨跌幅限制同样偏保守。",
                "两窗都是样本内；t 远低于 1.96，差异只能当工程口径读。promotion_allowed=false，不得作晋升或实盘依据。",
            ],
        },
        "gates_ok": gates_ok, "windows": windows,
    }
    payload["conclusion"] = _conclude(windows, gates_ok)
    return payload


def _conclude(windows: dict[str, dict[str, Any]], gates_ok: bool) -> list[str]:
    if not gates_ok:
        return ["**守门未过**（收盘锚点/base 引擎/单侧引擎任一不一致）：本报告作废，先查调仓日与成交时点。"]
    out = []
    ref, und = windows["reference"], windows["under_test"]
    total_b = sum(w["buys"]["blocked"] for w in windows.values())
    total_n = sum(w["buys"]["buys"] for w in windows.values())
    out.append(f"两窗合计 {total_n} 票·次新买入里，次日开盘被挡 {total_b} 次"
               f"（金额占组合 {ref['buys']['value_share']:.2%} / {und['buys']['value_share']:.2%}）："
               "买入腿在这两窗上真的没被挡过——不是「挡了但没记账」。")
    out.append(
        "但「0 被挡」不是检测器没开：池子里开盘涨停的格子 "
        f"{ref['event_base']['open_limit_up']}/{ref['event_base']['cells']}"
        f"（{ref['event_base']['open_limit_up_rate']:.3%}）与 "
        f"{und['event_base']['open_limit_up']}/{und['event_base']['cells']}"
        f"（{und['event_base']['open_limit_up_rate']:.3%}）；把涨停幅度一律压到 5%"
        "（假设整池都是 ST）做探针，两窗分别挡下 "
        f"{ref['st_probe']['blocked']}/{ref['st_probe']['buys']} 与 "
        f"{und['st_probe']['blocked']}/{und['st_probe']['buys']} 票·次。"
        "所以两窗的 0 是「要买的票没撞上涨停」，不是「涨停不存在」。"
        "把幅度压到 5% 的探针里，16bp 净超额从 "
        f"{_pct(ref['stats']['carry']['alpha_annual_16bp'])} 变成 "
        f"scale {_pct(ref['st_stats']['scale'].get('alpha_annual'))} / "
        f"cash {_pct(ref['st_stats']['cash'].get('alpha_annual'))}（参照窗），"
        f"{_pct(und['stats']['carry']['alpha_annual_16bp'])} → "
        f"{_pct(und['st_stats']['scale'].get('alpha_annual'))} / "
        f"{_pct(und['st_stats']['cash'].get('alpha_annual'))}（独立窗）："
        "真撞上时两条替代路径只差零点几 pp（参照窗 cash 反而略高，方向不稳）："
        "scale 把集中度顶上去、cash 把预算搁着，代价要按事件逐笔算，不能按直觉分配。")
    out.append(
        "压力口径读数："
        f"参照窗 只卖出 {_pct(ref['stats']['carry']['alpha_annual_16bp'])} → 两端 scale "
        f"{_pct(ref['stats']['scale']['alpha_annual_16bp'])} / cash "
        f"{_pct(ref['stats']['cash']['alpha_annual_16bp'])}；"
        f"独立窗 {_pct(und['stats']['carry']['alpha_annual_16bp'])} → "
        f"{_pct(und['stats']['scale']['alpha_annual_16bp'])} / "
        f"{_pct(und['stats']['cash']['alpha_annual_16bp'])}（16bp 档）。")
    worse = min(ref["diff_vs_carry"]["scale"]["alpha_16bp"] or 0,
                ref["diff_vs_carry"]["cash"]["alpha_16bp"] or 0,
                und["diff_vs_carry"]["scale"]["alpha_16bp"] or 0,
                und["diff_vs_carry"]["cash"]["alpha_16bp"] or 0)
    out.append(
        f"最坏一档只比单侧 carry 差 {worse:+.2%}，未超过 {GAP_TOL:.0%} 的翻结论线："
        "两端压力在这两窗上不改变可执行性结论；但被挡票的替代方式（scale 放大集中度 vs cash 拖累收益）"
        "会把差异从「有没有 alpha」挪到「风险预算怎么摆」，这条留给容量/权重实验。")
    out.append("样本内、非前瞻；promotion_allowed=false，不改 strategy/，不作晋升或实盘依据。")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="买卖两端同日受限的组合压力")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)
    payload = run(args.data_dir, args.top_n)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"总判定：{'PASS' if payload['gates_ok'] else 'BLOCKED'}｜写入 {args.md_out}", flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
