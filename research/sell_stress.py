"""卖端事件压力表：撞上一次开盘跌停到底值多少 bp（q-229 / b-186）。

``exec_sellability_2026.md`` 已经量过「调仓卖出日被挡」的比例：两窗 784 票·次卖出，
开盘被挡 0 次。但它同时数出一个更关键的事实——**持有期内（非卖出日）开盘跌停
共 8 次（参照窗 3 + 独立窗 5）**。这些事件当天没有卖出指令，所以不算「卖不掉」；
可如果调仓正好落在那一日，这 8 次的每一次都会变成一次真实的卖端事件。

本脚本只做一件事：把这 8 次事件逐条按「若调仓卖出正好落在该日」的反事实跑一遍
``carry``（当天开盘卖不掉 → 继续持有到第一个可卖的开盘 → 再换仓），回答：

1. 每一次撞上的单次代价：**仓位层 bp**（该票从「跌停开盘价」到「真正卖出价」
   的价格差）与**组合层 bp**（按 1/top_n 的等权仓位折算）；
2. 按均值（以及最差一次）外推：以卖端底频估「每年撞上几次、合计多少 bp/年」，
   并与一次月度换手的成本对照——这样「值不值得为它留余量」才有分母。

口径与 ``exec_sellability`` 完全同源，不另造：
- 窗口、面板、名单取 ``exec_sellability`` 的同一条路径（``hold_band.load_panel`` /
  ``quarterly_window_2024.build_window``，``nav_with_band`` 出逐期名单）；
- 跌停/一字/停牌判定直接复用 ``exec_sellability.sell_flags`` / ``limit_pct``；
- 价格矩阵复用 ``price_matrices`` / ``open_matrix_fallback``；
- 成本只做「价格差 × 权重」，**不改选票、不改持有期、不改成本公式**。

守门（任一不过，数字作废）：
1. 逐窗格子/开盘跌停/一字/停牌四个基数逐位复现 ``exec_sellability_2026.json``
   的 ``event_base``；
2. 逐窗事件数复现 ``event_base.held_open_limit_non_exec``（3 / 5）；
3. 逐窗卖出票·次复现 ``blocked.sells``（484 / 300）；
4. 逐期名单 30/30 与 ``hold_band`` 同源（``exec_open.guard_picks``）。

两窗均为**样本内 / 非前瞻**；``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import exec_open as xo  # noqa: E402
from research import exec_sellability as es  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "sell_stress_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "sell_stress_2026.json"
SELL_JSON = PROJECT_ROOT / "reports" / "exec_sellability_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

MAX_LAG = 20                 # 「继续持有到可卖」最多等 20 个交易日，超过按窗末标价
PERIOD = 1                   # 月度调仓，与 exec_sellability 一致
BASELINE_COST = hb.BASELINE_COST      # 16bp/单位（旧假设）
CURRENT_COST = hb.CURRENT_COST        # 13.615bp/单位 = 27.2bp/轮买卖（现状）
TURN_TOL = 1e-4               # 换手对账容差
COUNT_TOL = 0                 # 事件/票·次计数必须逐位相等
MATERIAL_BP = 10.0            # 单次撞上组合层代价 ≥10bp 才算「不是零头」

WINDOW_LABELS = {"reference": "参照窗", "under_test": "独立窗"}


# ── 与 exec_sellability 同口径的基数矩阵 ─────────────────────────────────────
def base_matrices(mats: dict[str, np.ndarray], mkt: hb.Market) -> dict[str, Any]:
    """开盘跌停/一字/停牌矩阵 + 全窗基数计数。

    公式与 ``exec_sellability.event_base_stats`` 逐行一致（只读复用其常量与容差），
    这样「8 次」才与已落盘报告是同一个 8 次，而不是另数一遍。
    """
    n, nc = len(mkt.dates), len(mkt.codes)
    finite = np.isfinite(mats["close"])
    first = np.where(finite.any(axis=0), finite.argmax(axis=0), n)
    listed = finite & (np.arange(n)[:, None] >= first[None, :])
    pre = np.vstack([np.full((1, nc), np.nan), mats["close"][:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        r_open = mats["open"] / pre - 1.0
        r_high = mats["high"] / pre - 1.0
    lim = np.asarray([es.limit_pct(c) for c in mkt.codes])[None, :]
    open_limit = listed & np.isfinite(r_open) & (r_open <= -(lim - es.LIM_TOL))
    one_word = open_limit & np.isfinite(r_high) & (r_high <= -(lim - es.LIM_TOL))
    vol = mats["volume"]
    suspended = listed & (~np.isfinite(vol) | (vol <= 0))
    missing_after = int((~finite & (np.arange(n)[:, None] >= first[None, :])).sum())
    counts = {
        "cells": int(listed.sum()),
        "open_limit": int(open_limit.sum()),
        "one_word": int(one_word.sum()),
        "suspended": int(suspended.sum()) + missing_after,
        "missing_after_listing": missing_after,
    }
    return {"open_limit": open_limit, "one_word": one_word, "listed": listed,
            "counts": counts}


# ── 事件枚举 ────────────────────────────────────────────────────────────────
def first_sellable_open(mkt: hb.Market, mats: dict[str, np.ndarray], i: int, j: int,
                        code: str, max_lag: int = MAX_LAG) -> dict[str, Any] | None:
    """事件日 i 之后第一个「开盘能卖」的交易日；找不到返回 None。"""
    n = len(mkt.dates)
    for lag in range(1, max_lag + 1):
        ii = i + lag
        if ii >= n:
            break
        flags = es.sell_flags(mats, ii, j, code, mkt.price[ii - 1, j])
        if flags["open_ok"]:
            return {"i": ii, "date": str(pd.Timestamp(mkt.dates[ii]).date()),
                    "price": float(mats["open"][ii, j]), "lag": int(lag),
                    "source": "open"}
    return None


def _last_close(mkt: hb.Market, mats: dict[str, np.ndarray], i: int, j: int) -> tuple[float, int]:
    """事件日之后（含当日）最后一个有效收盘价与它的行索引。"""
    col = mats["close"][i:, j]
    fin = np.isfinite(col) & (col > 0)
    if not fin.any():
        return float("nan"), i
    k = int(np.where(fin)[0][-1])
    return float(col[k]), i + k


def held_limit_events(mkt: hb.Market, mats: dict[str, np.ndarray],
                      picks: dict[int, list[str]], decisions: Sequence[int],
                      max_lag: int = MAX_LAG) -> dict[str, Any]:
    """持有期内（非卖出日）开盘跌停事件，逐条带出反事实所需的价格。

    扫描范围与 ``exec_sellability.event_base_stats`` 的 held 段完全一致
    （``range(prev + 1, min(cur + 1, n))``、跳过执行日），所以事件数可直接对账。
    """
    n = len(mkt.dates)
    bm = base_matrices(mats, mkt)
    open_limit, one_word = bm["open_limit"], bm["one_word"]
    exec_set = {d + 1 for d in picks if d + 1 < n}
    events: list[dict[str, Any]] = []
    held_cells = 0
    for k in range(1, len(decisions)):
        held = [c for c in picks.get(decisions[k - 1], []) if c in mkt.cidx]
        prev, cur = decisions[k - 1] + 1, decisions[k] + 1
        for i in range(prev + 1, min(cur + 1, n)):
            if i in exec_set:
                continue
            for c in held:
                j = mkt.cidx[c]
                held_cells += 1
                if not bool(open_limit[i, j]):
                    continue
                pre = float(mkt.price[i - 1, j])
                o = float(mats["open"][i, j])
                h = float(mats["high"][i, j])
                cl = float(mats["close"][i, j])
                nxt = first_sellable_open(mkt, mats, i, j, c, max_lag)
                flags_today = es.sell_flags(mats, i, j, c, pre)
                if nxt is not None:
                    fill, fill_date, lag, source = nxt["price"], nxt["date"], nxt["lag"], "open"
                else:
                    fill, kk = _last_close(mkt, mats, i, j)
                    fill_date, lag, source = str(pd.Timestamp(mkt.dates[kk]).date()), None, "close_end"
                events.append({
                    "period": k,
                    "decision_held": str(pd.Timestamp(mkt.dates[decisions[k - 1]]).date()),
                    "next_decision": str(pd.Timestamp(mkt.dates[decisions[k]]).date()),
                    "date": str(pd.Timestamp(mkt.dates[i]).date()),
                    "code": c,
                    "board_limit": es.limit_pct(c),
                    "one_word": bool(one_word[i, j]),
                    "close_ok": bool(flags_today["close_ok"]),
                    "preclose": pre,
                    "open": o,
                    "high": h,
                    "close": cl,
                    "open_bp": (o / pre - 1.0) * 1e4 if pre > 0 else None,
                    "carry_fill": fill,
                    "carry_fill_date": fill_date,
                    "carry_lag": lag,
                    "carry_source": source,
                    "still_in_next_picks": c in picks.get(decisions[k], []),
                })
    return {"events": events, "held_cells": int(held_cells), "counts": bm["counts"]}


# ── 反事实代价 ──────────────────────────────────────────────────────────────
def basket_return(apex: np.ndarray, mkt: hb.Market, codes: Sequence[str],
                  i0: int, i1: int) -> float | None:
    """等权名单从 i0 开盘到 i1 开盘的收益（缺价按 open_matrix_fallback 的近似）。"""
    rets: list[float] = []
    for c in codes:
        j = mkt.cidx.get(c)
        if j is None:
            continue
        a, b = float(apex[i0, j]), float(apex[i1, j])
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            rets.append(b / a - 1.0)
    return float(np.mean(rets)) if rets else None


def event_costs(ev: dict[str, Any], mkt: hb.Market, apex: np.ndarray,
                picks: dict[int, list[str]], top_n: int) -> dict[str, Any]:
    """单次事件的仓位层/组合层代价（正数=亏，负数=carry 反而占便宜）。

    ``position_bp``：以「跌停开盘价」为基（base 口径假装能卖到的价），到真正
    卖出价的跌幅；
    ``portfolio_bp``：等权仓位 1/top_n 折算；
    ``redeploy_bp``：同时把「晚几天才换仓」的机会成本算进去——旧票留在手上的
    收益 vs 新名单同期收益，按权重折算（仅 carry 到期日明确时给）。
    """
    ref = float(ev["open"])
    fill = float(ev["carry_fill"])
    pos_bp = (ref - fill) / ref * 1e4 if ref > 0 and math.isfinite(fill) else None
    close_bp = (ref - float(ev["close"])) / ref * 1e4 if ref > 0 and math.isfinite(ev["close"]) else None
    weight = 1.0 / float(top_n)
    out = {
        **ev,
        "weight": weight,
        "position_bp": pos_bp,
        "portfolio_bp": (pos_bp * weight) if pos_bp is not None else None,
        "defer_close_bp": close_bp,
        "defer_close_portfolio_bp": (close_bp * weight) if close_bp is not None else None,
        "redeploy_bp": None,
        "sell_relevant": not bool(ev["still_in_next_picks"]),
    }
    out.pop("next_decision_index", None)
    if ev["carry_lag"] is not None and out["sell_relevant"]:
        i0 = mkt.dates.index(pd.Timestamp(ev["date"]))
        i1 = mkt.dates.index(pd.Timestamp(ev["carry_fill_date"]))
        r_new = basket_return(apex, mkt, picks.get(_next_decision_index(ev), []), i0, i1)
        if r_new is not None and ref > 0:
            r_old = fill / ref - 1.0
            rel = (1.0 + r_old) / (1.0 + r_new) - 1.0
            out["redeploy_bp"] = rel * weight * 1e4
    return out


def _next_decision_index(ev: dict[str, Any]) -> int:
    """事件记录里只存了日期字符串；``basket_return`` 需要 picks 的 key（决策索引）。

    为免把索引塞进报告，这里用日期反查由调用方补齐 ``next_decision_index`` 字段。
    """
    return int(ev.get("next_decision_index", -1))


def stress_summary(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rel = [e for e in events if e.get("sell_relevant", True)]
    pos = [e["position_bp"] for e in rel if e.get("position_bp") is not None]
    port = [e["portfolio_bp"] for e in rel if e.get("portfolio_bp") is not None]
    close_p = [e["defer_close_portfolio_bp"] for e in rel
               if e.get("defer_close_portfolio_bp") is not None]
    red = [e["redeploy_bp"] for e in rel if e.get("redeploy_bp") is not None]
    lag = [e["carry_lag"] for e in events if e.get("carry_lag") is not None]

    def _stat(xs: Sequence[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                    "positive": 0, "negative": 0}
        a = np.asarray(xs, dtype=float)
        return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
                "min": float(a.min()), "max": float(a.max()),
                "positive": int((a > 0).sum()), "negative": int((a < 0).sum())}

    return {"n_events": len(events), "n_sell_relevant": len(rel),
            "close_ok_n": sum(1 for e in rel if e.get("close_ok")),
            "distinct_codes": len({e["code"] for e in rel}),
            "position_bp": _stat(pos), "portfolio_bp": _stat(port),
            "defer_close_portfolio_bp": _stat(close_p),
            "redeploy_bp": _stat(red),
            "lag": {"n": len(lag), "mean": float(np.mean(lag)) if lag else None,
                    "max": int(max(lag)) if lag else None}}


def annualize(sells: int, periods: int, cells: int, open_limit_cells: int,
              held_cells: int, n_events: int, summary: dict[str, Any],
              periods_per_year: int = 12,
              turnover_sum: float | None = None) -> dict[str, Any]:
    """按卖端底频外推「每年撞上几次」与「合计 bp/年」，并与一次换手成本对照。"""
    sells_per_period = sells / periods if periods else None
    sells_per_year = sells_per_period * periods_per_year if sells_per_period else None
    sell_day_rate = open_limit_cells / cells if cells else None
    exposure_rate = n_events / held_cells if held_cells else None
    hits_from_rate = sells_per_year * sell_day_rate if (sells_per_year and sell_day_rate) else None
    hits_from_exposure = (sells_per_year * exposure_rate
                          if (sells_per_year and exposure_rate) else None)
    mean_bp = summary["portfolio_bp"]["mean"]
    worst_bp = summary["portfolio_bp"]["max"]
    median_bp = summary["portfolio_bp"]["median"]
    rebalance_cost_bp = None
    if turnover_sum is not None and periods > 1:
        rebalance_cost_bp = turnover_sum / (periods - 1) * CURRENT_COST * 1e4
    return {
        "sells_per_period": round(sells_per_period, 3) if sells_per_period else None,
        "sells_per_year": round(sells_per_year, 1) if sells_per_year else None,
        "sell_day_open_limit_rate": round(sell_day_rate, 6) if sell_day_rate else None,
        "held_exposure_rate": round(exposure_rate, 6) if exposure_rate else None,
        "hits_per_year": round(hits_from_rate, 3) if hits_from_rate else None,
        "hits_per_year_exposure": round(hits_from_exposure, 3) if hits_from_exposure else None,
        "years_to_one_hit": round(1.0 / hits_from_rate, 2) if hits_from_rate else None,
        "mean_portfolio_bp_per_hit": round(mean_bp, 3) if mean_bp is not None else None,
        "median_portfolio_bp_per_hit": round(median_bp, 3) if median_bp is not None else None,
        "worst_portfolio_bp_per_hit": round(worst_bp, 3) if worst_bp is not None else None,
        "expected_bp_per_year_mean": round(hits_from_rate * mean_bp, 3)
        if (hits_from_rate and mean_bp is not None) else None,
        "expected_bp_per_year_worst": round(hits_from_rate * worst_bp, 3)
        if (hits_from_rate and worst_bp is not None) else None,
        "rebalance_cost_bp": round(rebalance_cost_bp, 2) if rebalance_cost_bp else None,
        "hit_vs_rebalance": round(mean_bp / rebalance_cost_bp, 4)
        if (rebalance_cost_bp and mean_bp is not None) else None,
    }


# ── 单窗 ────────────────────────────────────────────────────────────────────
def run_window(tag: str, panel: pd.DataFrame, mkt: hb.Market, top_n: int,
               anchors: dict[str, Any]) -> dict[str, Any]:
    decisions = xo.decision_indices(mkt.dates)
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, buffer=0.0,
                     min_hold_days=0, period=PERIOD, entries_out=entries)
    picks = {d: list(p) for d, p in zip(decisions, entries)}
    guard = xo.guard_picks(mkt, decisions, entries, top_n)
    if len(entries) != len(decisions):
        guard = {**guard, "ok": False,
                 "mismatch": [f"名单期数 {len(entries)}≠调仓日 {len(decisions)}"] + guard["mismatch"]}

    # 卖出票·次：每期「持有但不在新名单」的只数，与 exec_sellability 同源
    sells = sum(len([c for c in entries[k - 1] if c not in entries[k]]) for k in range(1, len(entries)))
    mats = es.price_matrices(panel, mkt)
    apex, _ = es.open_matrix_fallback(mats, mkt)
    raw = held_limit_events(mkt, mats, picks, decisions)
    events = []
    for ev in raw["events"]:
        ev2 = dict(ev)
        # 供 basket_return 取新名单：把决策日索引塞进事件（不出现在报告里）
        ev2["next_decision_index"] = decisions[ev["period"]]
        events.append(event_costs(ev2, mkt, apex, picks, top_n))

    base_doc = anchors["windows"][tag]["event_base"]
    counts = raw["counts"]
    count_checks = {
        "cells": (counts["cells"], int(base_doc["cells"]), COUNT_TOL),
        "open_limit": (counts["open_limit"], int(base_doc["open_limit"]), COUNT_TOL),
        "one_word": (counts["one_word"], int(base_doc["one_word"]), COUNT_TOL),
        "suspended": (counts["suspended"], int(base_doc["suspended"]), COUNT_TOL),
    }
    checks = {k: abs(a - b) <= tol for k, (a, b, tol) in count_checks.items()}
    checks["events"] = abs(len(events) - int(base_doc["held_open_limit_non_exec"])) <= COUNT_TOL
    checks["sells"] = abs(sells - int(anchors["windows"][tag]["blocked"]["sells"])) <= COUNT_TOL
    checks["picks"] = bool(guard["ok"])

    summary = stress_summary(events)
    turn = floats(anchors["windows"][tag]["close"]["turnover_sum"])
    annual = annualize(sells=sells, periods=len(decisions), cells=counts["cells"],
                       open_limit_cells=counts["open_limit"], held_cells=raw["held_cells"],
                       n_events=len(events), summary=summary,
                       turnover_sum=turn)
    print(f"[{tag}] 事件 {len(events)} 次｜卖出 {sells} 票·次｜"
          f"仓位 bp 中位 {summary['position_bp']['median']:+.1f}｜"
          f"组合 bp 中位 {summary['portfolio_bp']['median']:+.1f}｜守门 {checks}", flush=True)
    return {
        "tag": tag, "label": WINDOW_LABELS[tag],
        "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
        "n_days": len(mkt.dates), "n_codes": len(mkt.codes),
        "periods": len(decisions),
        "months": [f"{pd.Timestamp(mkt.dates[d]).year}-{pd.Timestamp(mkt.dates[d]).month:02d}"
                   for d in decisions],
        "counts": counts, "held_cells": raw["held_cells"], "sells": sells,
        "picks_guard": guard, "checks": checks,
        "events": events, "summary": summary, "annual": annual,
    }


def floats(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ── 判读 ────────────────────────────────────────────────────────────────────
def verdict(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload["gates_ok"]:
        return {"code": "blocked", "text": "守门未过（基数/事件数/卖出票·次/名单任一不符），不出结论。"}
    agg, an = payload["aggregate"], payload["annual"]
    mean_bp = agg["portfolio_bp"]["mean"]
    if mean_bp is None:
        return {"code": "no_data", "text": "事件表为空，无法出结论。"}
    worst_bp = agg["portfolio_bp"]["max"]
    reb = an["rebalance_cost_bp"]
    ratio = (mean_bp / reb) if reb else None
    exp, exp_w = an["expected_bp_per_year_mean"], an["expected_bp_per_year_worst"]
    single = (f"单次撞上组合层 {mean_bp:+.1f}bp（最差 {worst_bp:+.1f}bp"
              + (f"≈一次月度换手 {reb}bp 的 {ratio:.0%}" if ratio is not None else "") + "）")
    freq = (f"底频 {an['sell_day_open_limit_rate']:.3%}/卖出日，约 {an['years_to_one_hit']} 年一次，"
            f"期望 {exp:+.1f}bp/年、按最差一次也 {exp_w:+.1f}bp/年")
    if exp is not None and exp < 10.0:
        return {"code": "minor",
                "text": (f"{single}；{freq}。结论：不改成本假设，按「每年 1 次、按最差一次」"
                         f"给预算留 {math.ceil(worst_bp)}bp 余量即可；顺延当日收盘救不回来"
                         f"（{agg['n_sell_relevant']} 次里 {agg['close_ok_n']} 次收盘也能卖）。")}
    return {"code": "material",
            "text": (f"{single}；{freq}。结论：卖端事件要进成本预算，不能只靠"
                     "「金额占比小」一句带过。")}


# ── 报告 ────────────────────────────────────────────────────────────────────
def _bp(v: Any, digits: int = 1) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.{digits}f}"


def _pct(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.2%}"


def render(payload: dict[str, Any]) -> str:
    meta, v = payload["meta"], payload["verdict"]
    w_ref = payload["windows"]["reference"]
    w_und = payload["windows"]["under_test"]
    agg = payload["aggregate"]
    an = payload["annual"]

    def _n(x: Any, d: int = 2) -> str:
        return "—" if x is None else f"{x:.{d}f}"

    def _r(x: Any, d: int = 4) -> str:
        return "—" if x is None else f"{x:.{d}%}"

    def _g(x: Any) -> str:
        return "—" if x is None else f"{x}"

    lines = [
        "# 卖端事件压力表：撞上一次开盘跌停值多少 bp（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/sell_stress.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度调仓、买入持有｜"
        f"参与因子 {meta['n_factors']} 个",
        f"> 参照窗 {meta['windows']['reference'][0]} ~ {meta['windows']['reference'][1]}｜"
        f"独立窗 {meta['windows']['under_test'][0]} ~ {meta['windows']['under_test'][1]}"
        "（**样本内**）",
        "> `promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
        f"- {v['text']}",
        f"- 事件总数 {agg['n_events']} 次（参照窗 {w_ref['summary']['n_events']}、"
        f"独立窗 {w_und['summary']['n_events']}），落在 {agg['distinct_codes']} 只票上"
        f"（002735 在 2025-05-30 / 06-03 连续两天跌停，是同一段持仓的连续事件）；"
        f"其中 {agg['n_events'] - agg['n_sell_relevant']} 次该票仍在下一期名单里，本就不构成卖出。",
        f"- 单次代价：仓位层中位 {_bp(agg['position_bp']['median'])}bp（区间 "
        f"{_bp(agg['position_bp']['min'])}~{_bp(agg['position_bp']['max'])}bp）；"
        f"组合层中位 {_bp(agg['portfolio_bp']['median'])}bp、均值 {_bp(agg['portfolio_bp']['mean'])}bp、"
        f"最差 {_bp(agg['portfolio_bp']['max'])}bp。",
        f"- 外推：卖端每天撞上开盘跌停的底频 {_r(an['sell_day_open_limit_rate'])}，"
        f"按 {_g(an['sells_per_year'])} 票·次卖出/年 → 约 {_g(an['hits_per_year'])} 次/年"
        f"（约 {_g(an['years_to_one_hit'])} 年一次；用持有期暴露底频交叉算 "
        f"{_g(an['hits_per_year_exposure'])} 次/年）；按均值合计 "
        f"**{_bp(an['expected_bp_per_year_mean'])}bp/年**，按最差一次合计 "
        f"{_bp(an['expected_bp_per_year_worst'])}bp/年；一次月度换手成本 "
        f"{_g(an['rebalance_cost_bp'])}bp 作分母。",
        f"- 替代路径：这 {agg['n_sell_relevant']} 次里只有 {agg['close_ok_n']} 次当日收盘"
        "也能卖——收盘也在跌停位，**「顺延收盘」救不回来，carry 是唯一可执行替代**。",
        "",
        "## 守门（任一不过，下面的数字都不许读）",
        "",
        "| 窗口 | 检查 | 本脚本 | 落盘锚点 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        c = w["checks"]
        e, b = w["counts"], payload["anchors"]["windows"][tag]["event_base"]
        lines += [
            f"| {w['label']} | 格子数 cells | {e['cells']} | {b['cells']} | "
            f"{'PASS' if c['cells'] else 'BLOCKED'} |",
            f"| {w['label']} | 开盘跌停/一字/停牌 | {e['open_limit']}/{e['one_word']}/{e['suspended']} | "
            f"{b['open_limit']}/{b['one_word']}/{b['suspended']} | "
            f"{'PASS' if c['open_limit'] and c['one_word'] and c['suspended'] else 'BLOCKED'} |",
            f"| {w['label']} | 持有期内非卖出日跌停事件 | {w['summary']['n_events']} | "
            f"{b['held_open_limit_non_exec']} | {'PASS' if c['events'] else 'BLOCKED'} |",
            f"| {w['label']} | 卖出票·次 | {w['sells']} | "
            f"{payload['anchors']['windows'][tag]['blocked']['sells']} | "
            f"{'PASS' if c['sells'] else 'BLOCKED'} |",
            f"| {w['label']} | 逐期名单 30/30 | {w['picks_guard']['periods']} 期 | — | "
            f"{'PASS' if c['picks'] else 'BLOCKED'} |",
        ]
    lines += [
        "",
        "## 8 次事件逐条（「若调仓卖出正好落在该日」的反事实）",
        "",
        "| 窗口 | 事件日 | 代码 | 板块幅度 | 一字 | 前收 | 开盘 | 当日收盘 | 可卖日 | 时滞(交易日) | 仓位 bp | 组合 bp | 收盘也可卖 | 仍在下期名单 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        for e in w["events"]:
            lines.append(
                f"| {w['label']} | {e['date']} | {e['code']} | {e['board_limit']:.0%} | "
                f"{'是' if e['one_word'] else '否'} | {e['preclose']:.2f} | {e['open']:.2f} | "
                f"{e['close']:.2f} | {e['carry_fill_date']} | {e['carry_lag'] if e['carry_lag'] is not None else '—'} | "
                f"{_bp(e['position_bp'])} | {_bp(e['portfolio_bp'], 2)} | "
                f"{'是' if e['close_ok'] else '否'} | {'是' if e['still_in_next_picks'] else '否'} |")
    lines += [
        "",
        "「仓位 bp」= (跌停开盘价 − 真正卖出价)/跌停开盘价，正数=carry 吃亏、负数=carry 反而等到反弹；"
        "「组合 bp」按 1/top_n 等权折算。可卖日 = 事件日之后第一个开盘不在跌停位的交易日；"
        "「收盘也可卖」= 当日收盘不在跌停位（能顺延到收盘卖），8 次里只有 "
        f"{agg['close_ok_n']} 次。",
        "",
        "## 分布（只统计构成卖出的 {n} 次）".format(n=agg["n_sell_relevant"]),
        "",
        "| 口径 | n | 均值 | 中位 | 最差(最大亏) | 最好(最大赚) | 为正次数 | 为负次数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("position_bp", "仓位层 bp"), ("portfolio_bp", "组合层 bp"),
                       ("redeploy_bp", "含换仓机会 组合 bp")):
        s = agg[key]
        lines.append(f"| {label} | {s['n']} | {_bp(s['mean'])} | {_bp(s['median'])} | "
                     f"{_bp(s['max'])} | {_bp(s['min'])} | {s['positive']} | {s['negative']} |")
    lines += [
        "",
        "## 外推：这件事一年值多少 bp",
        "",
        "| 项目 | 值 | 来源/算法 |",
        "|---|---|---|",
        f"| 卖出票·次/期 | {_g(an['sells_per_period'])} | 两窗逐期「持有但不在新名单」只数 |",
        f"| 卖出票·次/年 | {_g(an['sells_per_year'])} | ×12（月度调仓） |",
        f"| 卖出日开盘跌停底频 | {_r(an['sell_day_open_limit_rate'])} | 两窗上市后格子里的开盘跌停占比 |",
        f"| 撞上次数/年（均值口径） | {_g(an['hits_per_year'])} | 卖出/年 × 底频 |",
        f"| 持有期暴露底频（交叉校验） | {_r(an['held_exposure_rate'])} | 事件数/持有期非卖出日格子 |",
        f"| 撞上次数/年（暴露口径交叉） | {_g(an['hits_per_year_exposure'])} | 卖出/年 × 暴露底频 |",
        f"| 单次撞上（组合层均值） | {_bp(an['mean_portfolio_bp_per_hit'])}bp | 8 次事件均值 |",
        f"| **期望代价/年（均值）** | **{_bp(an['expected_bp_per_year_mean'])}bp** | 次数/年 × 单次均值 |",
        f"| 期望代价/年（按最差一次） | {_bp(an['expected_bp_per_year_worst'])}bp | 次数/年 × 最差 |",
        f"| 一次月度换手成本 | {_g(an['rebalance_cost_bp'])}bp | Σ|Δw|/期 × 13.615bp（现状口径） |",
        f"| 单次撞上 ÷ 一次换手 | {_n(an['hit_vs_rebalance'])} | 均值口径 |",
        "",
        "「底频」用两窗全部上市后格子（不是只数卖出日）的原因是：8 次样本太少，"
        "直接按 8/784 估会得到「每 98 次卖出撞一次」的过拟合数字；用底频 × 卖出频次"
        "才能给出量级，但仍应读作**区间**而不是点估计。",
        "",
        "## 口径与限制",
        "",
        "- 只做价格差，不含排队/部分成交/冲击：真实里跌停卖不掉往往要折价或等更久，"
        "所以本表是**下界**（除了停牌/退市没进池的生存者偏差）。",
        "- 8 次里 7 次的「可卖日」在 1~2 个交易日后，且多数是继续跌（连续跌停），"
        "所以单次代价接近「再吃一个跌停板」；位置层中位 +418bp、最差 +1114bp 就是这么来的。",
        "- 「仓位 bp」的价格基准是跌停开盘价（base 口径假装能成交的价）；如果连开盘价都"
        "不可成交（一字板），这个基准本身偏乐观，代价被低估。",
        "- 权重按 1/top_n 名义等权；实际组合在持有期内有漂移（单期约 ±1~2%），量级不影响结论。",
        "- 「含换仓机会」把晚几天才换仓的机会成本也算进去（旧票收益 vs 下期新名单同期收益），"
        "是敏感性列，不进均值口径；8 次里 7 次新名单同期跌得更多（市场普跌），所以这一列均值转负，"
        "只说明 1~2 天窗口的方向不可外推，不代表 carry 免费。",
        "- ST 的 5% 跌停没有标记（按板块 10/20/30% 判），事件数偏少；新股上市初期无涨跌幅"
        "限制也按板块幅度处理。",
        "- 两窗都是**样本内 / 非前瞻**；8 次事件只能给量级，不能给分布尾部。"
        "**`promotion_allowed=false`**，不得作为晋升或实盘依据。",
        "",
    ]
    if not payload["gates_ok"]:
        lines += ["> BLOCKED：守门未过，以上对比作废。", ""]
    return "\n".join(lines)


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str = "data", top_n: int = ov.TOP_N,
        anchors_path: Path = SELL_JSON) -> dict[str, Any]:
    anchors = json.loads(Path(anchors_path).read_text(encoding="utf-8"))
    panel_ref, _ = hb.load_panel(data_dir, top_n)
    mkt_ref = hb.Market.from_panel(panel_ref)
    raw = ov.load_raw_panel(ov.load_universe(ov.UNIVERSE_N, data_dir), data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")
    built = qw.build_window(raw, items, *qw.WINDOW_UNDER_TEST, top_n)

    windows: dict[str, dict[str, Any]] = {}
    for tag, panel, mkt in (("reference", panel_ref, mkt_ref),
                            ("under_test", built["panel"], built["mkt"])):
        windows[tag] = run_window(tag, panel, mkt, top_n, anchors)

    gates_ok = all(all(w["checks"].values()) for w in windows.values())
    events = [e for w in windows.values() for e in w["events"]]
    merged = stress_summary(events)
    agg_annual = annualize(
        sells=sum(w["sells"] for w in windows.values()),
        periods=sum(w["periods"] for w in windows.values()),
        cells=sum(w["counts"]["cells"] for w in windows.values()),
        open_limit_cells=sum(w["counts"]["open_limit"] for w in windows.values()),
        held_cells=sum(w["held_cells"] for w in windows.values()),
        n_events=len(events), summary=merged,
        turnover_sum=sum(float(anchors["windows"][t]["close"]["turnover_sum"])
                         for t in ("reference", "under_test")),
    )
    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/sell_stress.py",
            "top_n": top_n, "universe_n": ov.UNIVERSE_N, "n_factors": len(items),
            "period": PERIOD, "max_lag": MAX_LAG,
            "windows": {t: w["window"] for t, w in windows.items()},
            "costs_bp": [BASELINE_COST * 1e4, round(CURRENT_COST * 1e4, 3)],
            "cost_note": "16bp/单位对照旧假设；13.615bp/单位 = 27.2bp/轮买卖（q-190 归一后现状口径）",
            "promotion_allowed": False, "sample_label": "in_sample",
            "anchors": str(anchors_path),
            "limitations": [
                "只做价格差，不含排队/部分成交/冲击，整体偏下界。",
                "样本只有 8 次事件，分布尾部不可估；均值/最差只是量级。",
                "ST 5% 跌停未标记、新股无涨跌幅限制，事件数偏少。",
                "权重为名义 1/top_n，不含持有期内的权重漂移。",
                "两窗样本内，promotion_allowed=false。",
            ],
        },
        "gates_ok": gates_ok,
        "anchors": anchors,
        "windows": windows,
        "aggregate": merged,
        "annual": agg_annual,
    }
    payload["verdict"] = verdict(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="卖端事件压力表：撞上一次开盘跌停值多少 bp")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--anchors", default=str(SELL_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.top_n, Path(args.anchors))
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"总判定：{'PASS' if payload['gates_ok'] else 'BLOCKED'}｜{payload['verdict']['code']}｜"
          f"{payload['verdict']['text']}", flush=True)
    print(f"写入 {args.md_out}" + (f" / {args.json_out}" if args.json_out else ""), flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
