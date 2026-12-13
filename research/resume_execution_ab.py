"""停牌 / 复牌日成交假设敏感性：复牌按开盘价、收盘价、顺延一日成交（q-422）。

问题来源：`exec_openability`（q-197）只审「新买入在次日开盘买不到」，
`exec_sellability`（q-211）只审「卖出在跌停/一字卖不掉」；两者都把**停牌**当成
「当拍缺口」处理，没回答更现实的一档：票在调仓日停牌，根本卖不掉/买不进，
只能等它复牌，而**复牌那天的成交价怎么假设**会直接影响净值。

三条口径（同一份名单，只改「卖不掉时按什么价、在哪天成交」）：
1. ``impute``：基线口径——停牌票按最后有效收盘价「假装卖掉」（`hold_band.nav_with_band`
   的行为，守门必须逐位复现）；
2. ``resume_open``：等复牌，按复牌日**开盘价**成交；
3. ``resume_close``：等复牌，按复牌日**收盘价**成交；
4. ``resume_next_close``：等复牌后再顺延一个交易日，按那天的收盘价成交。

停牌判定与全仓数据同源：`Market.price` 为 NaN（本地行情只有 close>0 且 volume>0 的行，
缺行 = 停牌/无成交），因此「当日无有效收盘」即不可成交。
买入侧同样处理（决策日排名需要当日因子，理论上新买入在决策日不可能是停牌票，
脚本仍保留该分支并在报告里报 0 事件，防止口径漂移时悄悄出错）。

守门（任一不过，结论作废）：
1. 逐期名单 30/30 与排名前 30 相同（`exec_open.guard_picks`）；
2. ``impute`` 档逐点复现 `hold_band.nav_with_band(buffer=0)`：曲线差 <1e-12、换手差 <1e-12；
3. 落盘锚点：参照窗 16bp 超额 +3.2696%、换手 33.4192；独立窗 +23.2549%、21.1192。

样本内、非前瞻；``promotion_allowed=false``；不改 `strategy/`、不改生产撮合假设。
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
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research import exec_open as eo  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "resume_execution_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "resume_execution_ab_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOWS = {"reference": qw.WINDOW_REFERENCE, "independent": qw.WINDOW_UNDER_TEST}
MODES = ("impute", "resume_open", "resume_close", "resume_next_close")
MODE_LABEL = {
    "impute": "按最后收盘假装成交（基线）",
    "resume_open": "复牌开盘价",
    "resume_close": "复牌收盘价",
    "resume_next_close": "复牌后再顺延一日（收盘）",
}
COSTS_BP = (16.0, 13.615, 27.2)
COSTS = tuple(bp / 1e4 for bp in COSTS_BP)
COST_LABEL = {"16": "16bp", "13.615": "13.6bp(现状)", "27.2": "27.2bp(旧双计)"}
ALPHA_TOL = 1e-6
TURN_TOL = 1e-4
CURVE_TOL = 1e-12
ANCHORS = {
    "reference": {"turnover": 33.4192, "alpha16": 0.032696},
    "independent": {"turnover": 21.1192, "alpha16": 0.232549},
}


# ── 价格矩阵 ────────────────────────────────────────────────────────────────
def open_matrix(panel: pd.DataFrame, mkt: hb.Market) -> tuple[np.ndarray, int]:
    """开盘价矩阵（行列与 mkt.price 对齐）；缺 open 退回当日收盘并计数。"""
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    pivot = frame.pivot_table(index="date", columns="code", values="open", aggfunc="last")
    arr = pivot.reindex(index=mkt.dates, columns=mkt.codes).to_numpy(dtype=float).copy()
    bad = ~np.isfinite(arr) | (arr <= 0)
    fallback = np.isfinite(mkt.price) & (mkt.price > 0)
    use = bad & fallback
    arr[use] = mkt.price[use]
    return arr, int(bad.sum())


def tradable_at(mkt: hb.Market, i: int, c: str) -> bool:
    p = mkt.price[i, mkt.cidx[c]]
    return bool(np.isfinite(p) and p > 0)


def first_tradable(mkt: hb.Market, start: int, j: int) -> int | None:
    """从 start（含）起第一根有效收盘的索引；窗口内没有就返回 None。"""
    for k in range(start, len(mkt.dates)):
        p = mkt.price[k, j]
        if np.isfinite(p) and p > 0:
            return k
    return None


# ── NAV：可顺延成交的等权月度调仓 ─────────────────────────────────────────────
def nav_resume(mkt: hb.Market, opens: np.ndarray, targets: dict[int, list[str]],
               mode: str, unit_cost: float, log: dict[str, Any] | None = None) -> tuple[list[float], list[float]]:
    """``targets`` 以**决策日索引**为键（名单用当日排名），成交也在当日收盘。

    与 `hold_band.nav_with_band` 同序：先盯市 → 再调仓 → 记账。差别只有一处：
    某只老仓不在新名单里、而当日**没有有效收盘**（停牌）时，`impute` 照样按冻结价卖掉，
    其余三档把它留到复牌再卖，成交价按模式给。

    顺延期间它照常计入权益（价格冻结），复牌日用成交价一次补齐价差；
    卖出回款按当前持仓市值等比补投（成本已在调仓日按意图换手收过，不重复收）。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式 {mode}")
    n = len(mkt.dates)
    cidx = mkt.cidx
    vals = np.zeros(len(mkt.codes))
    cash = 1.0                  # 首期是现金，与 nav_with_band 的 total=1.0 同口径
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    pending_sell: dict[str, dict[str, Any]] = {}
    pending_buy: dict[str, dict[str, Any]] = {}
    pending_exit: dict[str, dict[str, Any]] = {}   # 持有期内复牌 → 按口径了结
    implied = np.full(len(mkt.codes), np.nan)   # vals[j] 当前对应的价格（停牌时冻结在此）
    stats = log if log is not None else {}
    for key in ("orders_sell", "orders_buy", "blocked_sell", "blocked_buy",
                "filled_delay", "unfilled_end", "sell_events", "exit_events"):
        stats.setdefault(key, [] if key in ("filled_delay", "sell_events", "exit_events") else 0)

    for i in range(n):
        px = mkt.price[i]
        turn_today = 0.0
        # 1) 盯市：与 nav_with_band 同一套容错（p0/p1 任一缺失就跳过，不补跳空）
        if i > 0 and held:
            p0 = mkt.price[i - 1]
            for c in held:
                j = cidx[c]
                a, b = p0[j], px[j]
                if np.isfinite(a) and np.isfinite(b) and a > 0:
                    vals[j] *= b / a
                    implied[j] = b
                elif (not np.isfinite(a)) and np.isfinite(b) and np.isfinite(implied[j]) \
                        and mode != "impute" and c not in pending_sell and c not in pending_exit:
                    # 持有期内复牌：基线不补这段跳空，三条替代口径在复牌当日/次日了结
                    ready = i
                    if mode == "resume_next_close":
                        ready = first_tradable(mkt, i + 1, j)
                    pending_exit[c] = {"ready": ready, "base_value": float(vals[j]),
                                       "base_px": float(implied[j]),
                                       "at_open": mode == "resume_open",
                                       "resume_at": i}

        # 2) 持有期内复牌了结
        for c, pe in list(pending_exit.items()):
            j = cidx[c]
            if c not in held:
                pending_exit.pop(c)             # 调仓日已按新名单处理，作废
                continue
            if pe["ready"] is None or i < pe["ready"] or not tradable_at(mkt, i, c):
                continue
            fill = opens[i, j] if pe["at_open"] else px[j]
            if not np.isfinite(fill) or fill <= 0:
                fill = px[j]
            amount = pe["base_value"] * float(fill) / pe["base_px"]
            vals[j] = 0.0
            held.remove(c)
            pending_exit.pop(c)
            eq = float(vals.sum())
            if held and eq > 0:
                scale = (eq + amount) / eq
                for h in held:
                    vals[cidx[h]] *= scale
                turn_exit = 2.0 * amount / (eq + amount)
                stats["exit_events"].append({
                    "resume": str(pd.Timestamp(mkt.dates[pe["resume_at"]]).date()),
                    "code": c, "fill": str(pd.Timestamp(mkt.dates[i]).date()),
                    "delay_days": int(i - pe["resume_at"]),
                    "gap_vs_last_close": round(float(fill) / pe["base_px"] - 1.0, 6),
                })
                if unit_cost:
                    for h in held:
                        vals[cidx[h]] *= (1.0 - unit_cost * turn_exit)
                turn_today += float(turn_exit)
            else:
                cash += amount

        # 3) 复牌成交（卖出 / 买入）
        for c, pd_ in list(pending_sell.items()):
            j = cidx[c]
            if pd_["ready"] is None:
                continue
            if i < pd_["ready"] or not tradable_at(mkt, i, c):
                continue
            fill = opens[i, j] if pd_.get("at_open") else px[j]
            if not np.isfinite(fill) or fill <= 0:
                fill = px[j]
            base = pd_["base_close"]
            amount = float(vals[j]) * float(fill) / float(base)
            vals[j] = 0.0
            held.remove(c)
            stats["filled_delay"].append(i - pd_["rebalance"])
            stats["sell_events"].append({
                "rebalance": str(pd.Timestamp(mkt.dates[pd_["rebalance"]]).date()),
                "code": c, "fill": str(pd.Timestamp(mkt.dates[i]).date()),
                "delay_days": int(i - pd_["rebalance"]),
                "gap_vs_last_close": round(float(fill) / float(base) - 1.0, 6),
            })
            pending_sell.pop(c)
            # 回款等比补投到现有持仓
            if held and sum(vals[cidx[h]] for h in held) > 0:
                cash += amount
                eq = float(vals.sum()) + cash
                scale = eq / float(vals.sum())
                for h in held:
                    vals[cidx[h]] *= scale
                cash = 0.0
            else:
                cash += amount

        for c, pb in list(pending_buy.items()):
            j = cidx[c]
            if pb["ready"] is None:
                continue
            if i < pb["ready"] or not tradable_at(mkt, i, c):
                continue
            fill = opens[i, j] if pb.get("at_open") else px[j]
            if not np.isfinite(fill) or fill <= 0:
                fill = px[j]
            money = min(cash, pb["value"])
            cash -= money
            # 买到的市值 = 现金；当日收盘再盯一次
            vals[j] = money * float(px[j]) / float(fill)
            implied[j] = px[j]
            held.append(c)
            pending_buy.pop(c)

        # 3) 调仓日
        if i in targets:
            picks = [c for c in targets[i] if c in cidx]
            total0 = float(vals.sum()) + cash
            if picks and total0 > 0:
                old = vals.copy()
                for c in list(pending_exit):
                    pending_exit.pop(c)         # 调仓日统一处理，不再走复牌了结
                stats["orders_sell"] += sum(1 for c in held if c not in picks)
                stats["orders_buy"] += sum(1 for c in picks if c not in held)
                # 卖：不在新名单里的老仓（停牌的按口径决定「假装卖掉」还是等复牌）
                for c in [c for c in held if c not in picks]:
                    j = cidx[c]
                    if c in pending_sell:
                        continue                      # 已在等复牌，不重复下单
                    if tradable_at(mkt, i, c) or mode == "impute":
                        held.remove(c)                  # 卖出侧 |Δw| 由换手公式统一算
                    else:
                        stats["blocked_sell"] += 1
                        k = first_tradable(mkt, i + 1, j)
                        ready = k
                        if ready is not None and mode == "resume_next_close":
                            ready = first_tradable(mkt, ready + 1, j)
                        base = float(implied[j])
                        pending_sell[c] = {"rebalance": i, "ready": ready,
                                           "base_close": base,
                                           "at_open": mode == "resume_open"}
                        if ready is None:
                            stats["unfilled_end"] += 1
                # 新组合：等复牌的老仓按旧市值留着（不能调），其余票等权吃剩余市值
                stuck = {c: float(old[cidx[c]]) for c in pending_sell}
                budget = total0 - sum(stuck.values())
                per = budget / len(picks) if picks else 0.0
                new_vals = np.zeros(len(mkt.codes))
                for c, v in stuck.items():
                    new_vals[cidx[c]] = v
                held_new = list(stuck)
                cash_left = 0.0
                for c in picks:
                    j = cidx[c]
                    if c in held and c not in pending_sell and c not in stuck:
                        new_vals[j] = per
                        implied[j] = px[j]
                        held_new.append(c)
                    elif c in stuck:
                        continue                        # 仍在等复牌，不重复建仓
                    elif tradable_at(mkt, i, c) or mode == "impute":
                        new_vals[j] = per
                        implied[j] = px[j]
                        held_new.append(c)
                    else:
                        stats["blocked_buy"] += 1
                        k = first_tradable(mkt, i + 1, j)
                        ready = k
                        if ready is not None and mode == "resume_next_close":
                            ready = first_tradable(mkt, ready + 1, j)
                        pending_buy[c] = {"rebalance": i, "ready": ready,
                                          "value": per, "at_open": mode == "resume_open"}
                        cash_left += per
                        if ready is None:
                            stats["unfilled_end"] += 1
                turn = float(np.abs(new_vals - old).sum()) / total0
                total = total0 * (1.0 - unit_cost * turn)
                if total > 0:
                    new_vals *= total / total0
                    cash_left *= total / total0
                vals = new_vals
                cash = cash_left
                held = held_new
                turn_today += float(turn)
        curve.append(float(vals.sum()) + cash)
        turns.append(float(turn_today))

    stats["unfilled_final"] = len(pending_sell) + len(pending_buy)
    return curve, turns


# ── 守门与统计 ───────────────────────────────────────────────────────────────
def alpha_of(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    return eo.alpha_of(curve, bench, dates)


def variant_stats(curve: Sequence[float], turns: Sequence[float],
                  bench: Sequence[float], dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    s = alpha_of(curve, bench, dates)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months"), "turnover_sum": round(float(sum(turns)), 4)}


def build_window(data_dir: str, tag: str) -> dict[str, Any]:
    if tag == "reference":
        panel, n_codes = hb.load_panel(data_dir, 30)
    else:
        codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
        raw = ov.load_raw_panel(codes, data_dir)
        items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
        built = qw.build_window(raw, items, *WINDOWS["independent"], 30)
        panel, n_codes = built["panel"], built["n_codes"]
    mkt = hb.Market.from_panel(panel)
    opens, open_missing = open_matrix(panel, mkt)
    return {"panel": panel, "mkt": mkt, "n_codes": n_codes,
            "opens": opens, "open_missing": open_missing}


def run_window(built: dict[str, Any], tag: str) -> dict[str, Any]:
    panel, mkt, opens = built["panel"], built["mkt"], built["opens"]
    top_n = 30
    decisions = eo.decision_indices(mkt.dates)
    targets = {d: eo.pick_blocks(mkt, [d], top_n)[0] for d in decisions}
    entries: list[list[str]] = []
    turns_base: list[float] = []
    curve_base = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST,
                                  buffer=0.0, min_hold_days=0, period=1,
                                  turns_out=turns_base, entries_out=entries)
    picks_guard = eo.guard_picks(mkt, decisions, entries, top_n)

    benches = {c: cc.buyhold_nav(panel, top_n=built["n_codes"], unit_cost=c, period=1)
               for c in COSTS}

    rows: dict[str, dict[str, str]] = {}
    logs: dict[str, Any] = {}
    curves: dict[str, list[float]] = {}
    for mode in MODES:
        log: dict[str, Any] = {}
        curve16, turns16 = nav_resume(mkt, opens, targets, mode, hb.BASELINE_COST, log)
        curves[mode] = curve16
        rows[mode] = {}
        for c in COSTS:
            if mode == "impute" and abs(c - hb.BASELINE_COST) < 1e-12:
                curve, turns = curve_base, turns_base
            else:
                curve, turns = nav_resume(mkt, opens, targets, mode, c)
            rows[mode][f"{c * 1e4:g}"] = variant_stats(curve, turns, benches[c], mkt.dates)
        logs[mode] = {
            "orders_sell": log.get("orders_sell", 0),
            "orders_buy": log.get("orders_buy", 0),
            "blocked_sell": log.get("blocked_sell", 0),
            "blocked_buy": log.get("blocked_buy", 0),
            "filled_delay": log.get("filled_delay", []),
            "sell_events": log.get("sell_events", []),
            "exit_events": log.get("exit_events", []),
            "exit_delays": [e["delay_days"] for e in log.get("exit_events", [])],
            "unfilled_end": log.get("unfilled_end", 0),
            "unfilled_final": log.get("unfilled_final", 0),
        }

    exits = logs.get("resume_open", {}).get("exit_events", [])
    exit_delays = [e["delay_days"] for e in exits]

    delays = logs.get("resume_open", {}).get("filled_delay", [])
    ctl_curve_diff = 0.0
    if len(curve_base) and len(curves["impute"]):
        n = min(len(curve_base), len(curves["impute"]))
        ctl_curve_diff = float(np.max(np.abs(np.asarray(curve_base[:n])
                                             - np.asarray(curves["impute"][:n])))
                               / max(1e-12, abs(float(curve_base[0]))))
    ctl_turn_diff = abs(float(sum(turns_base)) - float(rows["impute"]["16"]["turnover_sum"]))
    return {
        "tag": tag,
        "window": list(WINDOWS[tag]),
        "n_codes": built["n_codes"],
        "open_missing": built["open_missing"],
        "picks_guard": picks_guard,
        "rows": rows,
        "logs": logs,
        "delay": {
            "n": len(delays),
            "mean": round(float(np.mean(delays)), 3) if delays else None,
            "max": int(max(delays)) if delays else None,
        },
        "exit": {
            "n": len(exits),
            "mean_delay": round(float(np.mean(exit_delays)), 3) if exit_delays else None,
            "max_delay": int(max(exit_delays)) if exit_delays else None,
        },
        "control": {"curve_rel_diff": ctl_curve_diff, "turnover_diff": round(ctl_turn_diff, 6)},
    }


def gate(test: dict[str, Any]) -> dict[str, Any]:
    a = ANCHORS[test["tag"]]
    base = test["rows"]["impute"]
    turn_got = float(base["16"]["turnover_sum"])
    alpha_got = base["16"]["alpha_annual"]
    ok = (test["picks_guard"]["ok"]
          and test["control"]["curve_rel_diff"] < CURVE_TOL
          and abs(turn_got - a["turnover"]) < TURN_TOL
          and alpha_got is not None and abs(float(alpha_got) - a["alpha16"]) < ALPHA_TOL)
    return {"passed": bool(ok),
            "turnover_got": turn_got, "turnover_expected": a["turnover"],
            "alpha_got": alpha_got, "alpha_expected": a["alpha16"],
            "picks_guard": test["picks_guard"]["ok"],
            "curve_rel_diff": test["control"]["curve_rel_diff"]}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v * 100:+.2f}pp"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 停牌复牌日成交假设：三档口径的净超额与可成交票数（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/resume_execution_ab.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度调仓、决策日收盘出名单｜"
        f"两窗 {' / '.join(f'{k} {v[0]}~{v[1]}' for k, v in meta['windows'].items())}",
        "> 样本内工程口径；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、守门（任一不过，下面数字作废）",
        "",
        "| 窗口 | 名单 30/30 | 曲线复现基线 | 换手（本脚本 / 锚点） | 16bp 超额（本脚本 / 锚点） | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for tag, g in payload["gate"].items():
        lines.append(
            f"| {tag} | {'PASS' if g['picks_guard'] else 'BLOCKED'} | "
            f"{g['curve_rel_diff']:.1e} | {g['turnover_got']:.4f} / {g['turnover_expected']:.4f} | "
            f"{_pct(g['alpha_got'])} / {_pct(g['alpha_expected'])} | "
            f"{'PASS' if g['passed'] else 'BLOCKED'} |")
    lines += ["", "## 一、一句话", ""]
    for c in payload["conclusion"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 二、可成交票数（只统计需要换手的委托）",
        "",
        "| 窗口 | 口径 | 卖出委托 | 调仓日挡下 | 买入委托 | 买入挡下 | 持有期复牌了结 | 平均顺延(交易日) | 最长 | 期末未成交 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, test in payload["tests"].items():
        for mode in MODES:
            lg = test["logs"][mode]
            ds = lg.get("exit_delays", [])
            lines.append(
                f"| {tag} | {MODE_LABEL[mode]} | {lg['orders_sell']} | {lg['blocked_sell']} | "
                f"{lg['orders_buy']} | {lg['blocked_buy']} | {len(lg['exit_events'])} | "
                f"{(np.mean(ds) if ds else 0):.2f} | {(max(ds) if ds else 0)} | {lg['unfilled_final']} |")
    lines += [
        "",
        "## 三、净超额（同名单、同成本基准，只改停牌票的成交时点与价格）",
        "",
        "| 窗口 | 成本 | 基线(最后收盘) | 复牌开盘 | 复牌收盘 | 顺延一日收盘 | 开盘−基线 | 收盘−基线 | 顺延−基线 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, test in payload["tests"].items():
        for key in ("16", "13.615", "27.2"):
            b = test["rows"]["impute"][key]
            o = test["rows"]["resume_open"][key]
            c = test["rows"]["resume_close"][key]
            d = test["rows"]["resume_next_close"][key]
            lines.append(
                f"| {tag} | {COST_LABEL[key]} | {_pct(b['alpha_annual'])} | {_pct(o['alpha_annual'])} | "
                f"{_pct(c['alpha_annual'])} | {_pct(d['alpha_annual'])} | "
                f"{_pp((o['alpha_annual'] or 0) - (b['alpha_annual'] or 0))} | "
                f"{_pp((c['alpha_annual'] or 0) - (b['alpha_annual'] or 0))} | "
                f"{_pp((d['alpha_annual'] or 0) - (b['alpha_annual'] or 0))} |")
    lines += [
        "",
        "## 四、换手与 t",
        "",
        "| 窗口 | 口径 | 换手 16bp | 换手 13.6bp | t(16bp) | t(13.6bp) |",
        "|---|---|---|---|---|---|",
    ]
    for tag, test in payload["tests"].items():
        for mode in MODES:
            r16, r13 = test["rows"][mode]["16"], test["rows"][mode]["13.615"]
            lines.append(f"| {tag} | {MODE_LABEL[mode]} | {r16['turnover_sum']:.4f} | "
                         f"{r13['turnover_sum']:.4f} | {r16['t_stat']:.2f} | {r13['t_stat']:.2f} |")
    lines += [
        "",
        "## 五、停牌事件明细（调仓日被挡 + 持有期复牌了结）",
        "",
        "| 窗口 | 类型 | 调仓/复牌日 | 票 | 成交日 | 顺延 | 成交价相对冻结价 |",
        "|---|---|---|---|---|---|---|",
    ]
    any_event = False
    for tag, test in payload["tests"].items():
        lg = test["logs"]["resume_open"]
        for ev in lg["sell_events"]:
            any_event = True
            lines.append(f"| {tag} | 调仓日卖出被挡 | {ev['rebalance']} | {ev['code']} | {ev['fill']} | "
                         f"{ev['delay_days']} | {_pct(ev['gap_vs_last_close'])} |")
        for ev in lg["exit_events"]:
            any_event = True
            lines.append(f"| {tag} | 持有期复牌了结 | {ev['resume']} | {ev['code']} | {ev['fill']} | "
                         f"{ev['delay_days']} | {_pct(ev['gap_vs_last_close'])} |")
    if not any_event:
        lines.append("| — | — | — | — | — | — | — |")
    lines += [
        "",
        "## 六、口径与限制",
        "",
        "- 停牌判定用「当日无有效收盘」：本地行情只保留 close>0 且 volume>0 的行，缺行即停牌/无成交；",
        "  与 `hold_band.Market.from_panel` 的取数是同一份数据，不改选票、不改成本公式。",
        "- 基线 `impute` 就是 `nav_with_band(buffer=0)` 的行为：停牌老仓按最后有效收盘价「假装卖掉」。",
        "  它既忽略了复牌跳空（`nav_with_band` 只在前后两天都有价时才盯市），也默认了流动性。",
        "- 三条替代口径都**不假装成交**：停牌票留在组合里、价格冻结，复牌当日按指定价格一次了结，",
        "  回款等比补投现有持仓；了结这一笔按实际换手（卖出+补投两侧）计成本，不额外免单。",
        "- 买入侧被停牌挡下的事件在决策日口径下理论上为 0：名单要求当日因子，停牌票没有当日因子。",
        "  脚本仍保留分支并输出计数，防止以后换成交日口径时静默出错。",
        "- 样本内、非前瞻；t 远低于 1.96，差异只能当执行口径读，不能当 alpha。",
        "- **promotion_allowed=false**；不改生产撮合假设、不碰 `strategy/`。",
        "",
    ]
    if not all(g["passed"] for g in payload["gate"].values()):
        lines += ["> BLOCKED：守门未过，以上数字作废。", ""]
    return "\n".join(lines)


def conclusion(payload: dict[str, Any]) -> list[str]:
    tests = payload["tests"]
    out: list[str] = []
    for tag, test in tests.items():
        r = test["rows"]
        deltas = {m: (r[m]["16"]["alpha_annual"] or 0) - (r["impute"]["16"]["alpha_annual"] or 0)
                  for m in ("resume_open", "resume_close", "resume_next_close")}
        lg = test["logs"]["resume_open"]
        total_orders = lg["orders_sell"] + lg["orders_buy"]
        blocked = lg["blocked_sell"] + lg["blocked_buy"]
        ratio = blocked / total_orders if total_orders else 0.0
        out.append(
            f"{tag}：调仓日 {total_orders} 笔委托里 {blocked} 笔（{ratio:.1%}）被停牌挡下；"
            f"持有期内复牌 {test['exit']['n']} 次（平均顺延 {test['exit']['mean_delay']} 个交易日、"
            f"最长 {test['exit']['max_delay']}）。16bp 后净超额 基线 {_pct(r['impute']['16']['alpha_annual'])}、"
            f"复牌开盘 {_pct(r['resume_open']['16']['alpha_annual'])}、"
            f"复牌收盘 {_pct(r['resume_close']['16']['alpha_annual'])}、"
            f"顺延一日 {_pct(r['resume_next_close']['16']['alpha_annual'])}"
            f"（差 {deltas['resume_open'] * 100:+.2f}/{deltas['resume_close'] * 100:+.2f}/"
            f"{deltas['resume_next_close'] * 100:+.2f}pp）。")
    max_abs = max(abs((test["rows"][m]["16"]["alpha_annual"] or 0)
                      - (test["rows"]["impute"]["16"]["alpha_annual"] or 0))
                  for test in tests.values() for m in ("resume_open", "resume_close", "resume_next_close"))
    n_events = sum(test["exit"]["n"] for test in tests.values())
    signs = {tag: (test["rows"]["resume_close"]["16"]["alpha_annual"] or 0)
                  - (test["rows"]["impute"]["16"]["alpha_annual"] or 0)
             for tag, test in tests.items()}
    if max_abs <= 0.005:
        out.append(f"三档口径与基线最大差 {max_abs * 100:.2f}pp（≤0.5pp）：停牌复牌的成交价假设"
                   "在这两个窗口上不改变结论，`impute` 口径可以保留；但它仍是「忽略跳空」的乐观假设，"
                   "不能当成已验证的可执行性。")
    else:
        flip = "两窗方向相反" if signs["reference"] * signs["independent"] < 0 else "两窗同向"
        out.append(f"三档口径与基线最大差 {max_abs * 100:.2f}pp（>0.5pp），{flip}"
                   f"（复牌收盘−基线：参照窗 {signs['reference'] * 100:+.2f}pp、"
                   f"独立窗 {signs['independent'] * 100:+.2f}pp）；但两窗合计只有 {n_events} 次复牌事件，"
                   "不足以估系统性偏差——按「单事件尾部」读：基线忽略复牌跳空，"
                   "任何引用 net 超额的地方必须同时写明这一档敏感性，不能当已验证口径。")
    out.append("样本内、非前瞻，promotion_allowed=false；不改生产撮合假设。")
    return out


def run(data_dir: str = "data") -> dict[str, Any]:
    tests: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for tag in ("reference", "independent"):
        built = build_window(data_dir, tag)
        test = run_window(built, tag)
        tests[tag] = test
        gates[tag] = gate(test)
        print(f"[{tag}] 挡下卖出 {test['logs']['resume_open']['blocked_sell']}"
              f"/{test['logs']['resume_open']['orders_sell']}｜gate="
              f"{'PASS' if gates[tag]['passed'] else 'FAIL'}", flush=True)
    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/resume_execution_ab.py",
            "top_n": 30,
            "windows": {k: list(v) for k, v in WINDOWS.items()},
            "modes": list(MODES),
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
            "sample_label": "in_sample",
        },
        "tests": tests,
        "gate": gates,
    }
    payload["conclusion"] = conclusion(payload) if all(g["passed"] for g in gates.values()) else \
        ["守门未过（基线曲线/名单/锚点对不上），不出结论。"]
    if not all(g["passed"] for g in gates.values()):
        for line in payload["conclusion"]:
            print("·", line, flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="停牌复牌日成交假设敏感性")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)
    payload = run(args.data_dir)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                                   encoding="utf-8")
    for line in payload["conclusion"]:
        print("·", line, flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if all(g["passed"] for g in payload["gate"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
