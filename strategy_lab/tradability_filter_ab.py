"""strategy_lab/tradability_filter_ab.py — 可交易性过滤 A/B（q-404）。

问题：所有回测都默认「调仓日按收盘价全额成交」，但 A 股有三类票在那一天根本买不到：

1. **涨停**（主板 +10%、创业板/科创 +20%）：封板时买单排不进，回测里的买入价拿不到；
2. **停牌**：当日无成交，既买不进也卖不出；
3. **ST**：多数风控/资金规则禁止买入（本仓库数据只有当前名称快照，无历史 ST 变更表）。

如果 top30 名单里这类票占比不低，回测超额就是「买到了买不到的票」的产物。
本脚本做一次**同名单、同调仓日、同基准**的 A/B：

- 对照组：不过滤，等同于生产口径（top30 等权、月度首日调仓）；
- 实验组：调仓日剔除不可买入的票，**按名次顺延**补满 30 只；已持有但当日停牌的票
  卖不掉，强制留在组合里（不许在回测里「卖出停牌股」）；整张名单都买不到时保持原仓/空仓，不交易。

输出：超额 / t / IR / 双边换手 / 最大回撤 / 不可交易日占比（分三类状态）。
不改 `strategy/`、不改默认、`promotion_allowed=false`。

守门（任一不过 → 不出结论）：
1. 参照窗（2025-07-01~2026-12-04）等权档复现 `alpha_power` 落盘（33.4192 / +3.27% / t 0.309）；
2. 五年窗「不过滤」路径与官方 `quarterly_permutation_test.nav_from_picks` 逐位相同（1e-12）。

口径限制（必须写进报告，不许当精确事实）：
- 数据源在停牌日直接**没有行**（`_read_stock_panel` 已过滤 volume<=0），所以「当日无报价」
  一律记作停牌；这也会把「因子缺失但确有成交」的日子误记为停牌，属保守近似。
- ST 用 `data/stock_names.json` 的**当前名称**回填全历史，不知道摘帽/戴帽时点，只能算静态近似。
- 涨停用「收盘 / 上一有报价日收盘」≥ 板别涨跌幅 − 0.5pp 判定；跨停牌复牌首日的涨幅会误判。
- 全部是样本内工程检验，不是收益预测；过滤只作用于回测路径，没有接进实盘/paper。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\tradability_filter_ab.py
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

from research import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "tradability_filter_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "tradability_filter_ab_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ws.WINDOW                    # 五年窗（2021-12-01~2026-12-04）
REF_WINDOW = ws.REF_WINDOW            # 参照窗，与 alpha_power 同段
TOP_N = ws.TOP_N
WARMUP_DAYS = ws.WARMUP_DAYS
PERIOD = ws.PERIOD

COSTS_BP = (0.0, ws.CURRENT_COST, ws.PRIMARY_COST)   # 毛 / 13.615bp 现状 / 16bp 假设
PRIMARY_COST = ws.PRIMARY_COST
LANDED = dict(ws.LANDED)
TURN_TOL = ws.TURN_TOL
ALPHA_TOL = ws.ALPHA_TOL
T_TOL = ws.T_TOL
PARITY_TOL = ws.PARITY_TOL

LIMIT_MAIN = 0.10        # 主板（00/60）涨停幅度
LIMIT_GROWTH = 0.20      # 创业板/科创（30/68）涨停幅度
LIMIT_TOL = 0.005        # 判定容差：涨幅 ≥ 板别阈值 −0.5pp 视为涨停（收盘价含四舍五入误差）
ST_MARK = "ST"           # 名称含 ST 即视为 ST（*ST 也命中）

STATE_CN = {"limit_up": "涨停", "suspend": "停牌", "st": "ST"}


# ---------------------------------------------------------------- 板别与状态判定（纯函数）
def board_limit(code: str) -> float:
    """按代码前缀给涨跌幅上限：30/68 是 20%，其余（00/60）10%。"""
    return LIMIT_GROWTH if str(code)[:2] in ("30", "68") else LIMIT_MAIN


def is_limit_up(code: str, close: float, prev_close: float, tol: float = LIMIT_TOL) -> bool:
    """涨幅是否够到涨停（用「上一有报价日收盘」当分母；NaN/非正价一律 False）。"""
    if not (np.isfinite(close) and np.isfinite(prev_close)) or prev_close <= 0 or close <= 0:
        return False
    return float(close) / float(prev_close) - 1.0 >= board_limit(code) - float(tol)


def is_st(name: str) -> bool:
    """名称含 ST（含 *ST、SST）即算 ST；空名不算。"""
    return ST_MARK in str(name or "")


def build_flags(raw: pd.DataFrame, mkt: hb.Market, names: dict[str, str]) -> dict[str, Any]:
    """把三类不可交易状态铺成与 Market 对齐的布尔矩阵。

    - ``suspend``：价格矩阵里当日无报价（数据源停牌日无行）；
    - ``limit_up``：收盘涨幅够到板别上限；
    - ``st``：名称快照含 ST（静态近似，全历史回填）；
    - ``buy_blocked`` = 三类任一；``sell_blocked`` = 仅停牌（涨停可以卖，ST 不影响卖出）。
    """
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame = frame.sort_values(["code", "date"], kind="mergesort")
    frame["prev_close"] = frame.groupby("code")["close"].shift(1)
    frame["limit_up"] = [
        is_limit_up(c, cl, pc)
        for c, cl, pc in zip(frame["code"], frame["close"], frame["prev_close"])
    ]
    frame["st"] = [is_st(names.get(str(c), "")) for c in frame["code"]]

    # 停牌 = Market 价格矩阵当日无报价（数据源在停牌日直接没有行，panel 里就是 NaN）
    missing = ~np.isfinite(np.asarray(mkt.price, dtype=float))

    def pivot(col: str) -> np.ndarray:
        table = frame.pivot_table(index="date", columns="code", values=col, aggfunc="last")
        table = table.reindex(index=pd.Index(mkt.dates), columns=mkt.codes)
        return table.fillna(False).to_numpy(dtype=bool)

    limit_up = pivot("limit_up")
    st_row = np.array([is_st(names.get(c, "")) for c in mkt.codes], dtype=bool)
    st = np.broadcast_to(st_row, missing.shape).copy()
    buy_blocked = missing | limit_up | st
    return {
        "suspend": missing,
        "limit_up": limit_up,
        "st": st,
        "buy_blocked": buy_blocked,
        "sell_blocked": missing,
        "shares": {
            "suspend": float(missing.mean()),
            "limit_up": float(limit_up.mean()),
            "st": float(st.mean()),
            "buy_blocked": float(buy_blocked.mean()),
            "n_cells": int(missing.size),
        },
    }


# ---------------------------------------------------------------- 选票（A/B 唯一差异点）
def select_picks(held: Sequence[str], ranking: Sequence[str], i: int,
                 mkt: hb.Market, flags: dict[str, Any] | None, top_n: int,
                 filter_on: bool, stats: dict[str, int]) -> list[str]:
    """调仓日的目标名单。

    - ``filter_on=False``：直接取排名前 ``top_n``（生产口径，逐位对齐 nav_from_picks）。
    - ``filter_on=True``：已持有且当日停牌的票卖不掉 → 强制留下；其余老仓按名次是否还在
      前 ``top_n`` 决定留不留；空位按名次顺延，跳过不可买入的票。
    - 全军覆没（无老仓、候选全不可买）→ 返回空列表，调用方保持现金/原仓不动。
    """
    for key in ("candidate_cells", "cells_limit_up", "cells_suspend", "cells_st",
                "filtered_buys", "forced_kept", "all_blocked_days", "rebalances"):
        stats.setdefault(key, 0)
    rank_pos = {c: k for k, c in enumerate(ranking)}
    cells = [c for c in ranking[:top_n] if c in mkt.cidx]
    if flags is not None:
        cidx = mkt.cidx
        for c in cells:
            j = cidx[c]
            stats["candidate_cells"] += 1
            if flags["suspend"][i, j]:
                stats["cells_suspend"] += 1
            elif flags["limit_up"][i, j]:
                stats["cells_limit_up"] += 1
            elif flags["st"][i, j]:
                stats["cells_st"] += 1

    if not filter_on:
        return [c for c in ranking[:top_n] if c in mkt.cidx]

    assert flags is not None
    cidx = mkt.cidx
    keep: list[str] = []
    for c in held:
        j = cidx[c]
        if flags["sell_blocked"][i, j]:          # 停牌，卖不掉 → 必须留着
            keep.append(c)
            stats["forced_kept"] += 1
            continue
        pos = rank_pos.get(c)
        if pos is not None and pos < top_n:
            keep.append(c)
    if len(keep) > top_n:                        # 只有极端停牌才会超，按名次截断
        keep = sorted(keep, key=lambda c: rank_pos.get(c, len(ranking)))[:top_n]

    picks = list(keep)
    for c in ranking:
        if len(picks) >= top_n:
            break
        if c in picks or c not in cidx:
            continue
        j = cidx[c]
        if flags["buy_blocked"][i, j]:
            stats["filtered_buys"] += 1
            continue
        picks.append(c)
    if not picks:
        stats["all_blocked_days"] += 1
    return picks


# ---------------------------------------------------------------- 净值引擎
def nav_with_filter(mkt: hb.Market, flags: dict[str, Any] | None = None, *,
                    top_n: int = TOP_N, unit_cost: float = 0.0, nav_start: int = 0,
                    filter_on: bool = False,
                    turns_out: list[float] | None = None,
                    stats_out: dict[str, int] | None = None) -> list[float]:
    """月度再平衡、买入持有的等权 NAV；``filter_on=False`` 时与 ``nav_from_picks`` 逐位相同。"""
    stats = stats_out if stats_out is not None else {}
    for key in ("rebalances", "candidate_cells", "cells_limit_up", "cells_suspend",
                "cells_st", "filtered_buys", "forced_kept", "all_blocked_days"):
        stats.setdefault(key, 0)

    vals = np.zeros(len(mkt.codes), dtype=float)
    held: list[str] = []
    curve: list[float] = []
    cash = 1.0                       # 空仓时的现金（全名单买不到的日子不许凭空空转成 0）
    for i in range(int(nav_start), len(mkt.dates)):
        d = mkt.dates[i]
        if i > int(nav_start) and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == int(nav_start) else (float(vals.sum()) if held else cash)
        prev = mkt.dates[i - 1] if i > int(nav_start) else None
        rebalance = (i == int(nav_start)) or (
            prev is not None and (d.month != prev.month or d.year != prev.year))
        turn = 0.0
        if rebalance:
            stats["rebalances"] += 1
            ranking = mkt.rankings.get(d) or []
            picks = select_picks(held, ranking, i, mkt, flags, top_n, filter_on, stats)
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - float(unit_cost) * turn)
                new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
        cash = total
        if turns_out is not None:
            turns_out.append(float(turn))
        curve.append(float(vals.sum()) if held else cash)
    return curve


def evaluate(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp], turns: Sequence[float],
             cost_bp: float) -> dict[str, Any]:
    stats, pairs = hb.alpha_of(curve, bench, dates)
    metrics = cc.nav_metrics(curve)
    half = len(curve) // 2
    return {
        "cost_bp": float(cost_bp),
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "info_ratio": stats.get("info_ratio"),
        "hit_rate": stats.get("hit_rate"),
        "n_months": stats.get("n_months"),
        "annualized_return": qp.annualized(curve, dates),
        "max_dd": metrics.get("max_dd"),
        "sharpe": metrics.get("sharpe"),
        "turnover_sum": round(float(sum(turns)), 4),
        "breakeven_bp": (round(float(stats.get("alpha_annual") or 0.0) / float(sum(turns)) * 1e4, 1)
                         if float(sum(turns)) > 0 else None),
        "seg_front_alpha": ap_alpha(pairs[:len(pairs) // 2]),
        "seg_back_alpha": ap_alpha(pairs[len(pairs) // 2:]),
        "max_dd_front": cc.nav_metrics(curve[:half]).get("max_dd"),
        "max_dd_back": cc.nav_metrics(curve[half:]).get("max_dd"),
    }


def ap_alpha(pairs: Sequence[tuple[str, float]]) -> float | None:
    return ap.alpha_stats(pairs).get("alpha_annual")


# ---------------------------------------------------------------- 守门
def gate_reference(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """参照窗等权复现 alpha_power 落盘。"""
    return ws.gate_reference(raw, items)


def gate_parity(mkt: hb.Market, nav_start: int, unit_cost: float) -> dict[str, Any]:
    """不过滤路径 vs 官方 nav_from_picks：曲线与逐日换手逐位相同。"""
    indices = ws.rebalance_indices(mkt, nav_start)
    picks = {mkt.dates[i]: qp.picks_at(mkt, i, TOP_N) for i in indices}
    turns: list[float] = []
    mine = nav_with_filter(mkt, None, unit_cost=unit_cost, nav_start=nav_start,
                           filter_on=False, turns_out=turns)
    cut = hb.Market(dates=mkt.dates[nav_start:], codes=list(mkt.codes),
                    price=mkt.price[nav_start:], rankings=mkt.rankings, cidx=dict(mkt.cidx))
    ref_curve, ref_turns = qp.nav_from_picks(cut, picks, unit_cost)
    n = min(len(mine), len(ref_curve))
    curve_diff = float(np.max(np.abs(np.asarray(mine[:n]) - np.asarray(ref_curve[:n])))
                       / max(1e-12, abs(ref_curve[0])))
    turn_diff = float(np.max(np.abs(np.asarray(turns[:n]) - np.asarray(ref_turns[:n]))))
    return {"curve_rel_diff": curve_diff, "turnover_max_abs_diff": turn_diff,
            "turnover_sum_mine": round(float(sum(turns)), 4),
            "turnover_sum_ref": round(float(sum(ref_turns)), 4),
            "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL)}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    names = json.loads((Path(data_dir) / "stock_names.json").read_text(encoding="utf-8"))
    payload_in = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])

    gates = {"reference": gate_reference(raw, items)}
    win = ws.main_window(raw, items, WINDOW[0], WINDOW[1], TOP_N, WARMUP_DAYS)
    mkt, nav_start, bench = win["mkt"], win["nav_start"], win["bench"]
    gates["parity"] = gate_parity(mkt, nav_start, PRIMARY_COST / 1e4)
    gates["passed"] = bool(gates["reference"]["passed"] and gates["parity"]["ok"])

    flags = build_flags(raw, mkt, names)
    # PIT 可实施口径：只剔涨停/停牌（当日可观测）；ST 用当前名称回填含后视信息，单列一臂
    flags_pit = {**flags, "buy_blocked": flags["suspend"] | flags["limit_up"]}
    arms = (("control", "对照组（不过滤）", None, False),
            ("filtered", "实验组（含 ST，静态后视）", flags, True),
            ("pit", "实验组（仅涨停/停牌，PIT 可实施）", flags_pit, True))
    table: dict[str, dict[str, Any]] = {key: {} for key, _, _, _ in arms}
    stats: dict[str, dict[str, int]] = {key: {} for key, _, _, _ in arms}
    for label, _cn, arm_flags, filter_on in arms:
        for cost in COSTS_BP:
            turns: list[float] = []
            block: dict[str, int] = {}
            curve = nav_with_filter(mkt, arm_flags, unit_cost=cost / 1e4, nav_start=nav_start,
                                    filter_on=filter_on, turns_out=turns, stats_out=block)
            row = evaluate(curve, bench[cost], mkt.dates[nav_start:], turns, cost)
            table[label][f"{cost:g}"] = row
            stats[label] = block
            print(f"[{label}] cost={cost:g}bp 换手 {row['turnover_sum']:.4f}｜"
                  f"超额 {_pct(row['alpha_annual'], 4)}｜t {row['t_stat']}｜"
                  f"IR {row['info_ratio']}｜回撤 {_pct(row['max_dd'])}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/tradability_filter_ab.py",
            "window": list(WINDOW),
            "ref_window": list(REF_WINDOW),
            "top_n": TOP_N,
            "period": PERIOD,
            "warmup_days": WARMUP_DAYS,
            "n_codes": win["n_codes"],
            "rebalances": stats["control"].get("rebalances"),
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
        },
        "gates": gates,
        "flags": flags["shares"],
        "stats": stats,
        "table": table,
        "conclusion": conclusions(table, stats, flags["shares"], gates),
    }
    return payload


def _delta(a: Any, b: Any) -> float:
    if a is None or b is None or not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return 0.0
    return float(a) - float(b)


def conclusions(table: dict[str, dict[str, Any]], stats: dict[str, dict[str, int]],
                shares: dict[str, Any], gates: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not gates.get("passed"):
        return ["守门未过：本脚本与研究基线口径不一致，下列数字全部作废。"]
    c16 = table["control"][f"{PRIMARY_COST:g}"]
    f16 = table["filtered"][f"{PRIMARY_COST:g}"]
    cells = max(1, stats["filtered"].get("candidate_cells", 1))
    lu = stats["filtered"].get("cells_limit_up", 0)
    sp = stats["filtered"].get("cells_suspend", 0)
    st = stats["filtered"].get("cells_st", 0)
    out.append(
        f"调仓日 top30 的候选格子里，不可买入的占 {(lu + sp + st) / cells:.2%}"
        f"（涨停 {lu / cells:.2%}、停牌 {sp / cells:.2%}、ST {st / cells:.2%}，共 {cells} 格）。"
        "这些票在不过滤的回测里照样按收盘价成交——回测和现实的第一个系统性偏差就在这里。")
    out.append(
        f"过滤并顺延后：双边换手 {c16['turnover_sum']:.2f} → {f16['turnover_sum']:.2f}"
        f"（{_delta(f16['turnover_sum'], c16['turnover_sum']):+.2f}），"
        f"16bp 后年化超额 {_pct(c16['alpha_annual'])} → {_pct(f16['alpha_annual'])}"
        f"（{_pp(_delta(f16['alpha_annual'], c16['alpha_annual']))}），"
        f"t {c16['t_stat']} → {f16['t_stat']}，IR {c16['info_ratio']} → {f16['info_ratio']}。")
    p16 = table["pit"][f"{PRIMARY_COST:g}"]
    st_cells = stats["filtered"].get("cells_st", 0)
    out.append(
        f"把 ST 拿掉、只留「当日可观测」的涨停/停牌过滤（PIT 臂）："
        f"16bp 后超额 {_pct(p16['alpha_annual'])}（{_pp(_delta(p16['alpha_annual'], c16['alpha_annual']))} vs 对照），"
        f"t {p16['t_stat']}，IR {p16['info_ratio']}，换手 {p16['turnover_sum']:.2f}。"
        f"**含 ST 那一臂多出来的部分不可当结论**：ST 是用 `stock_names.json` 的当前名称回填全历史，"
        f"等于「今天知道谁是 ST 就去改 2021 年的组合」，是后视偏差（{st_cells} 个 ST 候选格全靠它）；"
        f"仓库里没有历史戴帽/摘帽表，这条在真实决策里不可实施。")
    turn_delta = _delta(p16["turnover_sum"], c16["turnover_sum"])
    alpha_delta = _delta(p16["alpha_annual"], c16["alpha_annual"])
    if abs(alpha_delta) <= 0.005 and abs(turn_delta) <= 0.5:
        out.append(
            "PIT 臂（只剔当日可观测的涨停/停牌）带来的差异落在噪声以内：可交易性不是当前回测"
            "超额的来源，也不是漏洞；这条旋钮不改变「alpha 统计上不可区分于 0」的现状。")
    elif alpha_delta < 0:
        out.append(
            f"PIT 臂超额反而低了 {abs(alpha_delta) * 100:.2f}pp——被剔掉的那批票贡献了部分"
            "样本内超额，而这部分**本来就不可能买到**；真实可交易口径比现在的回测更差，"
            "任何基于现状口径的乐观读数都要再打折。")
    else:
        out.append(
            f"PIT 臂超额高了 {alpha_delta * 100:.2f}pp：涨停/停牌那批票在样本内更差，"
            "但这只是五年一段窗口的工程读数，先按「待复核」处理，不进任何默认口径。")
    forced = stats["filtered"].get("forced_kept", 0)
    blocked = stats["filtered"].get("all_blocked_days", 0)
    if forced or blocked:
        out.append(
            f"停牌卖不掉、被迫留在组合的持仓 {forced} 票·次；整张名单都买不到、"
            f"只能不交易的调仓日 {blocked} 次。这两类都没有被回测当成「照常成交」，"
            "是本次 A/B 比旧口径更接近现实的地方。")
    else:
        out.append(
            "停牌卖不掉、整张名单买不到这两种极端情形在本窗口计数为 0——因为停牌股当日"
            "**没有因子值，本来就进不了排名前 30**（选票层已经把它挡在外面）。"
            "机制仍按「卖不掉就不能卖」实现，并用单测钉住（全不可交易日不许凭空空转）。")
    out.append(
        "口径限制：停牌=数据源当日无行（会把因子缺失误记为停牌），ST 用当前名称静态回填、"
        "不知道历史戴帽摘帽，涨停按收盘涨幅够板别上限判定；全部为样本内工程检验，"
        "`promotion_allowed=false`，不构成可实盘/可盈利表述。")
    return out


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):+.{digits}%}"
    return "—"


def _pp(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v) * 100:+.2f}pp"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{digits}f}"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta, gates, flags = payload["meta"], payload["gates"], payload["flags"]
    stats = payload["stats"]
    table = payload["table"]
    ref = gates["reference"]
    par = gates["parity"]
    lines = [
        "# 可交易性过滤 A/B：涨停 / 停牌 / ST 剔除后，五年超额与换手怎么变（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab/tradability_filter_ab.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度调仓｜{meta['rebalances']} 次调仓｜"
        f"{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += [
        "",
        "## 守门（不过就不许读下面的表）",
        "",
        "| 项目 | 本脚本 | 基线 | 判定 |",
        "|---|---|---|---|",
        f"| 参照窗换手 | {ref['got']['turnover']:.4f} | 33.4192 | "
        f"{'PASS' if ref['checks']['turnover'] else 'FAIL'} |",
        f"| 参照窗 16bp 超额 | {_pct(ref['got']['alpha_16'], 4)} | {_pct(ref['expected']['alpha_16'], 4)} | "
        f"{'PASS' if ref['checks']['alpha_16'] else 'FAIL'} |",
        f"| 参照窗 t | {ref['got']['t_16']} | {ref['expected']['t_16']} | "
        f"{'PASS' if ref['checks']['t_16'] else 'FAIL'} |",
        f"| 五年窗不过滤 vs `nav_from_picks` 净值逐点 | {par['curve_rel_diff']:.2e} | 1e-12 | "
        f"{'PASS' if par['ok'] else 'FAIL'} |",
        f"| 五年窗逐日换手最大差 | {par['turnover_max_abs_diff']:.2e} | 1e-12 | "
        f"{'PASS' if par['ok'] else 'FAIL'} |",
        "",
        f"总判定：**{'通过' if gates['passed'] else '未通过，结论作废'}**。",
        "",
        "## 不可交易状态占比",
        "",
        "| 粒度 | 停牌 | 涨停 | ST | 任一不可买 | 样本格数 |",
        "|---|---|---|---|---|---|",
        f"| 调仓日 top30 候选格 | {stats['filtered']['cells_suspend']} | "
        f"{stats['filtered']['cells_limit_up']} | {stats['filtered']['cells_st']} | "
        f"{stats['filtered']['cells_suspend'] + stats['filtered']['cells_limit_up'] + stats['filtered']['cells_st']} | "
        f"{stats['filtered']['candidate_cells']} |",
        f"| 占比（候选格） | {stats['filtered']['cells_suspend'] / max(1, stats['filtered']['candidate_cells']):.2%} | "
        f"{stats['filtered']['cells_limit_up'] / max(1, stats['filtered']['candidate_cells']):.2%} | "
        f"{stats['filtered']['cells_st'] / max(1, stats['filtered']['candidate_cells']):.2%} | "
        f"{(stats['filtered']['cells_suspend'] + stats['filtered']['cells_limit_up'] + stats['filtered']['cells_st']) / max(1, stats['filtered']['candidate_cells']):.2%} | — |",
        f"| 全窗逐日 × 全池 | {flags['suspend']:.2%} | {flags['limit_up']:.2%} | {flags['st']:.2%} | "
        f"{flags['buy_blocked']:.2%} | {flags['n_cells']} |",
        "",
        "「候选格」= 每个调仓日排名前 30 的票 × 调仓次数，是回测里真正要下买单的那批；"
        "「全窗逐日 × 全池」含大量非调仓日与停牌日，只作背景，不要拿它当交易影响面。",
        "",
        "**ST 那一列是后视口径**：`data/stock_names.json` 只有当前名称，用它回填 2021 年的组合"
        "等于「今天知道谁是 ST，就去改五年前的名单」。所以主表拆成两臂——含 ST 的一臂只能看量级，"
        "**不能当可实现收益**；PIT 臂只剔「当日可观测」的涨停/停牌，才是真实决策能落地的口径。",
        "",
        "## A/B 主表",
        "",
        "| 组 | 成本(单位 Σ\\|Δw\\|) | 年化超额 | t | IR | 双边换手 | 年化收益 | 最大回撤 | 打平点 bp | 前半超额 | 后半超额 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, cn in (("control", "对照组（不过滤）"),
                      ("filtered", "实验组（含 ST，静态后视）"),
                      ("pit", "实验组（仅涨停/停牌，PIT）")):
        for cost in COSTS_BP:
            row = table[label][f"{cost:g}"]
            lines.append(
                f"| {cn} | {cost:g}bp | {_pct(row['alpha_annual'])} | {row['t_stat']} | "
                f"{_num(row['info_ratio'], 3)} | {row['turnover_sum']:.2f} | "
                f"{_pct(row['annualized_return'])} | {_pct(row['max_dd'])} | "
                f"{row['breakeven_bp'] if row['breakeven_bp'] is not None else '—'} | "
                f"{_pct(row['seg_front_alpha'])} | {_pct(row['seg_back_alpha'])} |")
    lines += [
        "",
        "## 机制诊断",
        "",
        "| 项目 | 对照组 | 实验组（含 ST） | PIT 臂 |",
        "|---|---|---|---|",
        f"| 调仓次数 | {stats['control']['rebalances']} | {stats['filtered']['rebalances']} | {stats['pit']['rebalances']} |",
        f"| 因不可买而顺延的买单（票·次） | 0 | {stats['filtered']['filtered_buys']} | {stats['pit']['filtered_buys']} |",
        f"| 停牌卖不掉被迫留下（票·次） | 0 | {stats['filtered']['forced_kept']} | {stats['pit']['forced_kept']} |",
        f"| 全名单买不到、整期不交易（次） | 0 | {stats['filtered']['all_blocked_days']} | {stats['pit']['all_blocked_days']} |",
        "",
        "## 口径与限制（读结论前先读这段）",
        "",
        "- 停牌 = 数据源当日**没有该股的行**（`_read_stock_panel` 已把 volume<=0 过滤掉），"
        "  所以「因子缺失但确有成交」的日子也会被记成停牌——这是**保守近似**，方向对但不精确。",
        "- ST 用 `data/stock_names.json` 的**当前名称**回填全历史：不知道何时戴帽/摘帽，"
        "  等于「今天叫 ST 的票，历史上每一天都被当成 ST」。属于静态近似，占比会偏高。",
        "- 涨停按「收盘 / 上一有报价日收盘 ≥ 板别上限 −0.5pp」判定；主板 10%、创业板/科创 20%。"
        "  跨停牌复牌首日的巨大涨幅会被误判成涨停。",
        "- 实验组对**买入**过滤；已持有停牌票卖不掉，强制留下；整张名单都买不到时保持原仓/空仓不交易。",
        "- 全部为样本内/验证段工程检验：不是实盘成交，不是收益预测，"
        "`promotion_allowed=false`，不构成「可实盘/可盈利」表述。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="可交易性过滤 A/B（涨停/停牌/ST）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    print(f"守门 {'PASS' if payload['gates']['passed'] else 'FAIL'}", flush=True)
    return 0 if payload["gates"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
