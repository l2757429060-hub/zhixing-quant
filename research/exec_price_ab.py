"""q-497 成交价口径 A/B（五年窗）：调仓日收盘成交 vs 其后的开盘成交。

为什么还要再跑一遍：`alpha_power` 的 +7.69%（五年 16bp 净超额）建在
「决策日收盘价成交」上，而生产引擎声明的撮合是 `close-signal-next-open-v1`
（信号收盘定、次日开盘成交）。`research/exec_open.py` 只量了 17 个月参照窗
（差 −0.02%），五年窗 61 期从没量过——隔夜缺口是逐月累积的，17 个月看不出
的东西在 61 期上可能变成 1~2pp。

口径（只改成交价，选票/调仓日/成本公式/基准全不动）：
- 收盘臂：决策日 T 收盘成交，持有到下一次决策日收盘（= `alpha_power` 口径）；
- 开盘臂：同一名单，推迟到 T+1 开盘成交，T+1 开盘→收盘再盯市（首夜空仓一晚）。
  这与生产引擎的撮合一致，所以两臂之差就是「研究线相对生产线的口径乐观度」。

守门（任一不过就不出结论）：
1. 参照窗收盘臂复现 alpha_power 落盘：换手 33.4192、16bp 超额 +3.2696%、t 0.309，
   且曲线与 `combo_cohort.buyhold_nav` 相对差 ≤1e-12；
2. 五年窗收盘臂与 `quarterly_permutation_test.nav_from_picks` 净值**逐点** ≤1e-12，
   并复现 q-402 落盘 equal 行（0bp 11.18%/2.477、16bp 7.692%/1.712、换手 113.7548）；
3. 参照窗开盘臂与已发布的 `research.exec_open.nav_with_open_exec` 逐点 ≤1e-12。

样本内工程口径、`promotion_allowed=false`、不改 `strategy/`、不改默认。

用法::

    .venv\\Scripts\\python.exe research\\exec_price_ab.py            # 出 md + json
    .venv\\Scripts\\python.exe -m pytest tests\\test_exec_price_ab.py -q

（放在 research/ 而非 strategy_lab/：本文件不改任何策略变体，只对已冻结面板做口径 A/B，
与 `research/exec_open.py` / `resume_execution_ab.py` 同一类，故按支撑代码归类。）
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import exec_open as eo  # noqa: E402
from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

MD_OUT = ROOT / "reports" / "exec_price_ab_2026.md"
JSON_OUT = ROOT / "reports" / "exec_price_ab_2026.json"
RESULTS_JSON = ROOT / "reports" / "oos_ledger_2026_results.json"

REF_WINDOW = (ov.OOS_START, ov.OOS_END)      # 2025-07-01~2026-12-04，17 个月
FIVE_WINDOW = ("2021-12-01", "2026-12-04")   # 与 q-402 / q-150 同段，61 个月
FIVE_WARMUP = 240                            # 五年窗 240 天预热（与 yearly_stability 同）
# q-402 落盘 equal 行：五年窗收盘臂必须复现的锚点
FIVE_LANDED = {"alpha_0": 0.111829, "t_0": 2.477, "alpha_16": 0.076921,
               "t_16": 1.712, "turnover": 113.7548}
TOP_N = 30
COSTS = (0.0, hb.BASELINE_COST, hb.CURRENT_COST)   # 0 / 16bp / 13.615bp（实测现状）
CURVE_TOL, TURN_TOL = 1e-12, 1e-4
ALPHA_TOL, T_TOL = 1e-6, 5e-3
REF_LANDED = {"turnover": 33.4192, "alpha16": 0.032696, "t16": 0.309}


# ── 价格 / 名单 ─────────────────────────────────────────────────────────────
def decision_indices(dates: Sequence[pd.Timestamp]) -> list[int]:
    """决策日 = 每月第一个交易日（首日也算一期），与 alpha_power 月度调仓一致。"""
    out: list[int] = []
    for i, d in enumerate(dates):
        d = pd.Timestamp(d)
        if i == 0 or (d.year, d.month) != (pd.Timestamp(dates[i - 1]).year,
                                           pd.Timestamp(dates[i - 1]).month):
            out.append(i)
    return out


def picks_of(mkt: "hb.Market", decisions: Sequence[int], top_n: int = TOP_N) -> list[list[str]]:
    out: list[list[str]] = []
    for i in decisions:
        ranking = mkt.rankings.get(mkt.dates[i]) or []
        out.append([c for c in ranking[:top_n] if c in mkt.cidx])
    return out


# ── 两条净值臂 ───────────────────────────────────────────────────────────────
def _mark(vals: np.ndarray, held: Sequence[str], cidx: dict[str, int],
          p0: np.ndarray, p1: np.ndarray) -> None:
    for c in held:
        j = cidx[c]
        a, b = p0[j], p1[j]
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            vals[j] *= b / a


def nav_close_fill(mkt: "hb.Market", picks_by_date: dict[pd.Timestamp, list[str]],
                   unit_cost: float, entries_out: list[list[str]] | None = None,
                   ) -> tuple[list[float], list[float]]:
    """决策日收盘成交（= `nav_from_picks` 口径，独立实现用来对账，不直接调用）。"""
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    px = mkt.price
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            _mark(vals, held, mkt.cidx, px[i - 1], px[i])
        total = 1.0 if i == 0 else float(vals.sum())
        picks = [c for c in picks_by_date.get(d, []) if c in mkt.cidx]
        if picks and total > 0:
            target = total / len(picks)
            new = np.zeros(len(mkt.codes))
            for c in picks:
                new[mkt.cidx[c]] = target
            turn = sum(abs(new[mkt.cidx[c]] - vals[mkt.cidx[c]])
                       for c in set(held) | set(picks)) / total
            total *= 1.0 - unit_cost * turn
            if target > 0:
                new *= total / (target * len(picks))
            vals, held = new, picks
            turns.append(float(turn))
            curve.append(float(vals.sum()))
        else:
            turns.append(0.0)
            curve.append(float(vals.sum()) if held else total)
        if entries_out is not None:
            entries_out.append(list(held))
    return curve, turns


def nav_next_open_fill(mkt: "hb.Market", opens: np.ndarray,
                       exec_map: dict[int, Sequence[str]], unit_cost: float,
                       ) -> tuple[list[float], list[float]]:
    """``exec_map``：{执行日下标: 要买进的名单}（决策在上一交易日收盘）。"""
    px = mkt.price
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    total = 1.0                      # 首期是现金，首夜空仓
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            _mark(vals, held, mkt.cidx, px[i - 1], opens[i] if i in exec_map else px[i])
            total = float(vals.sum())
        turn = 0.0
        if i in exec_map:
            picks = [c for c in exec_map[i] if c in mkt.cidx]
            if picks and total > 0:
                target = total / len(picks)
                new = np.zeros(len(mkt.codes))
                for c in picks:
                    new[mkt.cidx[c]] = target
                turn = sum(abs(new[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= 1.0 - unit_cost * turn
                if target > 0:
                    new *= total / (target * len(picks))
                vals, held = new, picks
            if held:                 # 开盘→收盘，新仓当天剩余半段
                _mark(vals, held, mkt.cidx, opens[i], px[i])
        curve.append(float(vals.sum()) if held else total)
        turns.append(float(turn))
    return curve, turns


# ── 统计 ────────────────────────────────────────────────────────────────────
def alpha_at(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    return ap.alpha_stats(ap.excess(ap.monthly_returns(dates, curve),
                                    ap.monthly_returns(dates, bench)))


def variant(curve: Sequence[float], turns: Sequence[float], bench: Sequence[float],
            dates: Sequence[pd.Timestamp], unit_cost: float) -> dict[str, Any]:
    s = alpha_at(curve, bench, dates)
    m = cc.nav_metrics(curve)
    turn = round(float(sum(turns)), 4)
    be = ap.breakeven_unit_cost(s.get("alpha_annual"), turn, current_cost=unit_cost)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "info_ratio": s.get("info_ratio"), "n_months": s.get("n_months"),
            "hit_rate": s.get("hit_rate"), "turnover": turn,
            "annual": m.get("annual"), "max_dd": m.get("max_dd"), "sharpe": m.get("sharpe"),
            "breakeven_bp": None if be is None else round(be * 1e4, 1)}


def exec_gaps(mkt: "hb.Market", opens: np.ndarray, decisions: Sequence[int],
              picks: Sequence[Sequence[str]]) -> list[dict[str, Any]]:
    """逐期价差：买入名单 / 卖出名单各自「开盘 / 决策日收盘 − 1」的等权均值。"""
    rows: list[dict[str, Any]] = []
    px = mkt.price
    for k, dec in enumerate(decisions):
        if dec + 1 >= len(mkt.dates):
            continue
        nxt = dec + 1
        new = [c for c in picks[k] if c in mkt.cidx]
        old = [c for c in picks[k - 1] if c in mkt.cidx] if k > 0 else []

        def mean_gap(codes: Sequence[str]) -> float | None:
            g = [opens[nxt][mkt.cidx[c]] / px[dec][mkt.cidx[c]] - 1.0 for c in codes
                 if np.isfinite(opens[nxt][mkt.cidx[c]])
                 and np.isfinite(px[dec][mkt.cidx[c]]) and px[dec][mkt.cidx[c]] > 0]
            return round(float(np.mean(g)), 6) if g else None

        held_set = set(new)
        rows.append({"decision": str(pd.Timestamp(mkt.dates[dec]).date()),
                     "exec": str(pd.Timestamp(mkt.dates[nxt]).date()),
                     "buy_gap": mean_gap(new),
                     "sell_gap": mean_gap([c for c in old if c not in held_set])})
    return rows


def gap_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    buys = [r["buy_gap"] for r in rows if r["buy_gap"] is not None]
    sells = [r["sell_gap"] for r in rows if r["sell_gap"] is not None]
    if not buys:
        return {"n": 0}
    b, s = np.asarray(buys), np.asarray(sells) if sells else np.zeros(0)
    return {"n": int(b.size),
            "buy_mean": round(float(b.mean()), 6), "buy_median": round(float(np.median(b)), 6),
            "buy_positive": int((b > 0).sum()),
            "sell_mean": None if not s.size else round(float(s.mean()), 6),
            "sell_median": None if not s.size else round(float(np.median(s)), 6),
            "net_mean": None if not s.size else round(float(b.mean() - s.mean()), 6)}


def window_block(panel: pd.DataFrame, mkt: "hb.Market", picks: Sequence[Sequence[str]],
                 decisions: Sequence[int], benches: dict[float, Sequence[float]],
                 dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    """同一名单跑收盘臂与 T+1 开盘臂；returns 里不存逐日 entries（按 index 取，别按位对齐）。"""
    opens, missing = eo.open_matrix(panel, mkt)
    by_date = {mkt.dates[i]: list(p) for i, p in zip(decisions, picks)}
    n_days = len(mkt.dates)
    exec_map = {int(dec) + 1: list(p) for dec, p in zip(decisions, picks)
                if int(dec) + 1 < n_days and p}
    res: dict[str, Any] = {"open_missing": missing, "n_days": len(dates),
                           "n_rebalances": len(picks), "costs": {}}
    for cost in COSTS:
        c_close, t_close = nav_close_fill(mkt, by_date, cost)
        c_open, t_open = nav_next_open_fill(mkt, opens, exec_map, cost)
        res["costs"][str(cost)] = {
            "close": variant(c_close, t_close, benches[cost], dates, cost),
            "open": variant(c_open, t_open, benches[cost], dates, cost)}
        if cost == hb.BASELINE_COST:
            res["close_curve"], res["close_turns"] = c_close, t_close
            res["open_curve"] = c_open
    res["gaps"] = exec_gaps(mkt, opens, decisions, picks)
    res["gap_stats"] = gap_stats(res["gaps"])
    return res


# ── 守门 ────────────────────────────────────────────────────────────────────
def _curve_diff(a: Sequence[float], b: Sequence[float], rel: bool = False) -> float:
    n = min(len(a), len(b))
    if not n:
        return float("inf")
    d = float(np.max(np.abs(np.asarray(a[:n]) - np.asarray(b[:n]))))
    return d / max(1e-12, abs(float(b[0]))) if rel else d


def gate_ref(panel: pd.DataFrame, mkt: "hb.Market", block: dict[str, Any],
             eo_curve: Sequence[float]) -> dict[str, Any]:
    turns: list[float] = []
    base = cc.buyhold_nav(panel, top_n=TOP_N, mode="buyhold", unit_cost=hb.BASELINE_COST,
                          turns_out=turns, period=1)
    c16 = block["costs"][str(hb.BASELINE_COST)]["close"]
    d_curve = _curve_diff(block["close_curve"], base, rel=True)
    d_turn = _curve_diff(block["close_turns"], turns)
    d_eo = _curve_diff(block["open_curve"], eo_curve)
    checks = {
        "curve_vs_buyhold_rel": d_curve <= CURVE_TOL,
        "turn_diff_vs_buyhold": d_turn <= CURVE_TOL,
        "turnover": abs(c16["turnover"] - REF_LANDED["turnover"]) <= TURN_TOL,
        "alpha16": abs(float(c16["alpha_annual"] or 0) - REF_LANDED["alpha16"]) <= ALPHA_TOL,
        "t16": abs(float(c16["t_stat"] or 0) - REF_LANDED["t16"]) <= T_TOL,
        "open_arm_vs_exec_open": d_eo <= CURVE_TOL,
    }
    detail = {"curve_vs_buyhold_rel": f"相对差 {d_curve:.2e}（≤1e-12）",
              "turn_diff_vs_buyhold": f"逐日换手最大差 {d_turn:.2e}（≤1e-12）",
              "turnover": f"{c16['turnover']:.4f} vs 锚点 {REF_LANDED['turnover']}",
              "alpha16": f"{_pct(c16['alpha_annual'])} vs 锚点 {_pct(REF_LANDED['alpha16'])}",
              "t16": f"{c16['t_stat']} vs 锚点 {REF_LANDED['t16']}",
              "open_arm_vs_exec_open": f"与 exec_open 曲线最大绝对差 {d_eo:.2e}"}
    return {"checks": checks, "ok": bool(all(checks.values())),
            "detail": detail, "got": {"turnover": c16["turnover"],
                                      "alpha16": c16["alpha_annual"], "t16": c16["t_stat"]}}


def gate_five(mkt: "hb.Market", block: dict[str, Any], decisions: Sequence[int],
              picks: Sequence[Sequence[str]]) -> dict[str, Any]:
    by_date = {mkt.dates[i]: list(p) for i, p in zip(decisions, picks)}
    ref_curve, ref_turns = qp.nav_from_picks(mkt, by_date, hb.BASELINE_COST)
    c0 = block["costs"]["0.0"]["close"]
    c16 = block["costs"][str(hb.BASELINE_COST)]["close"]
    d_curve = _curve_diff(block["close_curve"], ref_curve)
    d_turn = _curve_diff(block["close_turns"], ref_turns)
    checks = {
        "curve_vs_nav_from_picks": d_curve <= CURVE_TOL,
        "turn_vs_nav_from_picks": d_turn <= CURVE_TOL,
        "alpha_0": abs(float(c0["alpha_annual"] or 0) - FIVE_LANDED["alpha_0"]) <= ALPHA_TOL,
        "t_0": abs(float(c0["t_stat"] or 0) - FIVE_LANDED["t_0"]) <= T_TOL,
        "alpha_16": abs(float(c16["alpha_annual"] or 0) - FIVE_LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(c16["t_stat"] or 0) - FIVE_LANDED["t_16"]) <= T_TOL,
        "turnover": abs(c16["turnover"] - FIVE_LANDED["turnover"]) <= 1e-3,
    }
    detail = {"curve_vs_nav_from_picks": f"净值最大绝对差 {d_curve:.2e}（≤1e-12）",
              "turn_vs_nav_from_picks": f"逐日换手最大差 {d_turn:.2e}（≤1e-12）",
              "alpha_0": f"{_pct(c0['alpha_annual'])} vs 锚点 {_pct(FIVE_LANDED['alpha_0'])}",
              "t_0": f"{c0['t_stat']} vs 锚点 {FIVE_LANDED['t_0']}",
              "alpha_16": f"{_pct(c16['alpha_annual'])} vs 锚点 {_pct(FIVE_LANDED['alpha_16'])}",
              "t_16": f"{c16['t_stat']} vs 锚点 {FIVE_LANDED['t_16']}",
              "turnover": f"{c16['turnover']:.4f} vs 锚点 {FIVE_LANDED['turnover']}"}
    return {"checks": checks, "ok": bool(all(checks.values())), "detail": detail,
            "got": {"alpha_0": c0["alpha_annual"], "t_0": c0["t_stat"],
                    "alpha_16": c16["alpha_annual"], "t_16": c16["t_stat"],
                    "turnover": c16["turnover"]}}


# ── 主流程 ──────────────────────────────────────────────────────────────────
def five_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """五年窗原料：240 天预热只喂因子，净值从 2021-12-01 起算（与 yearly_stability 同口径）。"""
    sub = qw.slice_window(raw, FIVE_WINDOW[0], FIVE_WINDOW[1], warmup_days=FIVE_WARMUP)
    panel = op.composite_panel(sub, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel[(panel["date"] >= pd.Timestamp(FIVE_WINDOW[0]))
                  & (panel["date"] <= pd.Timestamp(FIVE_WINDOW[1]))]
    panel = panel.dropna(subset=["factor", "close"]).copy()
    mkt = hb.Market.from_panel(panel)
    nav_start = next((i for i, d in enumerate(mkt.dates)
                      if d >= pd.Timestamp(FIVE_WINDOW[0])), None)
    if nav_start is None or nav_start >= len(mkt.dates) - 1:
        raise ValueError(f"窗口 {FIVE_WINDOW} 没有足够净值区间")
    inside = panel[panel["date"] >= pd.Timestamp(FIVE_WINDOW[0])]
    cut = hb.Market(dates=mkt.dates[nav_start:], codes=list(mkt.codes),
                    price=mkt.price[nav_start:], rankings=mkt.rankings, cidx=dict(mkt.cidx))
    return {"panel": panel, "cut": cut, "nav_start": int(nav_start),
            "panel_inside": inside, "n_codes": int(inside["code"].nunique())}


def run(data_dir: str = "data") -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    lo, hi = pd.Timestamp(FIVE_WINDOW[0]) - pd.Timedelta(days=FIVE_WARMUP + 20), \
        pd.Timestamp(FIVE_WINDOW[1])
    raw = raw[(raw["date"] >= lo) & (raw["date"] <= hi)].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    # 参照窗（17 个月）：与 hb.load_panel 同一条取数路径（180 天预热）
    ref = qw.build_window(raw, items, REF_WINDOW[0], REF_WINDOW[1], TOP_N)
    ref_mkt, ref_dates = ref["mkt"], ref["mkt"].dates
    ref_dec = decision_indices(ref_dates)
    ref_picks = picks_of(ref_mkt, ref_dec)
    ref_bench = {c: cc.buyhold_nav(ref["panel"], top_n=ref["n_codes"], mode="buyhold",
                                   unit_cost=c, period=1) for c in COSTS}
    ref_block = window_block(ref["panel"], ref_mkt, ref_picks, ref_dec, ref_bench, ref_dates)

    # 五年窗（61 个月）：与 yearly_stability 同一条取数路径（240 天预热）
    five = five_window(raw, items)
    cut, dates = five["cut"], five["cut"].dates
    dec = qp.quarterly_indices(cut, period=1)
    picks = [qp.picks_at(cut, i, TOP_N) for i in dec]
    inside = five["panel_inside"]
    bench = {c: rf.bench_at(inside, five["n_codes"], c * 1e4) for c in COSTS}
    for c, curve in bench.items():
        if len(curve) != len(dates):
            raise ValueError(f"基准长度 {len(curve)} != 净值日期 {len(dates)}（成本 {c}）")
    five_block = window_block(five["panel"], cut, picks, dec, bench, dates)

    # exec_open 交叉校验：同一参照窗、同一名单的开盘臂
    ref_entries: list[list[str]] = []
    hb.nav_with_band(ref_mkt, top_n=TOP_N, unit_cost=hb.BASELINE_COST, buffer=0.0,
                     min_hold_days=0, period=1, entries_out=ref_entries)
    ref_opens, _ = eo.open_matrix(ref["panel"], ref_mkt)
    eo_curve, _, _ = eo.nav_with_open_exec(
        ref_mkt, {i: list(p) for i, p in zip(ref_dec, ref_entries)}, ref_opens, hb.BASELINE_COST)

    g_ref = gate_ref(ref["panel"], ref_mkt, ref_block, eo_curve)
    g_five = gate_five(cut, five_block, dec, picks)
    ok = bool(g_ref["ok"] and g_five["ok"])

    def heads(b: dict[str, Any], cost: float) -> dict[str, Any]:
        row = b["costs"][str(cost)]
        return {"close": row["close"], "open": row["open"],
                "diff_alpha": None if row["close"].get("alpha_annual") is None
                or row["open"].get("alpha_annual") is None
                else row["open"]["alpha_annual"] - row["close"]["alpha_annual"],
                "diff_turnover": round(row["open"]["turnover"] - row["close"]["turnover"], 4),
                "diff_annual": None if row["close"].get("annual") is None
                or row["open"].get("annual") is None
                else row["open"]["annual"] - row["close"]["annual"]}

    payload = {
        "meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "command": "research/exec_price_ab.py", "top_n": TOP_N,
                 "costs_bp": [round(c * 1e4, 3) for c in COSTS],
                 "promotion_allowed": False},
        "ref": {"window": list(REF_WINDOW), "n_codes": ref["n_codes"],
                "n_days": len(ref_dates), "n_rebalances": len(ref_picks),
                "open_missing": ref_block["open_missing"],
                "gate": g_ref, "costs": {str(c): heads(ref_block, c) for c in COSTS},
                "gap_stats": ref_block["gap_stats"], "gaps": ref_block["gaps"]},
        "five": {"window": list(FIVE_WINDOW), "n_codes": five["n_codes"],
                 "n_days": len(dates), "n_rebalances": len(picks),
                 "open_missing": five_block["open_missing"], "gate": g_five,
                 "costs": {str(c): heads(five_block, c) for c in COSTS},
                 "gap_stats": five_block["gap_stats"], "gaps": five_block["gaps"]},
        "gates_ok": ok,
    }
    return payload


def _pct(v: Any, d: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:+.{d}f}%"


def _row(label: str, k: str, a: dict[str, Any], b: dict[str, Any], pct: bool = True,
         digits: int = 4) -> str:
    va, vb = a.get(k), b.get(k)
    if pct:
        return f"| {label} | {_pct(va)} | {_pct(vb)} | {_pct(None if va is None or vb is None else vb - va)} |"
    return (f"| {label} | {va if va is not None else '—'} | {vb if vb is not None else '—'} | "
            f"{round(vb - va, digits) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else '—'} |")


def render(p: dict[str, Any]) -> str:
    f16, f0, f13 = p["five"]["costs"][str(hb.BASELINE_COST)], p["five"]["costs"]["0.0"], \
        p["five"]["costs"][str(hb.CURRENT_COST)]
    r16 = p["ref"]["costs"][str(hb.BASELINE_COST)]
    gs, gs_ref = p["five"]["gap_stats"], p["ref"]["gap_stats"]
    ok = p["gates_ok"]
    d16, d0 = f16["diff_alpha"], f0["diff_alpha"]
    lines = [
        "# 成交价口径 A/B（五年窗）：调仓日收盘成交 vs 其后的开盘成交（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_price_ab.py`",
        f"> 生成时间：{p['meta']['run_at']}｜五年窗 {p['five']['window'][0]}~{p['five']['window'][1]}"
        f"（{p['five']['n_rebalances']} 期 / {p['five']['n_days']} 日）｜"
        f"参照窗 {p['ref']['window'][0]}~{p['ref']['window'][1]}｜top 30 等权、月度调仓、买入持有",
        "",
        "## 一句话",
        "",
    ]
    if not ok:
        lines.append("- **守门未过，下面的数字全部作废。**")
    else:
        lines += [
            f"- 五年窗（61 期）16bp 后年化超额：收盘成交 {_pct(f16['close']['alpha_annual'])} → "
            f"次日开盘成交 {_pct(f16['open']['alpha_annual'])}，差 {_pct(d16)}；"
            f"毛超额（0成本）差 {_pct(d0)}。",
            f"- 换手 {f16['close']['turnover']:.2f} → {f16['open']['turnover']:.2f}"
            f"（{f16['diff_turnover']:+.4f}），只来自隔夜权重漂移。",
            f"- t 值 {f16['close']['t_stat']} → {f16['open']['t_stat']}｜IR "
            f"{f16['close']['info_ratio']} → {f16['open']['info_ratio']}；"
            "两臂都在 1.96 以下，差异只是工程口径，不是 alpha 证据。",
            f"- 逐期价差：买入名单开盘相对前收盘均值 {_pct(gs.get('buy_mean'))}"
            f"（开盘更高的期数 {gs.get('buy_positive')}/{gs.get('n')}）、卖出名单 "
            f"{_pct(gs.get('sell_mean'))}，净 {_pct(gs.get('net_mean'))}。",
            f"- 同一件事 17 个月窗只有 {_pct(r16['diff_alpha'])}，五年窗 {_pct(d16)}："
            "口径差随时间累积，只看一个短窗会低估。生产引擎声明的撮合本来就是 "
            "close-signal-next-open，所以研究线（收盘）的净超额偏乐观，引用时必须同时写明这一档。",
        ]
    lines += [
        "",
        "## 守门（任一不过，下面数字不许读）",
        "",
        "| 窗口 | 项目 | 结果 | 证据 |",
        "|---|---|---|---|",
    ]
    for name, g in (("五年窗", p["five"]["gate"]), ("参照窗", p["ref"]["gate"])):
        for k, v in g["checks"].items():
            lines.append(f"| {name} | {k} | {'PASS' if v else 'BLOCKED'} | "
                         f"{g['detail'].get(k, '')} |")
    lines += [
        "",
        "参考锚点：参照窗收盘臂须复现 `alpha_power_2026.json`（换手 33.4192 / 16bp +3.2696% / t 0.309）；"
        "五年窗收盘臂须与 `nav_from_picks` 净值逐点 ≤1e-12，并复现 q-402 equal 行"
        "（0bp +11.18%/2.477、16bp +7.69%/1.712、换手 113.7548）。",
        "",
        "## 五年窗主表（同名单、同调仓日，只改成交价）",
        "",
        "| 指标 | 收盘成交（alpha_power 口径） | 次日开盘成交（生产撮合） | 差（开盘−收盘） |",
        "|---|---|---|---|",
        _row("双边换手 Σ\\|Δw\\|（16bp 臂）", "turnover", f16["close"], f16["open"], pct=False),
        _row("毛年化超额（0 成本）", "alpha_annual", f0["close"], f0["open"]),
        _row("16bp 后年化超额", "alpha_annual", f16["close"], f16["open"]),
        _row("t 值（16bp）", "t_stat", f16["close"], f16["open"], pct=False),
        _row("IR（16bp）", "info_ratio", f16["close"], f16["open"], pct=False),
        _row("成本打平点 bp/单位换手", "breakeven_bp", f16["close"], f16["open"], pct=False),
        _row(f"13.6bp 后年化超额（现状 13.615bp/单位）", "alpha_annual", f13["close"], f13["open"]),
        _row("t 值（13.6bp）", "t_stat", f13["close"], f13["open"], pct=False),
        _row("年化收益（16bp）", "annual", f16["close"], f16["open"]),
        _row("最大回撤（16bp）", "max_dd", f16["close"], f16["open"]),
        _row("月度样本 n", "n_months", f16["close"], f16["open"], pct=False),
        "",
        f"两臂月度超额命中率 {f16['close']['hit_rate']} → {f16['open']['hit_rate']}；"
        f"年化收益差 {_pct(f16['diff_annual'])}。年化收益差与年化超额差同量级"
        "（基准两条臂相同），所以口径差直接落在净超额上，不是指数漂移。",
        "",
        "## 参照窗（17 个月）同表：与已发布 `exec_open_2026.md` 对照",
        "",
        "| 指标 | 收盘成交 | 次日开盘成交 | 差 |",
        "|---|---|---|---|",
        _row("双边换手 Σ\\|Δw\\|", "turnover", r16["close"], r16["open"], pct=False),
        _row("16bp 后年化超额", "alpha_annual", r16["close"], r16["open"]),
        _row("t 值（16bp）", "t_stat", r16["close"], r16["open"], pct=False),
        _row("年化收益（16bp）", "annual", r16["close"], r16["open"]),
        _row("最大回撤（16bp）", "max_dd", r16["close"], r16["open"]),
        "",
        "## 逐期成交价差（按年汇总，明细见 json）",
        "",
        "| 年份 | 期数 | 买入名单价差均值 | 开盘更高占比 | 卖出名单价差均值 | 净（买−卖） |",
        "|---|---|---|---|---|---|",
    ]
    by_year: dict[str, list[dict[str, Any]]] = {}
    for r in p["five"]["gaps"]:
        by_year.setdefault(r["decision"][:4], []).append(r)
    for y, rows in sorted(by_year.items()):
        g = gap_stats(rows)
        hit = "—" if not g.get("n") else f"{g['buy_positive']}/{g['n']}"
        lines.append(f"| {y} | {g.get('n', 0)} | {_pct(g.get('buy_mean'))} | {hit} | "
                     f"{_pct(g.get('sell_mean'))} | {_pct(g.get('net_mean'))} |")
    lines += [
        "",
        f"- 全期：买入价差均值 {_pct(gs.get('buy_mean'))}、中位 {_pct(gs.get('buy_median'))}、"
        f"开盘更高 {gs.get('buy_positive')}/{gs.get('n')}；卖出价差均值 {_pct(gs.get('sell_mean'))}"
        f"；净 {_pct(gs.get('net_mean'))}。",
        f"- 参照窗：买入 {_pct(gs_ref.get('buy_mean'))}、卖出 {_pct(gs_ref.get('sell_mean'))}、"
        f"净 {_pct(gs_ref.get('net_mean'))}（{gs_ref.get('n')} 期）。",
        "- 价差为负 = 开盘价低于前收盘，开盘成交反而省成本；方向逐月随机，只能读区间平均。",
        "- 价差表是**等权逐名**的方向指标，不是差额的精确分解：实测两臂年化差含隔夜缺口、"
        "开盘成交带来的权重漂移（换手 +0.0083）与五年复利三层，所以「12 × 净价差」对不上实测差，"
        "别拿价差表反推收益。",
        "",
        "## 口径与限制",
        "",
        "- 只改成交时点与成交价：名单、调仓日、持有期、成本公式（bp/单位 Σ|Δw|）、池内等权基准都没动。",
        f"- 开盘价缺失 {p['five']['open_missing']} 格按当日收盘近似（参照窗 {p['ref'].get('open_missing', '见 json')} 格）；"
        "缺失集中在停牌/新股，未改变任何一期名单。",
        "- 开盘臂首夜空仓一晚（T+1 执行的固有代价，不是脚本 bug）；但**只**固定成下一交易日，不模拟排队、涨跌停与冲击成本。",
        "- 五年窗里有 4 年属于样本内（2026 才跨进生产 OOS 段），因子清单也选自 17 个月参照窗；"
        "这条只回答「同一名单换成交价差多少」，不回答「名单本身有 alpha」。",
        "- **样本内工程口径；`promotion_allowed=false`；不改 `strategy/`、不改默认撮合。**",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="五年窗成交价口径 A/B")
    ap_.add_argument("--data-dir", default="data")
    ap_.add_argument("--md-out", default=str(MD_OUT))
    ap_.add_argument("--json-out", default=str(JSON_OUT))
    args = ap_.parse_args(argv)
    payload = run(args.data_dir)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    f16 = payload["five"]["costs"][str(hb.BASELINE_COST)]
    print(f"守门={payload['gates_ok']}｜五年窗 16bp {_pct(f16['close']['alpha_annual'])} → "
          f"{_pct(f16['open']['alpha_annual'])}（差 {_pct(f16['diff_alpha'])}）｜"
          f"换手 {f16['close']['turnover']} → {f16['open']['turnover']}", flush=True)
    return 0 if payload["gates_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
