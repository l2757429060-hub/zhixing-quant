"""换手集中度的非线性冲击：平方根冲击下，季度降频的省成本还剩多少（q-180）。

为什么需要这一份：整个降频路线（月度→季度）的收益只有一条腿——**省换手 × 单位成本**。
但它有两块地基没验过：

1. **单位口径**（`reports/cost_reconcile_2026.md`，q-098）：27.23bp 是「每单位**单边**换手」，
   换成双边单位是 13.62bp/双边；`buyhold_nav` 把 `unit_cost` 乘在**双边** Σ|Δw| 上，
   所以以往「27.2bp 后净超额」那一列其实按 27.2bp×双边收费，偏保守一倍。
   本脚本所有成本一律用**双边单位**报，并给出「现状 1 tick」「现状+印花」「16bp 假设」三档。
2. **集中度**（`reports/quarter_turnover_timing_2026.md`，q-167）：季度 10.43 的双边换手
   **100% 压在季末后第一个交易日**，单次规模 1.82~1.95、最大单日占全窗 18.7%。
   线性「bp×换手」口径对集中度不敏感；真实冲击是随**单日参与率**走的（平方根律）。
   若季度的单次规模显著大于月度，平方根会把省下来的成本吃回去。

所以本脚本回答一个具体问题：**把线性成本换成平方根冲击后，季度相对月度的成本优势还剩多少、
两窗是否同向**。为此：

- 自实现 ``nav_dynamic``（逐日按当天换手取 bp），``buffer=0 / min_hold=0`` 时**必须**与
  ``hold_band.nav_with_band`` 逐位相同（容差 1e-12），否则不出结论；
- 基准（池内等权）也按同一成本模型重算，避免「组合换了模型、基准没换」的假差；
- 27.23bp 的**反解是退化的**：佣金 3bp + 1 tick 10.62bp（双边口径）已经把 13.615bp 占满，
  冲击余量为 0（甚至因四舍五入为负）。所以冲击系数只能外锚：**10bp @ 10% 参与率**
  （k=31.62bp，±50% 做敏感性），并在报告里把「反解不出来」写成结论的一部分。

口径提醒：样本内/工程拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "impact_nonlinear_2026.md"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

# —— 成本口径（全部按「双边单位 Σ|Δw|」折算，见 cost_reconcile_2026.md）——
MEASURED_SINGLE_BP = 27.23     # cost_grid 现状 reference：1 tick + 佣金，无印花/冲击，单边口径
COMMISSION_BP = 3.00           # 买入+卖出各 3bp → 双边单位上 3.00bp
TICK_BP = 10.62                # 1 tick 滑点，双边单位（单边 21.23bp）
STAMP_BP = 5.00                # 卖出印花税 10bp，双边单位折 5bp
CURRENT_FIXED_BP = 13.62       # 佣金 + 1 tick（无印花、无冲击）= 现状
CURRENT_STAMP_BP = 18.62       # 现状 + 印花 = 更接近现实的固定成本
ASSUMED_BP = 16.0              # alpha_power 历史假设（其实现按双边收费，实际等效 32bp/满仓对倒）

# —— 冲击模型 ——
ANCHOR_IMPACT_BP = 10.0        # 外锚：10bp 冲击 @ 10% 参与率
ANCHOR_P = 0.10
K_BP = ANCHOR_IMPACT_BP / math.sqrt(ANCHOR_P)   # 31.62bp
# 三档资金规模：把「单次 0.95 单位单边换手」映射到 0.5% / 1% / 2% 参与率
BETAS = tuple(round(p / 0.95, 6) for p in (0.005, 0.010, 0.020))
BETA_LABELS = ("0.5%", "1%", "2%")

GATE_TOL = 1e-12
CONTROL_TOL = 1e-6
TURN_TOL = 1e-4


# ——————————————————————— 逐日成本净值（自实现，带闸门） ———————————————————————
def nav_dynamic(mkt: hb.Market, cost_bp: Callable[[float], float], top_n: int = 30,
                period: int = 1, turns_out: list[float] | None = None,
                entries_out: list[list[str]] | None = None,
                stats_out: dict[str, int] | None = None) -> list[float]:
    """与 ``hold_band.nav_with_band(buffer=0, min_hold=0)`` 同一炒法，只把「单位成本」换成逐日函数。

    ``cost_bp(turn)`` 返回当天这一次换仓的 bp/双边单位成本。恒定函数必须与
    ``nav_with_band(unit_cost=c/1e4)`` 逐位相同——这是本脚本的**第一道闸门**。
    """
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    step = max(1, int(period))
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded"):
        counter.setdefault(k, 0)
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - cost_bp(turn) / 1e4 * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
            if turn > 0:
                counter["traded"] += 1
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append(list(held))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def bench_dynamic(panel: pd.DataFrame, n_codes: int, cost_bp: Callable[[float], float],
                  period: int = 1) -> list[float]:
    """池内等权买入持有，逐日成本函数版；恒定函数须与 ``combo_cohort.buyhold_nav`` 逐位相同。"""
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    dates = list(close.index)
    cols = list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    ranking = {d: [c for c in sub.sort_values("factor", ascending=False)["code"].head(n_codes)
                   if c in cidx]
               for d, sub in frame.groupby("date")}
    vals = np.zeros(len(cols))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    step = max(1, int(period))
    for i, d in enumerate(dates):
        if i > 0 and held:
            for c in held:
                j = cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            picks = ranking.get(d) or []
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(cols))
                for c in picks:
                    new_vals[cidx[c]] = target
                turn = sum(abs(new_vals[cidx[c]] - vals[cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - cost_bp(turn) / 1e4 * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
        curve.append(float(vals.sum()) if held else total)
    return curve


# ——————————————————————— 成本模型 ———————————————————————
def fixed_cost(bp: float) -> Callable[[float], float]:
    return lambda _turn: bp


def sqrt_cost(k_bp: float, beta: float, fixed_bp: float) -> Callable[[float], float]:
    """``fixed + 0.5×k×sqrt(p)``：p 是**单边**成交额占 ADV 的比例。

    双边单位 Σ|Δw| 里单边成交只有 turn/2，所以参与率 p = 0.5×turn×beta（beta = 规模/篮子ADV），
    而冲击 bp 只施加在单边成交额上 → 每个双边单位摊到 ``0.5 × impact_bp``。
    """
    def f(turn: float) -> float:
        if turn <= 0:
            return fixed_bp
        p = 0.5 * turn * beta
        return fixed_bp + 0.5 * k_bp * math.sqrt(p)
    return f


def calibrate_from_measured(measured_single_bp: float = MEASURED_SINGLE_BP,
                            commission_bp: float = COMMISSION_BP,
                            tick_bp: float = TICK_BP) -> dict[str, Any]:
    """尝试用 27.23bp 反解冲击系数。现状已被佣金+点差占满时，反解退化为 0。"""
    bilateral = measured_single_bp / 2.0
    fixed = commission_bp + tick_bp
    residual = bilateral - fixed
    return {
        "measured_single_bp": measured_single_bp,
        "measured_bilateral_bp": round(bilateral, 4),
        "fixed_commission_tick_bilateral_bp": round(fixed, 4),
        "impact_residual_bp": round(residual, 4),
        "solvable": bool(residual > 0.5),       # 余量不到半个 bp，等于不可辨识
        "k_bp_if_solvable": (round(ANCHOR_IMPACT_BP / math.sqrt(ANCHOR_P), 4)
                             if residual > 0.5 else 0.0),
    }


def participation(turn: float, beta: float) -> float:
    return 0.5 * turn * beta


# ——————————————————————— 一个窗口的扫描 ———————————————————————
def cost_models() -> list[dict[str, Any]]:
    """成本档位：线性三档 + 平方根（外锚 k，三档规模）+ k±50% 敏感性。"""
    out = [
        {"key": "gross", "label": "毛超额（0 成本）", "fn": fixed_cost(0.0)},
        {"key": "assumed16", "label": f"假设 {ASSUMED_BP:g}bp（alpha_power 旧口径）",
         "fn": fixed_cost(ASSUMED_BP)},
        {"key": "current13_6", "label": f"现状 {CURRENT_FIXED_BP:g}bp（佣金+1 tick，无印花）",
         "fn": fixed_cost(CURRENT_FIXED_BP)},
        {"key": "current18_6", "label": f"现状+印花 {CURRENT_STAMP_BP:g}bp（更接近现实）",
         "fn": fixed_cost(CURRENT_STAMP_BP)},
    ]
    for beta, lab in zip(BETAS, BETA_LABELS):
        out.append({
            "key": f"sqrt_p{lab}",
            "label": f"平方根冲击 k={K_BP:.1f}bp @ 参与率 {lab}（固定 {CURRENT_STAMP_BP:g}bp）",
            "fn": sqrt_cost(K_BP, beta, CURRENT_STAMP_BP),
            "beta": beta,
        })
    for mult, tag in ((0.5, "k×0.5"), (1.5, "k×1.5")):
        out.append({
            "key": f"sqrt_sens_{tag}".replace("×", "x").replace(".", "_"),
            "label": f"平方根敏感性 {tag} @ 参与率 1%（固定 {CURRENT_STAMP_BP:g}bp）",
            "fn": sqrt_cost(K_BP * mult, BETAS[1], CURRENT_STAMP_BP),
            "beta": BETAS[1],
        })
    return out


def event_profile(turns: Sequence[float]) -> dict[str, Any]:
    """单次调仓规模画像：建仓首日单独计，其余按非零日算。"""
    live = [t for i, t in enumerate(turns) if i > 0 and t > 0]
    build = turns[0] if turns else 0.0
    if not live:
        return {"n_events": 0, "build": round(float(build), 4), "median": 0.0,
                "max": 0.0, "min": 0.0, "total": round(float(sum(turns)), 4)}
    return {
        "n_events": len(live),
        "build": round(float(build), 4),
        "median": round(float(np.median(live)), 4),
        "max": round(float(max(live)), 4),
        "min": round(float(min(live)), 4),
        "total": round(float(sum(turns)), 4),
    }


def run_window(built: dict[str, Any], top_n: int) -> dict[str, Any]:
    """一个窗口 × 两种频率 × 全部成本档位。"""
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    models = cost_models()
    rows: dict[str, list[dict[str, Any]]] = {}
    for period in (1, 3):
        per: list[dict[str, Any]] = []
        for m in models:
            turns: list[float] = []
            curve = nav_dynamic(mkt, m["fn"], top_n=top_n, period=period, turns_out=turns)
            bench = bench_dynamic(panel, n_codes, m["fn"], period=1)
            stats = hb.alpha_of(curve, bench, mkt.dates)[0]
            # 成本拖累按 bp 计：Σ(当日双边换手 × 当日 bp)，÷100 就是 pp/窗口
            drag_bp = float(sum(t * m["fn"](t) for t in turns))
            live_max = max([t for t in turns[1:] if t > 0], default=0.0)
            per.append({
                "key": m["key"],
                "label": m["label"],
                "period": period,
                "alpha_annual": stats.get("alpha_annual"),
                "t_stat": stats.get("t_stat"),
                "n_months": stats.get("n_months"),
                "turnover_sum": round(float(sum(turns)), 4),
                "cost_drag_bp": round(drag_bp, 2),
                "max_dd": cc.nav_metrics(curve).get("max_dd"),
                "events": event_profile(turns),
                "participation_max": round(participation(live_max, BETAS[1]), 6),
            })
        rows[f"p{period}"] = per
    return rows


def gate_check(built: dict[str, Any], top_n: int, cost_bp: float = 16.0,
               period: int = 1) -> dict[str, Any]:
    """闸门：恒定成本下 nav_dynamic / bench_dynamic 必须与既有实现逐位相同。"""
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    fn = fixed_cost(cost_bp)
    turns_a: list[float] = []
    turns_b: list[float] = []
    mine = nav_dynamic(mkt, fn, top_n=top_n, period=period, turns_out=turns_a)
    ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
                           turns_out=turns_b)
    curve_diff = float(np.max(np.abs(np.array(mine) - np.array(ref))) if len(mine) == len(ref) else 1e9)
    turn_diff = float(np.max(np.abs(np.array(turns_a) - np.array(turns_b))) if turns_a else 0.0)
    bench_mine = bench_dynamic(panel, n_codes, fn)
    bench_ref = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=cost_bp / 1e4)
    bench_diff = float(np.max(np.abs(np.array(bench_mine) - np.array(bench_ref)))
                       if len(bench_mine) == len(bench_ref) else 1e9)
    return {
        "cost_bp": cost_bp,
        "curve_max_abs_diff": curve_diff,
        "turn_max_abs_diff": turn_diff,
        "bench_max_abs_diff": bench_diff,
        "ok": bool(curve_diff < GATE_TOL and turn_diff < GATE_TOL and bench_diff < GATE_TOL),
    }


def control_vs_alpha_power(rows_ref: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """参照窗月度 p=1 的 16bp 行必须与 alpha_power 落盘对上（换手 + 净超额）。"""
    base = json.loads(ALPHA_POWER_JSON.read_text(encoding="utf-8"))
    row = next(r for r in rows_ref["p1"] if r["key"] == "assumed16")
    turn_diff = abs(float(row["turnover_sum"]) - float(base["cost"]["turnover_sum"]))
    alpha_diff = abs(float(row["alpha_annual"]) - float(base["alpha"]["alpha_annual"]))
    return {
        "turnover_got": row["turnover_sum"],
        "turnover_expected": base["cost"]["turnover_sum"],
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": row["alpha_annual"],
        "alpha_expected": base["alpha"]["alpha_annual"],
        "alpha_diff": round(alpha_diff, 8),
        "ok": bool(turn_diff < TURN_TOL and alpha_diff < CONTROL_TOL),
    }


# ——————————————————————— 判读 ———————————————————————
def compare(rows_under: dict[str, list[dict[str, Any]]],
            rows_ref: dict[str, list[dict[str, Any]]],
            calib: dict[str, Any]) -> list[str]:
    """事先写死的判读规则，不做事后改写。"""
    out: list[str] = []

    def get(rows: dict[str, list[dict[str, Any]]], period: str, key: str) -> dict[str, Any]:
        return next(r for r in rows[period] if r["key"] == key)

    # 1) 单次规模是否同级（决定平方根会不会区别对待两条路径）
    ev = []
    for tag, rows in (("参照窗", rows_ref), ("独立窗", rows_under)):
        for period in ("p1", "p3"):
            g = get(rows, period, "current13_6")["events"]
            ev.append((tag, period, g["median"], g["max"], g["n_events"]))
    q_med = [e[2] for e in ev if e[1] == "p3"]
    m_med = [e[2] for e in ev if e[1] == "p1"]
    ratio = max(q_med) / max(m_med) if max(m_med) > 0 else float("inf")
    out.append(
        "单次规模：季度每次双边换手中位数 "
        + "/".join(f"{x:.2f}" for x in q_med)
        + "、月度 "
        + "/".join(f"{x:.2f}" for x in m_med)
        + f"，季度/月度 = {ratio:.3f}。"
        + ("两边同级（≤1.10），平方根项对两条路径**同倍加价**，不区别对待。"
           if ratio <= 1.10 else
           "季度单次规模明显大于月度：平方根会按参与率惩罚季度，优势会被吃掉一部分。")
    )

    # 2) 成本差：线性 vs 平方根，两窗并排（bp → pp 除以 100）
    for tag, rows in (("参照窗", rows_ref), ("独立窗", rows_under)):
        lin = (get(rows, "p3", "current18_6")["cost_drag_bp"]
               - get(rows, "p1", "current18_6")["cost_drag_bp"]) / 100.0
        sq = {}
        for lab in BETA_LABELS:
            key = f"sqrt_p{lab}"
            sq[lab] = round((get(rows, "p3", key)["cost_drag_bp"]
                             - get(rows, "p1", key)["cost_drag_bp"]) / 100.0, 2)
        out.append(f"{tag}：季度−月度的成本差（pp/窗口）线性 {lin:+.2f}；"
                   f"平方根 " + "、".join(f"{lab} {v:+.2f}" for lab, v in sq.items()) + "。")

    # 3) 优势是否还在：季度累计成本 / 月度累计成本
    for tag, rows in (("参照窗", rows_ref), ("独立窗", rows_under)):
        base = get(rows, "p1", "current18_6")["cost_drag_bp"] or 1e-9
        q = get(rows, "p3", "current18_6")["cost_drag_bp"]
        ratio_lin = q / base
        p_ratio = {}
        for lab in BETA_LABELS:
            key = f"sqrt_p{lab}"
            p_ratio[lab] = round(get(rows, "p3", key)["cost_drag_bp"]
                                 / (get(rows, "p1", key)["cost_drag_bp"] or 1e-9), 4)
        out.append(f"{tag}：季度/月度成本比 线性 {ratio_lin:.3f}；平方根 "
                   + "、".join(f"{lab} {v:.3f}" for lab, v in p_ratio.items())
                   + ("——比例不变（差异只来自单次规模）" if max(p_ratio.values()) < 0.40
                      else "——比例被抬高，省成本被侵蚀") + "。")

    # 4) 判决（事先定死）
    if not calib["solvable"]:
        out.append(
            f"反解退化：现状 {calib['measured_single_bp']:g}bp/单边 = "
            f"{calib['measured_bilateral_bp']:.3f}bp/双边，佣金+1 tick 已占 "
            f"{calib['fixed_commission_tick_bilateral_bp']:.2f}bp，冲击余量 "
            f"{calib['impact_residual_bp']:+.3f}bp——**27.2bp 里没有冲击的空间**，"
            "任何非线性冲击都是在现状之上加码。")
    if ratio <= 1.10:
        out.append(
            "判读（规则事先写死）：两窗季度单次规模与月度同级 → 平方根冲击对两条路径同倍加价，"
            "**降频的成本节省（次数 18→6）不被非线性吃掉**；被改变的只有两者共同的绝对成本，"
            "因此净超额整体下移、打平点下降，但季度相对月度的成本优势比例不变。"
            "这不构成降频成立的理由，只是说明「集中执行」不是它的死因；真正的判决仍要看 forward 台账。")
    else:
        out.append(
            "判读（规则事先写死）：季度单次规模显著大于月度 → 平方根按参与率惩罚集中执行，"
            "降频的成本优势被侵蚀一部分；具体还剩多少见上面两窗的数，**不得**只报线性口径。")
    out.append("promotion_allowed=false：样本内拆解，不改 strategy/，不作为晋升或实盘依据。")
    return out


# ——————————————————————— 渲染 ———————————————————————
def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _t(v: float | None) -> str:
    return "—" if v is None else f"{v:.2f}"


def render(payload: dict[str, Any]) -> str:
    meta, calib, rows_u, rows_r = (payload["meta"], payload["calibration"],
                                   payload["rows"]["under_test"], payload["rows"]["reference"])
    gates, ctl, concl = payload["gates"], payload["control"], payload["conclusion"]
    L: list[str] = []
    L.append("# 换手集中度的非线性冲击：平方根冲击下季度降频的省成本还剩多少")
    L.append("")
    L.append(f"> 生成：`python research/impact_nonlinear.py`（{meta['run_at']}，q-180）")
    L.append(f"> 参照窗 {meta['reference_window'][0]}~{meta['reference_window'][1]}（17 期）｜"
             f"独立窗 {meta['under_test_window'][0]}~{meta['under_test_window'][1]}（12 期，样本内）")
    L.append(f"> 闸门：nav_dynamic / bench_dynamic 与既有实现最大差 "
             f"{gates['reference']['curve_max_abs_diff']:.2e} / "
             f"{gates['under_test']['curve_max_abs_diff']:.2e}"
             f"（容差 {GATE_TOL:.0e}）｜alpha_power 对账 {ctl['turnover_diff']:.2e} / {ctl['alpha_diff']:.2e}")
    L.append("")
    L.append("## 结论（读这段就够）")
    L.append("")
    for line in concl:
        L.append(f"- {line}")
    L.append("")
    L.append("## 一、为什么 27.2bp 反解不出冲击系数")
    L.append("")
    L.append("| 项 | bp/双边单位 | 说明 |")
    L.append("|---|---|---|")
    L.append(f"| 实测现状（cost_grid reference） | {calib['measured_bilateral_bp']:.3f} | "
             f"{calib['measured_single_bp']:g}bp/单边 ÷ 2 |")
    L.append(f"| 佣金 3bp×2 边 | {COMMISSION_BP:.2f} | 买卖各收一次 |")
    L.append(f"| 1 tick 滑点 | {TICK_BP:.2f} | 单边 21.23bp 折双边 |")
    L.append(f"| **冲击余量** | **{calib['impact_residual_bp']:+.3f}** | "
             f"{'可辨识' if calib['solvable'] else '不可辨识（≈0，甚至因四舍五入为负）'} |")
    L.append("")
    L.append("现状口径里 1 tick 点差已经把 27.2bp 占满，**没有给冲击留位置**。所以冲击只能外锚："
             f"10bp @ 10% 参与率 → k = {K_BP:.2f}bp，并按 ±50% 做敏感性。"
             "另外提醒：`buyhold_nav` 把 `unit_cost` 乘在双边 Σ|Δw| 上，历史报告里「16bp 后」"
             "实际等效 32bp/满仓对倒，偏保守——本报告所有成本一律按双边单位列。")
    L.append("")
    L.append("## 二、单次调仓规模与单日参与率")
    L.append("")
    L.append("| 窗口 | 频率 | 实际换仓次数 | 建仓首日 | 单次中位数 | 单次最大 | 窗口累计双边换手 | 最大单日参与率(1%档) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, rows, name in (("reference", rows_r, "参照窗"), ("under_test", rows_u, "独立窗")):
        for period, pname in (("p1", "月度"), ("p3", "季度")):
            g = next(r for r in rows[period] if r["key"] == "current13_6")
            e = g["events"]
            L.append(f"| {name} | {pname} | {e['n_events']} | {e['build']:.2f} | {e['median']:.2f} | "
                     f"{e['max']:.2f} | {g['turnover_sum']:.2f} | "
                     f"{(g['participation_max'] or 0) * 100:.2f}% |")
    L.append("")
    L.append("## 三、两窗并排：各成本口径的净超额")
    L.append("")
    for tag, rows, name in (("reference", rows_r, "参照窗"), ("under_test", rows_u, "独立窗")):
        L.append(f"### {name}")
        L.append("")
        L.append("| 成本口径 | 月度净超额 | 月度 t | 季度净超额 | 季度 t | 季度−月度 |")
        L.append("|---|---|---|---|---|---|")
        keys = [m["key"] for m in cost_models()]
        for key in keys:
            m = next(r for r in rows["p1"] if r["key"] == key)
            q = next(r for r in rows["p3"] if r["key"] == key)
            diff = (q["alpha_annual"] - m["alpha_annual"]
                    if q["alpha_annual"] is not None and m["alpha_annual"] is not None else None)
            L.append(f"| {m['label']} | {_pct(m['alpha_annual'])} | {_t(m['t_stat'])} | "
                     f"{_pct(q['alpha_annual'])} | {_t(q['t_stat'])} | "
                     f"{'—' if diff is None else f'{diff * 100:+.2f}pp'} |")
        L.append("")
    L.append("## 四、成本拖累（窗口累计 bp；÷100 = pp）")
    L.append("")
    L.append("| 窗口 | 频率 | 假设 16bp | 现状 13.6bp | 现状+印花 18.6bp | 平方根 0.5% | 平方根 1% | 平方根 2% |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, rows, name in (("reference", rows_r, "参照窗"), ("under_test", rows_u, "独立窗")):
        for period, pname in (("p1", "月度"), ("p3", "季度")):
            vals = []
            for key in ("assumed16", "current13_6", "current18_6", "sqrt_p0.5%", "sqrt_p1%", "sqrt_p2%"):
                vals.append(next(r for r in rows[period] if r["key"] == key)["cost_drag_bp"])
            L.append(f"| {name} | {pname} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    L.append("")
    L.append("成本拖累 = Σ(当日双边换手 × 当日 bp)，单位 bp；÷100 即 pp/窗口。"
             "与既有报告的「换手 × bp」同量纲，可直接与净超额差对照。")
    L.append("")
    L.append("## 五、限制")
    L.append("")
    for lim in meta["limitations"]:
        L.append(f"- {lim}")
    L.append("")
    return "\n".join(L) + "\n"


# ——————————————————————— 入口 ———————————————————————
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="换手集中度的非线性冲击（q-180）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    calib = calibrate_from_measured()
    built: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    rows: dict[str, Any] = {}
    for tag, (start, end) in (("reference", qw.WINDOW_REFERENCE), ("under_test", qw.WINDOW_UNDER_TEST)):
        built[tag] = qw.build_window(raw, items, start, end, args.top_n)
        gates[tag] = gate_check(built[tag], args.top_n, cost_bp=ASSUMED_BP, period=1)
        print(f"[gate:{tag}] curve_diff={gates[tag]['curve_max_abs_diff']:.2e} "
              f"turn_diff={gates[tag]['turn_max_abs_diff']:.2e} "
              f"bench_diff={gates[tag]['bench_max_abs_diff']:.2e} ok={gates[tag]['ok']}", flush=True)
        rows[tag] = run_window(built[tag], args.top_n)
        for period in ("p1", "p3"):
            for r in rows[tag][period]:
                print(f"[{tag}:{period}] {r['key']:<14} 换手 {r['turnover_sum']:>7.2f}｜"
                      f"净 {_pct(r['alpha_annual'])}｜t {_t(r['t_stat'])}", flush=True)

    if not (gates["reference"]["ok"] and gates["under_test"]["ok"]):
        print("闸门未通过，本报告的结论作废。", flush=True)
        return 1
    ctl = control_vs_alpha_power(rows["reference"])
    if not ctl["ok"]:
        print("alpha_power 对账未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)
        return 1

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/impact_nonlinear.py",
            "top_n": args.top_n,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "n_factors": len(items),
            "k_bp": round(K_BP, 4),
            "betas": list(BETAS),
            "cost_bp_bilateral": {
                "assumed": ASSUMED_BP, "current_fixed": CURRENT_FIXED_BP,
                "current_with_stamp": CURRENT_STAMP_BP,
            },
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "平方根律是外锚假设（10bp @ 10% 参与率，±50%），不是本仓库实测的冲击曲线；"
                "现状 27.2bp 里冲击余量为 0，无法从自身数据反解。",
                "参与率 = 0.5×双边换手×beta，beta = 组合规模/篮子 ADV20；三档 beta 对应 0.5%/1%/2% 单日参与率，"
                "没有逐票 ADV 与成交额拆分，属于聚合近似。",
                "成本按双边单位列；历史报告 16bp 列因 `buyhold_nav` 乘在双边换手上，实际等效 32bp，偏保守。",
                "独立窗 2024-07~2025-06 是这批因子的样本内区间；股票池是今天的 300 只，存在生存者偏差。",
                "未建模涨跌停买不到、停牌、部分成交；分批执行与真实盘口滑点另见 q-172/q-106。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "calibration": calib,
        "gates": gates,
        "control": ctl,
        "rows": rows,
        "conclusion": compare(rows["under_test"], rows["reference"], calib),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
